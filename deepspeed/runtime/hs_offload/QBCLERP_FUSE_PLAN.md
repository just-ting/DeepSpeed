# QBCLERP Fused Decode-Attention Kernel — Implementation Plan

> 這份文件是給 Claude Code 開工前先讀的規格。所有「事實」(shape / dtype / 公式 / 慣例)都已對過原始碼，請**照寫，不要自行重新推導**。每個 phase 都有明確的數值過關條件 (pass gate)，沒過綠燈不准進下一個 phase。

---

## 0. 目標與背景

我們把 KV cache 換成「儲存 QKV projection 之前的 hidden state」。滿 `block_tokens=64` 個 token 就用 QBCLERP codec 壓縮(INT4 group quant + 跨層 anchor/curve LERP)。Decode 時要把 hidden 解壓→解量化→做 KV projection→attention。

**最終目標**:把「解壓 + 解量化 + LERP 重建 + KV projection + RoPE + attention」融成一個 kernel，像 flash-attention 一樣**不把 hidden 或 K/V materialize 到 GPU global memory**。

**開發路線(必須照順序,逐 phase 過關):**

| Phase | 產物 | Pass gate |
|---|---|---|
| 1 | `qbclerp_fused_attn_ref`(naive oracle) + pytest 夾具 | ref output `allclose` 現有 PyTorch rebuild path |
| 2 | `fuse_kv`(dequant+LERP+KVproj 融合，輸出 K/V；attention 接 triton) | K/V `allclose` `_project_past_kv_for_decode`；final `allclose` rebuild |
| 3 | 全融合快版(flash-decoding，啥都不落地) | final `allclose` oracle(多 step generation)；microbench |

Reference precedent:`hs_offload/csrc/adaptive_shared_hidden_int4/ash_fused_attn_ref_cuda.cu`(ASH 的全融合 reference kernel)。我們的 kernel **只差 hidden 重建那一步**;其餘 (RoPE / online softmax / GQA / mask / current-token) 全照抄它。

環境:conda env **`deepspeed_v1`**。GPU 在本機。

---

## 1. 資料結構(已對過 `hs_offload/qbclerp.py`)

### 1.1 壓縮 prefix — `QBCLERPQuantizedArena`(block-major)

設 `B`=batch, `D`=hidden_dim, `T`=block_tokens(=64), `G`=quant_group_size(預設 32)，
`packed_dim = D/2`, `num_groups = D/G`。

| tensor | shape | dtype |
|---|---|---|
| `anchor_q4` | `[num_blocks, num_anchor_slots, B, T, D/2]` | uint8 |
| `anchor_scale` | `[num_blocks, num_anchor_slots, B, T, num_groups]` | fp16 |
| `anchor_min` | `[num_blocks, num_anchor_slots, B, T, num_groups]` | fp16 |
| `curve_q4` | `[num_blocks, num_segments, B, T, D/2]` | uint8 |
| `curve_scale` | `[num_blocks, num_segments, B, T, num_groups]` | fp16 |
| `curve_min` | `[num_blocks, num_segments, B, T, num_groups]` | fp16 |

- innermost (`D/2` 或 `num_groups`)對固定 `(block, slot, b)` 是連續的 → tile load coalesced。
- `num_blocks` 是**預配**的:`ceil(capacity / T)`，`capacity = max(seq_len, max_gen_len, seq_len+T)`。**Fused 路徑只能讀 `encoded_len = cache.seq_len`(= `full_blocks*T`)範圍，不可讀到 capacity 尾端的未初始化區。** 跑之前務必設好 `HS_MAX_GEN_LEN`，否則 arena 容量不足。

### 1.2 未壓縮 tail — `active_blocks_gpu`

- `active_blocks_gpu[layer]`:`[B, T, D]` fp16,**每層各自**存「還沒湊滿 64 的那段原始 hidden」。
- `active_block_lens[layer]`:`[B]` long,目前 tail 有效 token 數。
- **tail 是該層的真實 fp16 hidden，不需要 dequant / LERP**,只要做 KV projection + RoPE + attention。
- 每個 batch 的總長度 = `encoded_len`(壓縮 prefix) + `active_len`(tail)，必須 == `past_lens[b]`。

### 1.3 Schedule(`build_qbclerp_schedule`，以 L=32, prefix=4, stride=3 為例)

- anchors = `{0,1,2,3,6,9,12,15,18,21,24,27,30,31}` → **14 個 anchor slots**
- segments = `(3,6),(6,9),(9,12),(12,15),(15,18),(18,21),(21,24),(24,27),(27,30)` → **9 個 curve segments**
- 每層的 decode 資訊在 `cache.layer_to_decode_info[layer]`(`QBCLERPDecodeInfo`):
  - anchor 層:`is_anchor=True`, `anchor_slot`
  - interior 層:`is_anchor=False`, `segment_id`, `left_anchor_slot`, `right_anchor_slot`, `k`, `n`, `alpha`, `gamma`
  - **`alpha`、`gamma` 已經算好**(`alpha=k/n`,`gamma=k(k-1)/(2(n-1)) - k/2`)。kernel 直接收 scalar，不要在 kernel 內重算。

---

## 2. 數值慣例(務必精確 — 與 ASH 不同處特別標注)

### 2.1 INT4 packing / unpacking
打包(`quantize_qbclerp_int4`):
```
packed = (q[..., 0::2] << 4) | q[..., 1::2]    # even index → 高 nibble, odd → 低 nibble
```
解包:
```
hidden_idx 偶數 → (packed >> 4) & 0x0F
hidden_idx 奇數 → packed & 0x0F
```
(packing 與 ASH 一致。)

### 2.2 Dequant —— ⚠️ 與 ASH 不同
```
group   = h / G                       # 整數除
deq(h)  = q(h) * scale[group] + min[group]      # ★ 乘法 ★
```
**ASH 是 `q/scale + min`(除法)。QBCLERP 是 `q*scale + min`(乘法)。不要照抄 ASH 的 dequant。** 來源:`dequantize_qbclerp_int4`，`decoded = q * scale + min`。

### 2.3 LERP 重建(`qbclerp_decode_layer`)
- anchor 層:`H = deq(anchor_slot)`
- interior 層(**LERP 在 fp32 做，再 cast fp16**):
```
h_left  = deq(left_anchor_slot)    # fp32
h_right = deq(right_anchor_slot)   # fp32
curve   = deq(curve segment_id)    # fp32
H = (1 - alpha)*h_left + alpha*h_right + gamma*curve   # fp32
H = (half)H                        # 投影前 cast 成 fp16
```

### 2.4 RoPE(rotate-half，照 `ash_fused_attn_ref` 那段)
```
half = head_dim/2
k0 = k[d]; k1 = k[d+half]
c0 = cos[token_pos*head_dim + d];      s0 = sin[token_pos*head_dim + d]
c1 = cos[token_pos*head_dim + d+half]; s1 = sin[token_pos*head_dim + d+half]
k_rope[d]      = k0*c0 - k1*s0
k_rope[d+half] = k1*c1 + k0*s1
```
`token_pos` 來自 `token_positions`(past K 的位置),要跟模型的 `rope_apply_fn` 對齊。Query 已在 kernel 外投影 + RoPE 完(decode `q_len=1`)。

### 2.5 投影權重 W_k / W_v
quality / latency 設定 `quant_bits=4, quant_group_size=64`，所以 `k_proj`/`v_proj` 權重是 **INT4**。比照 ASH:**每層在 kernel 外 dequant 成 fp16 傳進來**(權重對所有 token 重用，per-layer 成本可忽略;用 `attn_module._hs_materialize_projection_weight`)。先不要在 kernel 內逐 token dequant 權重。

---

## 3. Kernel 設計

### 3.1 Phase 1 — Oracle `qbclerp_fused_attn_ref`
- 結構**完全照** `ash_fused_attn_ref_kernel`:grid `(num_heads, batch)`、1 thread、serial over `head_dim`/`hidden_dim`、online softmax、`include_current` 處理當前 token、可選 attention_mask。
- **唯一改動**:把 `ash_load_hidden_resolved(...)` 換成 `qbclerp_load_hidden(b, block_idx, local_token, h, decode_info)`,內部依 §2.2/§2.3 做 dequant(+LERP)。
- 還要處理 tail(§1.2):`token >= encoded_len` 時改讀 `active_blocks_gpu[b, token-encoded_len, :]`(fp16，跳過 dequant/LERP)。
- 慢沒關係，**它只當 oracle**。寫一次，永久保留。

### 3.2 Phase 2 — `fuse_kv`
- 一支 kernel 融合 **dequant + LERP + KV projection**;`H[T,D]` 只活在 smem/register，**不寫回 global**;輸出 `K/V` 到 global。
- attention 接現成的 **`hs_offload/triton_decode.py::chunked_decode_attention_kernel`**(已是 online-softmax chunked decode)。
- 投影 GEMM(`H[64,D] @ W[D,D_kv]`，M=64)**用 tensor core**(見 §4)。
- tail + current token 一併處理。
- RoPE:決定 K 輸出是 pre-RoPE 還是 post-RoPE，**驗證時兩邊要一致**(rebuild path 在投影後對 `k_past` 套 RoPE)。

### 3.3 Phase 3 — 全融合快版(flash-decoding)

> **Phase 2 status:已綠(small-D)。** fuse_kv 已驗證:H 真的只在 smem、K/V reference 是真 fp16(§7.2)、weight 轉置對齊 production、補零列用 slice 丟掉。K/V max abs ≈ 2e-3、final ≈ 1.2e-4,都在 2e-2 gate 內約一個量級。Phase 2 這支是 Phase 3 的底子,但下面 ⚠️ 與「Phase 3 要改的三件事」必讀。

#### ⚠️ 硬 blocker:整塊 H 進 smem 撐不到真實 D —— Phase 3 第一件事就是 K 維 tiling
Phase 2 把**整塊** `H[block_tokens, hidden_dim]` 放 dynamic smem = `block_tokens × hidden_dim × 2` bytes。`D=64` toy 測試只要 8KB 所以全綠,但:
- `D=512` → 64KB,超過 48KB 預設,沒 `cudaFuncSetAttribute` opt-in 就 launch 失敗。
- **`D=4096`(Llama-2-7b)→ 512KB,連 opt-in 上限都爆(Ada ~100KB / Hopper ~228KB)→ kernel 根本起不來。**

**修法(Phase 3 必做):沿 hidden(K)維度 tile。** 每次只把 `H[block_tokens, K_TILE]`(`K_TILE` ≈ 16–64,**必須是 16 的倍數**,3a 先用 16)dequant+LERP 進 smem → 累加進 wmma accumulator → 前進,smem 只需 `block_tokens × K_TILE × 2`(數 KB)。這就是 Marlin/AWQ 那類 fused-dequant-GEMM 的標準做法。**先在 §7 加一個真實 D 的測試把這個 blocker 變成紅燈,當 Phase 3 過關前提。**

#### ⚠️⚠️ tiling 的兩個必踩坑(Phase 3a 設計關鍵,別搞錯)
1. **投影的 N 只有 `head_dim`,不是整個 `D_kv`。** Phase 3 是 per-`(batch, kv_head)`,一個 block 只算這一個 kv_head 的 K/V,所以投影是 `H[block_tokens, D] @ W_k[:, this_kv_head]` = `[64, D] @ [D, head_dim]` → **N = head_dim(128),不是 4096**。把 `W_k/W_v` slice 成這個 kv_head 的 `[D, head_dim]` 欄。**Phase 2 投影整個 `D_kv` 是因為它不分 head——別照搬。** 正因為 N 只有 128,output tile `[block_tokens, head_dim]` 的 accumulator 才放得進 register/smem,K 維 reduction loop 才可行。
2. **loop order:k 當外層(reduction)、n 當內層。** 每個 dequant 出來的 `H[block_tokens, K_TILE]` slab 要**被這個 kv_head 的所有 `head_dim/16` 個 n-tile 重用一次後**才前進到下一個 k slab;`acc_k/acc_v` 的 fragments 跨整個 k loop 存活。**千萬不要 n 外 k 內**,那會對每個輸出欄重新 dequant 一次同一塊 H,redundancy 爆掉。

#### Phase 3 要改的三件事(別照搬 Phase 2)
1. **K/V 不能再落 global。** wmma 結果 `store_matrix_sync` 到 **smem**(不是 global),`K_tile/V_tile` 留在片上餵 attention。**不要直接從 wmma fragment 做 attention** —— fragment 的 element→邏輯位置對應是 architecture-specific / 未定義,務必先 store 到 smem 再讀。
2. **RoPE 進 kernel。** Phase 2 在 Python 後處理 rope;Phase 3 要在 kernel 內對 smem 裡的 `K_tile` 套(用 ASH ref 的 in-kernel rope 公式,§2.4),Python 的 per-batch 迴圈整個拿掉。
3. **grid 重架成 flash-decoding** `(batch, kv_head, seq_split)`;Phase 2 的 `(num_blocks, batch)` grid 與逐 batch Python 迴圈都不要帶進去。

#### 結構
- grid:`(batch, kv_head, seq_split)`;block ≈128–256 threads。
- 每個 KV block:K 維 tiling 的 dequant+LERP → wmma 投影 `K_tile/V_tile` → store 到 smem → in-kernel RoPE → 對共用此 kv_head 的所有 q_head 做 online softmax(FMA / warp-reduce)。
- **smem reuse(合法且鼓勵)**:單一 kernel launch 內,把投影後的 `K_tile/V_tile`(在 smem)給共用同一 kv_head 的 q_head 群、以及 online-softmax 累加重用。
- split-K 的話加一支 reduction kernel 合併各 split 的 `(m, l, out)`。
- tail / current token 同 Phase 2(slice 掉補零列;不過 Phase 3 是 in-kernel 處理,raw 段也走同一條 tiling 路徑)。
- **什麼都不落地**:hidden、K/V 都不寫 global。這才是對齊原始目標的版本。
- §6 的 runtime/staging 整合(`decode_path='fused-kernel'`、compressed-only restore、放行 staging 的 raise)在這個 phase 才接。

#### 建議的子分階段(各自過關再前進)
- **3a**:✅ **已綠(real-D)。** K 維 tiling 的全融合,先不 split-K——一個 block 管一個 `(batch, kv_head)`,serial 跑完所有 KV block + online softmax。real-D 誤差 3.7e-4、smem 66KB、253 regs/0 spill。**已知限制(非 bug,3b 要解):** grid 只有 `batch×num_kv_heads` 個 block(B=1 → 32 個,填不滿 GPU);且 Llama-2-7b 是 MHA(`kv_group_size=1`),每個 block 只有 1 個 thread 在做 attention、serial 掃整段 KV。**所以 3a 預期會比 rebuild 慢,正常。**
- **3b**:✅ **已綠。** warp-parallel attention(每 q_head 一個 warp、lane 各持 4 個 `out_i`、QK^T 用 `__shfl_xor` reduce)+ split-K(第二支 reduction kernel,online-softmax 合併已驗證正確)。register 253→176/0 spill,real-D 對 fp16-accum ref 仍綠。microbench 對 3a:1.0–1.7×(機制是 split-K 填滿閒置 SM,非 per-SM residency 上升)。
  - **⚠️ 但 occupancy 沒動:smem(66KB)是 binding constraint,卡 1 block/SM;253→176 砍在非瓶頸資源上。** → 見 3b.1。
- **3b.1**(必做,不是選配了):**把 smem `K_tile/V_tile` 從 fp32 改 fp16**,66KB→~34KB 解到 **2 blocks/SM**。這是這個 config 下**唯一動得了 occupancy 的槓桿**(3b 量出 smem-bound 後,原本的「選配」升級成優先項)。數值安全——production attention 本來就吃 fp16 K/V。改完重測 microbench。
- **3c**:接 runtime/staging(§6),並做**決定性的三角比較**(這才是 ship 不 ship 的依據,不是 3a-vs-3b):
  - **3b vs rebuild path**:證明 fusion 對 naive rebuild 有贏(kernel 有用)。
  - **vs 正常 KV cache**:latency 倍數 = 代價。
  - **peak memory** 三者各量:省下的記憶體 = 好處。
  - 在幾個 context 長度(例如 256 / 1k / 2k / 4k)各量一次 latency + peak mem。跑 lm_eval 確認 task accuracy。

> **設計本質(latency 數字背後,別誤判成 kernel 沒調好):** 因為不存 KV cache、改存壓縮 hidden,**每個 decode step 都要把整段歷史重新 decompress+project**——`O(past_len)`/step,整段生成 `O(T²)`(KV cache 是 `O(T)`)。fused kernel 能省 materialization,**省不掉這份重投影 FLOP**;對 KV cache 而言 compute 必然較慢,換到的是記憶體。3b 報告的「weight 每 KV block 重讀」只是症狀(且 ~1MB weight slice 多半已被 L2 接住),它的 L2-locality tuning 優先度排在 3b.1 與三角比較**之後**。

> **進 3b 前的兩個雜項(已完成):** (a) `test_..._smem_blocker` 已改 `pytest.mark.xfail(strict=True)`;(b) 3a baseline latency 已 microbench(266/1034/2058/4106 → 9.8/24/52.8/113 ms)。

---

## 4. Tensor Core 規則(別一刀切)

- ✅ **KV projection GEMM** 用 tensor core:`H[64,D] @ W_k[D,D_kv]`,`M=64, K=4096`,是甜蜜點。fp16×fp16→fp32 acc(`m16n8k16`),H 在 smem 排成 `ldmatrix` 友善的 layout。
- ❌ **Decode 的 attention matmul 不要上 tensor core**:`q_len=1` → QK^T 與 PV 的 `M=1`,`mma` 要 `M≥16`,硬上會 underutilize。用 FMA / warp-reduce dot product(flash-decoding 標準做法)。

---

## 5. Non-Goals / 約束(明確別做)

- **不做跨層 smem anchor 快取。** forward 是逐層呼叫 attention，smem 不跨 kernel launch / 不跨層存活，架構上做不到。若日後 profiler 證實 dequant-bound，替代方案是「每個 decode step 用一支 kernel 把 anchor 解到 fp16 **global** scratch」——但**先別做**(anchor 是 INT4，bandwidth 只有 fp16 1/4，dequant 又是便宜 ALU，幾乎不是瓶頸；瓶頸是投影 GEMM 與 attention)。
- 不改 codec / storage layout(`qbclerp.py` 的 arena 結構)。
- 不破壞「跨層 / 跨 batch 同步長度」不變量(`_qbclerp_tail_tokens` / `_qbclerp_current_block_idx` 會 raise)。
- 不支援 packed effective-length decode(store 明確拒絕;沿用 shared padded timeline)。

---

## 6. 整合點 / 地雷(改 runtime 時注意)

- `hs_offload/runtime.py` 約 L211–217:qbclerp 目前只放行 `hs_decode_path='rebuild'`。要新增 fused 分支(沿用 ASH 的 env flag 風格,如 `HS_QBCLERP_FUSED_ATTN`)。
- `runtime.py` `_maybe_prepare_decode_attention_ash_fused` 是模板:仿寫 `_maybe_prepare_decode_attention_qbclerp_fused`,掛在 `_prepare_decode_attention_rebuild` 最前面;失敗 fallback 回 rebuild。
- `hs_offload/staging.py` 約 L636–638:qbclerp + `decode_hidden=False` 目前直接 raise。fused/compressed-only 路徑要**放行**並改成「傳 cache/arena handle，跳過全 hidden 解碼」。
- `get_past_hiddens` 已把 `qbclerp_cache` 帶在 `LayerPastHiddens` 裡(連同 `active_blocks_gpu` / `active_block_lens` / `past_lens`)——直接用。
- arena 預配綁 `max_gen_len`:fused 路徑讀 arena 要用 `encoded_len = cache.seq_len`,不是 capacity。

---

## 7. 驗證夾具(Phase 1 就要建好)

`test_qbclerp_fused.py`(小 case，**幾秒內跑完**,不要用全 lm_eval sweep 當內迴圈):
- 小規模:例如 `L=8~12, D=256, G=32, B=1~2, seq=128`(D 要能被 2 與 G 整除)。
- 建 cache → 塞已知隨機 hidden → encode → 取 arena。
- **單元層級**:先測「dequant+LERP 重建」對 `qbclerp_decode_layer` 的輸出(逐層 anchor + interior)。
- **kernel 層級**:ref kernel final output 對現有 PyTorch rebuild path(`_project_past_kv_for_decode` → attention，或直接組 K/V 後 SDPA)做 `torch.allclose`。
- 固定 `atol`(fp16 建議從 `atol=2e-2, rtol=2e-2` 起，依實測收緊);用 env flag 開關 compare(對齊既有 `HS_QBCLERP_COMPARE` 風格)。
- Phase 2/3 共用同一夾具,各加自己的 K/V 與 final 比對。

> **Phase 1 status:已綠。** ref oracle 對 PyTorch rebuild path,8 層全測(anchor {0,1,4,7} + interior {2,3,5,6})、tail + current + GQA,max abs diff ≈ 6e-5(純 fp16 rounding noise)。下面兩個 note 是 Phase 2/3 判讀對錯的前提,務必先讀。

### 7.1 容忍度的心理預期(Phase 3 必讀)
現在 oracle 的投影與 attention **全跑 fp32**,所以誤差才到 6e-5。等 Phase 3 投影改用 **fp16 tensor-core mma**,對這支 fp32 oracle 的誤差會跳到大約 **`1e-3 ~ 1e-2`**——**這是 fp16 累加的正常現象,不是 bug**。判讀規則:
- `atol=2e-2, rtol=2e-2` 應該還守得住,**誤差從 6e-5 變成 ~1e-2 不算退步**,別去追這個幻影 regression。
- 若要把「演算法錯」跟「fp16 精度損失」分開,**另做一支 fp16-accum 的 reference**(投影/attention 都用 fp16 accumulate)專門比 Phase 3;對 fp16 reference 應該回到 ~1e-3 以內,對 fp32 oracle 則允許 ~1e-2。兩者一起看才能定位問題。
- 不要為了讓 Phase 3 對齊 6e-5 而把 GEMM 退回 fp32 accumulate——那會犧牲掉 tensor core 的意義。

### 7.2 Phase 2 的 K/V 比對要對齊 production dtype(Phase 2 必讀)
§3.2 的 pass gate 是「K/V `allclose` `_project_past_kv_for_decode`」。注意真正 runtime 裡那支是用 `attn_module.k_proj/v_proj` 在 **`compute_dtype`(通常 fp16)** 下投影的,**跟 Phase 1 測試 reference 的 fp32 matmul 不一樣**。所以:
- Phase 2 夾具的 K/V reference **必須用跟 production 相同的投影 dtype**(fp16 投影 → 量出 fp16 K/V),否則會把 fp16 投影誤差誤判成 kernel bug。
- 一致性檢查:RoPE 要在投影**之後**對 `k_past` 套(rebuild path 的順序),pre/post-RoPE 兩邊要對齊同一個版本再比。
- 先用「K/V `allclose`」鎖住投影正確性,再比 final attention output;K/V 過了 final 還錯,問題就在 attention 串接(triton wiring / mask / GQA repeat),範圍立刻縮小。

### 7.3 必加一個「真實 D」的測試(Phase 3 必讀,擋 smem blocker)
toy 的 `D=64` 測試會把「H 放不放得進 smem」整個藏住(見 §3.3 ⚠️)。**Phase 3 開工前先加一個接近真實的 case** 進夾具:
- 例如 `D=2048` 或 `D=4096`(少層即可,例如 `L=2~4`,seq 用 1–2 個 block 就好,維持秒級)。
- 這個 case 跑 fuse_kv / 全融合 kernel,**對 §7.1 的 fp16-accum reference** 比 `allclose`。
- **預期:在 K 維 tiling 做好之前,這個測試會因 smem 超限直接 launch 失敗(紅燈)** —— 這正是我們要的訊號,把它當 Phase 3 的過關前提。tiling 做完後它要轉綠,且 toy-D 的既有測試不能退。
- 同時驗 `D % K_TILE == 0`、`D_kv % 16 == 0`、`block_tokens % 16 == 0` 這些 wmma 整除前提在真實維度下成立(Llama-2-7b:`D=4096, D_kv=4096, head_dim=128`,皆 OK)。

---

## 8. Build / Test 迴圈

- 新增 csrc 目錄,鏡像 ASH:`hs_offload/csrc/qbclerp_int4/`
  - `qbclerp_fused_attn_ref_cuda.cu`、`qbclerp_layout.cuh`(dequant/LERP/offset helpers)、`qbclerp_fused.cpp`(pybind)、`setup.py`。
- build:該目錄 `setup.py` + ninja(參考 `csrc/adaptive_shared_hidden_int4/setup.py`)。
- 全程在 `conda env deepspeed_v1`;ninja build 與 pytest 都要 agent 自己跑過綠燈。

---

## 9. 給 Claude Code 的逐 phase 指令(範圍要極窄)

**Phase 1**
```
讀 QBCLERP_FUSE_PLAN.md、hs_offload/qbclerp.py、
hs_offload/csrc/adaptive_shared_hidden_int4/ash_fused_attn_ref_cuda.cu。
只做 Phase 1：移植成 qbclerp_fused_attn_ref（唯一改動是 hidden 重建，
照 §2 的 dequant(乘法) + LERP；tail 走 §1.2 fp16 路徑），
並建 test_qbclerp_fused.py（§7）。先別碰 fuse_kv，也先別優化。
ninja build + pytest 在 deepspeed_v1 裡自己跑到綠燈再回報。
```
**Phase 2**(Phase 1 綠燈後)
```
只做 Phase 2 fuse_kv（§3.2）：dequant+LERP+KV projection 融成一支 kernel，
H 只在 smem，輸出 K/V；attention 接 triton_decode。投影 GEMM 上 tensor core，
attention 不上（§4）。pass gate：K/V allclose _project_past_kv_for_decode，
且 final allclose rebuild。沿用 §7 夾具。
```
**Phase 3**(Phase 2 綠燈後;先做 3a)
```
QBCLERP_FUSE_PLAN.md §3.3 與 §7.3 已更新。Phase 2 已綠(small-D)。
先做 Phase 3a（不要做 3b/3c）：

0. 先在 test_qbclerp_fused.py 加一個真實 D 的測試（§7.3，D=2048 或 4096、L=2~4），
   對 §7.1 的 fp16-accum reference 比 allclose。預期它現在會因 smem 超限 launch 失敗——
   先讓我看到這個紅燈，確認 blocker 暴露出來。
1. 改全融合 kernel：沿 hidden(K)維度 tile（K_TILE≈16~64），只把 H[block_tokens,K_TILE]
   進 smem、累加進 wmma accumulator（§3.3 ⚠️）。wmma 結果 store 到 smem，K/V 不落 global；
   不要從 wmma fragment 直接做 attention（先 store smem 再讀）。RoPE 進 kernel（§2.4）。
   一個 block 管一個 (batch, kv_head)，serial 跑所有 KV block + online softmax，先不 split-K。
2. tail/current 走同一條 tiling 路徑（slice 掉補零列）。

pass gate：真實 D 測試 + toy-D 既有測試全綠；對 fp16-accum reference ~1e-3、
對 fp32 oracle 容許 ~1e-2（§7.1，別追幻影 regression）。先別碰 runtime.py / staging.py。
ninja build + pytest 在 deepspeed_v1 自己跑綠，回報附各組 max abs diff + smem 用量。
```
**Phase 3b.1**(3b 已綠後;先做這個再進 3c)
```
QBCLERP_FUSE_PLAN.md §3.3 3b 已綠、3b.1 子階段已加。3b 量出 occupancy 卡在
smem-bound（66KB → 1 block/SM），register 砍在非瓶頸上。做 Phase 3b.1：

把 3b kernel 的 smem K_tile/V_tile 從 fp32 改 fp16（66KB → ~34KB），解到 2 blocks/SM。
這是這個 config 下唯一動得了 occupancy 的槓桿。數值安全（production attention
本來就吃 fp16 K/V），但仍要對 §7.1 fp16-accum reference 驗 allclose（real-D + toy-D 全綠）。
RoPE 在 smem 對 fp16 K_tile 套即可。

pass gate：全綠；回報新的 smem/block、blocks/SM（要到 2）、以及對 3b 的 microbench
（latency 應再降一段）。先別碰 runtime.py / staging.py。ninja build + pytest 自己跑綠。
```
**Phase 3c**(3b.1 綠燈後)
```
做 Phase 3c：接 §6 的 runtime/staging 整合（decode_path='fused-kernel'、
compressed-only restore、放行 staging raise）。

整合完成後做「決定性三角比較」（§3.3 3c）——這才是 ship 依據：
在 context = 256/1k/2k/4k 各量一次：
  (a) 3b.1 fused kernel  (b) rebuild path  (c) 正常 KV cache
三者的 per-step latency 與 peak memory。再跑 lm_eval 確認 task accuracy 沒掉。
回報這張表 + accuracy。獨立一個 session。
（weight-reread 的 L2 tuning 排在這之後，別在 3c 順手做。）
```

---

## 10. 一句話總結
**ref 是 oracle 不是優化起點;fuse_kv 是第一個真正的優化里程碑;每一步先過 allclose 綠燈再談速度;tensor core 只上投影 GEMM;不要做跨層 smem anchor 快取。**
