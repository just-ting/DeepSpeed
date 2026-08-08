#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#include "qbclerp_layout.cuh"

namespace wmma = nvcuda::wmma;

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has unexpected dtype")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

namespace {

constexpr int kWmmaTile = 16;
constexpr int kMaxHeadDim = 256;
constexpr int kNumWarps = 4;  // fixed launch config: blockDim.x == 128 == kNumWarps*32

__device__ __forceinline__ float load_half(const __half* p, int64_t idx) { return __half2float(p[idx]); }

// Phase 3b (§3.3 3b, + 3b.1's smem halving) -- same K-dim tiled dequant+LERP
// -> tensor-core projection -> smem K/V -> in-kernel RoPE structure as Phase
// 3a, with three changes:
//
// 1. Attention parallelism is a *warp* per q_head (not a single thread).
//    Each lane owns `kElemsPerLane = ceil(head_dim/32)` elements of the
//    online-softmax accumulator `out_i` (4 for head_dim=128, vs. 3a's single
//    thread owning all 128) -- QK^T is a per-lane partial dot product
//    reduced via `__shfl_xor_sync`, broadcasting the same scalar score to
//    every lane so each lane's local (m,l) bookkeeping stays identical and
//    PV becomes a per-lane FMA over its own slice. This is what brings
//    register usage down from 3a's 253/thread.
// 2. Split-K over the KV-block sequence: grid gains a third dimension
//    (`seq_split`); each block only serially walks its assigned
//    [split_start, split_end) sub-range of KV blocks (every split is
//    guaranteed non-empty by the host's clamping) and writes its partial
//    (m, l, out) to global scratch instead of finalizing. A second,
//    untemplated reduction kernel (`qbclerp_phase3b_reduce_kernel`) merges
//    the splits per (batch, q_head) with the standard online-softmax merge
//    rule and writes the final fp16 output.
// 3. (3b.1) smem K_tile/V_tile are fp16, not fp32 -- this is the lever that
//    actually moves occupancy for this config (66KB/block was smem-bound at
//    1 block/SM regardless of the register cut from #1; fp16 K/V roughly
//    halves that). `wmma::store_matrix_sync` only writes the accumulator's
//    native fp32 type, and we are explicitly forbidden from reading fp32
//    fragment elements directly (architecture-specific layout, §3.3) -- so
//    each warp stores its 16x16 tile to a small *per-warp* fp32 smem scratch
//    (`kWmmaTile*kWmmaTile` floats, reused for K then V) and then
//    cast-copies that into the real fp16 K_tile/V_tile. This scratch is
//    `kNumWarps*256*4 = 4KB`, independent of head_dim -- much smaller than
//    the K/V tiles themselves at any real head_dim.
//
// Hidden and K/V still never touch global memory; only the small per-split
// (m, l, out) scratch does, which is the explicit split-K reduction contract
// (§3.3: "split-K 的話加一支 reduction kernel 合併各 split 的 (m,l,out)").
template <int N_TILES>
__global__ void qbclerp_phase3b_attn_kernel(
    QBCLERPArenaPtrs ptrs,
    QBCLERPPolicy policy,
    QBCLERPLayerInfo info,
    const int num_compressed_blocks,
    const int blocks_per_split,
    const __half* __restrict__ raw_hidden,       // [B, block_tokens, hidden_dim]
    const int64_t* __restrict__ raw_valid_len,   // [B]
    const __half* __restrict__ weight_k,         // [hidden_dim, D_kv]
    const __half* __restrict__ weight_v,
    const int dkv,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const __half* __restrict__ query_rope,       // [B, num_heads, head_dim]
    const __half* __restrict__ cos,              // [rope_seq_len, head_dim]
    const __half* __restrict__ sin,
    const int rope_seq_len,
    const int64_t* __restrict__ token_positions, // [B, max_seq_len], or nullptr -> token_pos = global token index
    const int max_seq_len,
    const float scale,
    float* __restrict__ m_partial,                // [B, num_heads, num_splits]
    float* __restrict__ l_partial,                // [B, num_heads, num_splits]
    float* __restrict__ out_partial                // [B, num_heads, num_splits, head_dim]
) {
    extern __shared__ unsigned char smem_raw[];
    const int block_tokens = policy.block_tokens;
    const int hidden_dim = policy.hidden_dim;

    __half* H_slab = reinterpret_cast<__half*>(smem_raw);
    unsigned char* after_h_slab = smem_raw + static_cast<size_t>(block_tokens) * kWmmaTile * sizeof(__half);
    float* store_scratch = reinterpret_cast<float*>(after_h_slab);  // [kNumWarps][kWmmaTile*kWmmaTile], reused for K then V
    unsigned char* after_scratch = after_h_slab + static_cast<size_t>(kNumWarps) * kWmmaTile * kWmmaTile * sizeof(float);
    __half* K_tile = reinterpret_cast<__half*>(after_scratch);
    __half* V_tile = K_tile + static_cast<size_t>(block_tokens) * head_dim;

    const int b = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int m_tiles = block_tokens / kWmmaTile;
    const int num_k_tiles = hidden_dim / kWmmaTile;
    const int kv_group_size = num_heads / num_kv_heads;
    const int encoded_len = num_compressed_blocks * block_tokens;
    const int total_kv_blocks = num_compressed_blocks + 1;  // +1: combined tail+current raw block (§1.2)

    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(total_kv_blocks, split_start + blocks_per_split);
    // Host guarantees split_start < total_kv_blocks for every launched split
    // (no empty splits), so the loop below always runs >=1 iteration and
    // m_i/l_i/out_i are never left at their uninitialized identity values.

    constexpr int kElemsPerLane = (N_TILES * kWmmaTile + 31) / 32;  // e.g. head_dim=128 -> 4

    const bool is_attn_warp = warp_id < kv_group_size;
    const int q_head = kv_head * kv_group_size + warp_id;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float out_i[kElemsPerLane];
    if (is_attn_warp) {
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) out_i[i] = 0.0f;
    }

    for (int kv_block = split_start; kv_block < split_end; ++kv_block) {
        const bool is_compressed = kv_block < num_compressed_blocks;
        const int valid_len = is_compressed ? block_tokens : static_cast<int>(raw_valid_len[b]);
        const int token_base = is_compressed ? kv_block * block_tokens : encoded_len;

        wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float> acc_k[N_TILES];
        wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float> acc_v[N_TILES];
        for (int n = 0; n < N_TILES; ++n) {
            wmma::fill_fragment(acc_k[n], 0.0f);
            wmma::fill_fragment(acc_v[n], 0.0f);
        }

        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            const int h_base = k_tile * kWmmaTile;
            for (int idx = tid; idx < block_tokens * kWmmaTile; idx += num_threads) {
                const int local_token = idx / kWmmaTile;
                const int h_off = idx - local_token * kWmmaTile;
                const int h = h_base + h_off;
                float value = 0.0f;
                if (local_token < valid_len) {
                    value = is_compressed
                        ? qbclerp_load_hidden(ptrs, policy, info, b, kv_block, local_token, h)
                        : __half2float(raw_hidden[(static_cast<int64_t>(b) * block_tokens + local_token) * hidden_dim + h]);
                }
                H_slab[idx] = __float2half_rn(value);
            }
            __syncthreads();

            if (warp_id < m_tiles) {
                wmma::fragment<wmma::matrix_a, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, H_slab + (warp_id * kWmmaTile) * kWmmaTile, kWmmaTile);
                for (int n = 0; n < N_TILES; ++n) {
                    const int64_t col_base = static_cast<int64_t>(kv_head) * head_dim + n * kWmmaTile;
                    wmma::fragment<wmma::matrix_b, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> bk_frag, bv_frag;
                    wmma::load_matrix_sync(bk_frag, weight_k + static_cast<int64_t>(h_base) * dkv + col_base, dkv);
                    wmma::load_matrix_sync(bv_frag, weight_v + static_cast<int64_t>(h_base) * dkv + col_base, dkv);
                    wmma::mma_sync(acc_k[n], a_frag, bk_frag, acc_k[n]);
                    wmma::mma_sync(acc_v[n], a_frag, bv_frag, acc_v[n]);
                }
            }
            __syncthreads();
        }

        if (warp_id < m_tiles) {
            float* warp_scratch = store_scratch + warp_id * (kWmmaTile * kWmmaTile);
            for (int n = 0; n < N_TILES; ++n) {
                // store_matrix_sync only writes the accumulator's native fp32
                // type; cast-copy through the small fp32 scratch instead of
                // touching fragment elements directly (forbidden -- §3.3).
                wmma::store_matrix_sync(warp_scratch, acc_k[n], kWmmaTile, wmma::mem_row_major);
                __syncwarp();
                for (int idx = lane_id; idx < kWmmaTile * kWmmaTile; idx += 32) {
                    const int local_token = warp_id * kWmmaTile + idx / kWmmaTile;
                    const int global_col = n * kWmmaTile + (idx % kWmmaTile);
                    K_tile[static_cast<size_t>(local_token) * head_dim + global_col] = __float2half_rn(warp_scratch[idx]);
                }
                __syncwarp();

                wmma::store_matrix_sync(warp_scratch, acc_v[n], kWmmaTile, wmma::mem_row_major);
                __syncwarp();
                for (int idx = lane_id; idx < kWmmaTile * kWmmaTile; idx += 32) {
                    const int local_token = warp_id * kWmmaTile + idx / kWmmaTile;
                    const int global_col = n * kWmmaTile + (idx % kWmmaTile);
                    V_tile[static_cast<size_t>(local_token) * head_dim + global_col] = __float2half_rn(warp_scratch[idx]);
                }
                __syncwarp();
            }
        }
        __syncthreads();

        const int half_dim = head_dim / 2;
        for (int idx = tid; idx < block_tokens * half_dim; idx += num_threads) {
            const int local_token = idx / half_dim;
            const int d = idx - local_token * half_dim;
            if (local_token >= valid_len) continue;
            // §2.4 / a real (possibly left-padded) decode batch: position
            // comes from token_positions (the model's own position_ids), not
            // the raw past-sequence index -- see qbclerp_phase3a_attn_cuda.cu's
            // matching comment for the bug this fixes.
            const int global_token = token_base + local_token;
            const int token_pos = (token_positions != nullptr)
                ? static_cast<int>(token_positions[static_cast<int64_t>(b) * max_seq_len + global_token])
                : global_token;
            if (token_pos < 0 || token_pos >= rope_seq_len) continue;
            __half* row = K_tile + static_cast<size_t>(local_token) * head_dim;
            const float k0 = __half2float(row[d]);
            const float k1 = __half2float(row[d + half_dim]);
            const float c0 = load_half(cos, static_cast<int64_t>(token_pos) * head_dim + d);
            const float s0 = load_half(sin, static_cast<int64_t>(token_pos) * head_dim + d);
            const float c1 = load_half(cos, static_cast<int64_t>(token_pos) * head_dim + d + half_dim);
            const float s1 = load_half(sin, static_cast<int64_t>(token_pos) * head_dim + d + half_dim);
            row[d] = __float2half_rn(k0 * c0 - k1 * s0);
            row[d + half_dim] = __float2half_rn(k1 * c1 + k0 * s1);
        }
        __syncthreads();

        if (is_attn_warp) {
            for (int local_token = 0; local_token < valid_len; ++local_token) {
                const __half* k_row = K_tile + static_cast<size_t>(local_token) * head_dim;
                const __half* v_row = V_tile + static_cast<size_t>(local_token) * head_dim;

                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const int d = lane_id * kElemsPerLane + i;
                    if (d < head_dim) {
                        const float q = load_half(query_rope, (static_cast<int64_t>(b) * num_heads + q_head) * head_dim + d);
                        partial += q * __half2float(k_row[d]);
                    }
                }
                float score = partial;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    score += __shfl_xor_sync(0xffffffffu, score, offset);
                }
                score *= scale;

                const float m_new = fmaxf(m_i, score);
                const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
                const float p = expf(score - m_new);
                #pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const int d = lane_id * kElemsPerLane + i;
                    if (d < head_dim) {
                        out_i[i] = out_i[i] * alpha + p * __half2float(v_row[d]);
                    }
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (is_attn_warp) {
        const int64_t base = (static_cast<int64_t>(b) * num_heads + q_head) * num_splits + split_idx;
        if (lane_id == 0) {
            m_partial[base] = m_i;
            l_partial[base] = l_i;
        }
        float* out_dst = out_partial + base * head_dim;
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane_id * kElemsPerLane + i;
            if (d < head_dim) out_dst[d] = out_i[i];
        }
    }
}

// Untemplated: merges num_splits partial (m, l, out) states per (batch,
// q_head) via the standard online-softmax merge rule. Grid (batch,
// num_heads); each block's threads stride over head_dim, redundantly
// recomputing the small (<=a few dozen splits) scalar merge per thread --
// cheap, and avoids any cross-thread communication for it.
__global__ void qbclerp_phase3b_reduce_kernel(
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    const float* __restrict__ out_partial,
    const int num_splits,
    const int head_dim,
    const int num_heads,
    __half* __restrict__ output) {
    const int b = blockIdx.x;
    const int q_head = blockIdx.y;
    const int64_t base = (static_cast<int64_t>(b) * num_heads + q_head) * num_splits;

    float m_final = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        m_final = fmaxf(m_final, m_partial[base + s]);
    }
    float l_final = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        l_final += l_partial[base + s] * expf(m_partial[base + s] - m_final);
    }

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float alpha = expf(m_partial[base + s] - m_final);
            acc += out_partial[(base + s) * head_dim + d] * alpha;
        }
        const float value = (l_final > 0.0f) ? (acc / l_final) : 0.0f;
        output[(static_cast<int64_t>(b) * num_heads + q_head) * head_dim + d] = __float2half_rn(value);
    }
}

template <int N_TILES>
void launch_phase3b_project(
    QBCLERPArenaPtrs ptrs,
    QBCLERPPolicy policy,
    QBCLERPLayerInfo info,
    int num_compressed_blocks,
    int blocks_per_split,
    const __half* raw_hidden,
    const int64_t* raw_valid_len,
    const __half* weight_k,
    const __half* weight_v,
    int dkv,
    int head_dim,
    int num_heads,
    int num_kv_heads,
    const __half* query_rope,
    const __half* cos,
    const __half* sin,
    int rope_seq_len,
    const int64_t* token_positions,
    int max_seq_len,
    float scale,
    float* m_partial,
    float* l_partial,
    float* out_partial,
    int batch_size,
    int num_splits,
    size_t smem_bytes,
    cudaStream_t stream) {
    auto* kernel = &qbclerp_phase3b_attn_kernel<N_TILES>;
    if (smem_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    dim3 grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits));
    dim3 block(128, 1, 1);
    kernel<<<grid, block, smem_bytes, stream>>>(
        ptrs, policy, info, num_compressed_blocks, blocks_per_split, raw_hidden, raw_valid_len, weight_k, weight_v,
        dkv, head_dim, num_heads, num_kv_heads, query_rope, cos, sin, rope_seq_len,
        token_positions, max_seq_len, scale, m_partial, l_partial, out_partial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

// Runs the K-dim tiled projection + warp-parallel attention, but stops
// *before* the cross-split reduction -- returns the raw per-split
// (m, l, out) state instead of a finalized fp16 output. This exists so the
// runtime integration can fold in one more "split" (the current decode
// token, whose K/V are already projected+RoPE'd by the model's own
// k_proj/v_proj before HS offload ever sees them -- see
// _maybe_prepare_decode_attention_qbclerp_fused) via the *same*
// qbclerp_phase3b_reduce_kernel, without re-deriving the online-softmax
// merge math in Python. qbclerp_phase3b_attn_cuda (below) is a thin wrapper
// around this that immediately reduces with no extra split, preserving its
// existing (and already pytest-covered) contract exactly.
std::vector<torch::Tensor> qbclerp_phase3b_project_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor raw_valid_len,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    torch::Tensor query_states,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_compressed_blocks,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    int64_t num_splits_requested) {
    CHECK_INPUT(anchor_q4);
    CHECK_INPUT(anchor_scale);
    CHECK_INPUT(anchor_min);
    CHECK_DTYPE(anchor_q4, torch::kUInt8);
    CHECK_DTYPE(anchor_scale, torch::kFloat16);
    CHECK_DTYPE(anchor_min, torch::kFloat16);
    if (curve_q4.numel() > 0) {
        CHECK_INPUT(curve_q4);
        CHECK_INPUT(curve_scale);
        CHECK_INPUT(curve_min);
        CHECK_DTYPE(curve_q4, torch::kUInt8);
        CHECK_DTYPE(curve_scale, torch::kFloat16);
        CHECK_DTYPE(curve_min, torch::kFloat16);
    }
    CHECK_INPUT(raw_hidden);
    CHECK_DTYPE(raw_hidden, torch::kFloat16);
    CHECK_INPUT(raw_valid_len);
    CHECK_DTYPE(raw_valid_len, torch::kInt64);
    CHECK_INPUT(weight_k_gemm);
    CHECK_INPUT(weight_v_gemm);
    CHECK_DTYPE(weight_k_gemm, torch::kFloat16);
    CHECK_DTYPE(weight_v_gemm, torch::kFloat16);
    CHECK_INPUT(query_states);
    CHECK_DTYPE(query_states, torch::kFloat16);
    CHECK_INPUT(cos);
    CHECK_INPUT(sin);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);
    if (token_positions.numel() > 0) {
        CHECK_INPUT(token_positions);
        CHECK_DTYPE(token_positions, torch::kInt64);
        TORCH_CHECK(token_positions.dim() == 2 && token_positions.size(0) == batch_size, "token_positions must be [B, max_seq_len]");
    }

    TORCH_CHECK(block_tokens > 0 && (block_tokens % kWmmaTile) == 0, "block_tokens must be a positive multiple of 16");
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % kWmmaTile) == 0, "hidden_dim must be a positive multiple of 16");
    TORCH_CHECK(head_dim > 0 && (head_dim % kWmmaTile) == 0, "head_dim must be a positive multiple of 16");
    TORCH_CHECK(head_dim <= kMaxHeadDim, "head_dim must be <= ", kMaxHeadDim);
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0 && (num_heads % num_key_value_heads) == 0, "invalid GQA head counts");
    const int64_t kv_group_size = num_heads / num_key_value_heads;
    TORCH_CHECK(kv_group_size <= 4, "Phase 3b: kv_group_size must be <= num_warps_per_block (4); "
        "larger GQA groups need multi-q-head-per-warp serialization, not implemented in 3b");
    TORCH_CHECK(weight_k_gemm.dim() == 2 && weight_k_gemm.size(0) == hidden_dim, "weight_k_gemm must be [hidden_dim, D_kv]");
    TORCH_CHECK(weight_v_gemm.sizes() == weight_k_gemm.sizes(), "weight_v_gemm shape must match weight_k_gemm");
    const int64_t dkv = weight_k_gemm.size(1);
    TORCH_CHECK((dkv % kWmmaTile) == 0, "D_kv must be a multiple of 16");
    TORCH_CHECK(raw_valid_len.dim() == 1 && raw_valid_len.size(0) == batch_size, "raw_valid_len must be [B]");
    TORCH_CHECK(raw_hidden.dim() == 3 && raw_hidden.size(0) == batch_size && raw_hidden.size(1) == block_tokens && raw_hidden.size(2) == hidden_dim, "raw_hidden must be [B, block_tokens, hidden_dim]");
    TORCH_CHECK(query_states.dim() == 3 && query_states.size(0) == batch_size && query_states.size(1) == num_heads && query_states.size(2) == head_dim, "query_states must be [B, num_heads, head_dim]");
    TORCH_CHECK(num_splits_requested >= 1, "num_splits_requested must be >= 1");

    const int total_kv_blocks = static_cast<int>(num_compressed_blocks) + 1;
    const int blocks_per_split = static_cast<int>((total_kv_blocks + num_splits_requested - 1) / num_splits_requested);
    const int num_splits = (total_kv_blocks + blocks_per_split - 1) / blocks_per_split;  // every split non-empty by construction

    const int n_tiles = static_cast<int>(head_dim / kWmmaTile);

    const auto fp32_options = torch::TensorOptions().dtype(torch::kFloat32).device(weight_k_gemm.device());
    auto m_partial = torch::empty({batch_size, num_heads, num_splits}, fp32_options);
    auto l_partial = torch::empty({batch_size, num_heads, num_splits}, fp32_options);
    auto out_partial = torch::empty({batch_size, num_heads, num_splits, head_dim}, fp32_options);

    QBCLERPPolicy policy;
    policy.batch_size = static_cast<int>(batch_size);
    policy.block_tokens = static_cast<int>(block_tokens);
    policy.hidden_dim = static_cast<int>(hidden_dim);
    policy.quant_group_size = static_cast<int>(quant_group_size);
    policy.num_anchor_slots = static_cast<int>(num_anchor_slots);
    policy.num_segments = static_cast<int>(num_segments);

    QBCLERPLayerInfo info;
    info.is_anchor = static_cast<int>(is_anchor);
    info.anchor_slot = static_cast<int>(anchor_slot);
    info.segment_id = static_cast<int>(segment_id);
    info.left_anchor_slot = static_cast<int>(left_anchor_slot);
    info.right_anchor_slot = static_cast<int>(right_anchor_slot);
    info.alpha = static_cast<float>(alpha);
    info.gamma = static_cast<float>(gamma);

    QBCLERPArenaPtrs ptrs;
    ptrs.anchor_q4 = anchor_q4.data_ptr<uint8_t>();
    ptrs.anchor_scale = reinterpret_cast<const __half*>(anchor_scale.data_ptr<at::Half>());
    ptrs.anchor_min = reinterpret_cast<const __half*>(anchor_min.data_ptr<at::Half>());
    ptrs.curve_q4 = curve_q4.numel() == 0 ? nullptr : curve_q4.data_ptr<uint8_t>();
    ptrs.curve_scale = curve_scale.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(curve_scale.data_ptr<at::Half>());
    ptrs.curve_min = curve_min.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(curve_min.data_ptr<at::Half>());

    const at::cuda::OptionalCUDAGuard device_guard(device_of(weight_k_gemm));
    // H_slab (fp16) + per-warp fp32 store scratch (kNumWarps*16*16, reused for
    // K then V) + K_tile/V_tile (fp16, 3b.1 -- was fp32 in plain 3b, halving
    // this from ~66KB to ~38KB at head_dim=128 is what unlocks 2 blocks/SM).
    const size_t smem_bytes = static_cast<size_t>(block_tokens) * kWmmaTile * sizeof(__half)
        + static_cast<size_t>(kNumWarps) * kWmmaTile * kWmmaTile * sizeof(float)
        + 2 * static_cast<size_t>(block_tokens) * static_cast<size_t>(head_dim) * sizeof(__half);
    auto stream = at::cuda::getCurrentCUDAStream();

    const __half* raw_hidden_ptr = reinterpret_cast<const __half*>(raw_hidden.data_ptr<at::Half>());
    const __half* weight_k_ptr = reinterpret_cast<const __half*>(weight_k_gemm.data_ptr<at::Half>());
    const __half* weight_v_ptr = reinterpret_cast<const __half*>(weight_v_gemm.data_ptr<at::Half>());
    const __half* query_ptr = reinterpret_cast<const __half*>(query_states.data_ptr<at::Half>());
    const __half* cos_ptr = reinterpret_cast<const __half*>(cos.data_ptr<at::Half>());
    const __half* sin_ptr = reinterpret_cast<const __half*>(sin.data_ptr<at::Half>());
    float* output_m_ptr = m_partial.data_ptr<float>();
    float* output_l_ptr = l_partial.data_ptr<float>();
    float* output_out_ptr = out_partial.data_ptr<float>();
    const int64_t* token_positions_ptr = token_positions.numel() == 0 ? nullptr : token_positions.data_ptr<int64_t>();
    const int max_seq_len = token_positions.numel() == 0 ? 0 : static_cast<int>(token_positions.size(1));

#define QBCLERP_PHASE3B_DISPATCH(NT) \
    case NT: \
        launch_phase3b_project<NT>(ptrs, policy, info, static_cast<int>(num_compressed_blocks), blocks_per_split, \
            raw_hidden_ptr, raw_valid_len.data_ptr<int64_t>(), weight_k_ptr, weight_v_ptr, static_cast<int>(dkv), \
            static_cast<int>(head_dim), static_cast<int>(num_heads), static_cast<int>(num_key_value_heads), \
            query_ptr, cos_ptr, sin_ptr, static_cast<int>(cos.size(0)), token_positions_ptr, max_seq_len, \
            static_cast<float>(scale), output_m_ptr, output_l_ptr, output_out_ptr, static_cast<int>(batch_size), \
            num_splits, smem_bytes, stream); \
        break;

    switch (n_tiles) {
        QBCLERP_PHASE3B_DISPATCH(1)
        QBCLERP_PHASE3B_DISPATCH(2)
        QBCLERP_PHASE3B_DISPATCH(4)
        QBCLERP_PHASE3B_DISPATCH(8)
        QBCLERP_PHASE3B_DISPATCH(16)
        default:
            TORCH_CHECK(false, "[QBCLERPPhase3b] unsupported head_dim/16 = ", n_tiles, " (supported: 1,2,4,8,16)");
    }
#undef QBCLERP_PHASE3B_DISPATCH

    return {m_partial, l_partial, out_partial};
}

// Thin wrapper around the existing (unchanged) qbclerp_phase3b_reduce_kernel,
// taking externally-assembled (m, l, out) partials. The runtime integration
// uses this to fold the current decode token in as one extra "split" (see
// qbclerp_phase3b_project_cuda's docstring) by concatenating its trivial
// single-token state (m=score, l=1, out=value) onto the kernel's own
// per-split outputs before calling this.
torch::Tensor qbclerp_phase3b_reduce_cuda(
    torch::Tensor m_partial,
    torch::Tensor l_partial,
    torch::Tensor out_partial,
    int64_t num_heads) {
    CHECK_INPUT(m_partial);
    CHECK_INPUT(l_partial);
    CHECK_INPUT(out_partial);
    CHECK_DTYPE(m_partial, torch::kFloat32);
    CHECK_DTYPE(l_partial, torch::kFloat32);
    CHECK_DTYPE(out_partial, torch::kFloat32);
    TORCH_CHECK(m_partial.dim() == 3 && m_partial.size(1) == num_heads, "m_partial must be [B, num_heads, num_splits]");
    TORCH_CHECK(l_partial.sizes() == m_partial.sizes(), "l_partial shape must match m_partial");
    const int64_t batch_size = m_partial.size(0);
    const int64_t num_splits = m_partial.size(2);
    TORCH_CHECK(
        out_partial.dim() == 4 && out_partial.size(0) == batch_size && out_partial.size(1) == num_heads
            && out_partial.size(2) == num_splits,
        "out_partial must be [B, num_heads, num_splits, head_dim]");
    const int64_t head_dim = out_partial.size(3);

    const auto fp16_options = torch::TensorOptions().dtype(torch::kFloat16).device(m_partial.device());
    auto output = torch::empty({batch_size, num_heads, head_dim}, fp16_options);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(m_partial));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 reduce_grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(num_heads), 1);
    dim3 reduce_block(static_cast<unsigned int>(std::min<int64_t>(head_dim, 128)), 1, 1);
    qbclerp_phase3b_reduce_kernel<<<reduce_grid, reduce_block, 0, stream>>>(
        m_partial.data_ptr<float>(), l_partial.data_ptr<float>(), out_partial.data_ptr<float>(),
        static_cast<int>(num_splits), static_cast<int>(head_dim), static_cast<int>(num_heads),
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// Thin wrapper: project (above) then immediately reduce with no extra split
// -- this is the original Phase 3b/3b.1 contract, unchanged, still what the
// toy-D/real-D pytest suite exercises.
torch::Tensor qbclerp_phase3b_attn_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor raw_valid_len,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    torch::Tensor query_states,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_compressed_blocks,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    int64_t num_splits_requested) {
    auto partials = qbclerp_phase3b_project_cuda(
        anchor_q4, anchor_scale, anchor_min, curve_q4, curve_scale, curve_min,
        raw_hidden, raw_valid_len, weight_k_gemm, weight_v_gemm, query_states, cos, sin, token_positions,
        batch_size, block_tokens, hidden_dim, quant_group_size, num_anchor_slots, num_segments,
        num_compressed_blocks, is_anchor, anchor_slot, segment_id, left_anchor_slot, right_anchor_slot,
        alpha, gamma, num_heads, num_key_value_heads, head_dim, scale, num_splits_requested);
    return qbclerp_phase3b_reduce_cuda(partials[0], partials[1], partials[2], num_heads);
}
