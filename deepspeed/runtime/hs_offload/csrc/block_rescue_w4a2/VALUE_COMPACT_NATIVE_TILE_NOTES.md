# Value Compact Native Tile Notes

## 1. Compact payload layout

The compact payload is parsed in `build_block_w4a2_chunk_descriptor()` in
`deepspeed/runtime/hs_offload/block_w4a2.py`.

Per chunk:
- `token_block_size = 64`
- `dim_block_size = 64`
- `block_values = 64 * 64 = 4096`
- `num_token_blocks = chunk_tokens / 64`
- `num_dim_blocks = hidden_dim / 64`

Sections inside each compact payload:
- `rescue_indices_offset = 0`
- `rescue_values_offset = chunk_tokens * rescue_k * 2`
- `base_payload_offset = rescue_indices_bytes + rescue_values_bytes`
- `int4_block_mask_offset = base_payload_offset`
- `int4_scale_offset = int4_block_mask_offset + num_token_blocks * num_dim_blocks`
- `int4_min_offset = int4_scale_offset + num_int4_blocks * 64 * 2`
- `int4_payload_offset = int4_min_offset + num_int4_blocks * 64 * 2`
- `int2_scale_offset = int4_payload_offset + num_int4_blocks * (4096 / 2)`
- `int2_min_offset = int2_scale_offset + num_int2_blocks * 64 * 2`
- `int2_payload_offset = int2_min_offset + num_int2_blocks * 64 * 2`

Per-block byte strides:
- rescue indices entry: `2` bytes per `(token, rescue_idx)`
- rescue values entry: `2` bytes per `(token, rescue_idx)`
- INT4 scale block: `64 * 2 = 128` bytes per hot block ordinal
- INT4 min block: `64 * 2 = 128` bytes per hot block ordinal
- INT4 q4 block: `64 * 64 / 2 = 2048` bytes per hot block ordinal
- INT2 scale block: `64 * 2 = 128` bytes per cold block ordinal
- INT2 min block: `64 * 2 = 128` bytes per cold block ordinal
- INT2 q2 block: `64 * 64 / 4 = 1024` bytes per cold block ordinal

Compact metadata tensors carrying per-chunk section offsets:
- `payload_offsets`
- `payload_lengths`
- `rescue_indices_offsets`
- `rescue_values_offsets`
- `base_payload_offsets`
- `int4_block_mask_offsets`
- `int4_scale_offsets`
- `int4_min_offsets`
- `int4_payload_offsets`
- `int2_scale_offsets`
- `int2_min_offsets`
- `int2_payload_offsets`
- `int4_block_ordinals[num_chunks, num_token_blocks, num_dim_blocks]`
- `int2_block_ordinals[num_chunks, num_token_blocks, num_dim_blocks]`

The dequant math already used by the compact direct kernels is:
- hot INT4: `h = q / scale + min`
- cold INT2: `h = q * scale + min`

The exact compact direct address formulas are already implemented in
`load_block_rescue_base_hidden_value()` in
`block_rescue_w4a2_common.cuh`.

## 2. Native staging to compact address mapping

The old native staging builder is in
`block_rescue_w4a2_build_weighted_hidden_native_staging_cuda()` in
`block_rescue_w4a2_weighted_hidden_block_optimized.cu`.

It materializes full tensors:
- `cold_q2[seq_block, dim_block, token_in_block, dim_byte]`
- `cold_scale[seq_block, dim_block, token_in_block]`
- `cold_min[seq_block, dim_block, token_in_block]`
- `hot_q4[seq_block, hot_slot, token_in_block, dim_byte]`
- `hot_scale[seq_block, hot_slot, token_in_block]`
- `hot_min[seq_block, hot_slot, token_in_block]`
- `hot_dim_block_ids[seq_block, hot_slot]`
- `hot_slot_by_dim_block[seq_block, dim_block]`
- `hot_group_offsets[num_dim_blocks + 1]`
- `hot_group_entries[num_hot_entries]`
- `hot_active_dim_block_ids[num_active_dim_blocks]`
- `rescue_dims[rescue_k, encoded_len]`
- `rescue_values[rescue_k, encoded_len]`

Equivalent compact mappings:

`cold_q2[seq_block, dim_block, token_in_block, dim_byte]`
- `token_idx_base = seq_block * 64`
- `chunk_idx = token_chunk_indices[token_idx_base]`
- `local_block_idx = token_local_indices[token_idx_base] / 64`
- `ordinal_index = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks + dim_block`
- `cold_ordinal = int2_block_ordinals[ordinal_index]`
- `chunk_base = payload_arena + payload_offsets[chunk_idx]`
- `block_payload = chunk_base + int2_payload_offsets[chunk_idx] + cold_ordinal * 1024`
- staged byte = `reorder_q2_byte_to_low_bits(block_payload[token_in_block * 16 + dim_byte])`

`cold_scale[seq_block, dim_block, token_in_block]`
- `chunk_base + int2_scale_offsets[chunk_idx] + (cold_ordinal * 64 + token_in_block) * 2`

`cold_min[seq_block, dim_block, token_in_block]`
- `chunk_base + int2_min_offsets[chunk_idx] + (cold_ordinal * 64 + token_in_block) * 2`

`hot_q4[seq_block, hot_slot, token_in_block, dim_byte]`
- `hot_slot` is the local enumeration order of `dim_block` values whose
  `int4_block_ordinals[ordinal_index] >= 0` inside one `(chunk_idx, local_block_idx)`
- `dim_block = hot_dim_block_ids[seq_block, hot_slot]`
- `hot_ordinal = int4_block_ordinals[ordinal_index]`
- `block_payload = chunk_base + int4_payload_offsets[chunk_idx] + hot_ordinal * 2048`
- staged byte = `swap_q4_nibbles(block_payload[token_in_block * 32 + dim_byte])`

`hot_scale[seq_block, hot_slot, token_in_block]`
- `chunk_base + int4_scale_offsets[chunk_idx] + (hot_ordinal * 64 + token_in_block) * 2`

`hot_min[seq_block, hot_slot, token_in_block]`
- `chunk_base + int4_min_offsets[chunk_idx] + (hot_ordinal * 64 + token_in_block) * 2`

`hot_dim_block_ids[seq_block, hot_slot]`
- derived by scanning `dim_block = 0 .. num_dim_blocks-1` and counting hot ordinals
  in ordinal order for the `(chunk_idx, local_block_idx)` block

`hot_slot_by_dim_block[seq_block, dim_block]`
- `-1` for cold blocks
- local hot-slot index for hot blocks in that token block

`hot_group_offsets / hot_group_entries / hot_active_dim_block_ids`
- derived from `hot_dim_block_ids` by regrouping hot slots by `dim_block`

`rescue_dims[rescue_idx, token_idx]`
- `chunk_base + rescue_indices_offsets[chunk_idx] + (local_token * rescue_k + rescue_idx) * 2`

`rescue_values[rescue_idx, token_idx]`
- `chunk_base + rescue_values_offsets[chunk_idx] + (local_token * rescue_k + rescue_idx) * 2`

## 3. Old optimized value kernel structure

The staged optimized weighted-hidden path is in
`block_rescue_w4a2_weighted_hidden_block_optimized.cu`.

Execution structure:
- every head uses `64` threads
- `head_group in {1,2,4,8}`
- `blockDim.x = head_group * 64`
- head mapping:
  - `local_head = threadIdx.x >> 6`
  - `sub = threadIdx.x & 63`
  - `head = blockIdx.x * head_group + local_head`

Cold staged kernels:
- `weighted_hidden_sum_block_optimized_cold_sync_kernel<HeadGroup>`
- `weighted_hidden_sum_block_optimized_cold_nosync_kernel<HeadGroup>`
- grid:
  - `grid.x = ceil_div(num_heads, head_group)`
  - `grid.y = num_dim_blocks`
- traverse `seq_block_idx = 0 .. seq_token_blocks-1`
- for each token lane load `alpha`
- load staged `cold_q2/cold_scale/cold_min`
- accumulate the cold body contribution into `out[head, dim]`

Hot staged kernels:
- atomic backend:
  - `weighted_hidden_sum_block_optimized_hot_atomic_kernel<HeadGroup>`
  - grid `(head_group_idx, seq_block_idx, hot_slot)`
- dense no-atomic backend:
  - `weighted_hidden_sum_block_optimized_hot_no_atomic_kernel<HeadGroup>`
  - grid `(head_group_idx, dim_block)` and loop over `seq_block_idx`
- grouped no-atomic backend:
  - `weighted_hidden_sum_block_optimized_hot_grouped_no_atomic_kernel<HeadGroup>`
  - grid `(head_group_idx, grouped_dim_idx)`
  - traverses `hot_group_offsets/hot_group_entries`

Rescue staged kernel:
- `weighted_hidden_sum_block_optimized_rescue_kernel`
- linear grid over `num_heads * encoded_len * rescue_k`
- uses staged `rescue_dims/rescue_values`
- exact mode reconstructs body via staged `hot_q4/hot_scale/hot_min` or
  `cold_q2/cold_scale/cold_min`
- approximate mode uses `rescue_delta = rescue_value`

Key point:
- the old staged optimized path already separates computation into
  `cold body + hot body + rescue correction`
- the true compact-native-tile value path should keep this execution structure,
  but replace staged q/scale/min/rescue loads with direct compact arena loads

## 4. Previous compact-native-tile implementation was not true compact-native-tile

The previous implementation of
`block_rescue_w4a2_weighted_hidden_sum_block_optimized_compact_native_tile_cuda()`:
- rebuilt `seq_block_chunk_indices` / `seq_block_local_block_indices`
- inferred `hot_k` and `rescue_k`
- called `block_rescue_w4a2_build_weighted_hidden_native_staging_cuda()`
- allocated full `cold_q2/cold_scale/cold_min/hot_q4/hot_scale/hot_min/...`
- then called the old staged optimized kernel

That path is transient full native staging, not true compact-native-tile.

## 5. Counter / dispatch diagnosis

Direct CUDA tests show the new C++ counters work when the test process calls
`ext.weighted_hidden_sum(...)` directly.

But the end-to-end smoke still reported all extension debug counters as `0`, including:
- `payload_offset_dtype_int32_calls`
- `payload_offset_dtype_int64_calls`
- `weighted_hidden_block_cuda_calls`
- `weighted_hidden_block_optimized_legacy_staging_calls`
- `weighted_hidden_block_optimized_compact_native_tile_calls`
- `weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls`

That is stronger than just “the weighted-hidden counters are wrong”: even score-side
compact paths should have incremented `payload_offset_dtype_*` counters, but smoke
metrics still saw `0`.

The runtime route counters proved the fused path executed:
- score compact/native-tile Python route counters were nonzero
- `block_w4a2_value_weighted_backend_block_optimized_calls` was nonzero

Diagnosis:
- the C++ counter increments happen in the extension module instance used on the
  execution path
- the end-of-run metrics summary was not reliably reading the same live extension
  state
- the loader logic in `block_w4a2.py` can select a repo-local binary or the installed
  `_block_rescue_w4a2_cuda` binary depending discovery/import state
- therefore the safe fix is to pin one canonical extension module object and make both
  execution and summary read counters from that exact object, instead of re-discovering
  the module later

## 6. Implementation direction

True compact-native-tile value kernel should:
- keep the old optimized execution structure
- directly read compact q2/q4/scale/min/rescue from `payload_arena + payload_offsets + section_offset + ordinal * stride`
- never call `build_weighted_hidden_native_staging` on the default compact path
- keep any remaining full native staging path only as an explicitly named transient fallback
