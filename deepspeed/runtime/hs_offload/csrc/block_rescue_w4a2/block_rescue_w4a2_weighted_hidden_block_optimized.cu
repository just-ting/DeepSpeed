#include <chrono>
#include <vector>

#include "block_rescue_w4a2_common.cuh"

namespace block_rescue_w4a2 {

namespace {

constexpr int kStagingThreads = 256;
constexpr int kThreadsPerHead = 64;
constexpr int kColdDimBytes = 16;
constexpr int kHotDimBytes = 32;

enum BlockRescueW4A2HotBackend : int {
    kHotBackendAtomic = 0,
    kHotBackendDenseNoAtomic = 1,
    kHotBackendGroupedNoAtomic = 2,
};

inline int ceil_div_int(int num, int den) {
    return (num + den - 1) / den;
}

inline bool is_supported_optimized_head_group(int64_t head_group) {
    return head_group == 1 || head_group == 2 || head_group == 4 || head_group == 8;
}

__device__ __forceinline__ uint8_t reorder_q2_byte_to_low_bits(uint8_t src) {
    return static_cast<uint8_t>(((src >> 6) & 0x03) | ((src >> 2) & 0x0c) | ((src << 2) & 0x30) | ((src << 6) & 0xc0));
}

__device__ __forceinline__ uint8_t swap_q4_nibbles(uint8_t src) {
    return static_cast<uint8_t>((src << 4) | (src >> 4));
}

__device__ __forceinline__ float dequant_cold_dim_from_staging(
    const uint8_t* __restrict__ cold_q2,
    const __half* __restrict__ cold_scale,
    const __half* __restrict__ cold_min,
    int seq_block_idx,
    int num_dim_blocks,
    int dim_block,
    int token_in_block,
    int local_dim
) {
    const int dim_byte = local_dim >> 2;
    const int q_shift = (local_dim & 3) * 2;
    const int64_t block_base = (static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize;
    const int64_t meta_idx = block_base + token_in_block;
    const uint8_t qbyte = cold_q2[meta_idx * kColdDimBytes + dim_byte];
    const float q = static_cast<float>((qbyte >> q_shift) & 0x03);
    const float scale = __half2float(cold_scale[meta_idx]);
    const float min_val = __half2float(cold_min[meta_idx]);
    return q * scale + min_val;
}

__device__ __forceinline__ float dequant_hot_dim_from_staging(
    const uint8_t* __restrict__ hot_q4,
    const __half* __restrict__ hot_scale,
    const __half* __restrict__ hot_min,
    int seq_block_idx,
    int hot_k,
    int hot_slot,
    int token_in_block,
    int local_dim
) {
    const int dim_byte = local_dim >> 1;
    const int q_shift = (local_dim & 1) * 4;
    const int64_t block_base = (static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize;
    const int64_t meta_idx = block_base + token_in_block;
    const uint8_t qbyte = hot_q4[meta_idx * kHotDimBytes + dim_byte];
    const float q = static_cast<float>((qbyte >> q_shift) & 0x0f);
    const float scale = __half2float(hot_scale[meta_idx]);
    const float min_val = __half2float(hot_min[meta_idx]);
    return q / scale + min_val;
}

template <typename OffsetT>
__global__ void stage_weighted_hidden_body_blocks_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const int32_t* __restrict__ seq_block_chunk_indices,
    const int32_t* __restrict__ seq_block_local_block_indices,
    uint8_t* __restrict__ cold_q2,
    __half* __restrict__ cold_scale,
    __half* __restrict__ cold_min,
    uint8_t* __restrict__ hot_q4,
    __half* __restrict__ hot_scale,
    __half* __restrict__ hot_min,
    int32_t* __restrict__ hot_dim_block_ids,
    int32_t* __restrict__ hot_slot_by_dim_block,
    int seq_token_blocks,
    int num_token_blocks,
    int num_dim_blocks,
    int hot_k
) {
    const int seq_block_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (seq_block_idx >= seq_token_blocks || dim_block >= num_dim_blocks) {
        return;
    }

    const int chunk_idx = seq_block_chunk_indices[seq_block_idx];
    const int local_block_idx = seq_block_local_block_indices[seq_block_idx];
    if (chunk_idx < 0 || local_block_idx < 0 || local_block_idx >= num_token_blocks) {
        return;
    }

    const int block_ordinal_base = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks;
    const int ordinal_index = block_ordinal_base + dim_block;
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const int global_hot_ordinal = int4_block_ordinals[ordinal_index];
    if (global_hot_ordinal >= 0) {
        int local_hot_slot = 0;
        for (int db = 0; db < dim_block; ++db) {
            if (int4_block_ordinals[block_ordinal_base + db] >= 0) {
                ++local_hot_slot;
            }
        }
        if (local_hot_slot >= hot_k) {
            return;
        }
        if (tid == 0) {
            hot_dim_block_ids[seq_block_idx * hot_k + local_hot_slot] = dim_block;
            hot_slot_by_dim_block[seq_block_idx * num_dim_blocks + dim_block] = local_hot_slot;
        }
        if (tid < kBlockSize) {
            const int token_in_block = tid;
            const int src_idx = global_hot_ordinal * kBlockSize + token_in_block;
            const int64_t dst_idx = (static_cast<int64_t>(seq_block_idx) * hot_k + local_hot_slot) * kBlockSize + token_in_block;
            hot_scale[dst_idx] = __float2half_rn(load_fp16_from_bytes(payload + int4_scale_offsets[chunk_idx], src_idx));
            hot_min[dst_idx] = __float2half_rn(load_fp16_from_bytes(payload + int4_min_offsets[chunk_idx], src_idx));
        }
        const uint8_t* src_block = payload + int4_payload_offsets[chunk_idx] + static_cast<int64_t>(global_hot_ordinal) * (kBlockSize * kBlockSize / 2);
        uint8_t* dst_block = hot_q4 + (static_cast<int64_t>(seq_block_idx) * hot_k + local_hot_slot) * (kBlockSize * kHotDimBytes);
        for (int byte_idx = tid; byte_idx < kBlockSize * kHotDimBytes; byte_idx += blockDim.x) {
            dst_block[byte_idx] = swap_q4_nibbles(src_block[byte_idx]);
        }
        return;
    }

    const int cold_ordinal = int2_block_ordinals[ordinal_index];
    if (cold_ordinal < 0) {
        return;
    }
    if (tid < kBlockSize) {
        const int token_in_block = tid;
        const int src_idx = cold_ordinal * kBlockSize + token_in_block;
        const int64_t dst_idx = (static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize + token_in_block;
        cold_scale[dst_idx] = __float2half_rn(load_fp16_from_bytes(payload + int2_scale_offsets[chunk_idx], src_idx));
        cold_min[dst_idx] = __float2half_rn(load_fp16_from_bytes(payload + int2_min_offsets[chunk_idx], src_idx));
    }
    const uint8_t* src_block = payload + int2_payload_offsets[chunk_idx] + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
    uint8_t* dst_block = cold_q2 + (static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * (kBlockSize * kColdDimBytes);
    for (int byte_idx = tid; byte_idx < kBlockSize * kColdDimBytes; byte_idx += blockDim.x) {
        dst_block[byte_idx] = reorder_q2_byte_to_low_bits(src_block[byte_idx]);
    }
}

template <typename OffsetT>
__global__ void stage_weighted_hidden_rescue_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    int32_t* __restrict__ rescue_dims,
    __half* __restrict__ rescue_values,
    int encoded_len,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(encoded_len) * rescue_k;
    if (linear >= total) {
        return;
    }

    const int token_idx = static_cast<int>(linear / rescue_k);
    const int rescue_idx = static_cast<int>(linear - static_cast<int64_t>(token_idx) * rescue_k);
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        return;
    }
    const int local_token = token_local_indices[token_idx];
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* rescue_indices_src = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values_src = payload + rescue_values_offsets[chunk_idx];
    const int src_idx = local_token * rescue_k + rescue_idx;
    rescue_dims[static_cast<int64_t>(rescue_idx) * encoded_len + token_idx] = static_cast<int32_t>(load_int16_from_bytes(rescue_indices_src, src_idx));
    rescue_values[static_cast<int64_t>(rescue_idx) * encoded_len + token_idx] = __float2half_rn(load_fp16_from_bytes(rescue_values_src, src_idx));
}

__global__ void build_hot_group_counts_kernel(
    const int32_t* __restrict__ hot_dim_block_ids,
    int32_t* __restrict__ hot_group_counts,
    int seq_token_blocks,
    int hot_k,
    int num_dim_blocks
) {
    const int dim_block = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (dim_block >= num_dim_blocks) {
        return;
    }

    int count = 0;
    for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
        const int base = seq_block_idx * hot_k;
        for (int hot_slot = 0; hot_slot < hot_k; ++hot_slot) {
            if (hot_dim_block_ids[base + hot_slot] == dim_block) {
                ++count;
            }
        }
    }
    hot_group_counts[dim_block] = count;
}

__global__ void build_hot_group_entries_kernel(
    const int32_t* __restrict__ hot_dim_block_ids,
    const int32_t* __restrict__ hot_group_offsets,
    int32_t* __restrict__ hot_group_entries,
    int seq_token_blocks,
    int hot_k,
    int num_dim_blocks
) {
    const int dim_block = static_cast<int>(blockIdx.x);
    if (dim_block >= num_dim_blocks || static_cast<int>(threadIdx.x) != 0) {
        return;
    }

    int write_idx = hot_group_offsets[dim_block];
    const int end = hot_group_offsets[dim_block + 1];
    for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
        const int base = seq_block_idx * hot_k;
        for (int hot_slot = 0; hot_slot < hot_k; ++hot_slot) {
            if (hot_dim_block_ids[base + hot_slot] == dim_block && write_idx < end) {
                hot_group_entries[write_idx++] = base + hot_slot;
            }
        }
    }
}

__global__ void build_seq_block_indices_from_token_indices_kernel(
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    int32_t* __restrict__ seq_block_chunk_indices,
    int32_t* __restrict__ seq_block_local_block_indices,
    int encoded_len
) {
    const int seq_block_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int seq_token_blocks = (encoded_len + kBlockSize - 1) / kBlockSize;
    if (seq_block_idx >= seq_token_blocks) {
        return;
    }

    const int token_idx = seq_block_idx * kBlockSize;
    if (token_idx >= encoded_len) {
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    const int local_token = token_local_indices[token_idx];
    seq_block_chunk_indices[seq_block_idx] = chunk_idx;
    seq_block_local_block_indices[seq_block_idx] = local_token >= 0 ? (local_token / kBlockSize) : -1;
}

template <int HeadGroup>
__global__ void weighted_hidden_sum_block_optimized_cold_sync_kernel(
    const uint8_t* __restrict__ cold_q2,
    const __half* __restrict__ cold_scale,
    const __half* __restrict__ cold_min,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int seq_token_blocks,
    int num_dim_blocks
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    constexpr int kThreads = HeadGroup * kThreadsPerHead;
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub & 15;
    const int token_lane = sub >> 4;
    const int head = head_group_idx * HeadGroup + local_head;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (head < num_heads && dim_block < num_dim_blocks) {
        for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
            for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 4) {
                const int token_idx = seq_block_idx * kBlockSize + token_in_block;
                if (token_idx >= encoded_len) {
                    continue;
                }
                const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
                const int64_t meta_idx = (static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize + token_in_block;
                const float scale = __half2float(cold_scale[meta_idx]);
                const float min_val = __half2float(cold_min[meta_idx]);
                const float beta = alpha_val * scale;
                const float gamma = alpha_val * min_val;
                const uint8_t qbyte = cold_q2[((static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize + token_in_block) * kColdDimBytes + dim_byte];
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
                acc0 += beta * q0 + gamma;
                acc1 += beta * q1 + gamma;
                acc2 += beta * q2 + gamma;
                acc3 += beta * q3 + gamma;
            }
        }
    }

    __shared__ float partial0[kThreads];
    __shared__ float partial1[kThreads];
    __shared__ float partial2[kThreads];
    __shared__ float partial3[kThreads];
    partial0[tid] = acc0;
    partial1[tid] = acc1;
    partial2[tid] = acc2;
    partial3[tid] = acc3;
    __syncthreads();

    if (token_lane == 0 && head < num_heads && dim_block < num_dim_blocks) {
        const int base = local_head * 64 + dim_byte;
        const float sum0 = partial0[base] + partial0[base + 16] + partial0[base + 32] + partial0[base + 48];
        const float sum1 = partial1[base] + partial1[base + 16] + partial1[base + 32] + partial1[base + 48];
        const float sum2 = partial2[base] + partial2[base + 16] + partial2[base + 32] + partial2[base + 48];
        const float sum3 = partial3[base] + partial3[base + 16] + partial3[base + 32] + partial3[base + 48];
        const int dim_base = dim_block * kBlockSize + dim_byte * 4;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] = sum0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] = sum1;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 2] = sum2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 3] = sum3;
    }
}

template <int HeadGroup>
__global__ void weighted_hidden_sum_block_optimized_cold_nosync_kernel(
    const uint8_t* __restrict__ cold_q2,
    const __half* __restrict__ cold_scale,
    const __half* __restrict__ cold_min,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int seq_token_blocks,
    int num_dim_blocks
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub >> 2;
    const int token_lane = sub & 3;
    const int head = head_group_idx * HeadGroup + local_head;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (head < num_heads && dim_block < num_dim_blocks) {
        for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
            for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 4) {
                const int token_idx = seq_block_idx * kBlockSize + token_in_block;
                if (token_idx >= encoded_len) {
                    continue;
                }
                const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
                const int64_t meta_idx = (static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize + token_in_block;
                const float scale = __half2float(cold_scale[meta_idx]);
                const float min_val = __half2float(cold_min[meta_idx]);
                const float beta = alpha_val * scale;
                const float gamma = alpha_val * min_val;
                const uint8_t qbyte = cold_q2[((static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize + token_in_block) * kColdDimBytes + dim_byte];
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
                acc0 += beta * q0 + gamma;
                acc1 += beta * q1 + gamma;
                acc2 += beta * q2 + gamma;
                acc3 += beta * q3 + gamma;
            }
        }
    }

    const unsigned mask = 0xffffffffu;
    acc0 += __shfl_xor_sync(mask, acc0, 1, 4);
    acc1 += __shfl_xor_sync(mask, acc1, 1, 4);
    acc2 += __shfl_xor_sync(mask, acc2, 1, 4);
    acc3 += __shfl_xor_sync(mask, acc3, 1, 4);
    acc0 += __shfl_xor_sync(mask, acc0, 2, 4);
    acc1 += __shfl_xor_sync(mask, acc1, 2, 4);
    acc2 += __shfl_xor_sync(mask, acc2, 2, 4);
    acc3 += __shfl_xor_sync(mask, acc3, 2, 4);

    if (token_lane == 0 && head < num_heads && dim_block < num_dim_blocks) {
        const int dim_base = dim_block * kBlockSize + dim_byte * 4;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] = acc0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] = acc1;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 2] = acc2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 3] = acc3;
    }
}

template <int HeadGroup>
__global__ void weighted_hidden_sum_block_optimized_hot_atomic_kernel(
    const uint8_t* __restrict__ hot_q4,
    const __half* __restrict__ hot_scale,
    const __half* __restrict__ hot_min,
    const int32_t* __restrict__ hot_dim_block_ids,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int seq_token_blocks,
    int hot_k
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int seq_block_idx = static_cast<int>(blockIdx.y);
    const int hot_slot = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub & 31;
    const int token_lane = sub >> 5;
    const int head = head_group_idx * HeadGroup + local_head;
    if (head >= num_heads || seq_block_idx >= seq_token_blocks || hot_slot >= hot_k) {
        return;
    }

    const int dim_block = hot_dim_block_ids[seq_block_idx * hot_k + hot_slot];
    if (dim_block < 0) {
        return;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 2) {
        const int token_idx = seq_block_idx * kBlockSize + token_in_block;
        if (token_idx >= encoded_len) {
            continue;
        }
        const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
        const int64_t meta_idx = (static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize + token_in_block;
        const float scale = __half2float(hot_scale[meta_idx]);
        const float min_val = __half2float(hot_min[meta_idx]);
        const float beta = alpha_val / scale;
        const float gamma = alpha_val * min_val;
        const uint8_t qbyte = hot_q4[((static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize + token_in_block) * kHotDimBytes + dim_byte];
        const float q0 = static_cast<float>(qbyte & 0x0f);
        const float q1 = static_cast<float>((qbyte >> 4) & 0x0f);
        acc0 += beta * q0 + gamma;
        acc1 += beta * q1 + gamma;
    }

    atomicAdd(out + static_cast<int64_t>(head) * hidden_dim + dim_block * kBlockSize + dim_byte * 2 + 0, acc0);
    atomicAdd(out + static_cast<int64_t>(head) * hidden_dim + dim_block * kBlockSize + dim_byte * 2 + 1, acc1);
}

template <int HeadGroup>
__global__ void weighted_hidden_sum_block_optimized_hot_no_atomic_kernel(
    const uint8_t* __restrict__ hot_q4,
    const __half* __restrict__ hot_scale,
    const __half* __restrict__ hot_min,
    const int32_t* __restrict__ hot_slot_by_dim_block,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int seq_token_blocks,
    int num_dim_blocks,
    int hot_k
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub >> 1;
    const int token_lane = sub & 1;
    const int head = head_group_idx * HeadGroup + local_head;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (head < num_heads && dim_block < num_dim_blocks) {
        for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
            const int hot_slot = hot_slot_by_dim_block[seq_block_idx * num_dim_blocks + dim_block];
            if (hot_slot < 0 || hot_slot >= hot_k) {
                continue;
            }
            for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 2) {
                const int token_idx = seq_block_idx * kBlockSize + token_in_block;
                if (token_idx >= encoded_len) {
                    continue;
                }
                const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
                const int64_t meta_idx = (static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize + token_in_block;
                const float scale = __half2float(hot_scale[meta_idx]);
                const float min_val = __half2float(hot_min[meta_idx]);
                const float beta = alpha_val / scale;
                const float gamma = alpha_val * min_val;
                const uint8_t qbyte = hot_q4[((static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize + token_in_block) * kHotDimBytes + dim_byte];
                const float q0 = static_cast<float>(qbyte & 0x0f);
                const float q1 = static_cast<float>((qbyte >> 4) & 0x0f);
                acc0 += beta * q0 + gamma;
                acc1 += beta * q1 + gamma;
            }
        }
    }

    const unsigned mask = 0xffffffffu;
    acc0 += __shfl_xor_sync(mask, acc0, 1, 2);
    acc1 += __shfl_xor_sync(mask, acc1, 1, 2);

    if (token_lane == 0 && head < num_heads && dim_block < num_dim_blocks) {
        const int dim_base = dim_block * kBlockSize + dim_byte * 2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] += acc0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] += acc1;
    }
}

template <int HeadGroup>
__global__ void weighted_hidden_sum_block_optimized_hot_grouped_no_atomic_kernel(
    const uint8_t* __restrict__ hot_q4,
    const __half* __restrict__ hot_scale,
    const __half* __restrict__ hot_min,
    const int32_t* __restrict__ hot_group_offsets,
    const int32_t* __restrict__ hot_group_entries,
    const int32_t* __restrict__ hot_active_dim_block_ids,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_dim_blocks,
    int hot_k,
    int num_active_dim_blocks,
    bool use_active_dim_block_ids
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int grouped_dim_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub >> 1;
    const int token_lane = sub & 1;
    const int head = head_group_idx * HeadGroup + local_head;
    if (head >= num_heads) {
        return;
    }

    int dim_block = grouped_dim_idx;
    if (use_active_dim_block_ids) {
        if (grouped_dim_idx >= num_active_dim_blocks) {
            return;
        }
        dim_block = hot_active_dim_block_ids[grouped_dim_idx];
    }
    if (dim_block < 0 || dim_block >= num_dim_blocks) {
        return;
    }

    const int begin = hot_group_offsets[dim_block];
    const int end = hot_group_offsets[dim_block + 1];
    if (begin >= end) {
        return;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int p = begin; p < end; ++p) {
        const int entry = hot_group_entries[p];
        const int seq_block_idx = entry / hot_k;
        const int hot_slot = entry - seq_block_idx * hot_k;
        for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 2) {
            const int token_idx = seq_block_idx * kBlockSize + token_in_block;
            if (token_idx >= encoded_len) {
                continue;
            }
            const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
            const int64_t meta_idx = (static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize + token_in_block;
            const float scale = __half2float(hot_scale[meta_idx]);
            const float min_val = __half2float(hot_min[meta_idx]);
            const float beta = alpha_val / scale;
            const float gamma = alpha_val * min_val;
            const uint8_t qbyte = hot_q4[((static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot) * kBlockSize + token_in_block) * kHotDimBytes + dim_byte];
            const float q0 = static_cast<float>(qbyte & 0x0f);
            const float q1 = static_cast<float>((qbyte >> 4) & 0x0f);
            acc0 += beta * q0 + gamma;
            acc1 += beta * q1 + gamma;
        }
    }

    const unsigned mask = 0xffffffffu;
    acc0 += __shfl_xor_sync(mask, acc0, 1, 2);
    acc1 += __shfl_xor_sync(mask, acc1, 1, 2);

    if (token_lane == 0) {
        const int dim_base = dim_block * kBlockSize + dim_byte * 2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] += acc0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] += acc1;
    }
}

__global__ void weighted_hidden_sum_block_optimized_rescue_kernel(
    const uint8_t* __restrict__ cold_q2,
    const __half* __restrict__ cold_scale,
    const __half* __restrict__ cold_min,
    const uint8_t* __restrict__ hot_q4,
    const __half* __restrict__ hot_scale,
    const __half* __restrict__ hot_min,
    const int32_t* __restrict__ hot_slot_by_dim_block,
    const int32_t* __restrict__ rescue_dims,
    const __half* __restrict__ rescue_values,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int seq_token_blocks,
    int num_dim_blocks,
    int hot_k,
    int rescue_k,
    bool rescue_approx
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len * rescue_k;
    if (linear >= total) {
        return;
    }

    const int rescue_idx = static_cast<int>(linear % rescue_k);
    const int64_t tmp = linear / rescue_k;
    const int token_idx = static_cast<int>(tmp % encoded_len);
    const int head = static_cast<int>(tmp / encoded_len);
    const int dim = rescue_dims[static_cast<int64_t>(rescue_idx) * encoded_len + token_idx];
    if (dim < 0 || dim >= hidden_dim) {
        return;
    }
    const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
    const float rescue_value = __half2float(rescue_values[static_cast<int64_t>(rescue_idx) * encoded_len + token_idx]);
    // Approximate rescue correction:
    // The rescued channel was zeroed before body quantization, so we can approximate
    // rescue_delta[k,t] = rescue_value[k,t].
    // Exact mode instead uses
    // rescue_value[k,t] - body_dequant_value_at_rescue_dim[k,t].
    float rescue_delta = rescue_value;
    if (!rescue_approx) {
        const int seq_block_idx = token_idx / kBlockSize;
        const int token_in_block = token_idx & (kBlockSize - 1);
        const int dim_block = dim / kBlockSize;
        const int local_dim = dim & (kBlockSize - 1);
        float body_value = 0.0f;
        if (seq_block_idx >= 0 && seq_block_idx < seq_token_blocks && dim_block >= 0 && dim_block < num_dim_blocks) {
            const int hot_slot = hot_slot_by_dim_block[seq_block_idx * num_dim_blocks + dim_block];
            if (hot_slot >= 0 && hot_slot < hot_k) {
                body_value = dequant_hot_dim_from_staging(
                    hot_q4,
                    hot_scale,
                    hot_min,
                    seq_block_idx,
                    hot_k,
                    hot_slot,
                    token_in_block,
                    local_dim
                );
            } else {
                body_value = dequant_cold_dim_from_staging(
                    cold_q2,
                    cold_scale,
                    cold_min,
                    seq_block_idx,
                    num_dim_blocks,
                    dim_block,
                    token_in_block,
                    local_dim
                );
            }
        }
        rescue_delta = rescue_value - body_value;
    }
    // TODO: bucket tokens by rescue_dim for OPT massive-channel case to reduce atomic contention.
    atomicAdd(out + static_cast<int64_t>(head) * hidden_dim + dim, alpha_val * rescue_delta);
}


inline int infer_compact_weighted_hidden_hot_k(const torch::Tensor& int4_block_ordinals) {
    if (int4_block_ordinals.numel() <= 0) {
        return 0;
    }
    return static_cast<int>(std::max<int64_t>(int4_block_ordinals.ge(0).sum(2).max().item<int64_t>(), 0));
}

inline int infer_compact_weighted_hidden_rescue_k(
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    int64_t chunk_tokens
) {
    if (rescue_indices_offsets.numel() <= 0) {
        return 0;
    }
    const int64_t rescue_byte_span = static_cast<int64_t>(rescue_values_offsets[0].item<int32_t>())
        - static_cast<int64_t>(rescue_indices_offsets[0].item<int32_t>());
    const int64_t bytes_per_rescue = chunk_tokens * 2;
    TORCH_CHECK(bytes_per_rescue > 0, "chunk_tokens must be > 0 for compact-native-tile rescue metadata");
    TORCH_CHECK(
        rescue_byte_span >= 0 && rescue_byte_span % bytes_per_rescue == 0,
        "invalid compact-native-tile rescue byte span: span=",
        rescue_byte_span,
        ", chunk_tokens=",
        chunk_tokens
    );
    return static_cast<int>(rescue_byte_span / bytes_per_rescue);
}

template <int HeadGroup, typename OffsetT>
__global__ void weighted_hidden_sum_block_optimized_compact_cold_sync_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int seq_token_blocks
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    constexpr int kThreads = HeadGroup * kThreadsPerHead;
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub & 15;
    const int token_lane = sub >> 4;
    const int head = head_group_idx * HeadGroup + local_head;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (head < num_heads && dim_block < num_dim_blocks) {
        for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
            const int token_idx_base = seq_block_idx * kBlockSize;
            if (token_idx_base >= encoded_len) {
                break;
            }
            const int chunk_idx = token_chunk_indices[token_idx_base];
            if (chunk_idx < 0) {
                continue;
            }
            const int local_block_idx = token_local_indices[token_idx_base] / kBlockSize;
            const int ordinal_index = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks + dim_block;
            const int cold_ordinal = int2_block_ordinals[ordinal_index];
            if (cold_ordinal < 0) {
                continue;
            }

            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
            const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
            const uint8_t* block_payload = payload + int2_payload_offsets[chunk_idx]
                + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);

            for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 4) {
                const int token_idx = token_idx_base + token_in_block;
                if (token_idx >= encoded_len) {
                    continue;
                }
                const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
                const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                const float beta = alpha_val * scale;
                const float gamma = alpha_val * min_val;
                const uint8_t qbyte = reorder_q2_byte_to_low_bits(block_payload[token_in_block * kColdDimBytes + dim_byte]);
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
                acc0 += beta * q0 + gamma;
                acc1 += beta * q1 + gamma;
                acc2 += beta * q2 + gamma;
                acc3 += beta * q3 + gamma;
            }
        }
    }

    __shared__ float partial0[kThreads];
    __shared__ float partial1[kThreads];
    __shared__ float partial2[kThreads];
    __shared__ float partial3[kThreads];
    partial0[tid] = acc0;
    partial1[tid] = acc1;
    partial2[tid] = acc2;
    partial3[tid] = acc3;
    __syncthreads();

    if (token_lane == 0 && head < num_heads && dim_block < num_dim_blocks) {
        const int base = local_head * 64 + dim_byte;
        const float sum0 = partial0[base] + partial0[base + 16] + partial0[base + 32] + partial0[base + 48];
        const float sum1 = partial1[base] + partial1[base + 16] + partial1[base + 32] + partial1[base + 48];
        const float sum2 = partial2[base] + partial2[base + 16] + partial2[base + 32] + partial2[base + 48];
        const float sum3 = partial3[base] + partial3[base + 16] + partial3[base + 32] + partial3[base + 48];
        const int dim_base = dim_block * kBlockSize + dim_byte * 4;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] = sum0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] = sum1;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 2] = sum2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 3] = sum3;
    }
}

template <int HeadGroup, typename OffsetT>
__global__ void weighted_hidden_sum_block_optimized_compact_cold_nosync_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int seq_token_blocks
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub >> 2;
    const int token_lane = sub & 3;
    const int head = head_group_idx * HeadGroup + local_head;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (head < num_heads && dim_block < num_dim_blocks) {
        for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
            const int token_idx_base = seq_block_idx * kBlockSize;
            if (token_idx_base >= encoded_len) {
                break;
            }
            const int chunk_idx = token_chunk_indices[token_idx_base];
            if (chunk_idx < 0) {
                continue;
            }
            const int local_block_idx = token_local_indices[token_idx_base] / kBlockSize;
            const int ordinal_index = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks + dim_block;
            const int cold_ordinal = int2_block_ordinals[ordinal_index];
            if (cold_ordinal < 0) {
                continue;
            }

            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
            const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
            const uint8_t* block_payload = payload + int2_payload_offsets[chunk_idx]
                + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);

            for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 4) {
                const int token_idx = token_idx_base + token_in_block;
                if (token_idx >= encoded_len) {
                    continue;
                }
                const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
                const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                const float beta = alpha_val * scale;
                const float gamma = alpha_val * min_val;
                const uint8_t qbyte = reorder_q2_byte_to_low_bits(block_payload[token_in_block * kColdDimBytes + dim_byte]);
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
                acc0 += beta * q0 + gamma;
                acc1 += beta * q1 + gamma;
                acc2 += beta * q2 + gamma;
                acc3 += beta * q3 + gamma;
            }
        }
    }

    const unsigned mask = 0xffffffffu;
    acc0 += __shfl_xor_sync(mask, acc0, 1, 4);
    acc1 += __shfl_xor_sync(mask, acc1, 1, 4);
    acc2 += __shfl_xor_sync(mask, acc2, 1, 4);
    acc3 += __shfl_xor_sync(mask, acc3, 1, 4);
    acc0 += __shfl_xor_sync(mask, acc0, 2, 4);
    acc1 += __shfl_xor_sync(mask, acc1, 2, 4);
    acc2 += __shfl_xor_sync(mask, acc2, 2, 4);
    acc3 += __shfl_xor_sync(mask, acc3, 2, 4);

    if (token_lane == 0 && head < num_heads && dim_block < num_dim_blocks) {
        const int dim_base = dim_block * kBlockSize + dim_byte * 4;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] = acc0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] = acc1;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 2] = acc2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 3] = acc3;
    }
}

template <int HeadGroup, typename OffsetT>
__global__ void weighted_hidden_sum_block_optimized_compact_hot_atomic_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int hot_k
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int seq_block_idx = static_cast<int>(blockIdx.y);
    const int hot_slot = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub & 31;
    const int token_lane = sub >> 5;
    const int head = head_group_idx * HeadGroup + local_head;
    if (head >= num_heads || hot_slot >= hot_k) {
        return;
    }

    const int token_idx_base = seq_block_idx * kBlockSize;
    if (token_idx_base >= encoded_len) {
        return;
    }
    const int chunk_idx = token_chunk_indices[token_idx_base];
    if (chunk_idx < 0) {
        return;
    }
    const int local_block_idx = token_local_indices[token_idx_base] / kBlockSize;
    const int ordinal_base = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks;

    __shared__ int shared_dim_block;
    __shared__ int shared_hot_ordinal;
    if (tid == 0) {
        shared_dim_block = -1;
        shared_hot_ordinal = -1;
        int seen_hot_slots = 0;
        for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
            const int hot_ordinal = int4_block_ordinals[ordinal_base + dim_block];
            if (hot_ordinal < 0) {
                continue;
            }
            if (seen_hot_slots == hot_slot) {
                shared_dim_block = dim_block;
                shared_hot_ordinal = hot_ordinal;
                break;
            }
            ++seen_hot_slots;
        }
    }
    __syncthreads();
    if (shared_hot_ordinal < 0 || shared_dim_block < 0) {
        return;
    }

    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
    const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
    const uint8_t* block_payload = payload + int4_payload_offsets[chunk_idx]
        + static_cast<int64_t>(shared_hot_ordinal) * (kBlockSize * kBlockSize / 2);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 2) {
        const int token_idx = token_idx_base + token_in_block;
        if (token_idx >= encoded_len) {
            continue;
        }
        const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
        const float scale = load_fp16_from_bytes(hot_scale, shared_hot_ordinal * kBlockSize + token_in_block);
        const float min_val = load_fp16_from_bytes(hot_min, shared_hot_ordinal * kBlockSize + token_in_block);
        const float beta = alpha_val / scale;
        const float gamma = alpha_val * min_val;
        const uint8_t qbyte = swap_q4_nibbles(block_payload[token_in_block * kHotDimBytes + dim_byte]);
        const float q0 = static_cast<float>(qbyte & 0x0f);
        const float q1 = static_cast<float>((qbyte >> 4) & 0x0f);
        acc0 += beta * q0 + gamma;
        acc1 += beta * q1 + gamma;
    }

    atomicAdd(out + static_cast<int64_t>(head) * hidden_dim + shared_dim_block * kBlockSize + dim_byte * 2 + 0, acc0);
    atomicAdd(out + static_cast<int64_t>(head) * hidden_dim + shared_dim_block * kBlockSize + dim_byte * 2 + 1, acc1);
}

template <int HeadGroup, typename OffsetT>
__global__ void weighted_hidden_sum_block_optimized_compact_hot_no_atomic_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int seq_token_blocks
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub >> 1;
    const int token_lane = sub & 1;
    const int head = head_group_idx * HeadGroup + local_head;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (head < num_heads && dim_block < num_dim_blocks) {
        for (int seq_block_idx = 0; seq_block_idx < seq_token_blocks; ++seq_block_idx) {
            const int token_idx_base = seq_block_idx * kBlockSize;
            if (token_idx_base >= encoded_len) {
                break;
            }
            const int chunk_idx = token_chunk_indices[token_idx_base];
            if (chunk_idx < 0) {
                continue;
            }
            const int local_block_idx = token_local_indices[token_idx_base] / kBlockSize;
            const int ordinal_index = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks + dim_block;
            const int hot_ordinal = int4_block_ordinals[ordinal_index];
            if (hot_ordinal < 0) {
                continue;
            }

            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
            const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
            const uint8_t* block_payload = payload + int4_payload_offsets[chunk_idx]
                + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);

            for (int token_in_block = token_lane; token_in_block < kBlockSize; token_in_block += 2) {
                const int token_idx = token_idx_base + token_in_block;
                if (token_idx >= encoded_len) {
                    continue;
                }
                const float alpha_val = alpha[static_cast<int64_t>(head) * encoded_len + token_idx];
                const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
                const float beta = alpha_val / scale;
                const float gamma = alpha_val * min_val;
                const uint8_t qbyte = swap_q4_nibbles(block_payload[token_in_block * kHotDimBytes + dim_byte]);
                const float q0 = static_cast<float>(qbyte & 0x0f);
                const float q1 = static_cast<float>((qbyte >> 4) & 0x0f);
                acc0 += beta * q0 + gamma;
                acc1 += beta * q1 + gamma;
            }
        }
    }

    const unsigned mask = 0xffffffffu;
    acc0 += __shfl_xor_sync(mask, acc0, 1, 2);
    acc1 += __shfl_xor_sync(mask, acc1, 1, 2);

    if (token_lane == 0 && head < num_heads && dim_block < num_dim_blocks) {
        const int dim_base = dim_block * kBlockSize + dim_byte * 2;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 0] += acc0;
        out[static_cast<int64_t>(head) * hidden_dim + dim_base + 1] += acc1;
    }
}

template <typename OffsetT>
__global__ void weighted_hidden_sum_block_optimized_compact_rescue_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    bool rescue_approx
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        return;
    }

    const float alpha_val = alpha[static_cast<int64_t>(head_idx) * encoded_len + token_idx];
    if (alpha_val == 0.0f) {
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
    const int rescue_base = local_token * rescue_k;
    for (int rescue_idx = 0; rescue_idx < rescue_k; ++rescue_idx) {
        const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base + rescue_idx));
        if (rescue_dim < 0 || rescue_dim >= hidden_dim) {
            continue;
        }
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base + rescue_idx);
        float rescue_delta = rescue_val;
        if (!rescue_approx) {
            const float base_val = load_block_rescue_base_hidden_value(
                payload_arena,
                payload_offsets,
                token_chunk_indices,
                token_local_indices,
                int4_scale_offsets,
                int4_min_offsets,
                int4_payload_offsets,
                int2_scale_offsets,
                int2_min_offsets,
                int2_payload_offsets,
                int4_block_ordinals,
                int2_block_ordinals,
                token_idx,
                rescue_dim,
                num_token_blocks,
                num_dim_blocks
            );
            rescue_delta = rescue_val - base_val;
        }
        atomicAdd(out + static_cast<int64_t>(head_idx) * hidden_dim + rescue_dim, alpha_val * rescue_delta);
    }
}

template <int HeadGroup, typename OffsetT>
void launch_weighted_hidden_sum_block_optimized_compact_native_tile(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    const torch::Tensor& int4_scale_offsets,
    const torch::Tensor& int4_min_offsets,
    const torch::Tensor& int4_payload_offsets,
    const torch::Tensor& int2_scale_offsets,
    const torch::Tensor& int2_min_offsets,
    const torch::Tensor& int2_payload_offsets,
    const torch::Tensor& int4_block_ordinals,
    const torch::Tensor& int2_block_ordinals,
    const torch::Tensor& alpha_f32,
    torch::Tensor& out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int seq_token_blocks,
    int hot_k,
    int rescue_k,
    bool rescue_approx,
    bool cold_nosync,
    int hot_backend_code,
    cudaStream_t stream
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    constexpr int kThreads = HeadGroup * kThreadsPerHead;

    const dim3 cold_grid(
        static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
        static_cast<unsigned int>(num_dim_blocks)
    );
    if (cold_nosync) {
        weighted_hidden_sum_block_optimized_compact_cold_nosync_kernel<HeadGroup, OffsetT><<<cold_grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            num_token_blocks,
            num_dim_blocks,
            seq_token_blocks
        );
    } else {
        weighted_hidden_sum_block_optimized_compact_cold_sync_kernel<HeadGroup, OffsetT><<<cold_grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            num_token_blocks,
            num_dim_blocks,
            seq_token_blocks
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (hot_backend_code == kHotBackendAtomic) {
        if (hot_k > 0) {
            const dim3 hot_grid(
                static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
                static_cast<unsigned int>(seq_token_blocks),
                static_cast<unsigned int>(hot_k)
            );
            weighted_hidden_sum_block_optimized_compact_hot_atomic_kernel<HeadGroup, OffsetT><<<hot_grid, kThreads, 0, stream>>>(
                payload_arena.data_ptr<uint8_t>(),
                payload_offsets.data_ptr<OffsetT>(),
                token_chunk_indices.data_ptr<int32_t>(),
                token_local_indices.data_ptr<int32_t>(),
                int4_scale_offsets.data_ptr<int32_t>(),
                int4_min_offsets.data_ptr<int32_t>(),
                int4_payload_offsets.data_ptr<int32_t>(),
                int4_block_ordinals.data_ptr<int32_t>(),
                alpha_f32.data_ptr<float>(),
                out.data_ptr<float>(),
                num_heads,
                encoded_len,
                hidden_dim,
                num_token_blocks,
                num_dim_blocks,
                hot_k
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else if (hot_backend_code == kHotBackendDenseNoAtomic || hot_backend_code == kHotBackendGroupedNoAtomic) {
        const dim3 hot_grid(
            static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
            static_cast<unsigned int>(num_dim_blocks)
        );
        weighted_hidden_sum_block_optimized_compact_hot_no_atomic_kernel<HeadGroup, OffsetT><<<hot_grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            num_token_blocks,
            num_dim_blocks,
            seq_token_blocks
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(false, "unsupported block_rescue_w4a2 hot backend code: ", hot_backend_code);
    }

    if (rescue_k > 0) {
        const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
        const dim3 rescue_grid(static_cast<unsigned int>((total + kStagingThreads - 1) / kStagingThreads));
        weighted_hidden_sum_block_optimized_compact_rescue_kernel<OffsetT><<<rescue_grid, kStagingThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            num_token_blocks,
            num_dim_blocks,
            rescue_k,
            rescue_approx
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void validate_weighted_hidden_native_staging_args(
    const torch::Tensor& cold_q2,
    const torch::Tensor& cold_scale,
    const torch::Tensor& cold_min,
    const torch::Tensor& hot_q4,
    const torch::Tensor& hot_scale,
    const torch::Tensor& hot_min,
    const torch::Tensor& hot_dim_block_ids,
    const torch::Tensor& hot_slot_by_dim_block,
    const torch::Tensor& hot_group_offsets,
    const torch::Tensor& hot_group_entries,
    const torch::Tensor& hot_active_dim_block_ids,
    const torch::Tensor& rescue_dims,
    const torch::Tensor& rescue_values,
    int64_t hidden_dim,
    int64_t encoded_len
) {
    BRW4A2_CHECK_CUDA(cold_q2);
    BRW4A2_CHECK_CUDA(cold_scale);
    BRW4A2_CHECK_CUDA(cold_min);
    BRW4A2_CHECK_CUDA(hot_q4);
    BRW4A2_CHECK_CUDA(hot_scale);
    BRW4A2_CHECK_CUDA(hot_min);
    BRW4A2_CHECK_CUDA(hot_dim_block_ids);
    BRW4A2_CHECK_CUDA(hot_slot_by_dim_block);
    BRW4A2_CHECK_CUDA(hot_group_offsets);
    BRW4A2_CHECK_CUDA(hot_group_entries);
    BRW4A2_CHECK_CUDA(hot_active_dim_block_ids);
    BRW4A2_CHECK_CUDA(rescue_dims);
    BRW4A2_CHECK_CUDA(rescue_values);
    BRW4A2_CHECK_CONTIGUOUS(cold_q2);
    BRW4A2_CHECK_CONTIGUOUS(cold_scale);
    BRW4A2_CHECK_CONTIGUOUS(cold_min);
    BRW4A2_CHECK_CONTIGUOUS(hot_q4);
    BRW4A2_CHECK_CONTIGUOUS(hot_scale);
    BRW4A2_CHECK_CONTIGUOUS(hot_min);
    BRW4A2_CHECK_CONTIGUOUS(hot_dim_block_ids);
    BRW4A2_CHECK_CONTIGUOUS(hot_slot_by_dim_block);
    BRW4A2_CHECK_CONTIGUOUS(hot_group_offsets);
    BRW4A2_CHECK_CONTIGUOUS(hot_group_entries);
    BRW4A2_CHECK_CONTIGUOUS(hot_active_dim_block_ids);
    BRW4A2_CHECK_CONTIGUOUS(rescue_dims);
    BRW4A2_CHECK_CONTIGUOUS(rescue_values);
    BRW4A2_CHECK_DTYPE(cold_q2, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(cold_scale, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(cold_min, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(hot_q4, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(hot_scale, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(hot_min, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(hot_dim_block_ids, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hot_slot_by_dim_block, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hot_group_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hot_group_entries, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hot_active_dim_block_ids, torch::kInt32);
    BRW4A2_CHECK_DTYPE(rescue_dims, torch::kInt32);
    BRW4A2_CHECK_DTYPE(rescue_values, torch::kFloat16);

    TORCH_CHECK(cold_q2.dim() == 4, "cold_q2 must be [seq_token_blocks, num_dim_blocks, 64, 16]");
    TORCH_CHECK(cold_scale.dim() == 3, "cold_scale must be [seq_token_blocks, num_dim_blocks, 64]");
    TORCH_CHECK(cold_min.sizes() == cold_scale.sizes(), "cold_min shape mismatch");
    TORCH_CHECK(cold_q2.size(0) == cold_scale.size(0), "cold_q2 seq block mismatch");
    TORCH_CHECK(cold_q2.size(1) == cold_scale.size(1), "cold_q2 dim block mismatch");
    TORCH_CHECK(cold_q2.size(2) == kBlockSize, "cold_q2 token block must be 64");
    TORCH_CHECK(cold_q2.size(3) == kColdDimBytes, "cold_q2 inner byte dim must be 16");
    TORCH_CHECK(cold_scale.size(2) == kBlockSize, "cold_scale token block must be 64");
    TORCH_CHECK(cold_q2.size(1) * kBlockSize == hidden_dim, "cold staging hidden_dim mismatch");
    TORCH_CHECK(cold_q2.size(0) == ceil_div_int(static_cast<int>(encoded_len), kBlockSize), "cold staging seq block mismatch");

    TORCH_CHECK(hot_q4.dim() == 4, "hot_q4 must be [seq_token_blocks, hot_k, 64, 32]");
    TORCH_CHECK(hot_scale.dim() == 3, "hot_scale must be [seq_token_blocks, hot_k, 64]");
    TORCH_CHECK(hot_min.sizes() == hot_scale.sizes(), "hot_min shape mismatch");
    TORCH_CHECK(hot_dim_block_ids.dim() == 2, "hot_dim_block_ids must be [seq_token_blocks, hot_k]");
    TORCH_CHECK(hot_slot_by_dim_block.dim() == 2, "hot_slot_by_dim_block must be [seq_token_blocks, num_dim_blocks]");
    TORCH_CHECK(hot_group_offsets.dim() == 1, "hot_group_offsets must be [num_dim_blocks + 1]");
    TORCH_CHECK(hot_group_entries.dim() == 1, "hot_group_entries must be [num_hot_entries]");
    TORCH_CHECK(hot_active_dim_block_ids.dim() == 1, "hot_active_dim_block_ids must be [num_active_dim_blocks]");
    TORCH_CHECK(hot_q4.size(0) == cold_q2.size(0), "hot_q4 seq block mismatch");
    TORCH_CHECK(hot_scale.size(0) == cold_q2.size(0), "hot_scale seq block mismatch");
    TORCH_CHECK(hot_dim_block_ids.size(0) == cold_q2.size(0), "hot_dim_block_ids seq block mismatch");
    TORCH_CHECK(hot_slot_by_dim_block.size(0) == cold_q2.size(0), "hot_slot_by_dim_block seq block mismatch");
    TORCH_CHECK(hot_q4.size(1) == hot_scale.size(1), "hot_q4 hot_k mismatch");
    TORCH_CHECK(hot_q4.size(1) == hot_dim_block_ids.size(1), "hot_dim_block_ids hot_k mismatch");
    TORCH_CHECK(hot_q4.size(2) == kBlockSize, "hot_q4 token block must be 64");
    TORCH_CHECK(hot_q4.size(3) == kHotDimBytes, "hot_q4 inner byte dim must be 32");
    TORCH_CHECK(hot_scale.size(2) == kBlockSize, "hot_scale token block must be 64");
    TORCH_CHECK(hot_slot_by_dim_block.size(1) == cold_q2.size(1), "hot_slot_by_dim_block num_dim_blocks mismatch");
    TORCH_CHECK(hot_group_offsets.size(0) == cold_q2.size(1) + 1, "hot_group_offsets num_dim_blocks mismatch");
    TORCH_CHECK(hot_group_entries.size(0) <= cold_q2.size(0) * hot_q4.size(1), "hot_group_entries length mismatch");
    TORCH_CHECK(hot_active_dim_block_ids.size(0) <= cold_q2.size(1), "hot_active_dim_block_ids length mismatch");

    TORCH_CHECK(rescue_dims.dim() == 2, "rescue_dims must be [rescue_k, encoded_len]");
    TORCH_CHECK(rescue_values.dim() == 2, "rescue_values must be [rescue_k, encoded_len]");
    TORCH_CHECK(rescue_values.sizes() == rescue_dims.sizes(), "rescue_values shape mismatch");
    TORCH_CHECK(rescue_dims.size(1) == encoded_len, "rescue_dims encoded_len mismatch");

    const int device_index = cold_q2.get_device();
    TORCH_CHECK(
        device_index == cold_scale.get_device() && device_index == cold_min.get_device() && device_index == hot_q4.get_device()
            && device_index == hot_scale.get_device() && device_index == hot_min.get_device() && device_index == hot_dim_block_ids.get_device()
            && device_index == hot_slot_by_dim_block.get_device() && device_index == hot_group_offsets.get_device()
            && device_index == hot_group_entries.get_device() && device_index == hot_active_dim_block_ids.get_device()
            && device_index == rescue_dims.get_device() && device_index == rescue_values.get_device(),
        "all block-optimized staging tensors must be on the same CUDA device"
    );
}

template <int HeadGroup>
void launch_weighted_hidden_sum_block_optimized(
    const torch::Tensor& cold_q2,
    const torch::Tensor& cold_scale,
    const torch::Tensor& cold_min,
    const torch::Tensor& hot_q4,
    const torch::Tensor& hot_scale,
    const torch::Tensor& hot_min,
    const torch::Tensor& hot_dim_block_ids,
    const torch::Tensor& hot_slot_by_dim_block,
    const torch::Tensor& hot_group_offsets,
    const torch::Tensor& hot_group_entries,
    const torch::Tensor& hot_active_dim_block_ids,
    const torch::Tensor& rescue_dims,
    const torch::Tensor& rescue_values,
    const torch::Tensor& alpha_f32,
    torch::Tensor& out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int seq_token_blocks,
    int num_dim_blocks,
    int hot_k,
    int rescue_k,
    int num_active_dim_blocks,
    bool rescue_approx,
    bool cold_nosync,
    int hot_backend_code,
    cudaStream_t stream
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    constexpr int kThreads = HeadGroup * kThreadsPerHead;

    const dim3 cold_grid(
        static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
        static_cast<unsigned int>(num_dim_blocks)
    );
    if (cold_nosync) {
        weighted_hidden_sum_block_optimized_cold_nosync_kernel<HeadGroup><<<cold_grid, kThreads, 0, stream>>>(
            cold_q2.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(cold_scale.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(cold_min.data_ptr<at::Half>()),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            seq_token_blocks,
            num_dim_blocks
        );
    } else {
        weighted_hidden_sum_block_optimized_cold_sync_kernel<HeadGroup><<<cold_grid, kThreads, 0, stream>>>(
            cold_q2.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(cold_scale.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(cold_min.data_ptr<at::Half>()),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            seq_token_blocks,
            num_dim_blocks
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (hot_k > 0) {
        switch (hot_backend_code) {
            case kHotBackendDenseNoAtomic: {
                const dim3 hot_grid(
                    static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
                    static_cast<unsigned int>(num_dim_blocks)
                );
                weighted_hidden_sum_block_optimized_hot_no_atomic_kernel<HeadGroup><<<hot_grid, kThreads, 0, stream>>>(
                    hot_q4.data_ptr<uint8_t>(),
                    reinterpret_cast<const __half*>(hot_scale.data_ptr<at::Half>()),
                    reinterpret_cast<const __half*>(hot_min.data_ptr<at::Half>()),
                    hot_slot_by_dim_block.data_ptr<int32_t>(),
                    alpha_f32.data_ptr<float>(),
                    out.data_ptr<float>(),
                    num_heads,
                    encoded_len,
                    hidden_dim,
                    seq_token_blocks,
                    num_dim_blocks,
                    hot_k
                );
                break;
            }
            case kHotBackendGroupedNoAtomic: {
                const bool use_active_dim_block_ids = num_active_dim_blocks > 0;
                const int hot_dim_grid = use_active_dim_block_ids ? num_active_dim_blocks : num_dim_blocks;
                if (hot_dim_grid > 0) {
                    const dim3 hot_grid(
                        static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
                        static_cast<unsigned int>(hot_dim_grid)
                    );
                    weighted_hidden_sum_block_optimized_hot_grouped_no_atomic_kernel<HeadGroup><<<hot_grid, kThreads, 0, stream>>>(
                        hot_q4.data_ptr<uint8_t>(),
                        reinterpret_cast<const __half*>(hot_scale.data_ptr<at::Half>()),
                        reinterpret_cast<const __half*>(hot_min.data_ptr<at::Half>()),
                        hot_group_offsets.data_ptr<int32_t>(),
                        hot_group_entries.data_ptr<int32_t>(),
                        hot_active_dim_block_ids.data_ptr<int32_t>(),
                        alpha_f32.data_ptr<float>(),
                        out.data_ptr<float>(),
                        num_heads,
                        encoded_len,
                        hidden_dim,
                        num_dim_blocks,
                        hot_k,
                        num_active_dim_blocks,
                        use_active_dim_block_ids
                    );
                }
                break;
            }
            case kHotBackendAtomic:
            default: {
                const dim3 hot_grid(
                    static_cast<unsigned int>(ceil_div_int(num_heads, HeadGroup)),
                    static_cast<unsigned int>(seq_token_blocks),
                    static_cast<unsigned int>(hot_k)
                );
                weighted_hidden_sum_block_optimized_hot_atomic_kernel<HeadGroup><<<hot_grid, kThreads, 0, stream>>>(
                    hot_q4.data_ptr<uint8_t>(),
                    reinterpret_cast<const __half*>(hot_scale.data_ptr<at::Half>()),
                    reinterpret_cast<const __half*>(hot_min.data_ptr<at::Half>()),
                    hot_dim_block_ids.data_ptr<int32_t>(),
                    alpha_f32.data_ptr<float>(),
                    out.data_ptr<float>(),
                    num_heads,
                    encoded_len,
                    hidden_dim,
                    seq_token_blocks,
                    hot_k
                );
                break;
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (rescue_k > 0) {
        const int64_t total = static_cast<int64_t>(num_heads) * encoded_len * rescue_k;
        const dim3 rescue_grid(static_cast<unsigned int>((total + kStagingThreads - 1) / kStagingThreads));
        weighted_hidden_sum_block_optimized_rescue_kernel<<<rescue_grid, kStagingThreads, 0, stream>>>(
            cold_q2.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(cold_scale.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(cold_min.data_ptr<at::Half>()),
            hot_q4.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(hot_scale.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(hot_min.data_ptr<at::Half>()),
            hot_slot_by_dim_block.data_ptr<int32_t>(),
            rescue_dims.data_ptr<int32_t>(),
            reinterpret_cast<const __half*>(rescue_values.data_ptr<at::Half>()),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            num_heads,
            encoded_len,
            hidden_dim,
            seq_token_blocks,
            num_dim_blocks,
            hot_k,
            rescue_k,
            rescue_approx
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

std::vector<torch::Tensor> block_rescue_w4a2_build_weighted_hidden_native_staging_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor seq_block_chunk_indices,
    torch::Tensor seq_block_local_block_indices,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t rescue_k,
    int64_t hot_k
) {
    const auto meta = validate_block_rescue_metadata_args(
        payload_arena,
        payload_offsets,
        payload_lengths,
        token_chunk_indices,
        token_local_indices,
        rescue_indices_offsets,
        rescue_values_offsets,
        int4_scale_offsets,
        int4_min_offsets,
        int4_payload_offsets,
        int2_scale_offsets,
        int2_min_offsets,
        int2_payload_offsets,
        int4_block_ordinals,
        int2_block_ordinals,
        hidden_dim,
        chunk_tokens,
        encoded_len
    );
    BRW4A2_CHECK_CUDA(seq_block_chunk_indices);
    BRW4A2_CHECK_CUDA(seq_block_local_block_indices);
    BRW4A2_CHECK_CONTIGUOUS(seq_block_chunk_indices);
    BRW4A2_CHECK_CONTIGUOUS(seq_block_local_block_indices);
    BRW4A2_CHECK_DTYPE(seq_block_chunk_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(seq_block_local_block_indices, torch::kInt32);
    TORCH_CHECK(rescue_k > 0, "rescue_k must be > 0");
    TORCH_CHECK(hot_k >= 0, "hot_k must be >= 0");

    const int seq_token_blocks = ceil_div_int(static_cast<int>(encoded_len), kBlockSize);
    TORCH_CHECK(seq_block_chunk_indices.dim() == 1, "seq_block_chunk_indices must be 1D");
    TORCH_CHECK(seq_block_local_block_indices.sizes() == seq_block_chunk_indices.sizes(), "seq_block_local_block_indices shape mismatch");
    TORCH_CHECK(seq_block_chunk_indices.size(0) == seq_token_blocks, "seq_block_chunk_indices length mismatch");

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    auto cold_q2 = torch::zeros(
        {seq_token_blocks, meta.num_dim_blocks, kBlockSize, kColdDimBytes},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kUInt8)
    );
    auto cold_scale = torch::zeros(
        {seq_token_blocks, meta.num_dim_blocks, kBlockSize},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat16)
    );
    auto cold_min = torch::zeros_like(cold_scale);
    auto hot_q4 = torch::zeros(
        {seq_token_blocks, static_cast<int>(hot_k), kBlockSize, kHotDimBytes},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kUInt8)
    );
    auto hot_scale = torch::zeros(
        {seq_token_blocks, static_cast<int>(hot_k), kBlockSize},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat16)
    );
    auto hot_min = torch::zeros_like(hot_scale);
    auto hot_dim_block_ids = torch::full(
        {seq_token_blocks, static_cast<int>(hot_k)},
        -1,
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kInt32)
    );
    auto hot_slot_by_dim_block = torch::full(
        {seq_token_blocks, meta.num_dim_blocks},
        -1,
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kInt32)
    );
    auto rescue_dims = torch::full(
        {static_cast<int>(rescue_k), static_cast<int>(encoded_len)},
        -1,
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kInt32)
    );
    auto rescue_values = torch::zeros(
        {static_cast<int>(rescue_k), static_cast<int>(encoded_len)},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat16)
    );
    const auto int32_options = torch::TensorOptions().device(payload_arena.device()).dtype(torch::kInt32);
    auto hot_group_offsets = torch::zeros({meta.num_dim_blocks + 1}, int32_options);
    auto hot_group_entries = torch::empty({0}, int32_options);
    auto hot_active_dim_block_ids = torch::empty({0}, int32_options);

    const dim3 body_grid(static_cast<unsigned int>(seq_token_blocks), static_cast<unsigned int>(meta.num_dim_blocks));
    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        stage_weighted_hidden_body_blocks_kernel<OffsetT><<<body_grid, kStagingThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            seq_block_chunk_indices.data_ptr<int32_t>(),
            seq_block_local_block_indices.data_ptr<int32_t>(),
            cold_q2.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(cold_scale.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(cold_min.data_ptr<at::Half>()),
            hot_q4.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(hot_scale.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(hot_min.data_ptr<at::Half>()),
            hot_dim_block_ids.data_ptr<int32_t>(),
            hot_slot_by_dim_block.data_ptr<int32_t>(),
            seq_token_blocks,
            meta.num_token_blocks,
            meta.num_dim_blocks,
            static_cast<int>(hot_k)
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t rescue_total = encoded_len * rescue_k;
    if (rescue_total > 0) {
        const dim3 rescue_grid(static_cast<unsigned int>((rescue_total + kStagingThreads - 1) / kStagingThreads));
        BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
            stage_weighted_hidden_rescue_kernel<OffsetT><<<rescue_grid, kStagingThreads, 0, stream>>>(
                payload_arena.data_ptr<uint8_t>(),
                payload_offsets.data_ptr<OffsetT>(),
                token_chunk_indices.data_ptr<int32_t>(),
                token_local_indices.data_ptr<int32_t>(),
                rescue_indices_offsets.data_ptr<int32_t>(),
                rescue_values_offsets.data_ptr<int32_t>(),
                rescue_dims.data_ptr<int32_t>(),
                reinterpret_cast<__half*>(rescue_values.data_ptr<at::Half>()),
                static_cast<int>(encoded_len),
                static_cast<int>(rescue_k)
            );
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (hot_k > 0 && seq_token_blocks > 0 && meta.num_dim_blocks > 0) {
        auto hot_group_counts = torch::zeros({meta.num_dim_blocks}, int32_options);
        const dim3 count_grid(static_cast<unsigned int>(ceil_div_int(meta.num_dim_blocks, kStagingThreads)));
        build_hot_group_counts_kernel<<<count_grid, kStagingThreads, 0, stream>>>(
            hot_dim_block_ids.data_ptr<int32_t>(),
            hot_group_counts.data_ptr<int32_t>(),
            seq_token_blocks,
            static_cast<int>(hot_k),
            meta.num_dim_blocks
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        auto hot_group_prefix = torch::cumsum(hot_group_counts, 0, torch::kInt32).contiguous();
        hot_group_offsets.slice(0, 1, meta.num_dim_blocks + 1).copy_(hot_group_prefix);

        const int64_t total_hot_entries_i64 = hot_group_counts.to(torch::kInt64).sum().item<int64_t>();
        const int total_hot_entries = static_cast<int>(total_hot_entries_i64);
        if (total_hot_entries > 0) {
            hot_group_entries = torch::empty({total_hot_entries}, int32_options);
            hot_active_dim_block_ids = torch::nonzero(hot_group_counts > 0).flatten().to(torch::kInt32).contiguous();
            const dim3 fill_grid(static_cast<unsigned int>(meta.num_dim_blocks));
            build_hot_group_entries_kernel<<<fill_grid, 1, 0, stream>>>(
                hot_dim_block_ids.data_ptr<int32_t>(),
                hot_group_offsets.data_ptr<int32_t>(),
                hot_group_entries.data_ptr<int32_t>(),
                seq_token_blocks,
                static_cast<int>(hot_k),
                meta.num_dim_blocks
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    return {
        cold_q2,
        cold_scale,
        cold_min,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hot_slot_by_dim_block,
        hot_group_offsets,
        hot_group_entries,
        hot_active_dim_block_ids,
        rescue_dims,
        rescue_values,
    };
}

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_optimized_transient_native_staging_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    int64_t hot_backend_code
) {
    const auto meta = validate_block_rescue_metadata_args(
        payload_arena,
        payload_offsets,
        payload_lengths,
        token_chunk_indices,
        token_local_indices,
        rescue_indices_offsets,
        rescue_values_offsets,
        int4_scale_offsets,
        int4_min_offsets,
        int4_payload_offsets,
        int2_scale_offsets,
        int2_min_offsets,
        int2_payload_offsets,
        int4_block_ordinals,
        int2_block_ordinals,
        hidden_dim,
        chunk_tokens,
        encoded_len
    );
    TORCH_CHECK(
        is_supported_optimized_head_group(head_group),
        "block-optimized weighted hidden sum supports head_group in {1,2,4,8}, got ",
        head_group
    );

    const int seq_token_blocks = ceil_div_int(static_cast<int>(encoded_len), kBlockSize);
    auto seq_block_chunk_indices = torch::full(
        {seq_token_blocks},
        -1,
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kInt32)
    );
    auto seq_block_local_block_indices = torch::full_like(seq_block_chunk_indices, -1);

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    if (seq_token_blocks > 0) {
        const dim3 grid(static_cast<unsigned int>(ceil_div_int(seq_token_blocks, kStagingThreads)));
        build_seq_block_indices_from_token_indices_kernel<<<grid, kStagingThreads, 0, stream>>>(
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            seq_block_chunk_indices.data_ptr<int32_t>(),
            seq_block_local_block_indices.data_ptr<int32_t>(),
            static_cast<int>(encoded_len)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t hot_k = 0;
    if (int4_block_ordinals.numel() > 0) {
        hot_k = int4_block_ordinals.ge(0).sum(2).max().item<int64_t>();
    }
    hot_k = std::max<int64_t>(hot_k, 0);

    int64_t rescue_k = 0;
    if (rescue_indices_offsets.numel() > 0) {
        const int64_t rescue_byte_span = static_cast<int64_t>(rescue_values_offsets[0].item<int32_t>())
            - static_cast<int64_t>(rescue_indices_offsets[0].item<int32_t>());
        const int64_t bytes_per_token = chunk_tokens * 2;
        TORCH_CHECK(bytes_per_token > 0, "chunk_tokens must be > 0 for compact-native-tile rescue staging");
        TORCH_CHECK(
            rescue_byte_span >= 0 && rescue_byte_span % bytes_per_token == 0,
            "invalid compact-native-tile rescue byte span: span=",
            rescue_byte_span,
            ", chunk_tokens=",
            chunk_tokens
        );
        rescue_k = rescue_byte_span / bytes_per_token;
    }

    const auto stage_start = std::chrono::steady_clock::now();
    auto staged = block_rescue_w4a2_build_weighted_hidden_native_staging_cuda(
        payload_arena,
        payload_offsets,
        payload_lengths,
        token_chunk_indices,
        token_local_indices,
        rescue_indices_offsets,
        rescue_values_offsets,
        int4_scale_offsets,
        int4_min_offsets,
        int4_payload_offsets,
        int2_scale_offsets,
        int2_min_offsets,
        int2_payload_offsets,
        int4_block_ordinals,
        int2_block_ordinals,
        seq_block_chunk_indices,
        seq_block_local_block_indices,
        hidden_dim,
        chunk_tokens,
        encoded_len,
        rescue_k,
        hot_k
    );
    TORCH_CHECK(staged.size() == 13, "expected 13 tensors from transient native staging builder");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "cudaStreamSynchronize failed after transient native staging build");
    int64_t staged_bytes = 0;
    for (const auto& tensor : staged) {
        if (tensor.defined()) {
            staged_bytes += static_cast<int64_t>(tensor.numel()) * static_cast<int64_t>(tensor.element_size());
        }
    }
    const auto stage_end = std::chrono::steady_clock::now();
    g_block_w4a2_transient_native_staging_build_calls.fetch_add(1, std::memory_order_relaxed);
    g_block_w4a2_transient_native_staging_bytes_total.fetch_add(staged_bytes, std::memory_order_relaxed);
    g_block_w4a2_transient_native_staging_time_us.fetch_add(
        static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(stage_end - stage_start).count()),
        std::memory_order_relaxed
    );
    return block_rescue_w4a2_weighted_hidden_sum_block_optimized_cuda(
        staged[0],
        staged[1],
        staged[2],
        staged[3],
        staged[4],
        staged[5],
        staged[6],
        staged[7],
        staged[8],
        staged[9],
        staged[10],
        staged[11],
        staged[12],
        alpha,
        hidden_dim,
        encoded_len,
        head_group,
        rescue_approx,
        cold_nosync,
        hot_backend_code
    );
}


torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_optimized_compact_native_tile_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    int64_t hot_backend_code
) {
    const auto meta = validate_block_rescue_metadata_args(
        payload_arena,
        payload_offsets,
        payload_lengths,
        token_chunk_indices,
        token_local_indices,
        rescue_indices_offsets,
        rescue_values_offsets,
        int4_scale_offsets,
        int4_min_offsets,
        int4_payload_offsets,
        int2_scale_offsets,
        int2_min_offsets,
        int2_payload_offsets,
        int4_block_ordinals,
        int2_block_ordinals,
        hidden_dim,
        chunk_tokens,
        encoded_len
    );
    (void)outlier_k;
    TORCH_CHECK(
        is_supported_optimized_head_group(head_group),
        "block-optimized compact-native-tile weighted hidden sum supports head_group in {1,2,4,8}, got ",
        head_group
    );

    BRW4A2_CHECK_CUDA(alpha);
    BRW4A2_CHECK_CONTIGUOUS(alpha);
    TORCH_CHECK(alpha.dim() == 2, "alpha must be [num_heads, encoded_len]");
    TORCH_CHECK(alpha.size(1) == encoded_len, "alpha encoded_len mismatch");
    TORCH_CHECK(alpha.get_device() == payload_arena.get_device(), "alpha and payload_arena must be on the same device");

    auto alpha_f32 = alpha.to(torch::kFloat32).contiguous();
    const int num_heads = static_cast<int>(alpha_f32.size(0));
    const int seq_token_blocks = ceil_div_int(static_cast<int>(encoded_len), kBlockSize);
    const int hot_k = hot_backend_code == kHotBackendAtomic
        ? infer_compact_weighted_hidden_hot_k(int4_block_ordinals)
        : 0;
    const int rescue_k = infer_compact_weighted_hidden_rescue_k(
        rescue_indices_offsets,
        rescue_values_offsets,
        chunk_tokens
    );

    auto out = torch::zeros(
        {num_heads, hidden_dim},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        switch (head_group) {
            case 1:
                launch_weighted_hidden_sum_block_optimized_compact_native_tile<1, OffsetT>(
                    payload_arena,
                    payload_offsets,
                    token_chunk_indices,
                    token_local_indices,
                    rescue_indices_offsets,
                    rescue_values_offsets,
                    int4_scale_offsets,
                    int4_min_offsets,
                    int4_payload_offsets,
                    int2_scale_offsets,
                    int2_min_offsets,
                    int2_payload_offsets,
                    int4_block_ordinals,
                    int2_block_ordinals,
                    alpha_f32,
                    out,
                    num_heads,
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    seq_token_blocks,
                    hot_k,
                    rescue_k,
                    rescue_approx,
                    cold_nosync,
                    static_cast<int>(hot_backend_code),
                    stream
                );
                break;
            case 2:
                launch_weighted_hidden_sum_block_optimized_compact_native_tile<2, OffsetT>(
                    payload_arena,
                    payload_offsets,
                    token_chunk_indices,
                    token_local_indices,
                    rescue_indices_offsets,
                    rescue_values_offsets,
                    int4_scale_offsets,
                    int4_min_offsets,
                    int4_payload_offsets,
                    int2_scale_offsets,
                    int2_min_offsets,
                    int2_payload_offsets,
                    int4_block_ordinals,
                    int2_block_ordinals,
                    alpha_f32,
                    out,
                    num_heads,
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    seq_token_blocks,
                    hot_k,
                    rescue_k,
                    rescue_approx,
                    cold_nosync,
                    static_cast<int>(hot_backend_code),
                    stream
                );
                break;
            case 4:
                launch_weighted_hidden_sum_block_optimized_compact_native_tile<4, OffsetT>(
                    payload_arena,
                    payload_offsets,
                    token_chunk_indices,
                    token_local_indices,
                    rescue_indices_offsets,
                    rescue_values_offsets,
                    int4_scale_offsets,
                    int4_min_offsets,
                    int4_payload_offsets,
                    int2_scale_offsets,
                    int2_min_offsets,
                    int2_payload_offsets,
                    int4_block_ordinals,
                    int2_block_ordinals,
                    alpha_f32,
                    out,
                    num_heads,
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    seq_token_blocks,
                    hot_k,
                    rescue_k,
                    rescue_approx,
                    cold_nosync,
                    static_cast<int>(hot_backend_code),
                    stream
                );
                break;
            case 8:
                launch_weighted_hidden_sum_block_optimized_compact_native_tile<8, OffsetT>(
                    payload_arena,
                    payload_offsets,
                    token_chunk_indices,
                    token_local_indices,
                    rescue_indices_offsets,
                    rescue_values_offsets,
                    int4_scale_offsets,
                    int4_min_offsets,
                    int4_payload_offsets,
                    int2_scale_offsets,
                    int2_min_offsets,
                    int2_payload_offsets,
                    int4_block_ordinals,
                    int2_block_ordinals,
                    alpha_f32,
                    out,
                    num_heads,
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    seq_token_blocks,
                    hot_k,
                    rescue_k,
                    rescue_approx,
                    cold_nosync,
                    static_cast<int>(hot_backend_code),
                    stream
                );
                break;
            default:
                TORCH_CHECK(false, "unsupported head_group for compact-native-tile weighted hidden sum: ", head_group);
        }
    });

    return out;
}

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_optimized_cuda(
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t encoded_len,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    int64_t hot_backend_code
) {
    TORCH_CHECK(
        is_supported_optimized_head_group(head_group),
        "block-optimized weighted hidden sum supports head_group in {1,2,4,8}, got ",
        head_group
    );
    validate_weighted_hidden_native_staging_args(
        cold_q2,
        cold_scale,
        cold_min,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hot_slot_by_dim_block,
        hot_group_offsets,
        hot_group_entries,
        hot_active_dim_block_ids,
        rescue_dims,
        rescue_values,
        hidden_dim,
        encoded_len
    );

    auto alpha_f32 = alpha.to(torch::kFloat32).contiguous();
    TORCH_CHECK(alpha_f32.dim() == 2, "alpha must be [num_heads, encoded_len]");
    TORCH_CHECK(alpha_f32.size(1) == encoded_len, "alpha encoded_len mismatch");
    TORCH_CHECK(alpha_f32.get_device() == cold_q2.get_device(), "alpha and native staging must be on the same CUDA device");

    const int num_heads = static_cast<int>(alpha_f32.size(0));
    const int seq_token_blocks = static_cast<int>(cold_q2.size(0));
    const int num_dim_blocks = static_cast<int>(cold_q2.size(1));
    const int hot_k = hot_q4.dim() >= 2 ? static_cast<int>(hot_q4.size(1)) : 0;
    const int rescue_k = rescue_dims.dim() >= 1 ? static_cast<int>(rescue_dims.size(0)) : 0;
    const int num_active_dim_blocks = hot_active_dim_block_ids.dim() >= 1
        ? static_cast<int>(hot_active_dim_block_ids.size(0))
        : 0;

    auto out = torch::zeros(
        {num_heads, hidden_dim},
        torch::TensorOptions().device(cold_q2.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(cold_q2.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(cold_q2.get_device());

    switch (static_cast<int>(head_group)) {
        case 1:
            launch_weighted_hidden_sum_block_optimized<1>(
                cold_q2,
                cold_scale,
                cold_min,
                hot_q4,
                hot_scale,
                hot_min,
                hot_dim_block_ids,
                hot_slot_by_dim_block,
                hot_group_offsets,
                hot_group_entries,
                hot_active_dim_block_ids,
                rescue_dims,
                rescue_values,
                alpha_f32,
                out,
                num_heads,
                static_cast<int>(encoded_len),
                static_cast<int>(hidden_dim),
                seq_token_blocks,
                num_dim_blocks,
                hot_k,
                rescue_k,
                num_active_dim_blocks,
                rescue_approx,
                cold_nosync,
                static_cast<int>(hot_backend_code),
                stream
            );
            break;
        case 2:
            launch_weighted_hidden_sum_block_optimized<2>(
                cold_q2,
                cold_scale,
                cold_min,
                hot_q4,
                hot_scale,
                hot_min,
                hot_dim_block_ids,
                hot_slot_by_dim_block,
                hot_group_offsets,
                hot_group_entries,
                hot_active_dim_block_ids,
                rescue_dims,
                rescue_values,
                alpha_f32,
                out,
                num_heads,
                static_cast<int>(encoded_len),
                static_cast<int>(hidden_dim),
                seq_token_blocks,
                num_dim_blocks,
                hot_k,
                rescue_k,
                num_active_dim_blocks,
                rescue_approx,
                cold_nosync,
                static_cast<int>(hot_backend_code),
                stream
            );
            break;
        case 4:
            launch_weighted_hidden_sum_block_optimized<4>(
                cold_q2,
                cold_scale,
                cold_min,
                hot_q4,
                hot_scale,
                hot_min,
                hot_dim_block_ids,
                hot_slot_by_dim_block,
                hot_group_offsets,
                hot_group_entries,
                hot_active_dim_block_ids,
                rescue_dims,
                rescue_values,
                alpha_f32,
                out,
                num_heads,
                static_cast<int>(encoded_len),
                static_cast<int>(hidden_dim),
                seq_token_blocks,
                num_dim_blocks,
                hot_k,
                rescue_k,
                num_active_dim_blocks,
                rescue_approx,
                cold_nosync,
                static_cast<int>(hot_backend_code),
                stream
            );
            break;
        case 8:
            launch_weighted_hidden_sum_block_optimized<8>(
                cold_q2,
                cold_scale,
                cold_min,
                hot_q4,
                hot_scale,
                hot_min,
                hot_dim_block_ids,
                hot_slot_by_dim_block,
                hot_group_offsets,
                hot_group_entries,
                hot_active_dim_block_ids,
                rescue_dims,
                rescue_values,
                alpha_f32,
                out,
                num_heads,
                static_cast<int>(encoded_len),
                static_cast<int>(hidden_dim),
                seq_token_blocks,
                num_dim_blocks,
                hot_k,
                rescue_k,
                num_active_dim_blocks,
                rescue_approx,
                cold_nosync,
                static_cast<int>(hot_backend_code),
                stream
            );
            break;
        default:
            TORCH_CHECK(false, "unsupported block-optimized head_group: ", head_group);
    }

    return out;
}

}  // namespace block_rescue_w4a2
