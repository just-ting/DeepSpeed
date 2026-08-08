#include "block_rescue_w4a2_common.cuh"

namespace block_rescue_w4a2 {
namespace {

constexpr int kDebugThreads = 128;

template <typename OffsetT>
__global__ void hot_int4_score_tensor_ab_debug_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int64_t* __restrict__ sampled_heads,
    const int64_t* __restrict__ sampled_tokens,
    float* __restrict__ out,
    int num_sample_heads,
    int num_sample_tokens,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int hidden_dim,
    int encoded_len,
    int num_token_blocks,
    int num_dim_blocks,
    int num_key_value_groups
) {
    const int linear = static_cast<int>(blockIdx.x);
    const int total = num_sample_heads * num_sample_tokens;
    if (linear >= total) {
        return;
    }

    const int head_slot = linear / num_sample_tokens;
    const int token_slot = linear - head_slot * num_sample_tokens;
    const int head_idx = static_cast<int>(sampled_heads[head_slot]);
    const int token_idx = static_cast<int>(sampled_tokens[token_slot]);
    if (head_idx < 0 || head_idx >= num_heads || token_idx < 0 || token_idx >= encoded_len) {
        if (threadIdx.x == 0) {
            out[linear] = 0.0f;
        }
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        if (threadIdx.x == 0) {
            out[linear] = 0.0f;
        }
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token - token_block * kBlockSize;
    if (token_block < 0 || token_block >= num_token_blocks || token_in_block < 0 || token_in_block >= kBlockSize) {
        if (threadIdx.x == 0) {
            out[linear] = 0.0f;
        }
        return;
    }

    const int kv_head_idx = head_idx / num_key_value_groups;
    if (kv_head_idx < 0 || kv_head_idx >= num_key_value_heads) {
        if (threadIdx.x == 0) {
            out[linear] = 0.0f;
        }
        return;
    }

    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
    const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
    const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
    const float* q_head = q + static_cast<int64_t>(head_idx) * head_dim;

    float thread_acc = 0.0f;
    const int work_items = num_dim_blocks * head_dim;
    for (int work = threadIdx.x; work < work_items; work += blockDim.x) {
        const int dim_group = work / head_dim;
        const int lane = work - dim_group * head_dim;
        const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_group;
        const int hot_ordinal = int4_block_ordinals[ordinal_index];
        if (hot_ordinal < 0) {
            continue;
        }

        const uint8_t* hidden_group = hot_payload
            + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2)
            + token_in_block * (kBlockSize / 2);
        const int64_t wk_base = (
            (static_cast<int64_t>(kv_head_idx) * num_dim_blocks + dim_group) * (kBlockSize / 2) * head_dim
        ) + lane;
        const uint8_t* weight_group = wk_q_packed_reordered + wk_base;
        const int64_t scale_idx = (static_cast<int64_t>(kv_head_idx) * num_dim_blocks + dim_group) * head_dim + lane;

        int int_dot = 0;
        int qh_sum = 0;
        int qw_sum = 0;
        #pragma unroll
        for (int k = 0; k < kBlockSize; ++k) {
            const uint8_t qh = read_uint4_packed(hidden_group, k);
            const uint8_t w_byte = weight_group[(k >> 1) * head_dim];
            const uint8_t qw = (k & 1) == 0
                ? static_cast<uint8_t>(w_byte >> 4)
                : static_cast<uint8_t>(w_byte & 0x0F);
            int_dot += static_cast<int>(qh) * static_cast<int>(qw);
            qh_sum += static_cast<int>(qh);
            qw_sum += static_cast<int>(qw);
        }

        const float hs = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
        const float hm = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
        const float ws = __half2float(wk_scale_reordered[scale_idx]);
        const float wm = __half2float(wk_min_reordered[scale_idx]);
        const float sh = 1.0f / hs;
        const float sw = 1.0f / ws;
        const float corrected_dot =
            sh * sw * static_cast<float>(int_dot)
            + sh * wm * static_cast<float>(qh_sum)
            + hm * sw * static_cast<float>(qw_sum)
            + hm * wm * static_cast<float>(kBlockSize);
        thread_acc += q_head[lane] * corrected_dot;
    }

    __shared__ float scratch[kDebugThreads];
    scratch[threadIdx.x] = thread_acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[linear] = scratch[0];
    }
}

}  // namespace

torch::Tensor block_rescue_w4a2_hot_int4_score_tensor_ab_cuda_debug(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor sampled_heads,
    torch::Tensor sampled_tokens,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
) {
    BRW4A2_CHECK_CUDA(payload_arena);
    BRW4A2_CHECK_CUDA(payload_offsets);
    BRW4A2_CHECK_CUDA(token_chunk_indices);
    BRW4A2_CHECK_CUDA(token_local_indices);
    BRW4A2_CHECK_CUDA(int4_scale_offsets);
    BRW4A2_CHECK_CUDA(int4_min_offsets);
    BRW4A2_CHECK_CUDA(int4_payload_offsets);
    BRW4A2_CHECK_CUDA(int4_block_ordinals);
    BRW4A2_CHECK_CUDA(q);
    BRW4A2_CHECK_CUDA(wk_q_packed_reordered);
    BRW4A2_CHECK_CUDA(wk_scale_reordered);
    BRW4A2_CHECK_CUDA(wk_min_reordered);
    BRW4A2_CHECK_CUDA(sampled_heads);
    BRW4A2_CHECK_CUDA(sampled_tokens);

    BRW4A2_CHECK_CONTIGUOUS(payload_arena);
    BRW4A2_CHECK_CONTIGUOUS(payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(token_chunk_indices);
    BRW4A2_CHECK_CONTIGUOUS(token_local_indices);
    BRW4A2_CHECK_CONTIGUOUS(int4_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_block_ordinals);
    BRW4A2_CHECK_CONTIGUOUS(wk_q_packed_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_scale_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_min_reordered);

    BRW4A2_CHECK_DTYPE(payload_arena, torch::kUInt8);
    TORCH_CHECK(payload_offsets.dtype() == torch::kInt32 || payload_offsets.dtype() == torch::kInt64, "payload_offsets must be int32 or int64");
    BRW4A2_CHECK_DTYPE(token_chunk_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_local_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_block_ordinals, torch::kInt32);
    BRW4A2_CHECK_DTYPE(wk_q_packed_reordered, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(wk_scale_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_min_reordered, torch::kFloat16);

    TORCH_CHECK(payload_arena.dim() == 1, "payload_arena must be 1D");
    TORCH_CHECK(token_chunk_indices.dim() == 1, "token_chunk_indices must be 1D");
    TORCH_CHECK(token_local_indices.dim() == 1, "token_local_indices must be 1D");
    TORCH_CHECK(int4_block_ordinals.dim() == 3, "int4_block_ordinals must be [num_chunks, num_token_blocks, num_dim_blocks]");
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed_reordered.dim() == 4, "wk_q_packed_reordered must be [num_kv_heads, num_groups, 32, head_dim]");
    TORCH_CHECK(wk_scale_reordered.dim() == 3, "wk_scale_reordered must be [num_kv_heads, num_groups, head_dim]");
    TORCH_CHECK(wk_min_reordered.dim() == 3, "wk_min_reordered must be [num_kv_heads, num_groups, head_dim]");

    TORCH_CHECK(hidden_dim > 0 && hidden_dim % kBlockSize == 0, "hidden_dim must be positive and divisible by 64");
    TORCH_CHECK(chunk_tokens > 0 && chunk_tokens % kBlockSize == 0, "chunk_tokens must be positive and divisible by 64");
    TORCH_CHECK(encoded_len > 0, "encoded_len must be positive");
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0 && num_heads % num_key_value_heads == 0, "invalid head counts");
    TORCH_CHECK(head_dim > 0, "head_dim must be positive");
    TORCH_CHECK(q.size(0) == num_heads && q.size(1) == head_dim, "q shape mismatch");

    const int64_t num_dim_blocks = hidden_dim / kBlockSize;
    const int64_t num_token_blocks = chunk_tokens / kBlockSize;
    TORCH_CHECK(int4_block_ordinals.size(1) == num_token_blocks, "int4_block_ordinals token block mismatch");
    TORCH_CHECK(int4_block_ordinals.size(2) == num_dim_blocks, "int4_block_ordinals dim block mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(0) == num_key_value_heads, "W_K reordered kv head mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(1) == num_dim_blocks, "W_K reordered group mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(2) == kBlockSize / 2, "W_K reordered group bytes must be 32");
    TORCH_CHECK(wk_q_packed_reordered.size(3) == head_dim, "W_K reordered head_dim mismatch");
    TORCH_CHECK(
        wk_scale_reordered.size(0) == num_key_value_heads
            && wk_scale_reordered.size(1) == num_dim_blocks
            && wk_scale_reordered.size(2) == head_dim,
        "W_K reordered scale shape mismatch"
    );
    TORCH_CHECK(
        wk_min_reordered.size(0) == num_key_value_heads
            && wk_min_reordered.size(1) == num_dim_blocks
            && wk_min_reordered.size(2) == head_dim,
        "W_K reordered min shape mismatch"
    );

    auto sampled_heads_i64 = sampled_heads.to(torch::kInt64).contiguous();
    auto sampled_tokens_i64 = sampled_tokens.to(torch::kInt64).contiguous();
    TORCH_CHECK(sampled_heads_i64.dim() == 1, "sampled_heads must be 1D");
    TORCH_CHECK(sampled_tokens_i64.dim() == 1, "sampled_tokens must be 1D");
    const int64_t num_sample_heads = sampled_heads_i64.numel();
    const int64_t num_sample_tokens = sampled_tokens_i64.numel();
    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {num_sample_heads, num_sample_tokens},
        torch::TensorOptions().device(q.device()).dtype(torch::kFloat32)
    );
    if (num_sample_heads == 0 || num_sample_tokens == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    const int64_t total = num_sample_heads * num_sample_tokens;
    const dim3 grid(static_cast<unsigned int>(total));
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&] {
        hot_int4_score_tensor_ab_debug_kernel<OffsetT><<<grid, kDebugThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            q_f32.data_ptr<float>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            sampled_heads_i64.data_ptr<int64_t>(),
            sampled_tokens_i64.data_ptr<int64_t>(),
            out.data_ptr<float>(),
            static_cast<int>(num_sample_heads),
            static_cast<int>(num_sample_tokens),
            static_cast<int>(num_heads),
            static_cast<int>(num_key_value_heads),
            static_cast<int>(head_dim),
            static_cast<int>(hidden_dim),
            static_cast<int>(encoded_len),
            static_cast<int>(num_token_blocks),
            static_cast<int>(num_dim_blocks),
            num_key_value_groups
        );
        return 0;
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


namespace {

constexpr int kTiledV1Threads = 128;
constexpr int kTiledV1TokenTile = 4;

template <typename OffsetT>
__global__ void hot_int4_score_intdot_tiled_v1_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int64_t* __restrict__ sampled_heads,
    const int64_t* __restrict__ sampled_tokens,
    float* __restrict__ out,
    int num_sample_heads,
    int num_sample_tokens,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int hidden_dim,
    int encoded_len,
    int num_token_blocks,
    int num_dim_blocks,
    int num_key_value_groups
) {
    const int head_slot = static_cast<int>(blockIdx.x);
    const int token_tile_start = static_cast<int>(blockIdx.y) * kTiledV1TokenTile;
    if (head_slot >= num_sample_heads) {
        return;
    }

    const int head_idx = static_cast<int>(sampled_heads[head_slot]);
    if (head_idx < 0 || head_idx >= num_heads) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < kTiledV1TokenTile; ++t) {
                const int token_slot = token_tile_start + t;
                if (token_slot < num_sample_tokens) {
                    out[head_slot * num_sample_tokens + token_slot] = 0.0f;
                }
            }
        }
        return;
    }

    const int kv_head_idx = head_idx / num_key_value_groups;
    if (kv_head_idx < 0 || kv_head_idx >= num_key_value_heads) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < kTiledV1TokenTile; ++t) {
                const int token_slot = token_tile_start + t;
                if (token_slot < num_sample_tokens) {
                    out[head_slot * num_sample_tokens + token_slot] = 0.0f;
                }
            }
        }
        return;
    }

    int chunk_idx[kTiledV1TokenTile];
    int token_block[kTiledV1TokenTile];
    int token_in_block[kTiledV1TokenTile];
    const uint8_t* hot_scale[kTiledV1TokenTile];
    const uint8_t* hot_min[kTiledV1TokenTile];
    const uint8_t* hot_payload[kTiledV1TokenTile];
    bool token_valid[kTiledV1TokenTile];

    #pragma unroll
    for (int t = 0; t < kTiledV1TokenTile; ++t) {
        chunk_idx[t] = -1;
        token_block[t] = -1;
        token_in_block[t] = -1;
        hot_scale[t] = nullptr;
        hot_min[t] = nullptr;
        hot_payload[t] = nullptr;
        token_valid[t] = false;
        const int token_slot = token_tile_start + t;
        if (token_slot >= num_sample_tokens) {
            continue;
        }
        const int token_idx = static_cast<int>(sampled_tokens[token_slot]);
        if (token_idx < 0 || token_idx >= encoded_len) {
            continue;
        }
        const int chunk = token_chunk_indices[token_idx];
        if (chunk < 0) {
            continue;
        }
        const int local_token = token_local_indices[token_idx];
        const int tb = local_token / kBlockSize;
        const int ti = local_token - tb * kBlockSize;
        if (tb < 0 || tb >= num_token_blocks || ti < 0 || ti >= kBlockSize) {
            continue;
        }
        const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk]);
        chunk_idx[t] = chunk;
        token_block[t] = tb;
        token_in_block[t] = ti;
        hot_scale[t] = payload + int4_scale_offsets[chunk];
        hot_min[t] = payload + int4_min_offsets[chunk];
        hot_payload[t] = payload + int4_payload_offsets[chunk];
        token_valid[t] = true;
    }

    const float* q_head = q + static_cast<int64_t>(head_idx) * head_dim;
    float thread_acc[kTiledV1TokenTile];
    #pragma unroll
    for (int t = 0; t < kTiledV1TokenTile; ++t) {
        thread_acc[t] = 0.0f;
    }

    const int work_items = num_dim_blocks * head_dim;
    for (int work = threadIdx.x; work < work_items; work += blockDim.x) {
        const int dim_group = work / head_dim;
        const int lane = work - dim_group * head_dim;
        const int64_t wk_base = (
            (static_cast<int64_t>(kv_head_idx) * num_dim_blocks + dim_group) * (kBlockSize / 2) * head_dim
        ) + lane;
        const uint8_t* weight_group = wk_q_packed_reordered + wk_base;
        const int64_t scale_idx = (static_cast<int64_t>(kv_head_idx) * num_dim_blocks + dim_group) * head_dim + lane;
        const float ws = __half2float(wk_scale_reordered[scale_idx]);
        const float wm = __half2float(wk_min_reordered[scale_idx]);
        const float sw = 1.0f / ws;
        const float q_lane = q_head[lane];

        #pragma unroll
        for (int t = 0; t < kTiledV1TokenTile; ++t) {
            if (!token_valid[t]) {
                continue;
            }
            const int ordinal_index = (chunk_idx[t] * num_token_blocks + token_block[t]) * num_dim_blocks + dim_group;
            const int hot_ordinal = int4_block_ordinals[ordinal_index];
            if (hot_ordinal < 0) {
                continue;
            }
            const uint8_t* hidden_group = hot_payload[t]
                + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2)
                + token_in_block[t] * (kBlockSize / 2);

            int int_dot = 0;
            int qh_sum = 0;
            int qw_sum = 0;
            #pragma unroll
            for (int k = 0; k < kBlockSize; ++k) {
                const uint8_t qh = read_uint4_packed(hidden_group, k);
                const uint8_t w_byte = weight_group[(k >> 1) * head_dim];
                const uint8_t qw = (k & 1) == 0
                    ? static_cast<uint8_t>(w_byte >> 4)
                    : static_cast<uint8_t>(w_byte & 0x0F);
                int_dot += static_cast<int>(qh) * static_cast<int>(qw);
                qh_sum += static_cast<int>(qh);
                qw_sum += static_cast<int>(qw);
            }

            const float hs = load_fp16_from_bytes(hot_scale[t], hot_ordinal * kBlockSize + token_in_block[t]);
            const float hm = load_fp16_from_bytes(hot_min[t], hot_ordinal * kBlockSize + token_in_block[t]);
            const float sh = 1.0f / hs;
            const float corrected_dot =
                sh * sw * static_cast<float>(int_dot)
                + sh * wm * static_cast<float>(qh_sum)
                + hm * sw * static_cast<float>(qw_sum)
                + hm * wm * static_cast<float>(kBlockSize);
            thread_acc[t] += q_lane * corrected_dot;
        }
    }

    __shared__ float scratch[kTiledV1TokenTile][kTiledV1Threads];
    #pragma unroll
    for (int t = 0; t < kTiledV1TokenTile; ++t) {
        scratch[t][threadIdx.x] = thread_acc[t];
    }
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            #pragma unroll
            for (int t = 0; t < kTiledV1TokenTile; ++t) {
                scratch[t][threadIdx.x] += scratch[t][threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < kTiledV1TokenTile; ++t) {
            const int token_slot = token_tile_start + t;
            if (token_slot < num_sample_tokens) {
                out[head_slot * num_sample_tokens + token_slot] = scratch[t][0];
            }
        }
    }
}

}  // namespace

torch::Tensor block_rescue_w4a2_hot_int4_score_intdot_tiled_v1_debug(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor sampled_heads,
    torch::Tensor sampled_tokens,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
) {
    BRW4A2_CHECK_CUDA(payload_arena);
    BRW4A2_CHECK_CUDA(payload_offsets);
    BRW4A2_CHECK_CUDA(token_chunk_indices);
    BRW4A2_CHECK_CUDA(token_local_indices);
    BRW4A2_CHECK_CUDA(int4_scale_offsets);
    BRW4A2_CHECK_CUDA(int4_min_offsets);
    BRW4A2_CHECK_CUDA(int4_payload_offsets);
    BRW4A2_CHECK_CUDA(int4_block_ordinals);
    BRW4A2_CHECK_CUDA(q);
    BRW4A2_CHECK_CUDA(wk_q_packed_reordered);
    BRW4A2_CHECK_CUDA(wk_scale_reordered);
    BRW4A2_CHECK_CUDA(wk_min_reordered);
    BRW4A2_CHECK_CUDA(sampled_heads);
    BRW4A2_CHECK_CUDA(sampled_tokens);

    BRW4A2_CHECK_CONTIGUOUS(payload_arena);
    BRW4A2_CHECK_CONTIGUOUS(payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(token_chunk_indices);
    BRW4A2_CHECK_CONTIGUOUS(token_local_indices);
    BRW4A2_CHECK_CONTIGUOUS(int4_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_block_ordinals);
    BRW4A2_CHECK_CONTIGUOUS(wk_q_packed_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_scale_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_min_reordered);

    BRW4A2_CHECK_DTYPE(payload_arena, torch::kUInt8);
    TORCH_CHECK(payload_offsets.dtype() == torch::kInt32 || payload_offsets.dtype() == torch::kInt64, "payload_offsets must be int32 or int64");
    BRW4A2_CHECK_DTYPE(token_chunk_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_local_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_block_ordinals, torch::kInt32);
    BRW4A2_CHECK_DTYPE(wk_q_packed_reordered, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(wk_scale_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_min_reordered, torch::kFloat16);

    TORCH_CHECK(payload_arena.dim() == 1, "payload_arena must be 1D");
    TORCH_CHECK(token_chunk_indices.dim() == 1, "token_chunk_indices must be 1D");
    TORCH_CHECK(token_local_indices.dim() == 1, "token_local_indices must be 1D");
    TORCH_CHECK(int4_block_ordinals.dim() == 3, "int4_block_ordinals must be [num_chunks, num_token_blocks, num_dim_blocks]");
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed_reordered.dim() == 4, "wk_q_packed_reordered must be [num_kv_heads, num_groups, 32, head_dim]");
    TORCH_CHECK(wk_scale_reordered.dim() == 3, "wk_scale_reordered must be [num_kv_heads, num_groups, head_dim]");
    TORCH_CHECK(wk_min_reordered.dim() == 3, "wk_min_reordered must be [num_kv_heads, num_groups, head_dim]");

    TORCH_CHECK(hidden_dim > 0 && hidden_dim % kBlockSize == 0, "hidden_dim must be positive and divisible by 64");
    TORCH_CHECK(chunk_tokens > 0 && chunk_tokens % kBlockSize == 0, "chunk_tokens must be positive and divisible by 64");
    TORCH_CHECK(encoded_len > 0, "encoded_len must be positive");
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0 && num_heads % num_key_value_heads == 0, "invalid head counts");
    TORCH_CHECK(head_dim > 0, "head_dim must be positive");
    TORCH_CHECK(q.size(0) == num_heads && q.size(1) == head_dim, "q shape mismatch");

    const int64_t num_dim_blocks = hidden_dim / kBlockSize;
    const int64_t num_token_blocks = chunk_tokens / kBlockSize;
    TORCH_CHECK(int4_block_ordinals.size(1) == num_token_blocks, "int4_block_ordinals token block mismatch");
    TORCH_CHECK(int4_block_ordinals.size(2) == num_dim_blocks, "int4_block_ordinals dim block mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(0) == num_key_value_heads, "W_K reordered kv head mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(1) == num_dim_blocks, "W_K reordered group mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(2) == kBlockSize / 2, "W_K reordered group bytes must be 32");
    TORCH_CHECK(wk_q_packed_reordered.size(3) == head_dim, "W_K reordered head_dim mismatch");
    TORCH_CHECK(
        wk_scale_reordered.size(0) == num_key_value_heads
            && wk_scale_reordered.size(1) == num_dim_blocks
            && wk_scale_reordered.size(2) == head_dim,
        "W_K reordered scale shape mismatch"
    );
    TORCH_CHECK(
        wk_min_reordered.size(0) == num_key_value_heads
            && wk_min_reordered.size(1) == num_dim_blocks
            && wk_min_reordered.size(2) == head_dim,
        "W_K reordered min shape mismatch"
    );

    auto sampled_heads_i64 = sampled_heads.to(torch::kInt64).contiguous();
    auto sampled_tokens_i64 = sampled_tokens.to(torch::kInt64).contiguous();
    TORCH_CHECK(sampled_heads_i64.dim() == 1, "sampled_heads must be 1D");
    TORCH_CHECK(sampled_tokens_i64.dim() == 1, "sampled_tokens must be 1D");
    const int64_t num_sample_heads = sampled_heads_i64.numel();
    const int64_t num_sample_tokens = sampled_tokens_i64.numel();
    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {num_sample_heads, num_sample_tokens},
        torch::TensorOptions().device(q.device()).dtype(torch::kFloat32)
    );
    if (num_sample_heads == 0 || num_sample_tokens == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_sample_heads),
        static_cast<unsigned int>((num_sample_tokens + kTiledV1TokenTile - 1) / kTiledV1TokenTile)
    );
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&] {
        hot_int4_score_intdot_tiled_v1_kernel<OffsetT><<<grid, kTiledV1Threads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            q_f32.data_ptr<float>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            sampled_heads_i64.data_ptr<int64_t>(),
            sampled_tokens_i64.data_ptr<int64_t>(),
            out.data_ptr<float>(),
            static_cast<int>(num_sample_heads),
            static_cast<int>(num_sample_tokens),
            static_cast<int>(num_heads),
            static_cast<int>(num_key_value_heads),
            static_cast<int>(head_dim),
            static_cast<int>(hidden_dim),
            static_cast<int>(encoded_len),
            static_cast<int>(num_token_blocks),
            static_cast<int>(num_dim_blocks),
            num_key_value_groups
        );
        return 0;
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


namespace {

constexpr int kCompactV1Threads = 128;
constexpr int kCompactV1TokenTile = 4;

template <typename OffsetT>
__global__ void hot_int4_score_intdot_compact_v1_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ hot_dim_group_list,
    const int32_t* __restrict__ hot_ordinal_list,
    const int32_t* __restrict__ hidden_qsum,
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int32_t* __restrict__ wk_qsum_reordered,
    const int64_t* __restrict__ sampled_heads,
    const int64_t* __restrict__ sampled_tokens,
    float* __restrict__ out,
    int num_sample_heads,
    int num_sample_tokens,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int encoded_len,
    int num_token_blocks,
    int num_dim_blocks,
    int hot_count,
    int num_key_value_groups
) {
    const int head_slot = static_cast<int>(blockIdx.x);
    const int token_tile_start = static_cast<int>(blockIdx.y) * kCompactV1TokenTile;
    if (head_slot >= num_sample_heads) {
        return;
    }

    const int head_idx = static_cast<int>(sampled_heads[head_slot]);
    if (head_idx < 0 || head_idx >= num_heads) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < kCompactV1TokenTile; ++t) {
                const int token_slot = token_tile_start + t;
                if (token_slot < num_sample_tokens) {
                    out[head_slot * num_sample_tokens + token_slot] = 0.0f;
                }
            }
        }
        return;
    }

    const int kv_head_idx = head_idx / num_key_value_groups;
    if (kv_head_idx < 0 || kv_head_idx >= num_key_value_heads) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < kCompactV1TokenTile; ++t) {
                const int token_slot = token_tile_start + t;
                if (token_slot < num_sample_tokens) {
                    out[head_slot * num_sample_tokens + token_slot] = 0.0f;
                }
            }
        }
        return;
    }

    int chunk_idx[kCompactV1TokenTile];
    int token_block[kCompactV1TokenTile];
    int token_in_block[kCompactV1TokenTile];
    const uint8_t* hot_scale[kCompactV1TokenTile];
    const uint8_t* hot_min[kCompactV1TokenTile];
    const uint8_t* hot_payload[kCompactV1TokenTile];
    bool token_valid[kCompactV1TokenTile];

    #pragma unroll
    for (int t = 0; t < kCompactV1TokenTile; ++t) {
        chunk_idx[t] = -1;
        token_block[t] = -1;
        token_in_block[t] = -1;
        hot_scale[t] = nullptr;
        hot_min[t] = nullptr;
        hot_payload[t] = nullptr;
        token_valid[t] = false;

        const int token_slot = token_tile_start + t;
        if (token_slot >= num_sample_tokens) {
            continue;
        }
        const int token_idx = static_cast<int>(sampled_tokens[token_slot]);
        if (token_idx < 0 || token_idx >= encoded_len) {
            continue;
        }
        const int chunk = token_chunk_indices[token_idx];
        if (chunk < 0) {
            continue;
        }
        const int local_token = token_local_indices[token_idx];
        const int tb = local_token / kBlockSize;
        const int ti = local_token - tb * kBlockSize;
        if (tb < 0 || tb >= num_token_blocks || ti < 0 || ti >= kBlockSize) {
            continue;
        }

        const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk]);
        chunk_idx[t] = chunk;
        token_block[t] = tb;
        token_in_block[t] = ti;
        hot_scale[t] = payload + int4_scale_offsets[chunk];
        hot_min[t] = payload + int4_min_offsets[chunk];
        hot_payload[t] = payload + int4_payload_offsets[chunk];
        token_valid[t] = true;
    }

    const float* q_head = q + static_cast<int64_t>(head_idx) * head_dim;
    float thread_acc[kCompactV1TokenTile];
    #pragma unroll
    for (int t = 0; t < kCompactV1TokenTile; ++t) {
        thread_acc[t] = 0.0f;
    }

    const int work_items = hot_count * head_dim;
    for (int work = threadIdx.x; work < work_items; work += blockDim.x) {
        const int hot_slot = work / head_dim;
        const int lane = work - hot_slot * head_dim;
        const float q_lane = q_head[lane];

        #pragma unroll
        for (int t = 0; t < kCompactV1TokenTile; ++t) {
            if (!token_valid[t]) {
                continue;
            }

            const int compact_idx = (chunk_idx[t] * num_token_blocks + token_block[t]) * hot_count + hot_slot;
            const int dim_group = hot_dim_group_list[compact_idx];
            const int hot_ordinal = hot_ordinal_list[compact_idx];
            if (dim_group < 0 || dim_group >= num_dim_blocks || hot_ordinal < 0) {
                continue;
            }

            const uint8_t* hidden_group = hot_payload[t]
                + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2)
                + token_in_block[t] * (kBlockSize / 2);
            const int64_t wk_base = (
                (static_cast<int64_t>(kv_head_idx) * num_dim_blocks + dim_group) * (kBlockSize / 2) * head_dim
            ) + lane;
            const uint8_t* weight_group = wk_q_packed_reordered + wk_base;
            const int64_t scale_idx = (static_cast<int64_t>(kv_head_idx) * num_dim_blocks + dim_group) * head_dim + lane;

            int int_dot = 0;
            #pragma unroll
            for (int k = 0; k < kBlockSize; ++k) {
                const uint8_t qh = read_uint4_packed(hidden_group, k);
                const uint8_t w_byte = weight_group[(k >> 1) * head_dim];
                const uint8_t qw = (k & 1) == 0
                    ? static_cast<uint8_t>(w_byte >> 4)
                    : static_cast<uint8_t>(w_byte & 0x0F);
                int_dot += static_cast<int>(qh) * static_cast<int>(qw);
            }

            const int qh_sum = hidden_qsum[compact_idx * kBlockSize + token_in_block[t]];
            const int qw_sum = wk_qsum_reordered[scale_idx];
            const float hs = load_fp16_from_bytes(hot_scale[t], hot_ordinal * kBlockSize + token_in_block[t]);
            const float hm = load_fp16_from_bytes(hot_min[t], hot_ordinal * kBlockSize + token_in_block[t]);
            const float ws = __half2float(wk_scale_reordered[scale_idx]);
            const float wm = __half2float(wk_min_reordered[scale_idx]);
            const float sh = 1.0f / hs;
            const float sw = 1.0f / ws;
            const float corrected_dot =
                sh * sw * static_cast<float>(int_dot)
                + sh * wm * static_cast<float>(qh_sum)
                + hm * sw * static_cast<float>(qw_sum)
                + hm * wm * static_cast<float>(kBlockSize);
            thread_acc[t] += q_lane * corrected_dot;
        }
    }

    __shared__ float scratch[kCompactV1TokenTile][kCompactV1Threads];
    #pragma unroll
    for (int t = 0; t < kCompactV1TokenTile; ++t) {
        scratch[t][threadIdx.x] = thread_acc[t];
    }
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            #pragma unroll
            for (int t = 0; t < kCompactV1TokenTile; ++t) {
                scratch[t][threadIdx.x] += scratch[t][threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < kCompactV1TokenTile; ++t) {
            const int token_slot = token_tile_start + t;
            if (token_slot < num_sample_tokens) {
                out[head_slot * num_sample_tokens + token_slot] = scratch[t][0];
            }
        }
    }
}

}  // namespace

torch::Tensor block_rescue_w4a2_hot_int4_score_intdot_compact_v1_debug(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor hot_dim_group_list,
    torch::Tensor hot_ordinal_list,
    torch::Tensor hidden_qsum,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    torch::Tensor sampled_heads,
    torch::Tensor sampled_tokens,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
) {
    BRW4A2_CHECK_CUDA(payload_arena);
    BRW4A2_CHECK_CUDA(payload_offsets);
    BRW4A2_CHECK_CUDA(token_chunk_indices);
    BRW4A2_CHECK_CUDA(token_local_indices);
    BRW4A2_CHECK_CUDA(int4_scale_offsets);
    BRW4A2_CHECK_CUDA(int4_min_offsets);
    BRW4A2_CHECK_CUDA(int4_payload_offsets);
    BRW4A2_CHECK_CUDA(hot_dim_group_list);
    BRW4A2_CHECK_CUDA(hot_ordinal_list);
    BRW4A2_CHECK_CUDA(hidden_qsum);
    BRW4A2_CHECK_CUDA(q);
    BRW4A2_CHECK_CUDA(wk_q_packed_reordered);
    BRW4A2_CHECK_CUDA(wk_scale_reordered);
    BRW4A2_CHECK_CUDA(wk_min_reordered);
    BRW4A2_CHECK_CUDA(wk_qsum_reordered);
    BRW4A2_CHECK_CUDA(sampled_heads);
    BRW4A2_CHECK_CUDA(sampled_tokens);

    BRW4A2_CHECK_CONTIGUOUS(payload_arena);
    BRW4A2_CHECK_CONTIGUOUS(payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(token_chunk_indices);
    BRW4A2_CHECK_CONTIGUOUS(token_local_indices);
    BRW4A2_CHECK_CONTIGUOUS(int4_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(hot_dim_group_list);
    BRW4A2_CHECK_CONTIGUOUS(hot_ordinal_list);
    BRW4A2_CHECK_CONTIGUOUS(hidden_qsum);
    BRW4A2_CHECK_CONTIGUOUS(wk_q_packed_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_scale_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_min_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_qsum_reordered);

    BRW4A2_CHECK_DTYPE(payload_arena, torch::kUInt8);
    TORCH_CHECK(payload_offsets.dtype() == torch::kInt32 || payload_offsets.dtype() == torch::kInt64, "payload_offsets must be int32 or int64");
    BRW4A2_CHECK_DTYPE(token_chunk_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_local_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hot_dim_group_list, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hot_ordinal_list, torch::kInt32);
    BRW4A2_CHECK_DTYPE(hidden_qsum, torch::kInt32);
    BRW4A2_CHECK_DTYPE(wk_q_packed_reordered, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(wk_scale_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_min_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_qsum_reordered, torch::kInt32);

    TORCH_CHECK(payload_arena.dim() == 1, "payload_arena must be 1D");
    TORCH_CHECK(token_chunk_indices.dim() == 1, "token_chunk_indices must be 1D");
    TORCH_CHECK(token_local_indices.dim() == 1, "token_local_indices must be 1D");
    TORCH_CHECK(hot_dim_group_list.dim() == 3, "hot_dim_group_list must be [num_chunks, num_token_blocks, hot_count]");
    TORCH_CHECK(hot_ordinal_list.sizes() == hot_dim_group_list.sizes(), "hot_ordinal_list shape mismatch");
    TORCH_CHECK(hidden_qsum.dim() == 4, "hidden_qsum must be [num_chunks, num_token_blocks, hot_count, 64]");
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed_reordered.dim() == 4, "wk_q_packed_reordered must be [num_kv_heads, num_groups, 32, head_dim]");
    TORCH_CHECK(wk_scale_reordered.dim() == 3, "wk_scale_reordered must be [num_kv_heads, num_groups, head_dim]");
    TORCH_CHECK(wk_min_reordered.dim() == 3, "wk_min_reordered must be [num_kv_heads, num_groups, head_dim]");
    TORCH_CHECK(wk_qsum_reordered.dim() == 3, "wk_qsum_reordered must be [num_kv_heads, num_groups, head_dim]");

    TORCH_CHECK(hidden_dim > 0 && hidden_dim % kBlockSize == 0, "hidden_dim must be positive and divisible by 64");
    TORCH_CHECK(chunk_tokens > 0 && chunk_tokens % kBlockSize == 0, "chunk_tokens must be positive and divisible by 64");
    TORCH_CHECK(encoded_len > 0, "encoded_len must be positive");
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0 && num_heads % num_key_value_heads == 0, "invalid head counts");
    TORCH_CHECK(head_dim > 0, "head_dim must be positive");
    TORCH_CHECK(q.size(0) == num_heads && q.size(1) == head_dim, "q shape mismatch");

    const int64_t num_dim_blocks = hidden_dim / kBlockSize;
    const int64_t num_token_blocks = chunk_tokens / kBlockSize;
    const int64_t hot_count = hot_dim_group_list.size(2);
    TORCH_CHECK(hot_count > 0, "hot_count must be positive");
    TORCH_CHECK(hot_dim_group_list.size(1) == num_token_blocks, "hot_dim_group_list token block mismatch");
    TORCH_CHECK(
        hidden_qsum.size(0) == hot_dim_group_list.size(0)
            && hidden_qsum.size(1) == num_token_blocks
            && hidden_qsum.size(2) == hot_count
            && hidden_qsum.size(3) == kBlockSize,
        "hidden_qsum shape mismatch"
    );
    TORCH_CHECK(wk_q_packed_reordered.size(0) == num_key_value_heads, "W_K reordered kv head mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(1) == num_dim_blocks, "W_K reordered group mismatch");
    TORCH_CHECK(wk_q_packed_reordered.size(2) == kBlockSize / 2, "W_K reordered group bytes must be 32");
    TORCH_CHECK(wk_q_packed_reordered.size(3) == head_dim, "W_K reordered head_dim mismatch");
    TORCH_CHECK(
        wk_scale_reordered.size(0) == num_key_value_heads
            && wk_scale_reordered.size(1) == num_dim_blocks
            && wk_scale_reordered.size(2) == head_dim,
        "W_K reordered scale shape mismatch"
    );
    TORCH_CHECK(
        wk_min_reordered.size(0) == num_key_value_heads
            && wk_min_reordered.size(1) == num_dim_blocks
            && wk_min_reordered.size(2) == head_dim,
        "W_K reordered min shape mismatch"
    );
    TORCH_CHECK(
        wk_qsum_reordered.size(0) == num_key_value_heads
            && wk_qsum_reordered.size(1) == num_dim_blocks
            && wk_qsum_reordered.size(2) == head_dim,
        "W_K reordered qsum shape mismatch"
    );

    auto sampled_heads_i64 = sampled_heads.to(torch::kInt64).contiguous();
    auto sampled_tokens_i64 = sampled_tokens.to(torch::kInt64).contiguous();
    TORCH_CHECK(sampled_heads_i64.dim() == 1, "sampled_heads must be 1D");
    TORCH_CHECK(sampled_tokens_i64.dim() == 1, "sampled_tokens must be 1D");
    const int64_t num_sample_heads = sampled_heads_i64.numel();
    const int64_t num_sample_tokens = sampled_tokens_i64.numel();
    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {num_sample_heads, num_sample_tokens},
        torch::TensorOptions().device(q.device()).dtype(torch::kFloat32)
    );
    if (num_sample_heads == 0 || num_sample_tokens == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_sample_heads),
        static_cast<unsigned int>((num_sample_tokens + kCompactV1TokenTile - 1) / kCompactV1TokenTile)
    );
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&] {
        hot_int4_score_intdot_compact_v1_kernel<OffsetT><<<grid, kCompactV1Threads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            hot_dim_group_list.data_ptr<int32_t>(),
            hot_ordinal_list.data_ptr<int32_t>(),
            hidden_qsum.data_ptr<int32_t>(),
            q_f32.data_ptr<float>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int32_t>(),
            sampled_heads_i64.data_ptr<int64_t>(),
            sampled_tokens_i64.data_ptr<int64_t>(),
            out.data_ptr<float>(),
            static_cast<int>(num_sample_heads),
            static_cast<int>(num_sample_tokens),
            static_cast<int>(num_heads),
            static_cast<int>(num_key_value_heads),
            static_cast<int>(head_dim),
            static_cast<int>(encoded_len),
            static_cast<int>(num_token_blocks),
            static_cast<int>(num_dim_blocks),
            static_cast<int>(hot_count),
            num_key_value_groups
        );
        return 0;
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


}  // namespace block_rescue_w4a2
