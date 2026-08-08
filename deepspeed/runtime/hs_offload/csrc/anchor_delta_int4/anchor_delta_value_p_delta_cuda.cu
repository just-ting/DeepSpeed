#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ int unpack_signed_int4(const uint8_t byte, const bool high_nibble) {
    const int nibble = high_nibble ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
    return (nibble >= 8) ? (nibble - 16) : nibble;
}

__device__ __forceinline__ float load_prob_value(const float* ptr, int64_t idx) {
    return ptr[idx];
}

__device__ __forceinline__ float load_prob_value(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

template <typename ProbT>
__global__ void anchor_delta_value_p_delta_generic_kernel(
    const ProbT* __restrict__ attn_probs,
    const uint8_t* __restrict__ delta_packed,
    const __half* __restrict__ delta_scales,
    float* __restrict__ u_delta,
    int64_t batch_size,
    int64_t num_heads,
    int64_t q_len,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_dim_blocks,
    int64_t token_block_size,
    int64_t dim_block_size,
    bool has_batch_dim
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x);
    const int64_t dim_idx = linear % hidden_dim;
    int64_t rem = linear / hidden_dim;
    const int64_t q_idx = rem % q_len;
    rem /= q_len;
    const int64_t head_idx = rem % num_heads;
    const int64_t batch_idx = rem / num_heads;
    const int64_t lane = threadIdx.x;

    float acc = 0.0f;
    for (int64_t token_idx = lane; token_idx < token_count; token_idx += blockDim.x) {
        const int64_t prob_idx = has_batch_dim
            ? (((batch_idx * num_heads + head_idx) * q_len + q_idx) * token_count + token_idx)
            : ((head_idx * q_len + q_idx) * token_count + token_idx);
        const int64_t value_idx = token_idx * hidden_dim + dim_idx;
        const uint8_t packed_byte = delta_packed[value_idx >> 1];
        const int q4 = unpack_signed_int4(packed_byte, (value_idx & 1) == 0);
        const int64_t scale_idx = (token_idx / token_block_size) * num_dim_blocks + (dim_idx / dim_block_size);
        const float delta_fp32 = static_cast<float>(q4) * __half2float(delta_scales[scale_idx]);
        // Match the Python fallback codec path, which materializes decoded deltas as FP16.
        const float delta = __half2float(__float2half_rn(delta_fp32));
        acc += load_prob_value(attn_probs, prob_idx) * delta;
    }

    __shared__ float smem[kThreads];
    smem[lane] = acc;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            smem[lane] += smem[lane + stride];
        }
        __syncthreads();
    }

    if (lane == 0) {
        u_delta[linear] = smem[0];
    }
}


inline int ceil_div_int64_to_int(int64_t num, int64_t den) {
    return static_cast<int>((num + den - 1) / den);
}

inline int anchor_delta_value_head_group_from_env() {
    const char* raw = std::getenv("HS_ANCHOR_DELTA_VALUE_HEAD_GROUP");
    if (raw == nullptr || raw[0] == '\0') {
        return 4;
    }
    const int parsed = std::atoi(raw);
    return (parsed == 1 || parsed == 2 || parsed == 4 || parsed == 8) ? parsed : 4;
}

template <int HeadGroup, typename ProbT>
__global__ void anchor_delta_value_p_delta_block64_kernel(
    const ProbT* __restrict__ attn_probs,
    const uint8_t* __restrict__ delta_packed,
    const __half* __restrict__ delta_scales,
    float* __restrict__ u_delta,
    int64_t batch_size,
    int64_t num_heads,
    int64_t q_len,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_token_blocks,
    int64_t num_dim_blocks,
    bool has_batch_dim
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int bq_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_head = tid >> 6;
    const int sub = tid & 63;
    const int dim_byte = sub >> 1;
    const int token_lane = sub & 1;
    const int64_t head = static_cast<int64_t>(head_group_idx * HeadGroup + local_head);
    const int64_t batch_idx = static_cast<int64_t>(bq_idx) / q_len;
    const int64_t q_idx = static_cast<int64_t>(bq_idx) - batch_idx * q_len;
    const int64_t dim0 = static_cast<int64_t>(dim_block) * 64 + static_cast<int64_t>(dim_byte) * 2;
    const int64_t dim1 = dim0 + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (head < num_heads && batch_idx < batch_size && q_idx < q_len && dim_block < num_dim_blocks && dim0 < hidden_dim) {
        for (int64_t token_block = 0; token_block < num_token_blocks; ++token_block) {
            const int64_t token_base = token_block * 64;
            if (token_base >= token_count) {
                break;
            }
            const float scale = __half2float(delta_scales[token_block * num_dim_blocks + dim_block]);
            for (int64_t token_in_block = token_lane; token_in_block < 64; token_in_block += 2) {
                const int64_t token_idx = token_base + token_in_block;
                if (token_idx >= token_count) {
                    continue;
                }
                const int64_t prob_idx = has_batch_dim
                    ? (((batch_idx * num_heads + head) * q_len + q_idx) * token_count + token_idx)
                    : ((head * q_len + q_idx) * token_count + token_idx);
                const float alpha = load_prob_value(attn_probs, prob_idx);
                const int64_t value_idx = token_idx * hidden_dim + dim0;
                const uint8_t packed_byte = delta_packed[value_idx >> 1];
                const int q0 = unpack_signed_int4(packed_byte, true);
                const int q1 = unpack_signed_int4(packed_byte, false);
                const float delta0 = __half2float(__float2half_rn(static_cast<float>(q0) * scale));
                const float delta1 = __half2float(__float2half_rn(static_cast<float>(q1) * scale));
                acc0 += alpha * delta0;
                acc1 += alpha * delta1;
            }
        }
    }

    const unsigned mask = 0xffffffffu;
    acc0 += __shfl_xor_sync(mask, acc0, 1, 2);
    acc1 += __shfl_xor_sync(mask, acc1, 1, 2);

    if (token_lane == 0 && head < num_heads && batch_idx < batch_size && q_idx < q_len && dim0 < hidden_dim) {
        const int64_t out_base = has_batch_dim
            ? (((batch_idx * num_heads + head) * q_len + q_idx) * hidden_dim)
            : ((head * q_len + q_idx) * hidden_dim);
        u_delta[out_base + dim0] = acc0;
        if (dim1 < hidden_dim) {
            u_delta[out_base + dim1] = acc1;
        }
    }
}

template <int HeadGroup, typename ProbT>
void launch_anchor_delta_value_p_delta_block64(
    const ProbT* prob_ptr,
    const uint8_t* packed_ptr,
    const __half* scales_ptr,
    float* u_delta_ptr,
    int64_t batch_size,
    int64_t num_heads,
    int64_t q_len,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_token_blocks,
    int64_t num_dim_blocks,
    bool has_batch_dim,
    cudaStream_t stream
) {
    constexpr int kBlock64Threads = HeadGroup * 64;
    const dim3 grid(
        static_cast<unsigned int>(ceil_div_int64_to_int(num_heads, HeadGroup)),
        static_cast<unsigned int>(num_dim_blocks),
        static_cast<unsigned int>(batch_size * q_len)
    );
    const dim3 block(kBlock64Threads);
    anchor_delta_value_p_delta_block64_kernel<HeadGroup><<<grid, block, 0, stream>>>(
        prob_ptr,
        packed_ptr,
        scales_ptr,
        u_delta_ptr,
        batch_size,
        num_heads,
        q_len,
        token_count,
        hidden_dim,
        num_token_blocks,
        num_dim_blocks,
        has_batch_dim
    );
}

template <typename ProbT>
void dispatch_anchor_delta_value_p_delta_block64(
    const ProbT* prob_ptr,
    const uint8_t* packed_ptr,
    const __half* scales_ptr,
    float* u_delta_ptr,
    int head_group,
    int64_t batch_size,
    int64_t num_heads,
    int64_t q_len,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_token_blocks,
    int64_t num_dim_blocks,
    bool has_batch_dim,
    cudaStream_t stream
) {
    switch (head_group) {
        case 1:
            launch_anchor_delta_value_p_delta_block64<1>(
                prob_ptr, packed_ptr, scales_ptr, u_delta_ptr, batch_size, num_heads, q_len, token_count,
                hidden_dim, num_token_blocks, num_dim_blocks, has_batch_dim, stream
            );
            break;
        case 2:
            launch_anchor_delta_value_p_delta_block64<2>(
                prob_ptr, packed_ptr, scales_ptr, u_delta_ptr, batch_size, num_heads, q_len, token_count,
                hidden_dim, num_token_blocks, num_dim_blocks, has_batch_dim, stream
            );
            break;
        case 8:
            launch_anchor_delta_value_p_delta_block64<8>(
                prob_ptr, packed_ptr, scales_ptr, u_delta_ptr, batch_size, num_heads, q_len, token_count,
                hidden_dim, num_token_blocks, num_dim_blocks, has_batch_dim, stream
            );
            break;
        case 4:
        default:
            launch_anchor_delta_value_p_delta_block64<4>(
                prob_ptr, packed_ptr, scales_ptr, u_delta_ptr, batch_size, num_heads, q_len, token_count,
                hidden_dim, num_token_blocks, num_dim_blocks, has_batch_dim, stream
            );
            break;
    }
}

void validate_value_inputs(
    const torch::Tensor& attn_probs,
    const torch::Tensor& delta_packed,
    const torch::Tensor& delta_scales,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t token_block_size,
    int64_t dim_block_size
) {
    TORCH_CHECK(attn_probs.is_cuda(), "attn_probs must be CUDA");
    TORCH_CHECK(delta_packed.is_cuda(), "delta_packed must be CUDA");
    TORCH_CHECK(delta_scales.is_cuda(), "delta_scales must be CUDA");
    TORCH_CHECK(attn_probs.is_contiguous(), "attn_probs must be contiguous");
    TORCH_CHECK(delta_packed.is_contiguous(), "delta_packed must be contiguous");
    TORCH_CHECK(delta_scales.is_contiguous(), "delta_scales must be contiguous");
    TORCH_CHECK(
        attn_probs.scalar_type() == torch::kFloat16 || attn_probs.scalar_type() == torch::kFloat32,
        "attn_probs must be fp16 or fp32"
    );
    TORCH_CHECK(delta_packed.scalar_type() == torch::kUInt8, "delta_packed must be uint8");
    TORCH_CHECK(delta_scales.scalar_type() == torch::kFloat16, "delta_scales must be fp16");
    TORCH_CHECK(attn_probs.dim() == 3 || attn_probs.dim() == 4, "attn_probs must be [heads, q_len, tokens] or [batch, heads, q_len, tokens]");
    TORCH_CHECK(token_count >= 0, "token_count must be non-negative");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be positive");
    TORCH_CHECK(token_block_size > 0, "token_block_size must be positive");
    TORCH_CHECK(dim_block_size > 0, "dim_block_size must be positive");
    TORCH_CHECK(attn_probs.size(attn_probs.dim() - 1) == token_count, "attn_probs token_count mismatch");
    TORCH_CHECK(delta_packed.numel() >= ((token_count * hidden_dim + 1) / 2), "delta_packed too small");
    TORCH_CHECK(delta_scales.dim() == 2, "delta_scales must be [token_blocks, dim_blocks]");
    TORCH_CHECK(delta_scales.size(0) >= ((token_count + token_block_size - 1) / token_block_size), "delta_scales token blocks too small");
    TORCH_CHECK(delta_scales.size(1) >= ((hidden_dim + dim_block_size - 1) / dim_block_size), "delta_scales dim blocks too small");
    TORCH_CHECK(attn_probs.get_device() == delta_packed.get_device(), "attn_probs/delta_packed device mismatch");
    TORCH_CHECK(attn_probs.get_device() == delta_scales.get_device(), "attn_probs/delta_scales device mismatch");
}

}  // namespace

torch::Tensor anchor_delta_value_p_delta_cuda(
    torch::Tensor attn_probs,
    torch::Tensor delta_packed,
    torch::Tensor delta_scales,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t token_block_size,
    int64_t dim_block_size
) {
    validate_value_inputs(
        attn_probs,
        delta_packed,
        delta_scales,
        token_count,
        hidden_dim,
        token_block_size,
        dim_block_size
    );

    const bool has_batch_dim = attn_probs.dim() == 4;
    const int64_t batch_size = has_batch_dim ? attn_probs.size(0) : 1;
    const int64_t num_heads = has_batch_dim ? attn_probs.size(1) : attn_probs.size(0);
    const int64_t q_len = has_batch_dim ? attn_probs.size(2) : attn_probs.size(1);

    std::vector<int64_t> out_shape;
    if (has_batch_dim) {
        out_shape = {batch_size, num_heads, q_len, hidden_dim};
    } else {
        out_shape = {num_heads, q_len, hidden_dim};
    }
    auto u_delta = torch::empty(out_shape, attn_probs.options().dtype(torch::kFloat32));
    if (token_count == 0 || num_heads == 0 || q_len == 0) {
        return u_delta.zero_();
    }

    const int64_t total_outputs = batch_size * num_heads * q_len * hidden_dim;
    TORCH_CHECK(total_outputs <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()), "anchor_delta_value_p_delta grid is too large for v0 kernel");
    const int64_t num_dim_blocks = delta_scales.size(1);
    const int64_t num_token_blocks = delta_scales.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint8_t* packed_ptr = delta_packed.data_ptr<uint8_t>();
    const __half* scales_ptr = reinterpret_cast<const __half*>(delta_scales.data_ptr<at::Half>());
    float* u_delta_ptr = u_delta.data_ptr<float>();
    const bool use_block64 = token_block_size == 64
        && dim_block_size == 64
        && (hidden_dim % 2 == 0)
        && num_dim_blocks == ((hidden_dim + 63) / 64)
        && num_token_blocks >= ((token_count + 63) / 64)
        && batch_size * q_len <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max())
        && num_dim_blocks <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max());

    if (attn_probs.scalar_type() == torch::kFloat16) {
        const __half* prob_ptr = reinterpret_cast<const __half*>(attn_probs.data_ptr<at::Half>());
        if (use_block64) {
            dispatch_anchor_delta_value_p_delta_block64(
                prob_ptr,
                packed_ptr,
                scales_ptr,
                u_delta_ptr,
                anchor_delta_value_head_group_from_env(),
                batch_size,
                num_heads,
                q_len,
                token_count,
                hidden_dim,
                num_token_blocks,
                num_dim_blocks,
                has_batch_dim,
                stream
            );
        } else {
            const dim3 grid(static_cast<unsigned int>(total_outputs));
            const dim3 block(kThreads);
            anchor_delta_value_p_delta_generic_kernel<<<grid, block, 0, stream>>>(
                prob_ptr,
                packed_ptr,
                scales_ptr,
                u_delta_ptr,
                batch_size,
                num_heads,
                q_len,
                token_count,
                hidden_dim,
                num_dim_blocks,
                token_block_size,
                dim_block_size,
                has_batch_dim
            );
        }
    } else {
        const float* prob_ptr = attn_probs.data_ptr<float>();
        if (use_block64) {
            dispatch_anchor_delta_value_p_delta_block64(
                prob_ptr,
                packed_ptr,
                scales_ptr,
                u_delta_ptr,
                anchor_delta_value_head_group_from_env(),
                batch_size,
                num_heads,
                q_len,
                token_count,
                hidden_dim,
                num_token_blocks,
                num_dim_blocks,
                has_batch_dim,
                stream
            );
        } else {
            const dim3 grid(static_cast<unsigned int>(total_outputs));
            const dim3 block(kThreads);
            anchor_delta_value_p_delta_generic_kernel<<<grid, block, 0, stream>>>(
                prob_ptr,
                packed_ptr,
                scales_ptr,
                u_delta_ptr,
                batch_size,
                num_heads,
                q_len,
                token_count,
                hidden_dim,
                num_dim_blocks,
                token_block_size,
                dim_block_size,
                has_batch_dim
            );
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return u_delta;
}
