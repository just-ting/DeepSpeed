#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <limits>

namespace {

constexpr int kThreads = 256;
constexpr int kBlock64ScoreTokenTile = 2;

__device__ __forceinline__ int unpack_signed_int4(const uint8_t byte, const bool high_nibble) {
    const int nibble = high_nibble ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
    return (nibble >= 8) ? (nibble - 16) : nibble;
}

__device__ __forceinline__ float load_coeff_value(const float* ptr, int64_t idx) {
    return ptr[idx];
}

__device__ __forceinline__ float load_coeff_value(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

template <typename CoeffT>
__global__ void anchor_delta_score_no_rope_generic_kernel(
    const __half* __restrict__ anchor_hidden,
    const uint8_t* __restrict__ delta_packed,
    const __half* __restrict__ delta_scales,
    const CoeffT* __restrict__ coeff_by_head,
    float* __restrict__ scores,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_dim_blocks,
    int64_t token_block_size,
    int64_t dim_block_size
) {
    const int64_t token_idx = blockIdx.x;
    const int64_t head_idx = blockIdx.y;
    const int64_t lane = threadIdx.x;

    float acc = 0.0f;
    for (int64_t dim_idx = lane; dim_idx < hidden_dim; dim_idx += blockDim.x) {
        const int64_t value_idx = token_idx * hidden_dim + dim_idx;
        const uint8_t packed_byte = delta_packed[value_idx >> 1];
        const int q = unpack_signed_int4(packed_byte, (value_idx & 1) == 0);
        const int64_t scale_idx = (token_idx / token_block_size) * num_dim_blocks + (dim_idx / dim_block_size);
        const float delta_fp32 = static_cast<float>(q) * __half2float(delta_scales[scale_idx]);
        const float delta = __half2float(__float2half_rn(delta_fp32));
        const float anchor = __half2float(anchor_hidden[value_idx]);
        const float coeff = load_coeff_value(coeff_by_head, head_idx * hidden_dim + dim_idx);
        acc += (anchor + delta) * coeff;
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
        scores[head_idx * token_count + token_idx] = smem[0];
    }
}

inline int ceil_div_int64_to_int(int64_t num, int64_t den) {
    return static_cast<int>((num + den - 1) / den);
}

inline int anchor_delta_score_head_group_from_env() {
    const char* raw = std::getenv("HS_ANCHOR_DELTA_SCORE_HEAD_GROUP");
    if (raw == nullptr || raw[0] == '\0') {
        return 4;
    }
    const int parsed = std::atoi(raw);
    return (parsed == 1 || parsed == 2 || parsed == 4 || parsed == 8) ? parsed : 4;
}

template <int HeadGroup, typename CoeffT>
__global__ void anchor_delta_score_no_rope_block64_kernel(
    const __half* __restrict__ anchor_hidden,
    const uint8_t* __restrict__ delta_packed,
    const __half* __restrict__ delta_scales,
    const CoeffT* __restrict__ coeff_by_head,
    float* __restrict__ scores,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_dim_blocks
) {
    static_assert(HeadGroup == 1 || HeadGroup == 2 || HeadGroup == 4 || HeadGroup == 8, "unsupported head_group");
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int pair_idx = tid >> 6;
    const int local_head = pair_idx / kBlock64ScoreTokenTile;
    const int local_token = pair_idx - local_head * kBlock64ScoreTokenTile;
    const int dim_lane = tid & 63;
    const int warp_lane = dim_lane & 31;
    const int warp_in_pair = dim_lane >> 5;
    const int64_t head_idx = static_cast<int64_t>(head_group_idx * HeadGroup + local_head);
    const int64_t token_idx = static_cast<int64_t>(token_tile * kBlock64ScoreTokenTile + local_token);

    float acc = 0.0f;
    if (token_idx < token_count && head_idx < num_heads) {
        const int64_t token_block = token_idx >> 6;
        const int64_t row_base = token_idx * hidden_dim;
        const int64_t coeff_base = head_idx * hidden_dim;
        for (int64_t dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
            const int64_t dim_idx = dim_block * 64 + dim_lane;
            if (dim_idx >= hidden_dim) {
                continue;
            }
            const int64_t value_idx = row_base + dim_idx;
            const uint8_t packed_byte = delta_packed[value_idx >> 1];
            const int q = unpack_signed_int4(packed_byte, (value_idx & 1) == 0);
            const float scale = __half2float(delta_scales[token_block * num_dim_blocks + dim_block]);
            const float delta_fp32 = static_cast<float>(q) * scale;
            const float delta = __half2float(__float2half_rn(delta_fp32));
            const float anchor = __half2float(anchor_hidden[value_idx]);
            const float coeff = load_coeff_value(coeff_by_head, coeff_base + dim_idx);
            acc += (anchor + delta) * coeff;
        }
    }

    const unsigned mask = 0xffffffffu;
    acc += __shfl_xor_sync(mask, acc, 16, 32);
    acc += __shfl_xor_sync(mask, acc, 8, 32);
    acc += __shfl_xor_sync(mask, acc, 4, 32);
    acc += __shfl_xor_sync(mask, acc, 2, 32);
    acc += __shfl_xor_sync(mask, acc, 1, 32);

    __shared__ float warp_partials[HeadGroup * kBlock64ScoreTokenTile * 2];
    if (warp_lane == 0) {
        warp_partials[pair_idx * 2 + warp_in_pair] = acc;
    }
    __syncthreads();

    if (dim_lane == 0 && token_idx < token_count && head_idx < num_heads) {
        scores[head_idx * token_count + token_idx] = warp_partials[pair_idx * 2] + warp_partials[pair_idx * 2 + 1];
    }
}

template <int HeadGroup, typename CoeffT>
void launch_anchor_delta_score_no_rope_block64(
    const __half* anchor_ptr,
    const uint8_t* packed_ptr,
    const __half* scales_ptr,
    const CoeffT* coeff_ptr,
    float* scores_ptr,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_dim_blocks,
    cudaStream_t stream
) {
    constexpr int kBlock64Threads = HeadGroup * kBlock64ScoreTokenTile * 64;
    const dim3 grid(
        static_cast<unsigned int>(ceil_div_int64_to_int(num_heads, HeadGroup)),
        static_cast<unsigned int>(ceil_div_int64_to_int(token_count, kBlock64ScoreTokenTile))
    );
    const dim3 block(kBlock64Threads);
    anchor_delta_score_no_rope_block64_kernel<HeadGroup><<<grid, block, 0, stream>>>(
        anchor_ptr,
        packed_ptr,
        scales_ptr,
        coeff_ptr,
        scores_ptr,
        token_count,
        hidden_dim,
        num_heads,
        num_dim_blocks
    );
}

template <typename CoeffT>
void dispatch_anchor_delta_score_no_rope_block64(
    const __half* anchor_ptr,
    const uint8_t* packed_ptr,
    const __half* scales_ptr,
    const CoeffT* coeff_ptr,
    float* scores_ptr,
    int head_group,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_dim_blocks,
    cudaStream_t stream
) {
    switch (head_group) {
        case 1:
            launch_anchor_delta_score_no_rope_block64<1>(
                anchor_ptr, packed_ptr, scales_ptr, coeff_ptr, scores_ptr,
                token_count, hidden_dim, num_heads, num_dim_blocks, stream
            );
            break;
        case 2:
            launch_anchor_delta_score_no_rope_block64<2>(
                anchor_ptr, packed_ptr, scales_ptr, coeff_ptr, scores_ptr,
                token_count, hidden_dim, num_heads, num_dim_blocks, stream
            );
            break;
        case 8:
            launch_anchor_delta_score_no_rope_block64<8>(
                anchor_ptr, packed_ptr, scales_ptr, coeff_ptr, scores_ptr,
                token_count, hidden_dim, num_heads, num_dim_blocks, stream
            );
            break;
        case 4:
        default:
            launch_anchor_delta_score_no_rope_block64<4>(
                anchor_ptr, packed_ptr, scales_ptr, coeff_ptr, scores_ptr,
                token_count, hidden_dim, num_heads, num_dim_blocks, stream
            );
            break;
    }
}

void validate_inputs(
    const torch::Tensor& anchor_hidden,
    const torch::Tensor& delta_packed,
    const torch::Tensor& delta_scales,
    const torch::Tensor& coeff_by_head,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t token_block_size,
    int64_t dim_block_size
) {
    TORCH_CHECK(anchor_hidden.is_cuda(), "anchor_hidden must be CUDA");
    TORCH_CHECK(delta_packed.is_cuda(), "delta_packed must be CUDA");
    TORCH_CHECK(delta_scales.is_cuda(), "delta_scales must be CUDA");
    TORCH_CHECK(coeff_by_head.is_cuda(), "coeff_by_head must be CUDA");
    TORCH_CHECK(anchor_hidden.is_contiguous(), "anchor_hidden must be contiguous");
    TORCH_CHECK(delta_packed.is_contiguous(), "delta_packed must be contiguous");
    TORCH_CHECK(delta_scales.is_contiguous(), "delta_scales must be contiguous");
    TORCH_CHECK(coeff_by_head.is_contiguous(), "coeff_by_head must be contiguous");
    TORCH_CHECK(anchor_hidden.scalar_type() == torch::kFloat16, "anchor_hidden must be fp16");
    TORCH_CHECK(delta_packed.scalar_type() == torch::kUInt8, "delta_packed must be uint8");
    TORCH_CHECK(delta_scales.scalar_type() == torch::kFloat16, "delta_scales must be fp16");
    TORCH_CHECK(
        coeff_by_head.scalar_type() == torch::kFloat16 || coeff_by_head.scalar_type() == torch::kFloat32,
        "coeff_by_head must be fp16 or fp32"
    );
    TORCH_CHECK(anchor_hidden.dim() == 2, "anchor_hidden must be [tokens, hidden_dim]");
    TORCH_CHECK(coeff_by_head.dim() == 2, "coeff_by_head must be [heads, hidden_dim]");
    TORCH_CHECK(token_count >= 0, "token_count must be non-negative");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be positive");
    TORCH_CHECK(token_block_size > 0, "token_block_size must be positive");
    TORCH_CHECK(dim_block_size > 0, "dim_block_size must be positive");
    TORCH_CHECK(anchor_hidden.size(0) == token_count, "anchor_hidden token_count mismatch");
    TORCH_CHECK(anchor_hidden.size(1) == hidden_dim, "anchor_hidden hidden_dim mismatch");
    TORCH_CHECK(coeff_by_head.size(1) == hidden_dim, "coeff_by_head hidden_dim mismatch");
    TORCH_CHECK(delta_packed.numel() >= ((token_count * hidden_dim + 1) / 2), "delta_packed too small");
    TORCH_CHECK(delta_scales.dim() == 2, "delta_scales must be [token_blocks, dim_blocks]");
    TORCH_CHECK(delta_scales.size(0) >= ((token_count + token_block_size - 1) / token_block_size), "delta_scales token blocks too small");
    TORCH_CHECK(delta_scales.size(1) >= ((hidden_dim + dim_block_size - 1) / dim_block_size), "delta_scales dim blocks too small");
    TORCH_CHECK(anchor_hidden.get_device() == delta_packed.get_device(), "anchor_hidden/delta_packed device mismatch");
    TORCH_CHECK(anchor_hidden.get_device() == delta_scales.get_device(), "anchor_hidden/delta_scales device mismatch");
    TORCH_CHECK(anchor_hidden.get_device() == coeff_by_head.get_device(), "anchor_hidden/coeff_by_head device mismatch");
}

}  // namespace

torch::Tensor anchor_delta_score_no_rope_cuda(
    torch::Tensor anchor_hidden,
    torch::Tensor delta_packed,
    torch::Tensor delta_scales,
    torch::Tensor coeff_by_head,
    int64_t token_count,
    int64_t hidden_dim,
    int64_t token_block_size,
    int64_t dim_block_size
) {
    validate_inputs(
        anchor_hidden,
        delta_packed,
        delta_scales,
        coeff_by_head,
        token_count,
        hidden_dim,
        token_block_size,
        dim_block_size
    );

    const int64_t num_heads = coeff_by_head.size(0);
    auto scores = torch::empty({num_heads, token_count}, anchor_hidden.options().dtype(torch::kFloat32));
    if (token_count == 0 || num_heads == 0) {
        return scores;
    }

    const int64_t num_dim_blocks = delta_scales.size(1);
    const int64_t num_token_blocks = delta_scales.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const __half* anchor_ptr = reinterpret_cast<const __half*>(anchor_hidden.data_ptr<at::Half>());
    const uint8_t* packed_ptr = delta_packed.data_ptr<uint8_t>();
    const __half* scales_ptr = reinterpret_cast<const __half*>(delta_scales.data_ptr<at::Half>());
    float* scores_ptr = scores.data_ptr<float>();
    const bool use_block64 = token_block_size == 64
        && dim_block_size == 64
        && num_dim_blocks == ((hidden_dim + 63) / 64)
        && num_token_blocks >= ((token_count + 63) / 64)
        && token_count <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max())
        && num_heads <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max());

    if (coeff_by_head.scalar_type() == torch::kFloat16) {
        const __half* coeff_ptr = reinterpret_cast<const __half*>(coeff_by_head.data_ptr<at::Half>());
        if (use_block64) {
            dispatch_anchor_delta_score_no_rope_block64(
                anchor_ptr,
                packed_ptr,
                scales_ptr,
                coeff_ptr,
                scores_ptr,
                anchor_delta_score_head_group_from_env(),
                token_count,
                hidden_dim,
                num_heads,
                num_dim_blocks,
                stream
            );
        } else {
            const dim3 grid(static_cast<unsigned int>(token_count), static_cast<unsigned int>(num_heads));
            const dim3 block(kThreads);
            anchor_delta_score_no_rope_generic_kernel<<<grid, block, 0, stream>>>(
                anchor_ptr,
                packed_ptr,
                scales_ptr,
                coeff_ptr,
                scores_ptr,
                token_count,
                hidden_dim,
                num_dim_blocks,
                token_block_size,
                dim_block_size
            );
        }
    } else {
        const float* coeff_ptr = coeff_by_head.data_ptr<float>();
        if (use_block64) {
            dispatch_anchor_delta_score_no_rope_block64(
                anchor_ptr,
                packed_ptr,
                scales_ptr,
                coeff_ptr,
                scores_ptr,
                anchor_delta_score_head_group_from_env(),
                token_count,
                hidden_dim,
                num_heads,
                num_dim_blocks,
                stream
            );
        } else {
            const dim3 grid(static_cast<unsigned int>(token_count), static_cast<unsigned int>(num_heads));
            const dim3 block(kThreads);
            anchor_delta_score_no_rope_generic_kernel<<<grid, block, 0, stream>>>(
                anchor_ptr,
                packed_ptr,
                scales_ptr,
                coeff_ptr,
                scores_ptr,
                token_count,
                hidden_dim,
                num_dim_blocks,
                token_block_size,
                dim_block_size
            );
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}
