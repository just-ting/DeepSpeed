#include "block_rescue_w4a2_common.cuh"

#include <c10/cuda/CUDAMacros.h>

namespace block_rescue_w4a2 {

namespace {

constexpr int kThreads = 256;

template <typename OffsetT>
__global__ void materialize_hidden_kernel(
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
    __half* __restrict__ out,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(encoded_len) * hidden_dim;
    if (linear >= total) {
        return;
    }

    const int token_idx = static_cast<int>(linear / hidden_dim);
    const int dim = static_cast<int>(linear - static_cast<int64_t>(token_idx) * hidden_dim);

    const float hidden_val = load_block_rescue_hidden_value(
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
        token_idx,
        dim,
        num_token_blocks,
        num_dim_blocks,
        rescue_k
    );
    out[linear] = __float2half_rn(hidden_val);
}

}  // namespace

torch::Tensor block_rescue_w4a2_materialize_hidden_cuda(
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
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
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

    auto out = torch::zeros(
        {encoded_len, hidden_dim},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat16)
    );

    const int64_t total = encoded_len * hidden_dim;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        materialize_hidden_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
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
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace block_rescue_w4a2
