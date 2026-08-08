#include "block_rescue_w4a2_common.cuh"

#include <c10/cuda/CUDAMacros.h>

namespace block_rescue_w4a2 {

namespace {

constexpr int kThreads = 256;
constexpr int kWeightedValueThreads = 256;

__global__ void project_query_wk_hidden_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    float* __restrict__ out,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int hidden_dim,
    int wk_group_size,
    int num_groups,
    int num_key_value_groups
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * hidden_dim;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / hidden_dim);
    const int hidden_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * hidden_dim);
    const int kv_head_idx = head_idx / num_key_value_groups;
    const int row_base = kv_head_idx * head_dim;

    float acc = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        const int weight_row = row_base + d;
        const float w = dequant_ds_int4_weight(
            wk_q_packed,
            wk_scale,
            wk_min,
            weight_row,
            hidden_idx,
            hidden_dim,
            wk_group_size,
            num_groups
        );
        acc += q[head_idx * head_dim + d] * w;
    }
    out[linear] = acc;
}

__global__ void project_query_wk_hidden_batch_kernel(
    const float* __restrict__ q_batch,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    float* __restrict__ out,
    int batch_size,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int hidden_dim,
    int wk_group_size,
    int num_groups,
    int num_key_value_groups
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(batch_size) * num_heads * hidden_dim;
    if (linear >= total) {
        return;
    }

    const int64_t heads_hidden = static_cast<int64_t>(num_heads) * hidden_dim;
    const int batch_idx = static_cast<int>(linear / heads_hidden);
    const int64_t rem = linear - static_cast<int64_t>(batch_idx) * heads_hidden;
    const int head_idx = static_cast<int>(rem / hidden_dim);
    const int hidden_idx = static_cast<int>(rem - static_cast<int64_t>(head_idx) * hidden_dim);
    const int kv_head_idx = head_idx / num_key_value_groups;
    const int row_base = kv_head_idx * head_dim;
    const float* q_row = q_batch + (static_cast<int64_t>(batch_idx) * num_heads + head_idx) * head_dim;

    float acc = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        const int weight_row = row_base + d;
        const float w = dequant_ds_int4_weight(
            wk_q_packed,
            wk_scale,
            wk_min,
            weight_row,
            hidden_idx,
            hidden_dim,
            wk_group_size,
            num_groups
        );
        acc += q_row[d] * w;
    }
    out[linear] = acc;
}

__global__ void project_hidden_to_output_ds_int4_kernel(
    const float* __restrict__ hidden,
    const uint8_t* __restrict__ q_packed,
    const __half* __restrict__ q_scale,
    const __half* __restrict__ q_min,
    float* __restrict__ out,
    int rows,
    int hidden_dim,
    int out_dim,
    int group_size,
    int num_groups
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * out_dim;
    if (linear >= total) {
        return;
    }

    const int row_idx = static_cast<int>(linear / out_dim);
    const int out_idx = static_cast<int>(linear - static_cast<int64_t>(row_idx) * out_dim);

    float acc = 0.0f;
    for (int hidden_idx = 0; hidden_idx < hidden_dim; ++hidden_idx) {
        const float w = dequant_ds_int4_weight(
            q_packed,
            q_scale,
            q_min,
            out_idx,
            hidden_idx,
            hidden_dim,
            group_size,
            num_groups
        );
        acc += hidden[row_idx * hidden_dim + hidden_idx] * w;
    }
    out[linear] = acc;
}

__global__ void project_hidden_to_kv_output_ds_int4_kernel(
    const float* __restrict__ hidden,
    const uint8_t* __restrict__ q_packed,
    const __half* __restrict__ q_scale,
    const __half* __restrict__ q_min,
    float* __restrict__ out,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int hidden_dim,
    int group_size,
    int num_groups,
    int num_key_value_groups
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * head_dim;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / head_dim);
    const int head_offset = static_cast<int>(linear - static_cast<int64_t>(head_idx) * head_dim);
    const int kv_head_idx = head_idx / num_key_value_groups;
    const int out_idx = kv_head_idx * head_dim + head_offset;

    float acc = 0.0f;
    const float* hidden_row = hidden + static_cast<int64_t>(head_idx) * hidden_dim;
    for (int hidden_idx = 0; hidden_idx < hidden_dim; ++hidden_idx) {
        const float w = dequant_ds_int4_weight(
            q_packed,
            q_scale,
            q_min,
            out_idx,
            hidden_idx,
            hidden_dim,
            group_size,
            num_groups
        );
        acc += hidden_row[hidden_idx] * w;
    }
    out[linear] = acc;
}


void validate_hidden_to_kv_output_ds_int4_args(
    const torch::Tensor& hidden,
    const torch::Tensor& q_packed,
    const torch::Tensor& q_scale,
    const torch::Tensor& q_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t group_size
) {
    validate_ds_int4_projection_args(q_packed, q_scale, q_min, hidden_dim, num_key_value_heads * head_dim, group_size);
    BRW4A2_CHECK_CUDA(hidden);
    BRW4A2_CHECK_CONTIGUOUS(hidden);
    TORCH_CHECK(hidden.dim() == 2, "hidden must be [num_heads, hidden_dim]");
    TORCH_CHECK(hidden.size(0) == num_heads, "hidden num_heads mismatch");
    TORCH_CHECK(hidden.size(1) == hidden_dim, "hidden hidden_dim mismatch");
    TORCH_CHECK(hidden.dtype() == torch::kFloat16 || hidden.dtype() == torch::kFloat32, "hidden must be fp16 or fp32");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");
}

__global__ void project_hidden_to_kv_output_ds_int4_parallel_kernel(
    const float* __restrict__ hidden,
    const uint8_t* __restrict__ q_packed,
    const __half* __restrict__ q_scale,
    const __half* __restrict__ q_min,
    float* __restrict__ out,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int hidden_dim,
    int group_size,
    int num_groups,
    int num_key_value_groups
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int head_offset = static_cast<int>(blockIdx.y);
    if (head_idx >= num_heads || head_offset >= head_dim) {
        return;
    }

    const int kv_head_idx = head_idx / num_key_value_groups;
    const int out_idx = kv_head_idx * head_dim + head_offset;
    const float* hidden_row = hidden + static_cast<int64_t>(head_idx) * hidden_dim;

    float thread_sum = 0.0f;
    for (int hidden_idx = threadIdx.x; hidden_idx < hidden_dim; hidden_idx += blockDim.x) {
        const float w = dequant_ds_int4_weight(
            q_packed,
            q_scale,
            q_min,
            out_idx,
            hidden_idx,
            hidden_dim,
            group_size,
            num_groups
        );
        thread_sum += hidden_row[hidden_idx] * w;
    }

    __shared__ float shared[kWeightedValueThreads];
    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = kWeightedValueThreads >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[static_cast<int64_t>(head_idx) * head_dim + head_offset] = shared[0];
    }
}

}  // namespace

torch::Tensor block_rescue_w4a2_project_query_wk_hidden_cuda(
    torch::Tensor q,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    validate_ds_int4_projection_args(
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        num_key_value_heads * head_dim,
        wk_group_size
    );
    BRW4A2_CHECK_CUDA(q);
    BRW4A2_CHECK_CONTIGUOUS(q);
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(q.size(0) == num_heads, "q num_heads mismatch");
    TORCH_CHECK(q.size(1) == head_dim, "q head_dim mismatch");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {num_heads, hidden_dim},
        torch::TensorOptions().device(q.device()).dtype(torch::kFloat32)
    );

    const int num_groups = static_cast<int>(hidden_dim / wk_group_size);
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);
    const int64_t total = num_heads * hidden_dim;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto* q_ptr = q_f32.data_ptr<float>();
    auto* q_packed_ptr = wk_q_packed.data_ptr<uint8_t>();
    auto* scale_ptr = reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>());
    auto* min_ptr = reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>());
    auto* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());

    // TODO: replace this correctness-first reference kernel with a tensor-core path.
    project_query_wk_hidden_kernel<<<grid, kThreads, 0, stream>>>(
        q_ptr,
        q_packed_ptr,
        scale_ptr,
        min_ptr,
        out_ptr,
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(hidden_dim),
        static_cast<int>(wk_group_size),
        num_groups,
        num_key_value_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor block_rescue_w4a2_project_query_wk_hidden_batch_cuda(
    torch::Tensor q_batch,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    validate_ds_int4_projection_args(
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        num_key_value_heads * head_dim,
        wk_group_size
    );
    BRW4A2_CHECK_CUDA(q_batch);
    BRW4A2_CHECK_CONTIGUOUS(q_batch);
    TORCH_CHECK(q_batch.dtype() == torch::kFloat16 || q_batch.dtype() == torch::kFloat32, "q_batch must be fp16 or fp32");
    TORCH_CHECK(q_batch.dim() == 3, "q_batch must be [batch_size, num_heads, head_dim]");
    TORCH_CHECK(q_batch.size(1) == num_heads, "q_batch num_heads mismatch");
    TORCH_CHECK(q_batch.size(2) == head_dim, "q_batch head_dim mismatch");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t batch_size = q_batch.size(0);
    auto q_f32 = q_batch.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {batch_size, num_heads, hidden_dim},
        torch::TensorOptions().device(q_batch.device()).dtype(torch::kFloat32)
    );

    const int num_groups = static_cast<int>(hidden_dim / wk_group_size);
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);
    const int64_t total = batch_size * num_heads * hidden_dim;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));

    const c10::cuda::CUDAGuard device_guard(q_batch.device());
    auto* q_ptr = q_f32.data_ptr<float>();
    auto* q_packed_ptr = wk_q_packed.data_ptr<uint8_t>();
    auto* scale_ptr = reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>());
    auto* min_ptr = reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>());
    auto* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_batch.get_device());

    project_query_wk_hidden_batch_kernel<<<grid, kThreads, 0, stream>>>(
        q_ptr,
        q_packed_ptr,
        scale_ptr,
        min_ptr,
        out_ptr,
        static_cast<int>(batch_size),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(hidden_dim),
        static_cast<int>(wk_group_size),
        num_groups,
        num_key_value_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor block_rescue_w4a2_project_hidden_to_output_ds_int4_cuda(
    torch::Tensor hidden,
    torch::Tensor q_packed,
    torch::Tensor q_scale,
    torch::Tensor q_min,
    int64_t hidden_dim,
    int64_t out_dim,
    int64_t group_size
) {
    validate_ds_int4_projection_args(q_packed, q_scale, q_min, hidden_dim, out_dim, group_size);
    BRW4A2_CHECK_CUDA(hidden);
    BRW4A2_CHECK_CONTIGUOUS(hidden);
    TORCH_CHECK(hidden.dim() == 2, "hidden must be [rows, hidden_dim]");
    TORCH_CHECK(hidden.size(1) == hidden_dim, "hidden hidden_dim mismatch");
    TORCH_CHECK(hidden.dtype() == torch::kFloat16 || hidden.dtype() == torch::kFloat32, "hidden must be fp16 or fp32");

    auto hidden_f32 = hidden.to(torch::kFloat32).contiguous();
    const int64_t rows = hidden_f32.size(0);
    auto out = torch::zeros(
        {rows, out_dim},
        torch::TensorOptions().device(hidden.device()).dtype(torch::kFloat32)
    );

    const int num_groups = static_cast<int>(hidden_dim / group_size);
    const int64_t total = rows * out_dim;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));

    const c10::cuda::CUDAGuard device_guard(hidden.device());
    auto* hidden_ptr = hidden_f32.data_ptr<float>();
    auto* q_packed_ptr = q_packed.data_ptr<uint8_t>();
    auto* scale_ptr = reinterpret_cast<const __half*>(q_scale.data_ptr<at::Half>());
    auto* min_ptr = reinterpret_cast<const __half*>(q_min.data_ptr<at::Half>());
    auto* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hidden.get_device());

    // TODO: replace this correctness-first reference kernel with a tensor-core path.
    project_hidden_to_output_ds_int4_kernel<<<grid, kThreads, 0, stream>>>(
        hidden_ptr,
        q_packed_ptr,
        scale_ptr,
        min_ptr,
        out_ptr,
        static_cast<int>(rows),
        static_cast<int>(hidden_dim),
        static_cast<int>(out_dim),
        static_cast<int>(group_size),
        num_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_cuda(
    torch::Tensor hidden,
    torch::Tensor q_packed,
    torch::Tensor q_scale,
    torch::Tensor q_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t group_size
) {
    validate_hidden_to_kv_output_ds_int4_args(
        hidden,
        q_packed,
        q_scale,
        q_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        group_size
    );

    auto hidden_f32 = hidden.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {num_heads, head_dim},
        torch::TensorOptions().device(hidden.device()).dtype(torch::kFloat32)
    );

    const int num_groups = static_cast<int>(hidden_dim / group_size);
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);
    const int64_t total = num_heads * head_dim;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));

    const c10::cuda::CUDAGuard device_guard(hidden.device());
    auto* hidden_ptr = hidden_f32.data_ptr<float>();
    auto* q_packed_ptr = q_packed.data_ptr<uint8_t>();
    auto* scale_ptr = reinterpret_cast<const __half*>(q_scale.data_ptr<at::Half>());
    auto* min_ptr = reinterpret_cast<const __half*>(q_min.data_ptr<at::Half>());
    auto* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hidden.get_device());

    project_hidden_to_kv_output_ds_int4_kernel<<<grid, kThreads, 0, stream>>>(
        hidden_ptr,
        q_packed_ptr,
        scale_ptr,
        min_ptr,
        out_ptr,
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(hidden_dim),
        static_cast<int>(group_size),
        num_groups,
        num_key_value_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_parallel_cuda(
    torch::Tensor hidden,
    torch::Tensor q_packed,
    torch::Tensor q_scale,
    torch::Tensor q_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t group_size
) {
    validate_hidden_to_kv_output_ds_int4_args(
        hidden,
        q_packed,
        q_scale,
        q_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        group_size
    );

    auto hidden_f32 = hidden.to(torch::kFloat32).contiguous();
    auto out = torch::zeros(
        {num_heads, head_dim},
        torch::TensorOptions().device(hidden.device()).dtype(torch::kFloat32)
    );

    const int num_groups = static_cast<int>(hidden_dim / group_size);
    const int num_key_value_groups = static_cast<int>(num_heads / num_key_value_heads);
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(head_dim)
    );

    const c10::cuda::CUDAGuard device_guard(hidden.device());
    auto* hidden_ptr = hidden_f32.data_ptr<float>();
    auto* q_packed_ptr = q_packed.data_ptr<uint8_t>();
    auto* scale_ptr = reinterpret_cast<const __half*>(q_scale.data_ptr<at::Half>());
    auto* min_ptr = reinterpret_cast<const __half*>(q_min.data_ptr<at::Half>());
    auto* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hidden.get_device());

    project_hidden_to_kv_output_ds_int4_parallel_kernel<<<grid, kWeightedValueThreads, 0, stream>>>(
        hidden_ptr,
        q_packed_ptr,
        scale_ptr,
        min_ptr,
        out_ptr,
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(hidden_dim),
        static_cast<int>(group_size),
        num_groups,
        num_key_value_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace block_rescue_w4a2
