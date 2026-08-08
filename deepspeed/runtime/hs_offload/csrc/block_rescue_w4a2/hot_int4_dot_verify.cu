#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kGroupBytes = 32;
constexpr int kGroupValues = 64;

__device__ __forceinline__ float load_meta_value(const void* ptr, int dtype_code, int64_t idx) {
    if (dtype_code == 0) {
        return static_cast<const float*>(ptr)[idx];
    }
    return __half2float(static_cast<const __half*>(ptr)[idx]);
}

__global__ void hot_int4_dot_verify_kernel(
    const uint8_t* __restrict__ hidden_packed,
    const uint8_t* __restrict__ weight_packed,
    const void* __restrict__ hidden_stored_scale,
    const void* __restrict__ hidden_min,
    const void* __restrict__ weight_stored_scale,
    const void* __restrict__ weight_min,
    float* __restrict__ out,
    int64_t n,
    int hidden_scale_dtype,
    int hidden_min_dtype,
    int weight_scale_dtype,
    int weight_min_dtype) {
    const int64_t group_idx = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (group_idx >= n || tid >= kGroupBytes) {
        return;
    }

    const int64_t byte_offset = group_idx * kGroupBytes + tid;
    const uint8_t h_byte = hidden_packed[byte_offset];
    const uint8_t w_byte = weight_packed[byte_offset];

    const int qh_even = static_cast<int>((h_byte >> 4) & 0x0F);
    const int qh_odd = static_cast<int>(h_byte & 0x0F);
    const int qw_even = static_cast<int>((w_byte >> 4) & 0x0F);
    const int qw_odd = static_cast<int>(w_byte & 0x0F);

    __shared__ int dot_parts[kGroupBytes];
    __shared__ int qh_parts[kGroupBytes];
    __shared__ int qw_parts[kGroupBytes];

    dot_parts[tid] = qh_even * qw_even + qh_odd * qw_odd;
    qh_parts[tid] = qh_even + qh_odd;
    qw_parts[tid] = qw_even + qw_odd;
    __syncthreads();

    if (tid == 0) {
        int int_dot = 0;
        int qh_sum = 0;
        int qw_sum = 0;
        #pragma unroll
        for (int i = 0; i < kGroupBytes; ++i) {
            int_dot += dot_parts[i];
            qh_sum += qh_parts[i];
            qw_sum += qw_parts[i];
        }

        const float hs = load_meta_value(hidden_stored_scale, hidden_scale_dtype, group_idx);
        const float hm = load_meta_value(hidden_min, hidden_min_dtype, group_idx);
        const float ws = load_meta_value(weight_stored_scale, weight_scale_dtype, group_idx);
        const float wm = load_meta_value(weight_min, weight_min_dtype, group_idx);
        const float sh = 1.0f / hs;
        const float sw = 1.0f / ws;

        out[group_idx] =
            sh * sw * static_cast<float>(int_dot)
            + sh * wm * static_cast<float>(qh_sum)
            + hm * sw * static_cast<float>(qw_sum)
            + hm * wm * static_cast<float>(kGroupValues);
    }
}

int dtype_code(torch::ScalarType scalar_type) {
    if (scalar_type == torch::kFloat32) {
        return 0;
    }
    TORCH_CHECK(scalar_type == torch::kFloat16, "metadata tensors must be fp16 or fp32");
    return 1;
}

}  // namespace

torch::Tensor hot_int4_dot_verify_cuda(
    torch::Tensor hidden_packed,
    torch::Tensor weight_packed,
    torch::Tensor hidden_stored_scale,
    torch::Tensor hidden_min,
    torch::Tensor weight_stored_scale,
    torch::Tensor weight_min) {
    const c10::cuda::CUDAGuard device_guard(hidden_packed.device());
    const int64_t n = hidden_packed.size(0);
    auto out = torch::empty({n}, hidden_packed.options().dtype(torch::kFloat32));

    if (n == 0) {
        return out;
    }

    const dim3 block(kGroupBytes);
    const dim3 grid(static_cast<unsigned int>(n));
    auto stream = at::cuda::getCurrentCUDAStream();
    hot_int4_dot_verify_kernel<<<grid, block, 0, stream>>>(
        hidden_packed.data_ptr<uint8_t>(),
        weight_packed.data_ptr<uint8_t>(),
        hidden_stored_scale.data_ptr(),
        hidden_min.data_ptr(),
        weight_stored_scale.data_ptr(),
        weight_min.data_ptr(),
        out.data_ptr<float>(),
        n,
        dtype_code(hidden_stored_scale.scalar_type()),
        dtype_code(hidden_min.scalar_type()),
        dtype_code(weight_stored_scale.scalar_type()),
        dtype_code(weight_min.scalar_type())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
