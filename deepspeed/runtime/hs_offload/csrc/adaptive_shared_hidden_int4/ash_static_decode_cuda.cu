#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

#include "ash_layout.cuh"

namespace {

constexpr int kThreads = 256;

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has wrong dtype")

inline int64_t ceil_div_i64(const int64_t a, const int64_t b) {
    return (a + b - 1) / b;
}

void check_tensor_common(const torch::Tensor& t, const char* name) {
    CHECK_CUDA(t);
    CHECK_CONTIGUOUS(t);
}

ASHPolicy make_policy(
    int64_t prefix_layers,
    int64_t base_group_size,
    int64_t split_group_size,
    int64_t base_num_groups,
    int64_t num_normal_groups,
    int64_t num_split_base_groups,
    int64_t num_split_physical_groups,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size
) {
    TORCH_CHECK(prefix_layers >= 0, "prefix_layers must be non-negative");
    TORCH_CHECK(base_group_size > 0, "base_group_size must be positive");
    TORCH_CHECK(split_group_size > 0, "split_group_size must be positive");
    TORCH_CHECK(split_group_size <= base_group_size, "split_group_size must be <= base_group_size");
    TORCH_CHECK(base_num_groups >= 0, "base_num_groups must be non-negative");
    TORCH_CHECK(num_normal_groups >= 0, "num_normal_groups must be non-negative");
    TORCH_CHECK(num_split_base_groups >= 0, "num_split_base_groups must be non-negative");
    TORCH_CHECK(num_split_physical_groups >= 0, "num_split_physical_groups must be non-negative");
    TORCH_CHECK(block_tokens > 0, "block_tokens must be positive");
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % 2) == 0, "hidden_dim must be positive and even");
    TORCH_CHECK(quant_group_size > 0 && (hidden_dim % quant_group_size) == 0, "hidden_dim must be divisible by quant_group_size");
    return ASHPolicy{
        static_cast<int>(prefix_layers),
        static_cast<int>(base_group_size),
        static_cast<int>(split_group_size),
        static_cast<int>(base_num_groups),
        static_cast<int>(num_normal_groups),
        static_cast<int>(num_split_base_groups),
        static_cast<int>(num_split_physical_groups),
        static_cast<int>(block_tokens),
        static_cast<int>(hidden_dim),
        static_cast<int>(quant_group_size),
    };
}

void validate_inputs(
    const torch::Tensor& prefix_q,
    const torch::Tensor& prefix_scale,
    const torch::Tensor& prefix_min,
    const torch::Tensor& normal_q,
    const torch::Tensor& normal_scale,
    const torch::Tensor& normal_min,
    const torch::Tensor& normal_mag,
    const torch::Tensor& split_q,
    const torch::Tensor& split_scale,
    const torch::Tensor& split_min,
    const torch::Tensor& split_mag,
    const torch::Tensor& split_flags,
    const torch::Tensor& normal_index,
    const torch::Tensor& split_index,
    const ASHPolicy& policy,
    const int64_t num_layers,
    const int64_t seq_len
) {
    const torch::Tensor tensors[] = {
        prefix_q, prefix_scale, prefix_min, normal_q, normal_scale, normal_min, normal_mag,
        split_q, split_scale, split_min, split_mag, split_flags, normal_index, split_index,
    };
    const char* names[] = {
        "prefix_q", "prefix_scale", "prefix_min", "normal_q", "normal_scale", "normal_min", "normal_mag",
        "split_q", "split_scale", "split_min", "split_mag", "split_flags", "normal_index", "split_index",
    };
    for (int i = 0; i < 14; ++i) {
        check_tensor_common(tensors[i], names[i]);
    }
    CHECK_DTYPE(prefix_q, torch::kUInt8);
    CHECK_DTYPE(normal_q, torch::kUInt8);
    CHECK_DTYPE(split_q, torch::kUInt8);
    CHECK_DTYPE(prefix_scale, torch::kFloat16);
    CHECK_DTYPE(prefix_min, torch::kFloat16);
    CHECK_DTYPE(normal_scale, torch::kFloat16);
    CHECK_DTYPE(normal_min, torch::kFloat16);
    CHECK_DTYPE(normal_mag, torch::kFloat16);
    CHECK_DTYPE(split_scale, torch::kFloat16);
    CHECK_DTYPE(split_min, torch::kFloat16);
    CHECK_DTYPE(split_mag, torch::kFloat16);
    CHECK_DTYPE(split_flags, torch::kUInt8);
    CHECK_DTYPE(normal_index, torch::kInt32);
    CHECK_DTYPE(split_index, torch::kInt32);

    TORCH_CHECK(prefix_q.dim() == 5, "prefix_q must be [B, prefix_layers, NB, block_tokens, hidden_dim/2]");
    TORCH_CHECK(prefix_scale.dim() == 5 && prefix_min.dim() == 5, "prefix_scale/prefix_min must be rank-5");
    TORCH_CHECK(normal_q.dim() == 5 && normal_scale.dim() == 5 && normal_min.dim() == 5, "normal q/scale/min must be rank-5");
    TORCH_CHECK(normal_mag.dim() == 5, "normal_mag must be rank-5");
    TORCH_CHECK(split_q.dim() == 5 && split_scale.dim() == 5 && split_min.dim() == 5, "split q/scale/min must be rank-5");
    TORCH_CHECK(split_mag.dim() == 5, "split_mag must be rank-5");
    TORCH_CHECK(split_flags.dim() == 1 && normal_index.dim() == 1 && split_index.dim() == 1, "metadata tensors must be rank-1");

    const int64_t B = prefix_q.size(0);
    const int64_t NB = prefix_q.size(2);
    const int64_t hidden_pairs = policy.hidden_dim / 2;
    const int64_t quant_groups = policy.hidden_dim / policy.quant_group_size;
    TORCH_CHECK(num_layers >= 0, "num_layers must be non-negative");
    TORCH_CHECK(seq_len >= 0, "seq_len must be non-negative");
    TORCH_CHECK(seq_len <= NB * static_cast<int64_t>(policy.block_tokens), "seq_len exceeds encoded block capacity");

    TORCH_CHECK(prefix_q.sizes() == torch::IntArrayRef({B, policy.prefix_layers, NB, policy.block_tokens, hidden_pairs}), "prefix_q shape mismatch");
    TORCH_CHECK(prefix_scale.sizes() == torch::IntArrayRef({B, policy.prefix_layers, NB, policy.block_tokens, quant_groups}), "prefix_scale shape mismatch");
    TORCH_CHECK(prefix_min.sizes() == prefix_scale.sizes(), "prefix_min shape mismatch");
    TORCH_CHECK(normal_q.sizes() == torch::IntArrayRef({B, policy.num_normal_groups, NB, policy.block_tokens, hidden_pairs}), "normal_q shape mismatch");
    TORCH_CHECK(normal_scale.sizes() == torch::IntArrayRef({B, policy.num_normal_groups, NB, policy.block_tokens, quant_groups}), "normal_scale shape mismatch");
    TORCH_CHECK(normal_min.sizes() == normal_scale.sizes(), "normal_min shape mismatch");
    TORCH_CHECK(normal_mag.sizes() == torch::IntArrayRef({B, policy.num_normal_groups, NB, policy.base_group_size, policy.block_tokens}), "normal_mag shape mismatch");
    TORCH_CHECK(split_q.sizes() == torch::IntArrayRef({B, policy.num_split_physical_groups, NB, policy.block_tokens, hidden_pairs}), "split_q shape mismatch");
    TORCH_CHECK(split_scale.sizes() == torch::IntArrayRef({B, policy.num_split_physical_groups, NB, policy.block_tokens, quant_groups}), "split_scale shape mismatch");
    TORCH_CHECK(split_min.sizes() == split_scale.sizes(), "split_min shape mismatch");
    TORCH_CHECK(split_mag.sizes() == torch::IntArrayRef({B, policy.num_split_physical_groups, NB, policy.split_group_size, policy.block_tokens}), "split_mag shape mismatch");
    TORCH_CHECK(split_flags.numel() == policy.base_num_groups, "split_flags length mismatch");
    TORCH_CHECK(normal_index.numel() == policy.base_num_groups, "normal_index length mismatch");
    TORCH_CHECK(split_index.numel() == policy.base_num_groups, "split_index length mismatch");
}

ASHLayoutPtrs make_ptrs(
    const torch::Tensor& prefix_q,
    const torch::Tensor& prefix_scale,
    const torch::Tensor& prefix_min,
    const torch::Tensor& normal_q,
    const torch::Tensor& normal_scale,
    const torch::Tensor& normal_min,
    const torch::Tensor& normal_mag,
    const torch::Tensor& split_q,
    const torch::Tensor& split_scale,
    const torch::Tensor& split_min,
    const torch::Tensor& split_mag,
    const torch::Tensor& split_flags,
    const torch::Tensor& normal_index,
    const torch::Tensor& split_index
) {
    return ASHLayoutPtrs{
        prefix_q.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(prefix_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(prefix_min.data_ptr<at::Half>()),
        normal_q.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(normal_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(normal_min.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(normal_mag.data_ptr<at::Half>()),
        split_q.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(split_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(split_min.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(split_mag.data_ptr<at::Half>()),
        split_flags.data_ptr<uint8_t>(),
        normal_index.data_ptr<int32_t>(),
        split_index.data_ptr<int32_t>(),
    };
}

template <typename OutT>
__device__ __forceinline__ void store_output(OutT* out, const int64_t idx, const float value);

template <>
__device__ __forceinline__ void store_output<float>(float* out, const int64_t idx, const float value) {
    out[idx] = value;
}

template <>
__device__ __forceinline__ void store_output<__half>(__half* out, const int64_t idx, const float value) {
    out[idx] = __float2half_rn(value);
}

template <typename OutT, bool SelectedLayer>
__global__ void ash_decode_kernel(
    ASHLayoutPtrs ptrs,
    ASHPolicy policy,
    OutT* __restrict__ out,
    int64_t batch_size,
    int64_t num_layers,
    int64_t seq_len,
    int64_t num_blocks,
    int64_t selected_layer
) {
    const int64_t hidden_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t token_idx = static_cast<int64_t>(blockIdx.y);
    const int64_t z = static_cast<int64_t>(blockIdx.z);
    const int hidden_idx = static_cast<int>(hidden_tile * blockDim.x + threadIdx.x);
    if (hidden_idx >= policy.hidden_dim || token_idx >= seq_len) {
        return;
    }

    int64_t b = 0;
    int64_t layer_idx = 0;
    if constexpr (SelectedLayer) {
        b = z;
        layer_idx = selected_layer;
    } else {
        b = z / num_layers;
        layer_idx = z - b * num_layers;
    }
    if (b >= batch_size || layer_idx < 0 || layer_idx >= num_layers) {
        return;
    }

    const int block_idx = static_cast<int>(token_idx / policy.block_tokens);
    const int local_token = static_cast<int>(token_idx - static_cast<int64_t>(block_idx) * policy.block_tokens);
    const ASHResolvedSource src = ash_resolve_source(
        policy,
        ptrs.split_flags,
        ptrs.normal_index,
        ptrs.split_index,
        static_cast<int>(layer_idx));
    const float value = ash_load_hidden_resolved(
        ptrs,
        policy,
        src,
        static_cast<int>(b),
        block_idx,
        local_token,
        hidden_idx,
        static_cast<int>(num_blocks));

    int64_t out_idx = 0;
    if constexpr (SelectedLayer) {
        out_idx = (b * seq_len + token_idx) * policy.hidden_dim + hidden_idx;
    } else {
        out_idx = ((b * num_layers + layer_idx) * seq_len + token_idx) * policy.hidden_dim + hidden_idx;
    }
    store_output<OutT>(out, out_idx, value);
}

template <typename OutT, bool SelectedLayer>
void launch_decode(
    const ASHLayoutPtrs& ptrs,
    const ASHPolicy& policy,
    torch::Tensor& out,
    int64_t batch_size,
    int64_t num_layers,
    int64_t seq_len,
    int64_t num_blocks,
    int64_t selected_layer
) {
    if (seq_len == 0 || batch_size == 0 || policy.hidden_dim == 0) {
        return;
    }
    const dim3 block(kThreads);
    const dim3 grid(
        static_cast<unsigned int>(ceil_div_i64(policy.hidden_dim, kThreads)),
        static_cast<unsigned int>(seq_len),
        static_cast<unsigned int>(SelectedLayer ? batch_size : batch_size * num_layers));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    OutT* out_ptr = nullptr;
    if constexpr (std::is_same<OutT, float>::value) {
        out_ptr = out.data_ptr<float>();
    } else {
        out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    }
    ash_decode_kernel<OutT, SelectedLayer><<<grid, block, 0, stream>>>(
        ptrs,
        policy,
        out_ptr,
        batch_size,
        num_layers,
        seq_len,
        num_blocks,
        selected_layer);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor decode_common(
    const torch::Tensor& prefix_q,
    const torch::Tensor& prefix_scale,
    const torch::Tensor& prefix_min,
    const torch::Tensor& normal_q,
    const torch::Tensor& normal_scale,
    const torch::Tensor& normal_min,
    const torch::Tensor& normal_mag,
    const torch::Tensor& split_q,
    const torch::Tensor& split_scale,
    const torch::Tensor& split_min,
    const torch::Tensor& split_mag,
    const torch::Tensor& split_flags,
    const torch::Tensor& normal_index,
    const torch::Tensor& split_index,
    int64_t num_layers,
    int64_t seq_len,
    const ASHPolicy& policy,
    bool selected,
    int64_t selected_layer,
    bool output_fp32
) {
    validate_inputs(
        prefix_q,
        prefix_scale,
        prefix_min,
        normal_q,
        normal_scale,
        normal_min,
        normal_mag,
        split_q,
        split_scale,
        split_min,
        split_mag,
        split_flags,
        normal_index,
        split_index,
        policy,
        num_layers,
        seq_len);
    TORCH_CHECK(num_layers > 0, "num_layers must be positive");
    if (selected) {
        TORCH_CHECK(selected_layer >= 0 && selected_layer < num_layers, "selected layer out of range");
    }
    const int64_t batch_size = prefix_q.size(0);
    const int64_t num_blocks = prefix_q.size(2);
    auto options = prefix_scale.options().dtype(output_fp32 ? torch::kFloat32 : torch::kFloat16);
    torch::Tensor out = selected
        ? torch::empty({batch_size, seq_len, static_cast<int64_t>(policy.hidden_dim)}, options)
        : torch::empty({batch_size, num_layers, seq_len, static_cast<int64_t>(policy.hidden_dim)}, options);
    const ASHLayoutPtrs ptrs = make_ptrs(
        prefix_q,
        prefix_scale,
        prefix_min,
        normal_q,
        normal_scale,
        normal_min,
        normal_mag,
        split_q,
        split_scale,
        split_min,
        split_mag,
        split_flags,
        normal_index,
        split_index);
    if (output_fp32) {
        if (selected) {
            launch_decode<float, true>(ptrs, policy, out, batch_size, num_layers, seq_len, num_blocks, selected_layer);
        } else {
            launch_decode<float, false>(ptrs, policy, out, batch_size, num_layers, seq_len, num_blocks, selected_layer);
        }
    } else {
        if (selected) {
            launch_decode<__half, true>(ptrs, policy, out, batch_size, num_layers, seq_len, num_blocks, selected_layer);
        } else {
            launch_decode<__half, false>(ptrs, policy, out, batch_size, num_layers, seq_len, num_blocks, selected_layer);
        }
    }
    return out;
}

}  // namespace

torch::Tensor ash_static_decode_all_layers_cuda(
    torch::Tensor prefix_q,
    torch::Tensor prefix_scale,
    torch::Tensor prefix_min,
    torch::Tensor normal_q,
    torch::Tensor normal_scale,
    torch::Tensor normal_min,
    torch::Tensor normal_mag,
    torch::Tensor split_q,
    torch::Tensor split_scale,
    torch::Tensor split_min,
    torch::Tensor split_mag,
    torch::Tensor split_flags,
    torch::Tensor normal_index,
    torch::Tensor split_index,
    int64_t num_layers,
    int64_t seq_len,
    int64_t prefix_layers,
    int64_t base_group_size,
    int64_t split_group_size,
    int64_t base_num_groups,
    int64_t num_normal_groups,
    int64_t num_split_base_groups,
    int64_t num_split_physical_groups,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    bool output_fp32
) {
    ASHPolicy policy = make_policy(
        prefix_layers,
        base_group_size,
        split_group_size,
        base_num_groups,
        num_normal_groups,
        num_split_base_groups,
        num_split_physical_groups,
        block_tokens,
        hidden_dim,
        quant_group_size);
    return decode_common(
        prefix_q,
        prefix_scale,
        prefix_min,
        normal_q,
        normal_scale,
        normal_min,
        normal_mag,
        split_q,
        split_scale,
        split_min,
        split_mag,
        split_flags,
        normal_index,
        split_index,
        num_layers,
        seq_len,
        policy,
        false,
        0,
        output_fp32);
}

torch::Tensor ash_static_decode_layer_cuda(
    torch::Tensor prefix_q,
    torch::Tensor prefix_scale,
    torch::Tensor prefix_min,
    torch::Tensor normal_q,
    torch::Tensor normal_scale,
    torch::Tensor normal_min,
    torch::Tensor normal_mag,
    torch::Tensor split_q,
    torch::Tensor split_scale,
    torch::Tensor split_min,
    torch::Tensor split_mag,
    torch::Tensor split_flags,
    torch::Tensor normal_index,
    torch::Tensor split_index,
    int64_t num_layers,
    int64_t seq_len,
    int64_t prefix_layers,
    int64_t base_group_size,
    int64_t split_group_size,
    int64_t base_num_groups,
    int64_t num_normal_groups,
    int64_t num_split_base_groups,
    int64_t num_split_physical_groups,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t layer_idx,
    bool output_fp32
) {
    ASHPolicy policy = make_policy(
        prefix_layers,
        base_group_size,
        split_group_size,
        base_num_groups,
        num_normal_groups,
        num_split_base_groups,
        num_split_physical_groups,
        block_tokens,
        hidden_dim,
        quant_group_size);
    return decode_common(
        prefix_q,
        prefix_scale,
        prefix_min,
        normal_q,
        normal_scale,
        normal_min,
        normal_mag,
        split_q,
        split_scale,
        split_min,
        split_mag,
        split_flags,
        normal_index,
        split_index,
        num_layers,
        seq_len,
        policy,
        true,
        layer_idx,
        output_fp32);
}
