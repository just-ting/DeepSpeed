#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <cfloat>

#include "ash_layout.cuh"

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has unexpected dtype")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

namespace {

constexpr int kMaxHeadDim = 256;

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
    int64_t quant_group_size) {
    ASHPolicy p;
    p.prefix_layers = static_cast<int>(prefix_layers);
    p.base_group_size = static_cast<int>(base_group_size);
    p.split_group_size = static_cast<int>(split_group_size);
    p.base_num_groups = static_cast<int>(base_num_groups);
    p.num_normal_groups = static_cast<int>(num_normal_groups);
    p.num_split_base_groups = static_cast<int>(num_split_base_groups);
    p.num_split_physical_groups = static_cast<int>(num_split_physical_groups);
    p.block_tokens = static_cast<int>(block_tokens);
    p.hidden_dim = static_cast<int>(hidden_dim);
    p.quant_group_size = static_cast<int>(quant_group_size);
    return p;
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
    const torch::Tensor& split_index) {
    ASHLayoutPtrs ptrs;
    ptrs.prefix_q = prefix_q.data_ptr<uint8_t>();
    ptrs.prefix_scale = reinterpret_cast<const __half*>(prefix_scale.data_ptr<at::Half>());
    ptrs.prefix_min = reinterpret_cast<const __half*>(prefix_min.data_ptr<at::Half>());
    ptrs.normal_q = normal_q.data_ptr<uint8_t>();
    ptrs.normal_scale = reinterpret_cast<const __half*>(normal_scale.data_ptr<at::Half>());
    ptrs.normal_min = reinterpret_cast<const __half*>(normal_min.data_ptr<at::Half>());
    ptrs.normal_mag = reinterpret_cast<const __half*>(normal_mag.data_ptr<at::Half>());
    ptrs.split_q = split_q.data_ptr<uint8_t>();
    ptrs.split_scale = reinterpret_cast<const __half*>(split_scale.data_ptr<at::Half>());
    ptrs.split_min = reinterpret_cast<const __half*>(split_min.data_ptr<at::Half>());
    ptrs.split_mag = reinterpret_cast<const __half*>(split_mag.data_ptr<at::Half>());
    ptrs.split_flags = split_flags.data_ptr<uint8_t>();
    ptrs.normal_index = normal_index.data_ptr<int32_t>();
    ptrs.split_index = split_index.data_ptr<int32_t>();
    return ptrs;
}

void validate_layout_inputs(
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
    const torch::Tensor& split_index) {
    CHECK_INPUT(prefix_q);
    CHECK_INPUT(prefix_scale);
    CHECK_INPUT(prefix_min);
    CHECK_INPUT(normal_q);
    CHECK_INPUT(normal_scale);
    CHECK_INPUT(normal_min);
    CHECK_INPUT(normal_mag);
    CHECK_INPUT(split_q);
    CHECK_INPUT(split_scale);
    CHECK_INPUT(split_min);
    CHECK_INPUT(split_mag);
    CHECK_INPUT(split_flags);
    CHECK_INPUT(normal_index);
    CHECK_INPUT(split_index);
    CHECK_DTYPE(prefix_q, torch::kUInt8);
    CHECK_DTYPE(normal_q, torch::kUInt8);
    CHECK_DTYPE(split_q, torch::kUInt8);
    CHECK_DTYPE(split_flags, torch::kUInt8);
    CHECK_DTYPE(normal_index, torch::kInt32);
    CHECK_DTYPE(split_index, torch::kInt32);
    CHECK_DTYPE(prefix_scale, torch::kFloat16);
    CHECK_DTYPE(prefix_min, torch::kFloat16);
    CHECK_DTYPE(normal_scale, torch::kFloat16);
    CHECK_DTYPE(normal_min, torch::kFloat16);
    CHECK_DTYPE(normal_mag, torch::kFloat16);
    CHECK_DTYPE(split_scale, torch::kFloat16);
    CHECK_DTYPE(split_min, torch::kFloat16);
    CHECK_DTYPE(split_mag, torch::kFloat16);
}

__device__ __forceinline__ float load_half(const __half* ptr, const int64_t idx) {
    return __half2float(ptr[idx]);
}

__device__ __forceinline__ int64_t query_offset(const int b, const int q_head, const int d, const int num_heads, const int head_dim) {
    return ((static_cast<int64_t>(b) * num_heads + q_head) * head_dim + d);
}

__device__ __forceinline__ int64_t kv_offset(
    const int b,
    const int kv_head,
    const int token_idx,
    const int d,
    const int num_kv_heads,
    const int seq_tokens,
    const int head_dim) {
    return (((static_cast<int64_t>(b) * num_kv_heads + kv_head) * seq_tokens + token_idx) * head_dim + d);
}

__device__ __forceinline__ int64_t weight_offset(const int kv_head, const int d, const int h, const int head_dim, const int hidden_dim) {
    return (static_cast<int64_t>(kv_head) * head_dim + d) * hidden_dim + h;
}

__device__ __forceinline__ int64_t token_position_offset(const int b, const int token, const int max_seq_len) {
    return static_cast<int64_t>(b) * max_seq_len + token;
}

__global__ void ash_fused_attn_ref_kernel(
    ASHLayoutPtrs ptrs,
    ASHPolicy policy,
    const int num_blocks,
    const int layer_idx,
    const int batch_size,
    const int max_seq_len,
    const int64_t* __restrict__ seq_lens,
    const int64_t* __restrict__ token_positions,
    const bool has_token_positions,
    const __half* __restrict__ query_rope,
    const __half* __restrict__ k_weight,
    const __half* __restrict__ v_weight,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    const int rope_seq_len,
    const __half* __restrict__ current_key_rope,
    const __half* __restrict__ current_value,
    const bool include_current,
    const float* __restrict__ attention_mask,
    const bool has_attention_mask,
    const int attention_mask_kv_len,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale,
    __half* __restrict__ output) {
    const int q_head = blockIdx.x;
    const int b = blockIdx.y;
    if (threadIdx.x != 0 || b >= batch_size || q_head >= num_heads) {
        return;
    }

    const int kv_group_size = num_heads / num_kv_heads;
    const int kv_head = q_head / kv_group_size;
    const int seq_len = static_cast<int>(seq_lens[b]);
    const ASHResolvedSource src = ash_resolve_source(policy, ptrs.split_flags, ptrs.normal_index, ptrs.split_index, layer_idx);

    float out[kMaxHeadDim];
    float k_buf[kMaxHeadDim];
    float k_rope[kMaxHeadDim];
    for (int d = 0; d < head_dim; ++d) {
        out[d] = 0.0f;
        k_buf[d] = 0.0f;
        k_rope[d] = 0.0f;
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int token = 0; token < seq_len; ++token) {
        const float mask_bias = has_attention_mask
            ? attention_mask[static_cast<int64_t>(b) * attention_mask_kv_len + token]
            : 0.0f;
        if (isinf(mask_bias) && mask_bias < 0.0f) {
            continue;
        }
        const int block_idx = token / policy.block_tokens;
        const int local_token = token - block_idx * policy.block_tokens;
        const int token_pos = has_token_positions
            ? static_cast<int>(token_positions[token_position_offset(b, token, max_seq_len)])
            : token;
        if (token_pos < 0 || token_pos >= rope_seq_len) {
            continue;
        }

        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int h = 0; h < policy.hidden_dim; ++h) {
                const float hidden = ash_load_hidden_resolved(ptrs, policy, src, b, block_idx, local_token, h, num_blocks);
                const float w = load_half(k_weight, weight_offset(kv_head, d, h, head_dim, policy.hidden_dim));
                acc += hidden * w;
            }
            k_buf[d] = acc;
        }

        const int half = head_dim >> 1;
        for (int d = 0; d < half; ++d) {
            const float k0 = k_buf[d];
            const float k1 = k_buf[d + half];
            const float c0 = load_half(cos, static_cast<int64_t>(token_pos) * head_dim + d);
            const float s0 = load_half(sin, static_cast<int64_t>(token_pos) * head_dim + d);
            const float c1 = load_half(cos, static_cast<int64_t>(token_pos) * head_dim + d + half);
            const float s1 = load_half(sin, static_cast<int64_t>(token_pos) * head_dim + d + half);
            k_rope[d] = k0 * c0 - k1 * s0;
            k_rope[d + half] = k1 * c1 + k0 * s1;
        }

        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            const float q = load_half(query_rope, query_offset(b, q_head, d, num_heads, head_dim));
            score += q * k_rope[d];
        }
        score *= scale;
        if (has_attention_mask) {
            score += mask_bias;
        }

        const float m_new = fmaxf(m, score);
        const float alpha = isinf(m) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        for (int d = 0; d < head_dim; ++d) {
            float vacc = 0.0f;
            for (int h = 0; h < policy.hidden_dim; ++h) {
                const float hidden = ash_load_hidden_resolved(ptrs, policy, src, b, block_idx, local_token, h, num_blocks);
                const float w = load_half(v_weight, weight_offset(kv_head, d, h, head_dim, policy.hidden_dim));
                vacc += hidden * w;
            }
            out[d] = out[d] * alpha + p * vacc;
        }
        l = l * alpha + p;
        m = m_new;
    }

    if (include_current) {
        const float mask_bias = has_attention_mask
            ? attention_mask[static_cast<int64_t>(b) * attention_mask_kv_len + seq_len]
            : 0.0f;
        if (!(isinf(mask_bias) && mask_bias < 0.0f)) {
            float score = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                const float q = load_half(query_rope, query_offset(b, q_head, d, num_heads, head_dim));
                const float k = load_half(current_key_rope, kv_offset(b, kv_head, 0, d, num_kv_heads, 1, head_dim));
                score += q * k;
            }
            score *= scale;
            if (has_attention_mask) {
                score += mask_bias;
            }
            const float m_new = fmaxf(m, score);
            const float alpha = isinf(m) ? 0.0f : expf(m - m_new);
            const float p = expf(score - m_new);
            for (int d = 0; d < head_dim; ++d) {
                const float v = load_half(current_value, kv_offset(b, kv_head, 0, d, num_kv_heads, 1, head_dim));
                out[d] = out[d] * alpha + p * v;
            }
            l = l * alpha + p;
            m = m_new;
        }
    }

    for (int d = 0; d < head_dim; ++d) {
        const float value = (l > 0.0f) ? (out[d] / l) : 0.0f;
        output[query_offset(b, q_head, d, num_heads, head_dim)] = __float2half_rn(value);
    }
}

} // namespace

torch::Tensor ash_fused_attn_ref_cuda(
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
    torch::Tensor seq_lens,
    torch::Tensor query_states,
    torch::Tensor k_weight,
    torch::Tensor v_weight,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor position_ids,
    torch::Tensor token_positions,
    torch::Tensor current_key_states,
    torch::Tensor current_value_states,
    torch::Tensor attention_mask,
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
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    bool include_current) {
    (void)num_layers;
    (void)position_ids;
    validate_layout_inputs(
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
    CHECK_INPUT(seq_lens);
    CHECK_INPUT(query_states);
    CHECK_INPUT(k_weight);
    CHECK_INPUT(v_weight);
    CHECK_INPUT(cos);
    CHECK_INPUT(sin);
    CHECK_INPUT(position_ids);
    CHECK_INPUT(token_positions);
    CHECK_INPUT(current_key_states);
    CHECK_INPUT(current_value_states);
    CHECK_INPUT(attention_mask);
    CHECK_DTYPE(seq_lens, torch::kInt64);
    CHECK_DTYPE(position_ids, torch::kInt64);
    CHECK_DTYPE(token_positions, torch::kInt64);
    CHECK_DTYPE(query_states, torch::kFloat16);
    CHECK_DTYPE(k_weight, torch::kFloat16);
    CHECK_DTYPE(v_weight, torch::kFloat16);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);
    CHECK_DTYPE(current_key_states, torch::kFloat16);
    CHECK_DTYPE(current_value_states, torch::kFloat16);
    CHECK_DTYPE(attention_mask, torch::kFloat32);

    TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers, "layer_idx out of range");
    TORCH_CHECK(hidden_dim > 0 && head_dim > 0, "hidden_dim/head_dim must be positive");
    TORCH_CHECK(head_dim <= kMaxHeadDim, "ash_fused_attn_ref currently supports head_dim <= ", kMaxHeadDim);
    TORCH_CHECK((head_dim % 2) == 0, "head_dim must be even for LLaMA RoPE");
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0, "num_heads/num_key_value_heads must be positive");
    TORCH_CHECK((num_heads % num_key_value_heads) == 0, "num_heads must be divisible by num_key_value_heads");
    TORCH_CHECK(block_tokens > 0, "block_tokens must be positive");
    TORCH_CHECK(hidden_dim == prefix_q.size(4) * 2 || prefix_q.size(1) == 0, "prefix_q hidden dim mismatch");
    TORCH_CHECK(query_states.dim() == 4, "query_states must be [B, num_heads, 1, head_dim]");
    TORCH_CHECK(query_states.size(1) == num_heads && query_states.size(2) == 1 && query_states.size(3) == head_dim, "query_states shape mismatch");
    TORCH_CHECK(k_weight.dim() == 2 && v_weight.dim() == 2, "k_weight/v_weight must be 2D");
    TORCH_CHECK(k_weight.size(0) == num_key_value_heads * head_dim && k_weight.size(1) == hidden_dim, "k_weight shape mismatch");
    TORCH_CHECK(v_weight.size(0) == num_key_value_heads * head_dim && v_weight.size(1) == hidden_dim, "v_weight shape mismatch");
    TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2 && cos.size(1) == head_dim && sin.size(1) == head_dim, "cos/sin must be [seq, head_dim]");
    TORCH_CHECK(cos.size(0) == sin.size(0), "cos/sin seq length mismatch");
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == query_states.size(0), "seq_lens must be [B]");
    TORCH_CHECK(token_positions.numel() == 0 || (token_positions.dim() == 2 && token_positions.size(0) == query_states.size(0)), "token_positions must be empty or [B, max_seq_len]");
    if (include_current) {
        TORCH_CHECK(current_key_states.dim() == 4 && current_value_states.dim() == 4, "current key/value must be rank-4");
        TORCH_CHECK(current_key_states.size(0) == query_states.size(0) && current_key_states.size(1) == num_key_value_heads && current_key_states.size(2) == 1 && current_key_states.size(3) == head_dim, "current_key_states shape mismatch");
        TORCH_CHECK(current_value_states.sizes() == current_key_states.sizes(), "current_value_states shape mismatch");
    } else {
        TORCH_CHECK(current_key_states.numel() == 0 && current_value_states.numel() == 0, "current key/value must be empty when include_current=false");
    }
    const bool has_attention_mask = attention_mask.numel() > 0;
    if (has_attention_mask) {
        TORCH_CHECK(
            attention_mask.dim() == 4
                && attention_mask.size(0) == query_states.size(0)
                && attention_mask.size(1) == 1
                && attention_mask.size(2) == 1,
            "attention_mask must be [B, 1, 1, kv_seq_len]");
        TORCH_CHECK(attention_mask.size(3) > 0, "attention_mask kv_seq_len must be positive");
    }

    const int batch_size = static_cast<int>(query_states.size(0));
    int num_blocks = 0;
    if (prefix_q.dim() >= 3 && prefix_q.size(1) > 0) {
        num_blocks = static_cast<int>(prefix_q.size(2));
    } else if (normal_q.dim() >= 3 && normal_q.size(1) > 0) {
        num_blocks = static_cast<int>(normal_q.size(2));
    } else if (split_q.dim() >= 3 && split_q.size(1) > 0) {
        num_blocks = static_cast<int>(split_q.size(2));
    }
    TORCH_CHECK(seq_len <= static_cast<int64_t>(num_blocks) * block_tokens, "seq_len exceeds ASH static storage capacity");
    const int max_seq_len = static_cast<int>(seq_len);
    const bool has_token_positions = token_positions.numel() > 0;
    if (has_token_positions) {
        TORCH_CHECK(token_positions.size(1) >= max_seq_len, "token_positions shorter than seq_len");
    }

    auto output = torch::empty_like(query_states);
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
    ASHLayoutPtrs ptrs = make_ptrs(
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

    const at::cuda::OptionalCUDAGuard device_guard(device_of(query_states));
    dim3 grid(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(batch_size), 1);
    dim3 block(1, 1, 1);
    ash_fused_attn_ref_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        ptrs,
        policy,
        num_blocks,
        static_cast<int>(layer_idx),
        batch_size,
        max_seq_len,
        seq_lens.data_ptr<int64_t>(),
        token_positions.numel() == 0 ? nullptr : token_positions.data_ptr<int64_t>(),
        has_token_positions,
        reinterpret_cast<const __half*>(query_states.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_weight.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_weight.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        static_cast<int>(cos.size(0)),
        current_key_states.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(current_key_states.data_ptr<at::Half>()),
        current_value_states.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(current_value_states.data_ptr<at::Half>()),
        include_current,
        attention_mask.numel() == 0 ? nullptr : attention_mask.data_ptr<float>(),
        has_attention_mask,
        has_attention_mask ? static_cast<int>(attention_mask.size(3)) : 0,
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<float>(scale),
        reinterpret_cast<__half*>(output.data_ptr<at::Half>())
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
