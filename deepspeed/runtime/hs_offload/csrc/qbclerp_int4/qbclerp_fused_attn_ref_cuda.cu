#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <cfloat>

#include "qbclerp_layout.cuh"

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has unexpected dtype")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

namespace {

constexpr int kMaxHeadDim = 256;

QBCLERPArenaPtrs make_arena_ptrs(
    const torch::Tensor& anchor_q4,
    const torch::Tensor& anchor_scale,
    const torch::Tensor& anchor_min,
    const torch::Tensor& curve_q4,
    const torch::Tensor& curve_scale,
    const torch::Tensor& curve_min) {
    QBCLERPArenaPtrs ptrs;
    ptrs.anchor_q4 = anchor_q4.data_ptr<uint8_t>();
    ptrs.anchor_scale = reinterpret_cast<const __half*>(anchor_scale.data_ptr<at::Half>());
    ptrs.anchor_min = reinterpret_cast<const __half*>(anchor_min.data_ptr<at::Half>());
    ptrs.curve_q4 = curve_q4.numel() == 0 ? nullptr : curve_q4.data_ptr<uint8_t>();
    ptrs.curve_scale = curve_scale.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(curve_scale.data_ptr<at::Half>());
    ptrs.curve_min = curve_min.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(curve_min.data_ptr<at::Half>());
    return ptrs;
}

void validate_arena_inputs(
    const torch::Tensor& anchor_q4,
    const torch::Tensor& anchor_scale,
    const torch::Tensor& anchor_min,
    const torch::Tensor& curve_q4,
    const torch::Tensor& curve_scale,
    const torch::Tensor& curve_min) {
    CHECK_INPUT(anchor_q4);
    CHECK_INPUT(anchor_scale);
    CHECK_INPUT(anchor_min);
    CHECK_DTYPE(anchor_q4, torch::kUInt8);
    CHECK_DTYPE(anchor_scale, torch::kFloat16);
    CHECK_DTYPE(anchor_min, torch::kFloat16);
    if (curve_q4.numel() > 0) {
        CHECK_INPUT(curve_q4);
        CHECK_INPUT(curve_scale);
        CHECK_INPUT(curve_min);
        CHECK_DTYPE(curve_q4, torch::kUInt8);
        CHECK_DTYPE(curve_scale, torch::kFloat16);
        CHECK_DTYPE(curve_min, torch::kFloat16);
    }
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

__device__ __forceinline__ int64_t tail_offset(const int b, const int tail_idx, const int h, const int max_tail_tokens, const int hidden_dim) {
    return ((static_cast<int64_t>(b) * max_tail_tokens + tail_idx) * hidden_dim + h);
}

// Structurally identical to ash_fused_attn_ref_kernel (grid (num_heads, batch),
// 1 thread, serial over head_dim/hidden_dim, online softmax, include_current,
// optional attention_mask). The only change is hidden reconstruction: encoded
// tokens go through qbclerp_load_hidden (INT4 dequant + LERP) instead of ASH's
// resolved-source dequant, and tail tokens (not yet compressed into a block)
// read straight from the per-layer fp16 active_blocks tensor.
__global__ void qbclerp_fused_attn_ref_kernel(
    QBCLERPArenaPtrs ptrs,
    QBCLERPPolicy policy,
    QBCLERPLayerInfo info,
    const int batch_size,
    const int max_seq_len,
    const int encoded_len,
    const __half* __restrict__ active_blocks,
    const int max_tail_tokens,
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
        const int token_pos = has_token_positions
            ? static_cast<int>(token_positions[token_position_offset(b, token, max_seq_len)])
            : token;
        if (token_pos < 0 || token_pos >= rope_seq_len) {
            continue;
        }

        const bool is_tail = token >= encoded_len;
        int block_idx = 0;
        int local_token = 0;
        int tail_idx = 0;
        if (is_tail) {
            tail_idx = token - encoded_len;
        } else {
            block_idx = token / policy.block_tokens;
            local_token = token - block_idx * policy.block_tokens;
        }

        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int h = 0; h < policy.hidden_dim; ++h) {
                const float hidden = is_tail
                    ? load_half(active_blocks, tail_offset(b, tail_idx, h, max_tail_tokens, policy.hidden_dim))
                    : qbclerp_load_hidden(ptrs, policy, info, b, block_idx, local_token, h);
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
        const float alpha_softmax = isinf(m) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        for (int d = 0; d < head_dim; ++d) {
            float vacc = 0.0f;
            for (int h = 0; h < policy.hidden_dim; ++h) {
                const float hidden = is_tail
                    ? load_half(active_blocks, tail_offset(b, tail_idx, h, max_tail_tokens, policy.hidden_dim))
                    : qbclerp_load_hidden(ptrs, policy, info, b, block_idx, local_token, h);
                const float w = load_half(v_weight, weight_offset(kv_head, d, h, head_dim, policy.hidden_dim));
                vacc += hidden * w;
            }
            out[d] = out[d] * alpha_softmax + p * vacc;
        }
        l = l * alpha_softmax + p;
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
            const float alpha_softmax = isinf(m) ? 0.0f : expf(m - m_new);
            const float p = expf(score - m_new);
            for (int d = 0; d < head_dim; ++d) {
                const float v = load_half(current_value, kv_offset(b, kv_head, 0, d, num_kv_heads, 1, head_dim));
                out[d] = out[d] * alpha_softmax + p * v;
            }
            l = l * alpha_softmax + p;
            m = m_new;
        }
    }

    for (int d = 0; d < head_dim; ++d) {
        const float value = (l > 0.0f) ? (out[d] / l) : 0.0f;
        output[query_offset(b, q_head, d, num_heads, head_dim)] = __float2half_rn(value);
    }
}

} // namespace

torch::Tensor qbclerp_fused_attn_ref_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor active_blocks,
    torch::Tensor seq_lens,
    torch::Tensor query_states,
    torch::Tensor k_weight,
    torch::Tensor v_weight,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    torch::Tensor current_key_states,
    torch::Tensor current_value_states,
    torch::Tensor attention_mask,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t encoded_len,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double scale,
    bool include_current) {
    validate_arena_inputs(anchor_q4, anchor_scale, anchor_min, curve_q4, curve_scale, curve_min);
    CHECK_INPUT(active_blocks);
    CHECK_DTYPE(active_blocks, torch::kFloat16);
    CHECK_INPUT(seq_lens);
    CHECK_INPUT(query_states);
    CHECK_INPUT(k_weight);
    CHECK_INPUT(v_weight);
    CHECK_INPUT(cos);
    CHECK_INPUT(sin);
    CHECK_INPUT(token_positions);
    CHECK_INPUT(current_key_states);
    CHECK_INPUT(current_value_states);
    CHECK_INPUT(attention_mask);
    CHECK_DTYPE(seq_lens, torch::kInt64);
    CHECK_DTYPE(token_positions, torch::kInt64);
    CHECK_DTYPE(query_states, torch::kFloat16);
    CHECK_DTYPE(k_weight, torch::kFloat16);
    CHECK_DTYPE(v_weight, torch::kFloat16);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);
    CHECK_DTYPE(current_key_states, torch::kFloat16);
    CHECK_DTYPE(current_value_states, torch::kFloat16);
    CHECK_DTYPE(attention_mask, torch::kFloat32);

    TORCH_CHECK(hidden_dim > 0 && head_dim > 0, "hidden_dim/head_dim must be positive");
    TORCH_CHECK(head_dim <= kMaxHeadDim, "qbclerp_fused_attn_ref currently supports head_dim <= ", kMaxHeadDim);
    TORCH_CHECK((head_dim % 2) == 0, "head_dim must be even for LLaMA RoPE");
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0, "num_heads/num_key_value_heads must be positive");
    TORCH_CHECK((num_heads % num_key_value_heads) == 0, "num_heads must be divisible by num_key_value_heads");
    TORCH_CHECK(block_tokens > 0, "block_tokens must be positive");
    TORCH_CHECK(query_states.dim() == 4, "query_states must be [B, num_heads, 1, head_dim]");
    TORCH_CHECK(query_states.size(0) == batch_size, "query_states batch mismatch");
    TORCH_CHECK(query_states.size(1) == num_heads && query_states.size(2) == 1 && query_states.size(3) == head_dim, "query_states shape mismatch");
    TORCH_CHECK(k_weight.dim() == 2 && v_weight.dim() == 2, "k_weight/v_weight must be 2D");
    TORCH_CHECK(k_weight.size(0) == num_key_value_heads * head_dim && k_weight.size(1) == hidden_dim, "k_weight shape mismatch");
    TORCH_CHECK(v_weight.size(0) == num_key_value_heads * head_dim && v_weight.size(1) == hidden_dim, "v_weight shape mismatch");
    TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2 && cos.size(1) == head_dim && sin.size(1) == head_dim, "cos/sin must be [seq, head_dim]");
    TORCH_CHECK(cos.size(0) == sin.size(0), "cos/sin seq length mismatch");
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == batch_size, "seq_lens must be [B]");
    TORCH_CHECK(token_positions.numel() == 0 || (token_positions.dim() == 2 && token_positions.size(0) == batch_size), "token_positions must be empty or [B, max_seq_len]");
    if (include_current) {
        TORCH_CHECK(current_key_states.dim() == 4 && current_value_states.dim() == 4, "current key/value must be rank-4");
        TORCH_CHECK(current_key_states.size(0) == batch_size && current_key_states.size(1) == num_key_value_heads && current_key_states.size(2) == 1 && current_key_states.size(3) == head_dim, "current_key_states shape mismatch");
        TORCH_CHECK(current_value_states.sizes() == current_key_states.sizes(), "current_value_states shape mismatch");
    } else {
        TORCH_CHECK(current_key_states.numel() == 0 && current_value_states.numel() == 0, "current key/value must be empty when include_current=false");
    }
    const bool has_attention_mask = attention_mask.numel() > 0;
    if (has_attention_mask) {
        TORCH_CHECK(
            attention_mask.dim() == 4
                && attention_mask.size(0) == batch_size
                && attention_mask.size(1) == 1
                && attention_mask.size(2) == 1,
            "attention_mask must be [B, 1, 1, kv_seq_len]");
        TORCH_CHECK(attention_mask.size(3) > 0, "attention_mask kv_seq_len must be positive");
    }

    const int max_tail_tokens = static_cast<int>(active_blocks.size(1));
    TORCH_CHECK(active_blocks.dim() == 3 && active_blocks.size(0) == batch_size && active_blocks.size(2) == hidden_dim, "active_blocks must be [B, max_tail_tokens, hidden_dim]");

    const int batch = static_cast<int>(batch_size);
    const int max_seq_len = static_cast<int>(seq_lens.max().item<int64_t>());
    const bool has_token_positions = token_positions.numel() > 0;
    if (has_token_positions) {
        TORCH_CHECK(token_positions.size(1) >= max_seq_len, "token_positions shorter than seq_len");
    }

    QBCLERPPolicy policy;
    policy.batch_size = batch;
    policy.block_tokens = static_cast<int>(block_tokens);
    policy.hidden_dim = static_cast<int>(hidden_dim);
    policy.quant_group_size = static_cast<int>(quant_group_size);
    policy.num_anchor_slots = static_cast<int>(num_anchor_slots);
    policy.num_segments = static_cast<int>(num_segments);

    QBCLERPLayerInfo info;
    info.is_anchor = static_cast<int>(is_anchor);
    info.anchor_slot = static_cast<int>(anchor_slot);
    info.segment_id = static_cast<int>(segment_id);
    info.left_anchor_slot = static_cast<int>(left_anchor_slot);
    info.right_anchor_slot = static_cast<int>(right_anchor_slot);
    info.alpha = static_cast<float>(alpha);
    info.gamma = static_cast<float>(gamma);

    QBCLERPArenaPtrs ptrs = make_arena_ptrs(anchor_q4, anchor_scale, anchor_min, curve_q4, curve_scale, curve_min);

    auto output = torch::empty_like(query_states);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(query_states));
    dim3 grid(static_cast<unsigned int>(num_heads), static_cast<unsigned int>(batch), 1);
    dim3 block(1, 1, 1);
    qbclerp_fused_attn_ref_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        ptrs,
        policy,
        info,
        batch,
        max_seq_len,
        static_cast<int>(encoded_len),
        reinterpret_cast<const __half*>(active_blocks.data_ptr<at::Half>()),
        max_tail_tokens,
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
