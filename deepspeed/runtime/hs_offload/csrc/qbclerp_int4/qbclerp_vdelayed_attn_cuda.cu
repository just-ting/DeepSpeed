#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has unexpected dtype")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

namespace {

constexpr int kNumWarps = 4;      // blockDim.x == 128; kv_group_size <= kNumWarps (one warp per q_head)
constexpr int kMaxHeadDim = 256;
constexpr int kHeadDimElemsPerLane = kMaxHeadDim / 32;  // 8: fixed upper bound for the QK^T dot product

__device__ __forceinline__ float load_half(const __half* p, int64_t idx) { return __half2float(p[idx]); }

// rebuild_vdelayed ("混血": K 走 rebuild 既有 cuBLAS 投影, V 改 delayed projection).
//
// Unlike the qbclerp phase3a/3b fused kernels, there is no compressed arena
// here at all: K (h_past projected through k_proj, then RoPE'd) and h_past
// itself (rebuild's already-materialized full hidden restore) are both
// plain, already-realized [*, *, width] tensors in global memory by the time
// this kernel runs -- this is a hybrid with rebuild, not a qbclerp-codec-
// specific kernel. Per (batch, q_head) it runs the textbook online-softmax
// recurrence, but the thing being accumulated is the *raw hidden state* h_t
// (width hidden_dim) instead of an already-projected value vector (width
// head_dim) -- V-projection through W_V is deferred until after
// normalization (a small GEMV done by the Python wrapper), which is exact by
// associativity of matmul over the softmax-weighted sum:
//   softmax(QK^T) @ (H @ W_V) == (softmax(QK^T) @ H) @ W_V
//
// Parallelism mirrors qbclerp_phase3b_attn_cuda.cu: one warp per q_head
// (kv_group_size <= kNumWarps), split-K over the past-token range with a
// second reduction kernel merging per-split (m, l, u_h) via the standard
// online-softmax merge rule. mask_bias folds in the caller's additive
// attention_mask (rebuild's own fallback never masks internally -- it
// returns raw K/V and lets the model's generic attention apply the mask;
// since this path computes attn_output itself, it must replicate that here).
template <int HIDDEN_ELEMS_PER_LANE>
__global__ void qbclerp_vdelayed_attn_kernel(
    const __half* __restrict__ h_past,        // [B, past_len, hidden_dim]
    const __half* __restrict__ k_past,        // [B, num_kv_heads, past_len, head_dim], already RoPE'd
    const __half* __restrict__ query_rope,     // [B, num_heads, head_dim], already RoPE'd
    const float* __restrict__ mask_bias,       // [B, past_len] additive bias, or nullptr -> 0 everywhere
    const int batch_size,
    const int past_len,
    const int hidden_dim,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const float scale,
    const int tokens_per_split,
    float* __restrict__ m_partial,             // [B, num_heads, num_splits]
    float* __restrict__ l_partial,             // [B, num_heads, num_splits]
    float* __restrict__ u_h_partial            // [B, num_heads, num_splits, hidden_dim]
) {
    extern __shared__ unsigned char smem_raw[];
    __half* H_tile = reinterpret_cast<__half*>(smem_raw);                                                     // [hidden_dim]
    __half* K_tile = reinterpret_cast<__half*>(smem_raw + static_cast<size_t>(hidden_dim) * sizeof(__half));   // [head_dim]

    const int b = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int kv_group_size = num_heads / num_kv_heads;

    const int split_start = split_idx * tokens_per_split;
    const int split_end = min(past_len, split_start + tokens_per_split);
    // Host guarantees split_start < past_len for every launched split (no
    // empty splits; see qbclerp_vdelayed_project_cuda), so the loop below
    // always runs >=1 iteration and m_i/l_i/u_h_i are never left at their
    // uninitialized identity values.

    const bool is_attn_warp = warp_id < kv_group_size;
    const int q_head = kv_head * kv_group_size + warp_id;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float u_h_i[HIDDEN_ELEMS_PER_LANE];
    if (is_attn_warp) {
        #pragma unroll
        for (int i = 0; i < HIDDEN_ELEMS_PER_LANE; ++i) u_h_i[i] = 0.0f;
    }

    for (int t = split_start; t < split_end; ++t) {
        // Cooperative smem load: every warp in this block shares the same
        // kv_head, so K_tile is read identically by all of them; H_tile is
        // shared by construction (it does not depend on kv_head at all).
        // Caching both avoids kv_group_size-fold redundant global reads.
        for (int idx = tid; idx < hidden_dim; idx += num_threads) {
            H_tile[idx] = h_past[(static_cast<int64_t>(b) * past_len + t) * hidden_dim + idx];
        }
        for (int idx = tid; idx < head_dim; idx += num_threads) {
            K_tile[idx] = k_past[((static_cast<int64_t>(b) * num_kv_heads + kv_head) * past_len + t) * head_dim + idx];
        }
        __syncthreads();

        if (is_attn_warp) {
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < kHeadDimElemsPerLane; ++i) {
                const int d = lane_id * kHeadDimElemsPerLane + i;
                if (d < head_dim) {
                    const float q = load_half(query_rope, (static_cast<int64_t>(b) * num_heads + q_head) * head_dim + d);
                    partial += q * __half2float(K_tile[d]);
                }
            }
            float score = partial;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                score += __shfl_xor_sync(0xffffffffu, score, offset);
            }
            score = score * scale + (mask_bias != nullptr ? mask_bias[static_cast<int64_t>(b) * past_len + t] : 0.0f);

            const float m_new = fmaxf(m_i, score);
            const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
            const float p = expf(score - m_new);
            // Symmetric rescale: both l_i and every element of u_h_i must be
            // multiplied by the same alpha on every m update, or the running
            // sums silently desync from the new max (the most-likely-to-be-
            // wrong step per the task spec).
            #pragma unroll
            for (int i = 0; i < HIDDEN_ELEMS_PER_LANE; ++i) {
                const int d = lane_id * HIDDEN_ELEMS_PER_LANE + i;
                if (d < hidden_dim) {
                    u_h_i[i] = u_h_i[i] * alpha + p * __half2float(H_tile[d]);
                }
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (is_attn_warp) {
        const int64_t base = (static_cast<int64_t>(b) * num_heads + q_head) * num_splits + split_idx;
        if (lane_id == 0) {
            m_partial[base] = m_i;
            l_partial[base] = l_i;
        }
        float* out_dst = u_h_partial + base * hidden_dim;
        #pragma unroll
        for (int i = 0; i < HIDDEN_ELEMS_PER_LANE; ++i) {
            const int d = lane_id * HIDDEN_ELEMS_PER_LANE + i;
            if (d < hidden_dim) out_dst[d] = u_h_i[i];
        }
    }
}

// Untemplated: merges num_splits partial (m, l, u_h) states per (batch,
// q_head) via the standard online-softmax merge rule -- same rescale-by-w_s
// rule for l and u_h together as the per-token update above. Unlike
// qbclerp_phase3b_reduce_kernel, output stays fp32 (not cast to fp16): the
// caller still needs to run this through W_V, and the task spec calls for
// fp32 accumulation throughout to match rebuild's own fp32 attention
// precision -- casting to fp16 here before that GEMV would throw that away.
__global__ void qbclerp_vdelayed_reduce_kernel(
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    const float* __restrict__ u_h_partial,
    const int num_splits,
    const int hidden_dim,
    const int num_heads,
    float* __restrict__ output) {
    const int b = blockIdx.x;
    const int q_head = blockIdx.y;
    const int64_t base = (static_cast<int64_t>(b) * num_heads + q_head) * num_splits;

    float m_final = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        m_final = fmaxf(m_final, m_partial[base + s]);
    }
    float l_final = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        l_final += l_partial[base + s] * expf(m_partial[base + s] - m_final);
    }

    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float w_s = expf(m_partial[base + s] - m_final);
            acc += u_h_partial[(base + s) * hidden_dim + d] * w_s;
        }
        output[(static_cast<int64_t>(b) * num_heads + q_head) * hidden_dim + d] = (l_final > 0.0f) ? (acc / l_final) : 0.0f;
    }
}

template <int HIDDEN_ELEMS_PER_LANE>
void launch_vdelayed_project(
    const __half* h_past_ptr,
    const __half* k_past_ptr,
    const __half* query_ptr,
    const float* mask_bias_ptr,
    int batch_size,
    int past_len,
    int hidden_dim,
    int head_dim,
    int num_heads,
    int num_kv_heads,
    float scale,
    int tokens_per_split,
    float* m_ptr,
    float* l_ptr,
    float* u_h_ptr,
    int num_splits,
    size_t smem_bytes,
    cudaStream_t stream) {
    auto* kernel = &qbclerp_vdelayed_attn_kernel<HIDDEN_ELEMS_PER_LANE>;
    if (smem_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    dim3 grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits));
    dim3 block(32 * kNumWarps, 1, 1);
    kernel<<<grid, block, smem_bytes, stream>>>(
        h_past_ptr, k_past_ptr, query_ptr, mask_bias_ptr,
        batch_size, past_len, hidden_dim, head_dim, num_heads, num_kv_heads, scale,
        tokens_per_split, m_ptr, l_ptr, u_h_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

// Runs the split-K online-softmax accumulation over h_past/k_past, stopping
// *before* the cross-split reduction -- mirrors qbclerp_phase3b_project_cuda
// so the runtime integration can fold in the current decode token (whose own
// h_cur is available "for free": it's the same hidden state the model's own
// k_proj/v_proj would have consumed) as one extra split via the *same*
// qbclerp_vdelayed_reduce_cuda, without re-deriving the online-softmax merge
// math in Python.
std::vector<torch::Tensor> qbclerp_vdelayed_project_cuda(
    torch::Tensor h_past,
    torch::Tensor k_past,
    torch::Tensor query_rope,
    torch::Tensor mask_bias,
    double scale,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t hidden_dim,
    int64_t num_splits_requested) {
    CHECK_INPUT(h_past);
    CHECK_DTYPE(h_past, torch::kFloat16);
    CHECK_INPUT(k_past);
    CHECK_DTYPE(k_past, torch::kFloat16);
    CHECK_INPUT(query_rope);
    CHECK_DTYPE(query_rope, torch::kFloat16);
    if (mask_bias.numel() > 0) {
        CHECK_INPUT(mask_bias);
        CHECK_DTYPE(mask_bias, torch::kFloat32);
    }

    TORCH_CHECK(h_past.dim() == 3, "h_past must be [B, past_len, hidden_dim]");
    const int64_t batch_size = h_past.size(0);
    const int64_t past_len = h_past.size(1);
    TORCH_CHECK(h_past.size(2) == hidden_dim, "h_past hidden_dim mismatch: ", h_past.size(2), " != ", hidden_dim);
    TORCH_CHECK(
        k_past.dim() == 4 && k_past.size(0) == batch_size && k_past.size(1) == num_key_value_heads
            && k_past.size(2) == past_len && k_past.size(3) == head_dim,
        "k_past must be [B, num_kv_heads, past_len, head_dim]");
    TORCH_CHECK(
        query_rope.dim() == 3 && query_rope.size(0) == batch_size && query_rope.size(1) == num_heads
            && query_rope.size(2) == head_dim,
        "query_rope must be [B, num_heads, head_dim]");
    if (mask_bias.numel() > 0) {
        TORCH_CHECK(
            mask_bias.dim() == 2 && mask_bias.size(0) == batch_size && mask_bias.size(1) == past_len,
            "mask_bias must be [B, past_len]");
    }
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0 && (num_heads % num_key_value_heads) == 0, "invalid GQA head counts");
    const int64_t kv_group_size = num_heads / num_key_value_heads;
    TORCH_CHECK(kv_group_size <= kNumWarps, "rebuild_vdelayed: kv_group_size must be <= ", kNumWarps,
        " (one warp per q_head, fixed launch config)");
    TORCH_CHECK(head_dim > 0 && head_dim <= kMaxHeadDim, "head_dim must be in (0, ", kMaxHeadDim, "]");
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % 32) == 0, "hidden_dim must be a positive multiple of 32");
    TORCH_CHECK(num_splits_requested >= 1, "num_splits_requested must be >= 1");

    const auto fp32_options = torch::TensorOptions().dtype(torch::kFloat32).device(h_past.device());

    if (past_len == 0) {
        auto m_partial = torch::full({batch_size, num_heads, 1}, -FLT_MAX, fp32_options);
        auto l_partial = torch::zeros({batch_size, num_heads, 1}, fp32_options);
        auto u_h_partial = torch::zeros({batch_size, num_heads, 1, hidden_dim}, fp32_options);
        return {m_partial, l_partial, u_h_partial};
    }

    const int64_t num_splits_cap = std::min<int64_t>(num_splits_requested, past_len);
    const int64_t tokens_per_split = (past_len + num_splits_cap - 1) / num_splits_cap;
    const int64_t num_splits = (past_len + tokens_per_split - 1) / tokens_per_split;  // every split non-empty by construction

    auto m_partial = torch::empty({batch_size, num_heads, num_splits}, fp32_options);
    auto l_partial = torch::empty({batch_size, num_heads, num_splits}, fp32_options);
    auto u_h_partial = torch::empty({batch_size, num_heads, num_splits, hidden_dim}, fp32_options);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(h_past));
    const size_t smem_bytes = (static_cast<size_t>(hidden_dim) + static_cast<size_t>(head_dim)) * sizeof(__half);
    auto stream = at::cuda::getCurrentCUDAStream();

    const __half* h_past_ptr = reinterpret_cast<const __half*>(h_past.data_ptr<at::Half>());
    const __half* k_past_ptr = reinterpret_cast<const __half*>(k_past.data_ptr<at::Half>());
    const __half* query_ptr = reinterpret_cast<const __half*>(query_rope.data_ptr<at::Half>());
    const float* mask_bias_ptr = mask_bias.numel() == 0 ? nullptr : mask_bias.data_ptr<float>();
    float* m_ptr = m_partial.data_ptr<float>();
    float* l_ptr = l_partial.data_ptr<float>();
    float* u_h_ptr = u_h_partial.data_ptr<float>();

#define QBCLERP_VDELAYED_DISPATCH(ELEMS) \
    case ELEMS: \
        launch_vdelayed_project<ELEMS>(h_past_ptr, k_past_ptr, query_ptr, mask_bias_ptr, \
            static_cast<int>(batch_size), static_cast<int>(past_len), static_cast<int>(hidden_dim), static_cast<int>(head_dim), \
            static_cast<int>(num_heads), static_cast<int>(num_key_value_heads), static_cast<float>(scale), \
            static_cast<int>(tokens_per_split), m_ptr, l_ptr, u_h_ptr, static_cast<int>(num_splits), smem_bytes, stream); \
        break;

    const int64_t hidden_elems_per_lane = (hidden_dim + 31) / 32;
    switch (hidden_elems_per_lane) {
        QBCLERP_VDELAYED_DISPATCH(2)    // hidden_dim 64 (pytest toy-D fixtures)
        QBCLERP_VDELAYED_DISPATCH(128)  // hidden_dim 4096 (Llama-2/3 7B/8B)
        QBCLERP_VDELAYED_DISPATCH(160)  // hidden_dim 5120 (Llama-2 13B)
        QBCLERP_VDELAYED_DISPATCH(208)  // hidden_dim 6656 (Llama 30B)
        QBCLERP_VDELAYED_DISPATCH(256)  // hidden_dim 8192 (Llama-2 70B)
        default:
            TORCH_CHECK(false, "[QBCLERPVDelayed] unsupported hidden_dim/32 = ", hidden_elems_per_lane,
                " (supported: 2,128,160,208,256 i.e. hidden_dim in {64,4096,5120,6656,8192})");
    }
#undef QBCLERP_VDELAYED_DISPATCH

    return {m_partial, l_partial, u_h_partial};
}

// Thin wrapper around qbclerp_vdelayed_reduce_kernel, taking externally-
// assembled (m, l, u_h) partials -- the runtime integration uses this to
// fold the current decode token in as one extra "split" (its trivial
// single-token state: m=score_cur, l=1, u_h=h_cur) before calling this, the
// same pattern qbclerp_phase3b_attention_with_projected_current uses.
torch::Tensor qbclerp_vdelayed_reduce_cuda(
    torch::Tensor m_partial,
    torch::Tensor l_partial,
    torch::Tensor u_h_partial,
    int64_t num_heads) {
    CHECK_INPUT(m_partial);
    CHECK_INPUT(l_partial);
    CHECK_INPUT(u_h_partial);
    CHECK_DTYPE(m_partial, torch::kFloat32);
    CHECK_DTYPE(l_partial, torch::kFloat32);
    CHECK_DTYPE(u_h_partial, torch::kFloat32);
    TORCH_CHECK(m_partial.dim() == 3 && m_partial.size(1) == num_heads, "m_partial must be [B, num_heads, num_splits]");
    TORCH_CHECK(l_partial.sizes() == m_partial.sizes(), "l_partial shape must match m_partial");
    const int64_t batch_size = m_partial.size(0);
    const int64_t num_splits = m_partial.size(2);
    TORCH_CHECK(
        u_h_partial.dim() == 4 && u_h_partial.size(0) == batch_size && u_h_partial.size(1) == num_heads
            && u_h_partial.size(2) == num_splits,
        "u_h_partial must be [B, num_heads, num_splits, hidden_dim]");
    const int64_t hidden_dim = u_h_partial.size(3);

    const auto fp32_options = torch::TensorOptions().dtype(torch::kFloat32).device(m_partial.device());
    auto output = torch::empty({batch_size, num_heads, hidden_dim}, fp32_options);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(m_partial));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 reduce_grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(num_heads), 1);
    dim3 reduce_block(static_cast<unsigned int>(std::min<int64_t>(hidden_dim, 256)), 1, 1);
    qbclerp_vdelayed_reduce_kernel<<<reduce_grid, reduce_block, 0, stream>>>(
        m_partial.data_ptr<float>(), l_partial.data_ptr<float>(), u_h_partial.data_ptr<float>(),
        static_cast<int>(num_splits), static_cast<int>(hidden_dim), static_cast<int>(num_heads),
        output.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
