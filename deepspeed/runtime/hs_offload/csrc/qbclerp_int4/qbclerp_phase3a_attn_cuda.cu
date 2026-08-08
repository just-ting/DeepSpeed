#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "qbclerp_layout.cuh"

namespace wmma = nvcuda::wmma;

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has unexpected dtype")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

namespace {

constexpr int kWmmaTile = 16;
constexpr int kMaxHeadDim = 256;

__device__ __forceinline__ float load_half(const __half* p, int64_t idx) { return __half2float(p[idx]); }

// Phase 3a (§3.3): one block per (batch, kv_head). Hidden is K-dim tiled
// (K_TILE == kWmmaTile == 16, the minimal/required granularity, §3.3's
// "tiling 兩個必踩坑" #2) so only `H[block_tokens, 16]` ever sits in smem --
// the reduction loop (`k_tile`) is outer, the projection's N loop (`n`, sized
// to `head_dim/16 = N_TILES`, NOT `D_kv/16`, per pitfall #1) is inner, and
// `acc_k`/`acc_v`'s N_TILES fragments live in registers across the *entire*
// k_tile loop. N_TILES is a template parameter (not a padded static cap) so
// the accumulator footprint scales with head_dim only, never with hidden_dim
// or D_kv -- this is what keeps register usage bounded regardless of model
// size (§3.3's whole point of restricting the GEMM's N to head_dim).
//
// The projected K_tile/V_tile (fp32) are store_matrix_sync'd to *shared*
// memory (never global, and never read directly out of a wmma fragment --
// fragment element layout is architecture-specific). RoPE is then applied
// in-kernel directly on the smem K_tile (§2.4, post-projection). Finally,
// online-softmax attention update against this KV block runs as a plain FMA
// loop (no tensor core, §4): one thread per local q_head sharing this
// kv_head, persisting (m, l, out) in registers across the whole serial KV
// block loop (no split-K in 3a).
template <int N_TILES>
__global__ void qbclerp_phase3a_attn_kernel(
    QBCLERPArenaPtrs ptrs,
    QBCLERPPolicy policy,
    QBCLERPLayerInfo info,
    const int num_compressed_blocks,
    const __half* __restrict__ raw_hidden,       // [B, block_tokens, hidden_dim], tail+current padded to block_tokens
    const int64_t* __restrict__ raw_valid_len,   // [B]
    const __half* __restrict__ weight_k,         // [hidden_dim, D_kv], row-major
    const __half* __restrict__ weight_v,
    const int dkv,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const __half* __restrict__ query_rope,       // [B, num_heads, head_dim], not pre-scaled
    const __half* __restrict__ cos,              // [rope_seq_len, head_dim]
    const __half* __restrict__ sin,
    const int rope_seq_len,
    const int64_t* __restrict__ token_positions, // [B, max_seq_len], or nullptr -> token_pos = global token index
    const int max_seq_len,
    const float scale,
    __half* __restrict__ output                  // [B, num_heads, head_dim]
) {
    extern __shared__ unsigned char smem_raw[];
    const int block_tokens = policy.block_tokens;
    const int hidden_dim = policy.hidden_dim;

    __half* H_slab = reinterpret_cast<__half*>(smem_raw);                                   // [block_tokens, kWmmaTile]
    float* K_tile = reinterpret_cast<float*>(smem_raw + block_tokens * kWmmaTile * sizeof(__half));  // [block_tokens, head_dim]
    float* V_tile = K_tile + static_cast<size_t>(block_tokens) * head_dim;                   // [block_tokens, head_dim]

    const int b = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;
    const int warp_id = tid / 32;
    const int m_tiles = block_tokens / kWmmaTile;
    const int num_k_tiles = hidden_dim / kWmmaTile;
    const int kv_group_size = num_heads / num_kv_heads;
    const int encoded_len = num_compressed_blocks * block_tokens;
    const int total_kv_blocks = num_compressed_blocks + 1;  // +1: combined tail+current raw block (§1.2)

    const bool is_attn_thread = tid < kv_group_size;
    const int q_head = kv_head * kv_group_size + tid;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    // Sized exactly to this instantiation's head_dim (N_TILES*16), not a
    // padded kMaxHeadDim -- this is the same accumulator-bloat trap as the
    // K/V fragment arrays (§3.3 pitfall #1); `head_dim == N_TILES*16` always
    // holds by construction (the host dispatch table only ever launches
    // template<N_TILES> with head_dim == N_TILES*16). Loop bounds below
    // intentionally stay on the runtime `head_dim` param, not a forced
    // compile-time unroll -- empirically ptxas keeps this in 253 registers
    // with zero spilling that way; forcing a fully-unrolled compile-time
    // bound here made ptxas spill instead (255 regs + ~300B spill), so don't
    // "optimize" this further without re-checking -Xptxas -v.
    float out_i[N_TILES * kWmmaTile];
    if (is_attn_thread) {
        for (int d = 0; d < head_dim; ++d) out_i[d] = 0.0f;
    }

    for (int kv_block = 0; kv_block < total_kv_blocks; ++kv_block) {
        const bool is_compressed = kv_block < num_compressed_blocks;
        const int valid_len = is_compressed ? block_tokens : static_cast<int>(raw_valid_len[b]);
        const int token_base = is_compressed ? kv_block * block_tokens : encoded_len;

        wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float> acc_k[N_TILES];
        wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float> acc_v[N_TILES];
        for (int n = 0; n < N_TILES; ++n) {
            wmma::fill_fragment(acc_k[n], 0.0f);
            wmma::fill_fragment(acc_v[n], 0.0f);
        }

        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            const int h_base = k_tile * kWmmaTile;
            for (int idx = tid; idx < block_tokens * kWmmaTile; idx += num_threads) {
                const int local_token = idx / kWmmaTile;
                const int h_off = idx - local_token * kWmmaTile;
                const int h = h_base + h_off;
                float value = 0.0f;
                if (local_token < valid_len) {
                    value = is_compressed
                        ? qbclerp_load_hidden(ptrs, policy, info, b, kv_block, local_token, h)
                        : __half2float(raw_hidden[(static_cast<int64_t>(b) * block_tokens + local_token) * hidden_dim + h]);
                }
                H_slab[idx] = __float2half_rn(value);
            }
            __syncthreads();

            if (warp_id < m_tiles) {
                wmma::fragment<wmma::matrix_a, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, H_slab + (warp_id * kWmmaTile) * kWmmaTile, kWmmaTile);
                for (int n = 0; n < N_TILES; ++n) {
                    const int64_t col_base = static_cast<int64_t>(kv_head) * head_dim + n * kWmmaTile;
                    wmma::fragment<wmma::matrix_b, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> bk_frag, bv_frag;
                    wmma::load_matrix_sync(bk_frag, weight_k + static_cast<int64_t>(h_base) * dkv + col_base, dkv);
                    wmma::load_matrix_sync(bv_frag, weight_v + static_cast<int64_t>(h_base) * dkv + col_base, dkv);
                    wmma::mma_sync(acc_k[n], a_frag, bk_frag, acc_k[n]);
                    wmma::mma_sync(acc_v[n], a_frag, bv_frag, acc_v[n]);
                }
            }
            __syncthreads();  // H_slab is about to be overwritten by the next k_tile
        }

        if (warp_id < m_tiles) {
            for (int n = 0; n < N_TILES; ++n) {
                float* k_dst = K_tile + (warp_id * kWmmaTile) * head_dim + n * kWmmaTile;
                float* v_dst = V_tile + (warp_id * kWmmaTile) * head_dim + n * kWmmaTile;
                wmma::store_matrix_sync(k_dst, acc_k[n], head_dim, wmma::mem_row_major);
                wmma::store_matrix_sync(v_dst, acc_v[n], head_dim, wmma::mem_row_major);
            }
        }
        __syncthreads();

        const int half_dim = head_dim / 2;
        for (int idx = tid; idx < block_tokens * half_dim; idx += num_threads) {
            const int local_token = idx / half_dim;
            const int d = idx - local_token * half_dim;
            if (local_token >= valid_len) continue;
            // §2.4 / a real (possibly left-padded) decode batch: the token's
            // RoPE position is NOT simply its index in the past sequence --
            // it must come from the model's own position_ids (token_positions),
            // exactly like ash_fused_attn_ref. Falls back to the raw global
            // index only when no token_positions is supplied (token_positions
            // is null), which is what the toy/real-D pytest fixtures exercise.
            const int global_token = token_base + local_token;
            const int token_pos = (token_positions != nullptr)
                ? static_cast<int>(token_positions[static_cast<int64_t>(b) * max_seq_len + global_token])
                : global_token;
            if (token_pos < 0 || token_pos >= rope_seq_len) continue;
            float* row = K_tile + static_cast<size_t>(local_token) * head_dim;
            const float k0 = row[d];
            const float k1 = row[d + half_dim];
            const float c0 = load_half(cos, static_cast<int64_t>(token_pos) * head_dim + d);
            const float s0 = load_half(sin, static_cast<int64_t>(token_pos) * head_dim + d);
            const float c1 = load_half(cos, static_cast<int64_t>(token_pos) * head_dim + d + half_dim);
            const float s1 = load_half(sin, static_cast<int64_t>(token_pos) * head_dim + d + half_dim);
            row[d] = k0 * c0 - k1 * s0;
            row[d + half_dim] = k1 * c1 + k0 * s1;
        }
        __syncthreads();

        if (is_attn_thread) {
            for (int local_token = 0; local_token < valid_len; ++local_token) {
                const float* k_row = K_tile + static_cast<size_t>(local_token) * head_dim;
                const float* v_row = V_tile + static_cast<size_t>(local_token) * head_dim;
                float score = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    const float q = load_half(query_rope, (static_cast<int64_t>(b) * num_heads + q_head) * head_dim + d);
                    score += q * k_row[d];
                }
                score *= scale;
                const float m_new = fmaxf(m_i, score);
                const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
                const float p = expf(score - m_new);
                for (int d = 0; d < head_dim; ++d) {
                    out_i[d] = out_i[d] * alpha + p * v_row[d];
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        __syncthreads();  // H_slab/K_tile/V_tile are about to be reused by the next kv_block
    }

    if (is_attn_thread) {
        for (int d = 0; d < head_dim; ++d) {
            const float value = (l_i > 0.0f) ? (out_i[d] / l_i) : 0.0f;
            output[(static_cast<int64_t>(b) * num_heads + q_head) * head_dim + d] = __float2half_rn(value);
        }
    }
}

template <int N_TILES>
void launch_phase3a(
    QBCLERPArenaPtrs ptrs,
    QBCLERPPolicy policy,
    QBCLERPLayerInfo info,
    int num_compressed_blocks,
    const __half* raw_hidden,
    const int64_t* raw_valid_len,
    const __half* weight_k,
    const __half* weight_v,
    int dkv,
    int head_dim,
    int num_heads,
    int num_kv_heads,
    const __half* query_rope,
    const __half* cos,
    const __half* sin,
    int rope_seq_len,
    const int64_t* token_positions,
    int max_seq_len,
    float scale,
    __half* output,
    int batch_size,
    size_t smem_bytes,
    cudaStream_t stream) {
    auto* kernel = &qbclerp_phase3a_attn_kernel<N_TILES>;
    if (smem_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    dim3 grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(num_kv_heads), 1);
    dim3 block(128, 1, 1);
    kernel<<<grid, block, smem_bytes, stream>>>(
        ptrs, policy, info, num_compressed_blocks, raw_hidden, raw_valid_len, weight_k, weight_v,
        dkv, head_dim, num_heads, num_kv_heads, query_rope, cos, sin, rope_seq_len,
        token_positions, max_seq_len, scale, output);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

torch::Tensor qbclerp_phase3a_attn_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor raw_valid_len,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    torch::Tensor query_states,
    torch::Tensor cos,
    torch::Tensor sin,
    torch::Tensor token_positions,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_compressed_blocks,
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
    double scale) {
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
    CHECK_INPUT(raw_hidden);
    CHECK_DTYPE(raw_hidden, torch::kFloat16);
    CHECK_INPUT(raw_valid_len);
    CHECK_DTYPE(raw_valid_len, torch::kInt64);
    CHECK_INPUT(weight_k_gemm);
    CHECK_INPUT(weight_v_gemm);
    CHECK_DTYPE(weight_k_gemm, torch::kFloat16);
    CHECK_DTYPE(weight_v_gemm, torch::kFloat16);
    CHECK_INPUT(query_states);
    CHECK_DTYPE(query_states, torch::kFloat16);
    CHECK_INPUT(cos);
    CHECK_INPUT(sin);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);
    if (token_positions.numel() > 0) {
        CHECK_INPUT(token_positions);
        CHECK_DTYPE(token_positions, torch::kInt64);
        TORCH_CHECK(token_positions.dim() == 2 && token_positions.size(0) == batch_size, "token_positions must be [B, max_seq_len]");
    }

    TORCH_CHECK(block_tokens > 0 && (block_tokens % kWmmaTile) == 0, "block_tokens must be a positive multiple of 16");
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % kWmmaTile) == 0, "hidden_dim must be a positive multiple of 16");
    TORCH_CHECK(head_dim > 0 && (head_dim % kWmmaTile) == 0, "head_dim must be a positive multiple of 16");
    TORCH_CHECK(head_dim <= kMaxHeadDim, "head_dim must be <= ", kMaxHeadDim);
    TORCH_CHECK(num_heads > 0 && num_key_value_heads > 0 && (num_heads % num_key_value_heads) == 0, "invalid GQA head counts");
    TORCH_CHECK((num_heads / num_key_value_heads) <= 128, "kv_group_size must fit in one block's threads (<=128)");
    TORCH_CHECK(weight_k_gemm.dim() == 2 && weight_k_gemm.size(0) == hidden_dim, "weight_k_gemm must be [hidden_dim, D_kv]");
    TORCH_CHECK(weight_v_gemm.sizes() == weight_k_gemm.sizes(), "weight_v_gemm shape must match weight_k_gemm");
    const int64_t dkv = weight_k_gemm.size(1);
    TORCH_CHECK((dkv % kWmmaTile) == 0, "D_kv must be a multiple of 16");
    TORCH_CHECK(raw_valid_len.dim() == 1 && raw_valid_len.size(0) == batch_size, "raw_valid_len must be [B]");
    TORCH_CHECK(raw_hidden.dim() == 3 && raw_hidden.size(0) == batch_size && raw_hidden.size(1) == block_tokens && raw_hidden.size(2) == hidden_dim, "raw_hidden must be [B, block_tokens, hidden_dim]");
    TORCH_CHECK(query_states.dim() == 3 && query_states.size(0) == batch_size && query_states.size(1) == num_heads && query_states.size(2) == head_dim, "query_states must be [B, num_heads, head_dim]");

    const int n_tiles = static_cast<int>(head_dim / kWmmaTile);

    const auto options = torch::TensorOptions().dtype(torch::kFloat16).device(weight_k_gemm.device());
    auto output = torch::empty({batch_size, num_heads, head_dim}, options);

    QBCLERPPolicy policy;
    policy.batch_size = static_cast<int>(batch_size);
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

    QBCLERPArenaPtrs ptrs;
    ptrs.anchor_q4 = anchor_q4.data_ptr<uint8_t>();
    ptrs.anchor_scale = reinterpret_cast<const __half*>(anchor_scale.data_ptr<at::Half>());
    ptrs.anchor_min = reinterpret_cast<const __half*>(anchor_min.data_ptr<at::Half>());
    ptrs.curve_q4 = curve_q4.numel() == 0 ? nullptr : curve_q4.data_ptr<uint8_t>();
    ptrs.curve_scale = curve_scale.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(curve_scale.data_ptr<at::Half>());
    ptrs.curve_min = curve_min.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(curve_min.data_ptr<at::Half>());

    const at::cuda::OptionalCUDAGuard device_guard(device_of(weight_k_gemm));
    const size_t smem_bytes = static_cast<size_t>(block_tokens) * kWmmaTile * sizeof(__half)
        + 2 * static_cast<size_t>(block_tokens) * static_cast<size_t>(head_dim) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream();

    const __half* raw_hidden_ptr = reinterpret_cast<const __half*>(raw_hidden.data_ptr<at::Half>());
    const __half* weight_k_ptr = reinterpret_cast<const __half*>(weight_k_gemm.data_ptr<at::Half>());
    const __half* weight_v_ptr = reinterpret_cast<const __half*>(weight_v_gemm.data_ptr<at::Half>());
    const __half* query_ptr = reinterpret_cast<const __half*>(query_states.data_ptr<at::Half>());
    const __half* cos_ptr = reinterpret_cast<const __half*>(cos.data_ptr<at::Half>());
    const __half* sin_ptr = reinterpret_cast<const __half*>(sin.data_ptr<at::Half>());
    __half* output_ptr = reinterpret_cast<__half*>(output.data_ptr<at::Half>());
    const int64_t* token_positions_ptr = token_positions.numel() == 0 ? nullptr : token_positions.data_ptr<int64_t>();
    const int max_seq_len = token_positions.numel() == 0 ? 0 : static_cast<int>(token_positions.size(1));

#define QBCLERP_PHASE3A_DISPATCH(NT) \
    case NT: \
        launch_phase3a<NT>(ptrs, policy, info, static_cast<int>(num_compressed_blocks), raw_hidden_ptr, \
            raw_valid_len.data_ptr<int64_t>(), weight_k_ptr, weight_v_ptr, static_cast<int>(dkv), \
            static_cast<int>(head_dim), static_cast<int>(num_heads), static_cast<int>(num_key_value_heads), \
            query_ptr, cos_ptr, sin_ptr, static_cast<int>(cos.size(0)), token_positions_ptr, max_seq_len, \
            static_cast<float>(scale), output_ptr, static_cast<int>(batch_size), smem_bytes, stream); \
        break;

    switch (n_tiles) {
        QBCLERP_PHASE3A_DISPATCH(1)
        QBCLERP_PHASE3A_DISPATCH(2)
        QBCLERP_PHASE3A_DISPATCH(4)
        QBCLERP_PHASE3A_DISPATCH(8)
        QBCLERP_PHASE3A_DISPATCH(16)
        default:
            TORCH_CHECK(false, "[QBCLERPPhase3a] unsupported head_dim/16 = ", n_tiles, " (supported: 1,2,4,8,16)");
    }
#undef QBCLERP_PHASE3A_DISPATCH

    return output;
}
