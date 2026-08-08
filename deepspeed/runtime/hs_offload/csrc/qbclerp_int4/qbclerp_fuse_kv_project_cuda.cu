#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>

#include "qbclerp_layout.cuh"

namespace wmma = nvcuda::wmma;

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dtype) TORCH_CHECK((x).scalar_type() == (dtype), #x " has unexpected dtype")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

namespace {

constexpr int kWmmaTile = 16;

// Phase 2 fuse_kv (§3.2): one kernel fuses INT4 dequant + LERP reconstruction
// (or, for tail/current tokens, a plain fp16 passthrough) with the KV
// projection GEMM. The reconstructed hidden tile `H[block_tokens, hidden_dim]`
// lives only in shared memory/registers -- it is never written back to global
// memory. Only the projected K/V tiles are written to global (fp32 here;
// RoPE + the fp16 cast happen afterwards on the host side, post-projection,
// matching the rebuild path's ordering -- see §7.2).
//
// The projection GEMM (`H[64,D] @ W[D,D_kv]`) uses tensor cores via the CUDA
// C++ wmma API (fp16 x fp16 -> fp32 accumulate, 16x16x16 fragments); decode
// attention itself stays off tensor cores (§4) and is handled separately by
// the existing triton `chunked_decode_attention_kernel`.
__global__ void qbclerp_fuse_kv_project_kernel(
    QBCLERPArenaPtrs ptrs,
    QBCLERPPolicy policy,
    QBCLERPLayerInfo info,
    const bool is_compressed,
    const __half* __restrict__ raw_hidden,
    const int raw_len,
    const int64_t* __restrict__ valid_lens,
    const __half* __restrict__ weight_k,
    const __half* __restrict__ weight_v,
    const int dkv,
    float* __restrict__ k_out,
    float* __restrict__ v_out) {
    extern __shared__ unsigned char smem_raw[];
    __half* H_smem = reinterpret_cast<__half*>(smem_raw);  // [block_tokens, hidden_dim]

    const int block_idx = blockIdx.x;
    const int num_blocks = gridDim.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;
    const int block_tokens = policy.block_tokens;
    const int hidden_dim = policy.hidden_dim;
    const int64_t valid_len = valid_lens[b];

    const int total_elems = block_tokens * hidden_dim;
    for (int idx = tid; idx < total_elems; idx += num_threads) {
        const int local_token = idx / hidden_dim;
        const int h = idx - local_token * hidden_dim;
        float value = 0.0f;
        if (local_token < valid_len) {
            if (is_compressed) {
                value = qbclerp_load_hidden(ptrs, policy, info, b, block_idx, local_token, h);
            } else {
                value = __half2float(
                    raw_hidden[(static_cast<int64_t>(b) * raw_len + local_token) * hidden_dim + h]);
            }
        }
        H_smem[idx] = __float2half_rn(value);
    }
    __syncthreads();

    const int warp_id = tid / 32;
    const int num_warps = num_threads / 32;
    const int m_tiles = block_tokens / kWmmaTile;
    const int n_tiles = dkv / kWmmaTile;
    const int k_tiles = hidden_dim / kWmmaTile;
    const int64_t row_base_for_block = static_cast<int64_t>(block_idx) * block_tokens;
    const int64_t batch_row_stride = static_cast<int64_t>(num_blocks) * block_tokens;

    for (int m_tile = warp_id; m_tile < m_tiles; m_tile += num_warps) {
        for (int n_tile = 0; n_tile < n_tiles; ++n_tile) {
            wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float> acc_k;
            wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float> acc_v;
            wmma::fill_fragment(acc_k, 0.0f);
            wmma::fill_fragment(acc_v, 0.0f);

            for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
                wmma::fragment<wmma::matrix_a, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> bk_frag;
                wmma::fragment<wmma::matrix_b, kWmmaTile, kWmmaTile, kWmmaTile, half, wmma::row_major> bv_frag;
                wmma::load_matrix_sync(
                    a_frag, H_smem + (m_tile * kWmmaTile) * hidden_dim + k_tile * kWmmaTile, hidden_dim);
                wmma::load_matrix_sync(
                    bk_frag, weight_k + (k_tile * kWmmaTile) * dkv + n_tile * kWmmaTile, dkv);
                wmma::load_matrix_sync(
                    bv_frag, weight_v + (k_tile * kWmmaTile) * dkv + n_tile * kWmmaTile, dkv);
                wmma::mma_sync(acc_k, a_frag, bk_frag, acc_k);
                wmma::mma_sync(acc_v, a_frag, bv_frag, acc_v);
            }

            const int64_t row_base = static_cast<int64_t>(b) * batch_row_stride + row_base_for_block + m_tile * kWmmaTile;
            float* k_dst = k_out + row_base * dkv + n_tile * kWmmaTile;
            float* v_dst = v_out + row_base * dkv + n_tile * kWmmaTile;
            wmma::store_matrix_sync(k_dst, acc_k, dkv, wmma::mem_row_major);
            wmma::store_matrix_sync(v_dst, acc_v, dkv, wmma::mem_row_major);
        }
    }
}

} // namespace

std::vector<torch::Tensor> qbclerp_fuse_kv_project_cuda(
    torch::Tensor anchor_q4,
    torch::Tensor anchor_scale,
    torch::Tensor anchor_min,
    torch::Tensor curve_q4,
    torch::Tensor curve_scale,
    torch::Tensor curve_min,
    torch::Tensor raw_hidden,
    torch::Tensor valid_lens,
    torch::Tensor weight_k_gemm,
    torch::Tensor weight_v_gemm,
    int64_t batch_size,
    int64_t block_tokens,
    int64_t hidden_dim,
    int64_t quant_group_size,
    int64_t num_anchor_slots,
    int64_t num_segments,
    int64_t num_blocks,
    bool is_compressed,
    int64_t is_anchor,
    int64_t anchor_slot,
    int64_t segment_id,
    int64_t left_anchor_slot,
    int64_t right_anchor_slot,
    double alpha,
    double gamma) {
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
    CHECK_INPUT(valid_lens);
    CHECK_DTYPE(valid_lens, torch::kInt64);
    CHECK_INPUT(weight_k_gemm);
    CHECK_INPUT(weight_v_gemm);
    CHECK_DTYPE(weight_k_gemm, torch::kFloat16);
    CHECK_DTYPE(weight_v_gemm, torch::kFloat16);

    TORCH_CHECK(block_tokens > 0 && (block_tokens % kWmmaTile) == 0, "block_tokens must be a positive multiple of 16");
    TORCH_CHECK(hidden_dim > 0 && (hidden_dim % kWmmaTile) == 0, "hidden_dim must be a positive multiple of 16");
    TORCH_CHECK(weight_k_gemm.dim() == 2 && weight_k_gemm.size(0) == hidden_dim, "weight_k_gemm must be [hidden_dim, D_kv]");
    TORCH_CHECK(weight_v_gemm.sizes() == weight_k_gemm.sizes(), "weight_v_gemm shape must match weight_k_gemm");
    const int64_t dkv = weight_k_gemm.size(1);
    TORCH_CHECK((dkv % kWmmaTile) == 0, "D_kv (num_key_value_heads * head_dim) must be a multiple of 16");
    TORCH_CHECK(valid_lens.dim() == 1 && valid_lens.size(0) == batch_size, "valid_lens must be [B]");
    if (!is_compressed) {
        TORCH_CHECK(raw_hidden.dim() == 3 && raw_hidden.size(0) == batch_size && raw_hidden.size(2) == hidden_dim, "raw_hidden must be [B, raw_len, hidden_dim]");
        TORCH_CHECK(num_blocks == 1, "raw (tail/current) fuse_kv calls must cover exactly one pseudo-block");
    }

    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(weight_k_gemm.device());
    auto k_out = torch::empty({batch_size, num_blocks * block_tokens, dkv}, options);
    auto v_out = torch::empty({batch_size, num_blocks * block_tokens, dkv}, options);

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
    dim3 grid(static_cast<unsigned int>(num_blocks), static_cast<unsigned int>(batch_size), 1);
    dim3 block(128, 1, 1);
    const size_t smem_bytes = static_cast<size_t>(block_tokens) * static_cast<size_t>(hidden_dim) * sizeof(__half);

    qbclerp_fuse_kv_project_kernel<<<grid, block, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        ptrs,
        policy,
        info,
        is_compressed,
        raw_hidden.numel() == 0 ? nullptr : reinterpret_cast<const __half*>(raw_hidden.data_ptr<at::Half>()),
        static_cast<int>(raw_hidden.size(1)),
        valid_lens.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(weight_k_gemm.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight_v_gemm.data_ptr<at::Half>()),
        static_cast<int>(dkv),
        k_out.data_ptr<float>(),
        v_out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {k_out, v_out};
}
