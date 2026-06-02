#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>

#include <cstdint>
#include <tuple>

namespace py = pybind11;

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, t) TORCH_CHECK((x).scalar_type() == (t), #x " has wrong dtype")

namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ uint8_t unpack_uint2_code(
    const uint8_t packed_byte,
    const int dim_mod4
) {
    // Python packing:
    // dim 4*j+0 -> bits 7:6
    // dim 4*j+1 -> bits 5:4
    // dim 4*j+2 -> bits 3:2
    // dim 4*j+3 -> bits 1:0
    const int shift = 6 - 2 * dim_mod4;
    return static_cast<uint8_t>((packed_byte >> shift) & 0x03u);
}

__global__ void grouped_asym_int2_dequant_body_kernel(
    const uint8_t* __restrict__ payload,
    __half* __restrict__ out,
    int chunk_tokens,
    int hidden_dim,
    int group_size,
    int num_groups,
    int outlier_k,
    int64_t scale_bytes_len,
    int64_t min_bytes_len,
    int64_t idx_bytes_len,
    int64_t val_bytes_len
) {
    const int64_t n =
        static_cast<int64_t>(chunk_tokens) * static_cast<int64_t>(hidden_dim);

    const int64_t linear =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (linear >= n) {
        return;
    }

    const int token = static_cast<int>(linear / hidden_dim);
    const int dim = static_cast<int>(
        linear - static_cast<int64_t>(token) * hidden_dim
    );

    const int group = dim / group_size;
    const int packed_col = dim >> 2;
    const int dim_mod4 = dim & 3;

    const uint8_t* scale_base = payload;
    const uint8_t* min_base = payload + scale_bytes_len;
    const uint8_t* idx_base = min_base + min_bytes_len;
    const uint8_t* val_base = idx_base + idx_bytes_len;
    const uint8_t* packed_base = val_base + val_bytes_len;

    const __half* scale_ptr = reinterpret_cast<const __half*>(scale_base);
    const __half* min_ptr = reinterpret_cast<const __half*>(min_base);

    const int group_offset = token * num_groups + group;

    const uint8_t packed_byte =
        packed_base[
            static_cast<int64_t>(token) * (hidden_dim >> 2) + packed_col
        ];

    const uint8_t q = unpack_uint2_code(packed_byte, dim_mod4);

    const __half scale_h = scale_ptr[group_offset];
    const __half min_h = min_ptr[group_offset];
    const __half q_h = __int2half_rn(static_cast<int>(q));
    // Match PyTorch fp16 elementwise path more closely:
    // tmp = q_h * scale_h, rounded to fp16
    // out = tmp + min_h, rounded to fp16
    const __half tmp_h = __hmul(q_h, scale_h);
    const __half value_h = __hadd(tmp_h, min_h);

    out[linear] = value_h;
}

__global__ void grouped_asym_int2_scatter_outliers_kernel(
    const uint8_t* __restrict__ payload,
    __half* __restrict__ out,
    int chunk_tokens,
    int hidden_dim,
    int outlier_k,
    int64_t scale_bytes_len,
    int64_t min_bytes_len,
    int64_t idx_bytes_len
) {
    const int64_t n =
        static_cast<int64_t>(chunk_tokens) * static_cast<int64_t>(outlier_k);

    const int64_t linear =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (linear >= n) {
        return;
    }

    const int token = static_cast<int>(linear / outlier_k);
    const int k = static_cast<int>(
        linear - static_cast<int64_t>(token) * outlier_k
    );

    const uint8_t* min_base = payload + scale_bytes_len;
    const uint8_t* idx_base = min_base + min_bytes_len;
    const uint8_t* val_base = idx_base + idx_bytes_len;

    const int16_t* idx_ptr = reinterpret_cast<const int16_t*>(idx_base);
    const __half* val_ptr = reinterpret_cast<const __half*>(val_base);

    const int dim =
        static_cast<int>(idx_ptr[static_cast<int64_t>(token) * outlier_k + k]);

    if (dim >= 0 && dim < hidden_dim) {
        out[static_cast<int64_t>(token) * hidden_dim + dim] =
            val_ptr[static_cast<int64_t>(token) * outlier_k + k];
    }
}

void validate_args(
    const torch::Tensor& payload,
    int64_t chunk_tokens,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k
) {
    CHECK_CUDA(payload);
    CHECK_CONTIGUOUS(payload);
    CHECK_DTYPE(payload, torch::kUInt8);

    TORCH_CHECK(chunk_tokens > 0, "chunk_tokens must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(group_size > 0, "group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");

    TORCH_CHECK(
        hidden_dim % 4 == 0,
        "hidden_dim must be divisible by 4"
    );

    TORCH_CHECK(
        hidden_dim % group_size == 0,
        "hidden_dim must be divisible by group_size"
    );

    TORCH_CHECK(
        outlier_k <= hidden_dim,
        "outlier_k must be <= hidden_dim"
    );

    const int64_t num_groups = hidden_dim / group_size;

    const int64_t scale_bytes_len = chunk_tokens * num_groups * 2;
    const int64_t min_bytes_len = chunk_tokens * num_groups * 2;
    const int64_t idx_bytes_len = chunk_tokens * outlier_k * 2;
    const int64_t val_bytes_len = chunk_tokens * outlier_k * 2;
    const int64_t packed_bytes_len = chunk_tokens * (hidden_dim / 4);

    const int64_t expected =
        scale_bytes_len +
        min_bytes_len +
        idx_bytes_len +
        val_bytes_len +
        packed_bytes_len;

    TORCH_CHECK(
        payload.numel() >= expected,
        "payload is too short for grouped_asym_int2_outlier layout: got ",
        payload.numel(),
        ", expected at least ",
        expected
    );
}

void launch_decode(
    const torch::Tensor& payload,
    const torch::Tensor& out,
    int64_t chunk_tokens_i64,
    int64_t hidden_dim_i64,
    int64_t group_size_i64,
    int64_t outlier_k_i64
) {
    validate_args(
        payload,
        chunk_tokens_i64,
        hidden_dim_i64,
        group_size_i64,
        outlier_k_i64
    );

    CHECK_CUDA(out);
    CHECK_CONTIGUOUS(out);
    CHECK_DTYPE(out, torch::kFloat16);

    TORCH_CHECK(
        out.dim() == 2,
        "out must be 2D [chunk_tokens, hidden_dim]"
    );

    TORCH_CHECK(
        out.size(0) == chunk_tokens_i64,
        "out.size(0) mismatch"
    );

    TORCH_CHECK(
        out.size(1) == hidden_dim_i64,
        "out.size(1) mismatch"
    );

    TORCH_CHECK(
        payload.get_device() == out.get_device(),
        "payload and out must be on the same CUDA device"
    );

    const c10::cuda::CUDAGuard device_guard(payload.device());

    const int chunk_tokens = static_cast<int>(chunk_tokens_i64);
    const int hidden_dim = static_cast<int>(hidden_dim_i64);
    const int group_size = static_cast<int>(group_size_i64);
    const int outlier_k = static_cast<int>(outlier_k_i64);
    const int num_groups = hidden_dim / group_size;

    const int64_t scale_bytes_len =
        chunk_tokens_i64 * static_cast<int64_t>(num_groups) * 2;

    const int64_t min_bytes_len =
        chunk_tokens_i64 * static_cast<int64_t>(num_groups) * 2;

    const int64_t idx_bytes_len =
        chunk_tokens_i64 * outlier_k_i64 * 2;

    const int64_t val_bytes_len =
        chunk_tokens_i64 * outlier_k_i64 * 2;

    const uint8_t* payload_ptr = payload.data_ptr<uint8_t>();
    __half* out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload.get_device());

    const int64_t body_elems = chunk_tokens_i64 * hidden_dim_i64;

    const dim3 body_grid(
        static_cast<unsigned int>((body_elems + THREADS - 1) / THREADS)
    );

    grouped_asym_int2_dequant_body_kernel<<<body_grid, THREADS, 0, stream>>>(
        payload_ptr,
        out_ptr,
        chunk_tokens,
        hidden_dim,
        group_size,
        num_groups,
        outlier_k,
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (outlier_k > 0) {
        const int64_t outlier_elems = chunk_tokens_i64 * outlier_k_i64;

        const dim3 outlier_grid(
            static_cast<unsigned int>(
                (outlier_elems + THREADS - 1) / THREADS
            )
        );

        grouped_asym_int2_scatter_outliers_kernel<<<
            outlier_grid,
            THREADS,
            0,
            stream
        >>>(
            payload_ptr,
            out_ptr,
            chunk_tokens,
            hidden_dim,
            outlier_k,
            scale_bytes_len,
            min_bytes_len,
            idx_bytes_len
        );

        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

torch::Tensor grouped_asym_int2_outlier_decode_cuda(
    torch::Tensor payload,
    int64_t chunk_tokens,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k
) {
    validate_args(payload, chunk_tokens, hidden_dim, group_size, outlier_k);

    const c10::cuda::CUDAGuard device_guard(payload.device());

    auto out = torch::empty(
        {chunk_tokens, hidden_dim},
        torch::TensorOptions()
            .dtype(torch::kFloat16)
            .device(payload.device())
    );

    launch_decode(
        payload,
        out,
        chunk_tokens,
        hidden_dim,
        group_size,
        outlier_k
    );

    return out;
}

void grouped_asym_int2_outlier_decode_into_cuda(
    torch::Tensor payload,
    torch::Tensor out,
    int64_t chunk_tokens,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k
) {
    launch_decode(
        payload,
        out,
        chunk_tokens,
        hidden_dim,
        group_size,
        outlier_k
    );
}

namespace {

constexpr int M3_SCORE_THREADS = 256;

__device__ __forceinline__ uint8_t m3_unpack_uint2_code(
    const uint8_t packed_byte,
    const int dim_mod4
) {
    const int shift = 6 - 2 * dim_mod4;
    return static_cast<uint8_t>((packed_byte >> shift) & 0x03u);
}

__device__ __forceinline__ uint32_t m4_pack_q2_u8x4_and_sum(
    const uint8_t q2_packed,
    int* qsum
) {
    const uint32_t q2_0 = static_cast<uint32_t>(m3_unpack_uint2_code(q2_packed, 0));
    const uint32_t q2_1 = static_cast<uint32_t>(m3_unpack_uint2_code(q2_packed, 1));
    const uint32_t q2_2 = static_cast<uint32_t>(m3_unpack_uint2_code(q2_packed, 2));
    const uint32_t q2_3 = static_cast<uint32_t>(m3_unpack_uint2_code(q2_packed, 3));

    *qsum = static_cast<int>(q2_0 + q2_1 + q2_2 + q2_3);
    return q2_0 | (q2_1 << 8) | (q2_2 << 16) | (q2_3 << 24);
}

__device__ __forceinline__ uint32_t m4_pack_w4_u8x4(
    const uint8_t wk_byte0,
    const uint8_t wk_byte1
) {
    const uint32_t qw_0 = static_cast<uint32_t>((wk_byte0 >> 4) & 0x0f);
    const uint32_t qw_1 = static_cast<uint32_t>(wk_byte0 & 0x0f);
    const uint32_t qw_2 = static_cast<uint32_t>((wk_byte1 >> 4) & 0x0f);
    const uint32_t qw_3 = static_cast<uint32_t>(wk_byte1 & 0x0f);
    return qw_0 | (qw_1 << 8) | (qw_2 << 16) | (qw_3 << 24);
}

__device__ __forceinline__ int m4_dot4_q2_w4_dp4a(
    int acc,
    const uint32_t packed_q2_u8x4,
    const uint8_t wk_byte0,
    const uint8_t wk_byte1
) {
    const uint32_t packed_qw_u8x4 = m4_pack_w4_u8x4(wk_byte0, wk_byte1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(static_cast<int>(packed_q2_u8x4), static_cast<int>(packed_qw_u8x4), acc);
#else
    acc += static_cast<int>(packed_q2_u8x4 & 0xffu) * static_cast<int>(packed_qw_u8x4 & 0xffu);
    acc += static_cast<int>((packed_q2_u8x4 >> 8) & 0xffu) * static_cast<int>((packed_qw_u8x4 >> 8) & 0xffu);
    acc += static_cast<int>((packed_q2_u8x4 >> 16) & 0xffu) * static_cast<int>((packed_qw_u8x4 >> 16) & 0xffu);
    acc += static_cast<int>((packed_q2_u8x4 >> 24) & 0xffu) * static_cast<int>((packed_qw_u8x4 >> 24) & 0xffu);
    return acc;
#endif
}

__device__ __forceinline__ float m3_dequant_grouped_asym_int2_outlier(
    const uint8_t* __restrict__ payload,
    const int token,
    const int dim,
    const int chunk_tokens,
    const int hidden_dim,
    const int group_size,
    const int num_groups,
    const int outlier_k,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const uint8_t* scale_base = payload;
    const uint8_t* min_base = payload + scale_bytes_len;
    const uint8_t* idx_base = min_base + min_bytes_len;
    const uint8_t* val_base = idx_base + idx_bytes_len;
    const uint8_t* packed_base = val_base + val_bytes_len;

    if (outlier_k > 0) {
        const int16_t* idx_ptr = reinterpret_cast<const int16_t*>(idx_base);
        const __half* val_ptr = reinterpret_cast<const __half*>(val_base);

        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            if (k >= outlier_k) {
                break;
            }
            const int outlier_dim = static_cast<int>(
                idx_ptr[static_cast<int64_t>(token) * outlier_k + k]
            );
            if (outlier_dim == dim) {
                return __half2float(
                    val_ptr[static_cast<int64_t>(token) * outlier_k + k]
                );
            }
        }
    }

    const __half* scale_ptr = reinterpret_cast<const __half*>(scale_base);
    const __half* min_ptr = reinterpret_cast<const __half*>(min_base);

    const int group = dim / group_size;
    const int packed_col = dim >> 2;
    const int dim_mod4 = dim & 3;

    const int group_offset = token * num_groups + group;

    const uint8_t packed_byte =
        packed_base[
            static_cast<int64_t>(token) * (hidden_dim >> 2) + packed_col
        ];

    const uint8_t q = m3_unpack_uint2_code(packed_byte, dim_mod4);

    const float scale = __half2float(scale_ptr[group_offset]);
    const float min_val = __half2float(min_ptr[group_offset]);

    return static_cast<float>(q) * scale + min_val;
}

__global__ void grouped_asym_int2_score_fp16_wk_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int* __restrict__ token_starts,
    const int* __restrict__ token_lens,
    const int64_t* __restrict__ token_positions,
    const __half* __restrict__ q_rope,
    const __half* __restrict__ wk,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    float* __restrict__ scores,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int group_size,
    const int num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[c];
        const int len = token_lens[c];
        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(q_head) * past_len + token_idx] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int kv_base = kv_head * head_dim;
    const int half_dim = head_dim >> 1;

    const int64_t position = token_positions[token_idx];

    const uint8_t* payload =
        payloads + static_cast<int64_t>(chunk_idx) * payload_stride;

    float thread_sum = 0.0f;

    for (int hidden_i = threadIdx.x; hidden_i < hidden_dim; hidden_i += blockDim.x) {
        const float h_val = m3_dequant_grouped_asym_int2_outlier(
            payload,
            local_token,
            hidden_i,
            chunk_tokens,
            hidden_dim,
            group_size,
            num_groups,
            outlier_k,
            scale_bytes_len,
            min_bytes_len,
            idx_bytes_len,
            val_bytes_len
        );

        float projected_query_weight = 0.0f;

        for (int d = 0; d < head_dim; ++d) {
            float beta;

            const float q_d = __half2float(
                q_rope[static_cast<int64_t>(q_head) * head_dim + d]
            );

            const float cos_d = __half2float(
                cos[position * head_dim + d]
            );

            if (d < half_dim) {
                const float q_pair = __half2float(
                    q_rope[static_cast<int64_t>(q_head) * head_dim + d + half_dim]
                );
                const float sin_pair = __half2float(
                    sin[position * head_dim + d + half_dim]
                );
                beta = q_d * cos_d + q_pair * sin_pair;
            } else {
                const float q_pair = __half2float(
                    q_rope[static_cast<int64_t>(q_head) * head_dim + d - half_dim]
                );
                const float sin_pair = __half2float(
                    sin[position * head_dim + d - half_dim]
                );
                beta = q_d * cos_d - q_pair * sin_pair;
            }

            const float w = __half2float(
                wk[static_cast<int64_t>(kv_base + d) * hidden_dim + hidden_i]
            );

            projected_query_weight += beta * w;
        }

        thread_sum += h_val * projected_query_weight;
    }

    __shared__ float shared[M3_SCORE_THREADS];
    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(q_head) * past_len + token_idx] =
            shared[0] * softmax_scale;
    }
}

void validate_m3_score_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& token_positions,
    const torch::Tensor& q_rope,
    const torch::Tensor& wk,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
) {
    CHECK_CUDA(payloads);
    CHECK_CUDA(token_starts);
    CHECK_CUDA(token_lens);
    CHECK_CUDA(token_positions);
    CHECK_CUDA(q_rope);
    CHECK_CUDA(wk);
    CHECK_CUDA(cos);
    CHECK_CUDA(sin);

    CHECK_CONTIGUOUS(payloads);
    CHECK_CONTIGUOUS(token_starts);
    CHECK_CONTIGUOUS(token_lens);
    CHECK_CONTIGUOUS(token_positions);
    CHECK_CONTIGUOUS(q_rope);
    CHECK_CONTIGUOUS(wk);
    CHECK_CONTIGUOUS(cos);
    CHECK_CONTIGUOUS(sin);

    CHECK_DTYPE(payloads, torch::kUInt8);
    CHECK_DTYPE(token_starts, torch::kInt32);
    CHECK_DTYPE(token_lens, torch::kInt32);
    CHECK_DTYPE(token_positions, torch::kInt64);
    CHECK_DTYPE(q_rope, torch::kFloat16);
    CHECK_DTYPE(wk, torch::kFloat16);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);

    TORCH_CHECK(payloads.dim() == 2, "payloads must be [num_chunks, payload_bytes]");
    TORCH_CHECK(q_rope.dim() == 2, "q_rope must be [num_heads, head_dim]");
    TORCH_CHECK(wk.dim() == 2, "wk must be [num_kv_heads * head_dim, hidden_dim]");
    TORCH_CHECK(cos.dim() == 2, "cos must be [rope_len, head_dim]");
    TORCH_CHECK(sin.dim() == 2, "sin must be [rope_len, head_dim]");

    TORCH_CHECK(past_len > 0, "past_len must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(group_size > 0, "group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");

    TORCH_CHECK(hidden_dim % 4 == 0, "hidden_dim must be divisible by 4");
    TORCH_CHECK(hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size");
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even for Llama rotate_half");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    TORCH_CHECK(q_rope.size(0) == num_heads, "q_rope num_heads mismatch");
    TORCH_CHECK(q_rope.size(1) == head_dim, "q_rope head_dim mismatch");
    TORCH_CHECK(wk.size(0) == num_key_value_heads * head_dim, "wk output dim mismatch");
    TORCH_CHECK(wk.size(1) == hidden_dim, "wk hidden_dim mismatch");
    TORCH_CHECK(cos.size(1) == head_dim, "cos head_dim mismatch");
    TORCH_CHECK(sin.size(1) == head_dim, "sin head_dim mismatch");
    TORCH_CHECK(token_starts.numel() == payloads.size(0), "token_starts size mismatch");
    TORCH_CHECK(token_lens.numel() == payloads.size(0), "token_lens size mismatch");
    TORCH_CHECK(token_positions.numel() >= past_len, "token_positions must cover past_len");

    TORCH_CHECK(
        payloads.get_device() == q_rope.get_device()
        && payloads.get_device() == wk.get_device()
        && payloads.get_device() == cos.get_device()
        && payloads.get_device() == sin.get_device(),
        "all CUDA tensors must be on the same device"
    );
}

}  // namespace


torch::Tensor grouped_asym_int2_outlier_score_fp16_wk_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    double softmax_scale
) {
    validate_m3_score_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk,
        cos,
        sin,
        past_len,
        hidden_dim,
        group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());

    auto scores = torch::empty(
        {num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    const int64_t chunk_tokens = static_cast<int64_t>(payloads.size(1));  // placeholder, overwritten below
    (void)chunk_tokens;

    const int64_t num_groups = hidden_dim / group_size;

    // Payload layout depends on codec chunk_tokens. For grouped_asym_int2_outlier,
    // infer chunk_tokens from payload length:
    // payload_bytes = ct*num_groups*2 + ct*num_groups*2 + ct*outlier_k*2 + ct*outlier_k*2 + ct*hidden_dim/4
    const int64_t bytes_per_token =
        num_groups * 2
        + num_groups * 2
        + outlier_k * 2
        + outlier_k * 2
        + hidden_dim / 4;

    TORCH_CHECK(bytes_per_token > 0, "invalid bytes_per_token");
    TORCH_CHECK(
        payloads.size(1) % bytes_per_token == 0,
        "payload byte length is not divisible by inferred bytes_per_token"
    );

    const int inferred_chunk_tokens =
        static_cast<int>(payloads.size(1) / bytes_per_token);

    const int64_t scale_bytes_len =
        static_cast<int64_t>(inferred_chunk_tokens) * num_groups * 2;
    const int64_t min_bytes_len =
        static_cast<int64_t>(inferred_chunk_tokens) * num_groups * 2;
    const int64_t idx_bytes_len =
        static_cast<int64_t>(inferred_chunk_tokens) * outlier_k * 2;
    const int64_t val_bytes_len =
        static_cast<int64_t>(inferred_chunk_tokens) * outlier_k * 2;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());

    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len)
    );

    grouped_asym_int2_score_fp16_wk_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_starts.data_ptr<int>(),
        token_lens.data_ptr<int>(),
        token_positions.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(q_rope.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int>(payloads.size(0)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(group_size),
        static_cast<int>(num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return scores;
}

namespace {

__device__ __forceinline__ float m4_dequant_wk_ds_uint4_asym(
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    const int row,
    const int col,
    const int hidden_dim,
    const int wk_group_size,
    const int wk_num_groups
) {
    const int packed_col = col >> 1;

    const uint8_t packed =
        wk_q_packed[static_cast<int64_t>(row) * (hidden_dim >> 1) + packed_col];

    // DeepSpeed compress_uint8_to_uint4:
    // even hidden dim -> high nibble
    // odd hidden dim  -> low nibble
    const uint8_t q =
        ((col & 1) == 0)
            ? static_cast<uint8_t>((packed >> 4) & 0x0fu)
            : static_cast<uint8_t>(packed & 0x0fu);

    const int group = col / wk_group_size;
    const int64_t group_offset =
        static_cast<int64_t>(row) * wk_num_groups + group;

    const float scale = __half2float(wk_scale[group_offset]);
    const float min_val = __half2float(wk_min[group_offset]);

    // DeepSpeed asymmetric dequant:
    // w = q / scale + min
    return static_cast<float>(q) / scale + min_val;
}


__global__ void grouped_asym_int2_score_ds_int4_wk_asym_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int* __restrict__ token_starts,
    const int* __restrict__ token_lens,
    const int64_t* __restrict__ token_positions,
    const __half* __restrict__ q_rope,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    float* __restrict__ scores,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[c];
        const int len = token_lens[c];

        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(q_head) * past_len + token_idx] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int kv_base = kv_head * head_dim;
    const int half_dim = head_dim >> 1;

    const int64_t position = token_positions[token_idx];

    const uint8_t* payload =
        payloads + static_cast<int64_t>(chunk_idx) * payload_stride;

    float thread_sum = 0.0f;

    for (int hidden_i = threadIdx.x; hidden_i < hidden_dim; hidden_i += blockDim.x) {
        const float h_val = m3_dequant_grouped_asym_int2_outlier(
            payload,
            local_token,
            hidden_i,
            chunk_tokens,
            hidden_dim,
            hidden_group_size,
            hidden_num_groups,
            outlier_k,
            scale_bytes_len,
            min_bytes_len,
            idx_bytes_len,
            val_bytes_len
        );

        float projected_query_weight = 0.0f;

        for (int d = 0; d < head_dim; ++d) {
            float beta;

            const float q_d = __half2float(
                q_rope[static_cast<int64_t>(q_head) * head_dim + d]
            );

            const float cos_d = __half2float(
                cos[position * head_dim + d]
            );

            if (d < half_dim) {
                const float q_pair = __half2float(
                    q_rope[static_cast<int64_t>(q_head) * head_dim + d + half_dim]
                );
                const float sin_pair = __half2float(
                    sin[position * head_dim + d + half_dim]
                );

                beta = q_d * cos_d + q_pair * sin_pair;
            } else {
                const float q_pair = __half2float(
                    q_rope[static_cast<int64_t>(q_head) * head_dim + d - half_dim]
                );
                const float sin_pair = __half2float(
                    sin[position * head_dim + d - half_dim]
                );

                beta = q_d * cos_d - q_pair * sin_pair;
            }

            const int wk_row = kv_base + d;

            const float w = m4_dequant_wk_ds_uint4_asym(
                wk_q_packed,
                wk_scale,
                wk_min,
                wk_row,
                hidden_i,
                hidden_dim,
                wk_group_size,
                wk_num_groups
            );

            projected_query_weight += beta * w;
        }

        thread_sum += h_val * projected_query_weight;
    }

    __shared__ float shared[M3_SCORE_THREADS];

    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(q_head) * past_len + token_idx] =
            shared[0] * softmax_scale;
    }
}


__global__ void grouped_asym_int2_score_ds_int4_wk_asym_batched_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_batch_stride,
    const int64_t payload_chunk_stride,
    const int* __restrict__ token_starts,
    const int64_t token_batch_stride,
    const int* __restrict__ token_lens,
    const int64_t token_lens_batch_stride,
    const int64_t* __restrict__ token_positions,
    const int64_t token_positions_batch_stride,
    const __half* __restrict__ q_rope,
    const int64_t q_rope_batch_stride,
    const int64_t q_rope_head_stride,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    float* __restrict__ scores,
    const int64_t scores_batch_stride,
    const int64_t scores_head_stride,
    const int batch_size,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);

    if (batch_idx >= batch_size || q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;
    const int token_start_base = batch_idx * static_cast<int>(token_batch_stride);
    const int token_len_base = batch_idx * static_cast<int>(token_lens_batch_stride);

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[token_start_base + c];
        const int len = token_lens[token_len_base + c];

        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[
                static_cast<int64_t>(batch_idx) * scores_batch_stride
                + static_cast<int64_t>(q_head) * scores_head_stride
                + token_idx
            ] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int kv_base = kv_head * head_dim;
    const int half_dim = head_dim >> 1;

    const int64_t position = token_positions[
        static_cast<int64_t>(batch_idx) * token_positions_batch_stride + token_idx
    ];

    const uint8_t* payload =
        payloads
        + static_cast<int64_t>(batch_idx) * payload_batch_stride
        + static_cast<int64_t>(chunk_idx) * payload_chunk_stride;

    const __half* q_rope_batch = q_rope + static_cast<int64_t>(batch_idx) * q_rope_batch_stride;

    float thread_sum = 0.0f;

    for (int hidden_i = threadIdx.x; hidden_i < hidden_dim; hidden_i += blockDim.x) {
        const float h_val = m3_dequant_grouped_asym_int2_outlier(
            payload,
            local_token,
            hidden_i,
            chunk_tokens,
            hidden_dim,
            hidden_group_size,
            hidden_num_groups,
            outlier_k,
            scale_bytes_len,
            min_bytes_len,
            idx_bytes_len,
            val_bytes_len
        );

        float projected_query_weight = 0.0f;

        for (int d = 0; d < head_dim; ++d) {
            float beta;
            const float q_d = __half2float(
                q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d]
            );
            const float cos_d = __half2float(cos[position * head_dim + d]);

            if (d < half_dim) {
                const float q_pair = __half2float(
                    q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d + half_dim]
                );
                const float sin_pair = __half2float(sin[position * head_dim + d + half_dim]);
                beta = q_d * cos_d + q_pair * sin_pair;
            } else {
                const float q_pair = __half2float(
                    q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d - half_dim]
                );
                const float sin_pair = __half2float(sin[position * head_dim + d - half_dim]);
                beta = q_d * cos_d - q_pair * sin_pair;
            }

            const int wk_row = kv_base + d;
            const float w = m4_dequant_wk_ds_uint4_asym(
                wk_q_packed,
                wk_scale,
                wk_min,
                wk_row,
                hidden_i,
                hidden_dim,
                wk_group_size,
                wk_num_groups
            );

            projected_query_weight += beta * w;
        }

        thread_sum += h_val * projected_query_weight;
    }

    __shared__ float shared[M3_SCORE_THREADS];
    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[
            static_cast<int64_t>(batch_idx) * scores_batch_stride
            + static_cast<int64_t>(q_head) * scores_head_stride
            + token_idx
        ] = shared[0] * softmax_scale;
    }
}

constexpr int M4_GROUPDOT_GROUP_SIZE = 128;
constexpr int M4_GROUPDOT_ACT_PACKED_BYTES = M4_GROUPDOT_GROUP_SIZE / 4;
constexpr int M4_GROUPDOT_WK_PACKED_BYTES = M4_GROUPDOT_GROUP_SIZE / 2;

__global__ void grouped_asym_int2_score_ds_int4_wk_asym_batched_groupdot_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_batch_stride,
    const int64_t payload_chunk_stride,
    const int* __restrict__ token_starts,
    const int64_t token_batch_stride,
    const int* __restrict__ token_lens,
    const int64_t token_lens_batch_stride,
    const int64_t* __restrict__ token_positions,
    const int64_t token_positions_batch_stride,
    const __half* __restrict__ q_rope,
    const int64_t q_rope_batch_stride,
    const int64_t q_rope_head_stride,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    const int* __restrict__ wk_qsum,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    float* __restrict__ scores,
    const int64_t scores_batch_stride,
    const int64_t scores_head_stride,
    const int batch_size,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);

    if (batch_idx >= batch_size || q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;
    const int token_start_base = batch_idx * static_cast<int>(token_batch_stride);
    const int token_len_base = batch_idx * static_cast<int>(token_lens_batch_stride);

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[token_start_base + c];
        const int len = token_lens[token_len_base + c];
        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[
                static_cast<int64_t>(batch_idx) * scores_batch_stride
                + static_cast<int64_t>(q_head) * scores_head_stride
                + token_idx
            ] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int kv_base = kv_head * head_dim;
    const int half_dim = head_dim >> 1;
    const int64_t position = token_positions[
        static_cast<int64_t>(batch_idx) * token_positions_batch_stride + token_idx
    ];

    const uint8_t* payload =
        payloads
        + static_cast<int64_t>(batch_idx) * payload_batch_stride
        + static_cast<int64_t>(chunk_idx) * payload_chunk_stride;
    const __half* q_rope_batch = q_rope + static_cast<int64_t>(batch_idx) * q_rope_batch_stride;
    const __half* scale_ptr = reinterpret_cast<const __half*>(payload);
    const __half* min_ptr = reinterpret_cast<const __half*>(payload + scale_bytes_len);
    const uint8_t* packed_base = payload + scale_bytes_len + min_bytes_len + idx_bytes_len + val_bytes_len;
    const int64_t token_group_base = static_cast<int64_t>(local_token) * hidden_num_groups;
    const int64_t token_packed_base = static_cast<int64_t>(local_token) * (hidden_dim >> 2);

    const int d = static_cast<int>(threadIdx.x);
    float beta = 0.0f;
    int wk_row = -1;
    if (d < head_dim) {
        const float q_d = __half2float(
            q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d]
        );
        const float cos_d = __half2float(cos[position * head_dim + d]);

        if (d < half_dim) {
            const float q_pair = __half2float(
                q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d + half_dim]
            );
            const float sin_pair = __half2float(sin[position * head_dim + d + half_dim]);
            beta = q_d * cos_d + q_pair * sin_pair;
        } else {
            const float q_pair = __half2float(
                q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d - half_dim]
            );
            const float sin_pair = __half2float(sin[position * head_dim + d - half_dim]);
            beta = q_d * cos_d - q_pair * sin_pair;
        }
        wk_row = kv_base + d;
    }

    __shared__ uint8_t act_group_packed[M4_GROUPDOT_ACT_PACKED_BYTES];
    __shared__ float act_group_scale;
    __shared__ float act_group_min;
    __shared__ int act_group_qsum;
    __shared__ float shared[M3_SCORE_THREADS];

    float thread_sum = 0.0f;

    for (int group = 0; group < hidden_num_groups; ++group) {
        const int64_t act_group_offset = token_packed_base + static_cast<int64_t>(group) * M4_GROUPDOT_ACT_PACKED_BYTES;
        if (threadIdx.x < M4_GROUPDOT_ACT_PACKED_BYTES) {
            act_group_packed[threadIdx.x] = packed_base[act_group_offset + threadIdx.x];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            act_group_scale = __half2float(scale_ptr[token_group_base + group]);
            act_group_min = __half2float(min_ptr[token_group_base + group]);
            int qsum = 0;
            #pragma unroll
            for (int byte_i = 0; byte_i < M4_GROUPDOT_ACT_PACKED_BYTES; ++byte_i) {
                const uint8_t packed = act_group_packed[byte_i];
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 0));
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 1));
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 2));
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 3));
            }
            act_group_qsum = qsum;
        }
        __syncthreads();

        if (d < head_dim) {
            const int64_t wk_group_offset = static_cast<int64_t>(wk_row) * (hidden_dim >> 1)
                + static_cast<int64_t>(group) * M4_GROUPDOT_WK_PACKED_BYTES;
            int dot_q2_qw = 0;
            #pragma unroll
            for (int byte_i = 0; byte_i < M4_GROUPDOT_ACT_PACKED_BYTES; ++byte_i) {
                const uint8_t q2_packed = act_group_packed[byte_i];
                const uint8_t wk_byte0 = wk_q_packed[wk_group_offset + (byte_i << 1)];
                const uint8_t wk_byte1 = wk_q_packed[wk_group_offset + (byte_i << 1) + 1];

                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 0)) * static_cast<int>((wk_byte0 >> 4) & 0x0f);
                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 1)) * static_cast<int>(wk_byte0 & 0x0f);
                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 2)) * static_cast<int>((wk_byte1 >> 4) & 0x0f);
                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 3)) * static_cast<int>(wk_byte1 & 0x0f);
            }

            const int64_t wk_stat_offset = static_cast<int64_t>(wk_row) * wk_num_groups + group;
            const float wk_scale_val = __half2float(wk_scale[wk_stat_offset]);
            const float wk_min_val = __half2float(wk_min[wk_stat_offset]);
            const int wk_sum_val = wk_qsum[wk_stat_offset];
            const float inv_wk_scale = 1.0f / wk_scale_val;
            const float group_dot =
                (act_group_scale * inv_wk_scale) * static_cast<float>(dot_q2_qw)
                + (act_group_scale * wk_min_val) * static_cast<float>(act_group_qsum)
                + (act_group_min * inv_wk_scale) * static_cast<float>(wk_sum_val)
                + (act_group_min * wk_min_val) * static_cast<float>(M4_GROUPDOT_GROUP_SIZE);
            thread_sum += beta * group_dot;
        }
        __syncthreads();
    }

    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[
            static_cast<int64_t>(batch_idx) * scores_batch_stride
            + static_cast<int64_t>(q_head) * scores_head_stride
            + token_idx
        ] = shared[0] * softmax_scale;
    }
}


__global__ void grouped_asym_int2_score_ds_int4_wk_asym_batched_groupdot_reordered_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_batch_stride,
    const int64_t payload_chunk_stride,
    const int* __restrict__ token_starts,
    const int64_t token_batch_stride,
    const int* __restrict__ token_lens,
    const int64_t token_lens_batch_stride,
    const int64_t* __restrict__ token_positions,
    const int64_t token_positions_batch_stride,
    const __half* __restrict__ q_rope,
    const int64_t q_rope_batch_stride,
    const int64_t q_rope_head_stride,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    float* __restrict__ scores,
    const int64_t scores_batch_stride,
    const int64_t scores_head_stride,
    const int batch_size,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);

    if (batch_idx >= batch_size || q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;
    const int token_start_base = batch_idx * static_cast<int>(token_batch_stride);
    const int token_len_base = batch_idx * static_cast<int>(token_lens_batch_stride);

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[token_start_base + c];
        const int len = token_lens[token_len_base + c];
        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[
                static_cast<int64_t>(batch_idx) * scores_batch_stride
                + static_cast<int64_t>(q_head) * scores_head_stride
                + token_idx
            ] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int half_dim = head_dim >> 1;
    const int64_t position = token_positions[
        static_cast<int64_t>(batch_idx) * token_positions_batch_stride + token_idx
    ];

    const uint8_t* payload =
        payloads
        + static_cast<int64_t>(batch_idx) * payload_batch_stride
        + static_cast<int64_t>(chunk_idx) * payload_chunk_stride;
    const __half* q_rope_batch = q_rope + static_cast<int64_t>(batch_idx) * q_rope_batch_stride;
    const __half* scale_ptr = reinterpret_cast<const __half*>(payload);
    const __half* min_ptr = reinterpret_cast<const __half*>(payload + scale_bytes_len);
    const uint8_t* packed_base = payload + scale_bytes_len + min_bytes_len + idx_bytes_len + val_bytes_len;
    const int64_t token_group_base = static_cast<int64_t>(local_token) * hidden_num_groups;
    const int64_t token_packed_base = static_cast<int64_t>(local_token) * (hidden_dim >> 2);

    const int d = static_cast<int>(threadIdx.x);
    float beta = 0.0f;
    if (d < head_dim) {
        const float q_d = __half2float(
            q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d]
        );
        const float cos_d = __half2float(cos[position * head_dim + d]);

        if (d < half_dim) {
            const float q_pair = __half2float(
                q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d + half_dim]
            );
            const float sin_pair = __half2float(sin[position * head_dim + d + half_dim]);
            beta = q_d * cos_d + q_pair * sin_pair;
        } else {
            const float q_pair = __half2float(
                q_rope_batch[static_cast<int64_t>(q_head) * q_rope_head_stride + d - half_dim]
            );
            const float sin_pair = __half2float(sin[position * head_dim + d - half_dim]);
            beta = q_d * cos_d - q_pair * sin_pair;
        }
    }

    __shared__ uint8_t act_group_packed[M4_GROUPDOT_ACT_PACKED_BYTES];
    __shared__ float act_group_scale;
    __shared__ float act_group_min;
    __shared__ int act_group_qsum;
    __shared__ float shared[M3_SCORE_THREADS];

    float thread_sum = 0.0f;

    for (int group = 0; group < hidden_num_groups; ++group) {
        const int64_t act_group_offset = token_packed_base + static_cast<int64_t>(group) * M4_GROUPDOT_ACT_PACKED_BYTES;
        if (threadIdx.x < M4_GROUPDOT_ACT_PACKED_BYTES) {
            act_group_packed[threadIdx.x] = packed_base[act_group_offset + threadIdx.x];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            act_group_scale = __half2float(scale_ptr[token_group_base + group]);
            act_group_min = __half2float(min_ptr[token_group_base + group]);
            int qsum = 0;
            #pragma unroll
            for (int byte_i = 0; byte_i < M4_GROUPDOT_ACT_PACKED_BYTES; ++byte_i) {
                const uint8_t packed = act_group_packed[byte_i];
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 0));
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 1));
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 2));
                qsum += static_cast<int>(m3_unpack_uint2_code(packed, 3));
            }
            act_group_qsum = qsum;
        }
        __syncthreads();

        if (d < head_dim) {
            const int64_t wk_group_offset = (
                (static_cast<int64_t>(kv_head) * hidden_num_groups + group)
                * M4_GROUPDOT_WK_PACKED_BYTES
            ) * head_dim;
            int dot_q2_qw = 0;
            #pragma unroll
            for (int byte_i = 0; byte_i < M4_GROUPDOT_ACT_PACKED_BYTES; ++byte_i) {
                const uint8_t q2_packed = act_group_packed[byte_i];
                const uint8_t wk_byte0 = wk_q_packed_reordered[
                    wk_group_offset + static_cast<int64_t>(byte_i << 1) * head_dim + d
                ];
                const uint8_t wk_byte1 = wk_q_packed_reordered[
                    wk_group_offset + static_cast<int64_t>((byte_i << 1) + 1) * head_dim + d
                ];

                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 0)) * static_cast<int>((wk_byte0 >> 4) & 0x0f);
                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 1)) * static_cast<int>(wk_byte0 & 0x0f);
                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 2)) * static_cast<int>((wk_byte1 >> 4) & 0x0f);
                dot_q2_qw += static_cast<int>(m3_unpack_uint2_code(q2_packed, 3)) * static_cast<int>(wk_byte1 & 0x0f);
            }

            const int64_t wk_stat_offset =
                (static_cast<int64_t>(kv_head) * hidden_num_groups + group) * head_dim + d;
            const float wk_scale_val = __half2float(wk_scale_reordered[wk_stat_offset]);
            const float wk_min_val = __half2float(wk_min_reordered[wk_stat_offset]);
            const int wk_sum_val = wk_qsum_reordered[wk_stat_offset];
            const float inv_wk_scale = 1.0f / wk_scale_val;
            const float group_dot =
                (act_group_scale * inv_wk_scale) * static_cast<float>(dot_q2_qw)
                + (act_group_scale * wk_min_val) * static_cast<float>(act_group_qsum)
                + (act_group_min * inv_wk_scale) * static_cast<float>(wk_sum_val)
                + (act_group_min * wk_min_val) * static_cast<float>(M4_GROUPDOT_GROUP_SIZE);
            thread_sum += beta * group_dot;
        }
        __syncthreads();
    }

    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[
            static_cast<int64_t>(batch_idx) * scores_batch_stride
            + static_cast<int64_t>(q_head) * scores_head_stride
            + token_idx
        ] = shared[0] * softmax_scale;
    }
}


__global__ void grouped_asym_int2_score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_batch_stride,
    const int64_t payload_chunk_stride,
    const int* __restrict__ token_starts,
    const int64_t token_batch_stride,
    const int* __restrict__ token_lens,
    const int64_t token_lens_batch_stride,
    const int64_t* __restrict__ token_positions,
    const int64_t token_positions_batch_stride,
    const __half* __restrict__ q_rope,
    const int64_t q_rope_batch_stride,
    const int64_t q_rope_head_stride,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const __half* __restrict__ cos,
    const __half* __restrict__ sin,
    float* __restrict__ scores,
    const int64_t scores_batch_stride,
    const int64_t scores_head_stride,
    const int batch_size,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);

    if (batch_idx >= batch_size || q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    const int64_t score_offset =
        static_cast<int64_t>(batch_idx) * scores_batch_stride
        + static_cast<int64_t>(q_head) * scores_head_stride
        + token_idx;

    int chunk_idx = -1;
    int local_token = -1;
    const int token_start_base = batch_idx * static_cast<int>(token_batch_stride);
    const int token_len_base = batch_idx * static_cast<int>(token_lens_batch_stride);

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[token_start_base + c];
        const int len = token_lens[token_len_base + c];
        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[score_offset] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int64_t kv_group_base = static_cast<int64_t>(kv_head) * hidden_num_groups;
    const int half_dim = head_dim >> 1;
    const int d = static_cast<int>(threadIdx.x);
    const int64_t token_positions_offset = static_cast<int64_t>(batch_idx) * token_positions_batch_stride;
    const int64_t position = token_positions[token_positions_offset + token_idx];

    const uint8_t* payload =
        payloads
        + static_cast<int64_t>(batch_idx) * payload_batch_stride
        + static_cast<int64_t>(chunk_idx) * payload_chunk_stride;
    const __half* q_rope_batch = q_rope + static_cast<int64_t>(batch_idx) * q_rope_batch_stride;
    const __half* q_rope_head_base = q_rope_batch + static_cast<int64_t>(q_head) * q_rope_head_stride;
    const __half* cos_position_base = cos + position * head_dim;
    const __half* sin_position_base = sin + position * head_dim;
    const __half* scale_ptr = reinterpret_cast<const __half*>(payload);
    const __half* min_ptr = reinterpret_cast<const __half*>(payload + scale_bytes_len);
    const uint8_t* packed_base = payload + scale_bytes_len + min_bytes_len + idx_bytes_len + val_bytes_len;
    const int64_t token_group_base = static_cast<int64_t>(local_token) * hidden_num_groups;
    const __half* token_scale_base = scale_ptr + token_group_base;
    const __half* token_min_base = min_ptr + token_group_base;
    const uint8_t* token_packed_base = packed_base + static_cast<int64_t>(local_token) * (hidden_dim >> 2);

    float beta = 0.0f;
    if (d < head_dim) {
        const float q_d = __half2float(q_rope_head_base[d]);
        const float cos_d = __half2float(cos_position_base[d]);

        if (d < half_dim) {
            const float q_pair = __half2float(q_rope_head_base[d + half_dim]);
            const float sin_pair = __half2float(sin_position_base[d + half_dim]);
            beta = q_d * cos_d + q_pair * sin_pair;
        } else {
            const float q_pair = __half2float(q_rope_head_base[d - half_dim]);
            const float sin_pair = __half2float(sin_position_base[d - half_dim]);
            beta = q_d * cos_d - q_pair * sin_pair;
        }
    }

    __shared__ uint32_t act_group_q2_u8x4[M4_GROUPDOT_ACT_PACKED_BYTES];
    __shared__ float act_group_scale;
    __shared__ float act_group_min;
    __shared__ int act_group_qsum;
    __shared__ float shared[M3_SCORE_THREADS];

    float thread_sum = 0.0f;

    for (int group = 0; group < hidden_num_groups; ++group) {
        const uint8_t* act_group_base = token_packed_base + static_cast<int64_t>(group) * M4_GROUPDOT_ACT_PACKED_BYTES;
        if (threadIdx.x < M4_GROUPDOT_ACT_PACKED_BYTES) {
            int qsum = 0;
            act_group_q2_u8x4[threadIdx.x] = m4_pack_q2_u8x4_and_sum(act_group_base[threadIdx.x], &qsum);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qsum += __shfl_down_sync(0xffffffffu, qsum, offset);
            }
            if (threadIdx.x == 0) {
                act_group_scale = __half2float(token_scale_base[group]);
                act_group_min = __half2float(token_min_base[group]);
                act_group_qsum = qsum;
            }
        }
        __syncthreads();

        if (d < head_dim) {
            const int64_t wk_group_index = kv_group_base + group;
            const uint8_t* wk_group_base =
                wk_q_packed_reordered
                + (wk_group_index * M4_GROUPDOT_WK_PACKED_BYTES) * head_dim;
            const __half* wk_scale_group_base = wk_scale_reordered + wk_group_index * head_dim;
            const __half* wk_min_group_base = wk_min_reordered + wk_group_index * head_dim;
            const int* wk_qsum_group_base = wk_qsum_reordered + wk_group_index * head_dim;
            const uint8_t* wk_byte_ptr = wk_group_base + d;
            const int wk_pair_stride = head_dim << 1;
            int dot_q2_qw = 0;
            #pragma unroll
            for (int byte_i = 0; byte_i < M4_GROUPDOT_ACT_PACKED_BYTES; ++byte_i) {
                const uint8_t wk_byte0 = wk_byte_ptr[0];
                const uint8_t wk_byte1 = wk_byte_ptr[head_dim];
                dot_q2_qw = m4_dot4_q2_w4_dp4a(
                    dot_q2_qw,
                    act_group_q2_u8x4[byte_i],
                    wk_byte0,
                    wk_byte1
                );
                wk_byte_ptr += wk_pair_stride;
            }

            const float act_group_scale_val = act_group_scale;
            const float act_group_min_val = act_group_min;
            const int act_group_qsum_val = act_group_qsum;
            const float wk_scale_val = __half2float(wk_scale_group_base[d]);
            const float wk_min_val = __half2float(wk_min_group_base[d]);
            const int wk_sum_val = wk_qsum_group_base[d];
            const float inv_wk_scale = 1.0f / wk_scale_val;
            const float group_dot =
                (act_group_scale_val * inv_wk_scale) * static_cast<float>(dot_q2_qw)
                + (act_group_scale_val * wk_min_val) * static_cast<float>(act_group_qsum_val)
                + (act_group_min_val * inv_wk_scale) * static_cast<float>(wk_sum_val)
                + (act_group_min_val * wk_min_val) * static_cast<float>(M4_GROUPDOT_GROUP_SIZE);
            thread_sum += beta * group_dot;
        }
        __syncthreads();
    }

    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[score_offset] = shared[0] * softmax_scale;
    }
}


__global__ void grouped_asym_int2_project_query_wk_hidden_ds_int4_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    float* __restrict__ hidden_coeffs,
    const int num_heads,
    const int head_dim,
    const int hidden_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const int kv_group_size
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * hidden_dim;
    if (linear >= total) {
        return;
    }

    const int q_head = static_cast<int>(linear / hidden_dim);
    const int hidden_i = static_cast<int>(linear - static_cast<int64_t>(q_head) * hidden_dim);
    const int kv_head = q_head / kv_group_size;
    const int kv_base = kv_head * head_dim;

    float acc = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        const int wk_row = kv_base + d;
        const float w = m4_dequant_wk_ds_uint4_asym(
            wk_q_packed,
            wk_scale,
            wk_min,
            wk_row,
            hidden_i,
            hidden_dim,
            wk_group_size,
            wk_num_groups
        );
        acc += q[static_cast<int64_t>(q_head) * head_dim + d] * w;
    }

    hidden_coeffs[linear] = acc;
}

__global__ void grouped_asym_int2_score_from_hidden_coeffs_no_rope_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int* __restrict__ token_starts,
    const int* __restrict__ token_lens,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;
    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[c];
        const int len = token_lens[c];
        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(q_head) * past_len + token_idx] = 0.0f;
        }
        return;
    }

    const uint8_t* payload = payloads + static_cast<int64_t>(chunk_idx) * payload_stride;
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(q_head) * hidden_dim;

    float thread_sum = 0.0f;
    for (int hidden_i = threadIdx.x; hidden_i < hidden_dim; hidden_i += blockDim.x) {
        const float h_val = m3_dequant_grouped_asym_int2_outlier(
            payload,
            local_token,
            hidden_i,
            chunk_tokens,
            hidden_dim,
            hidden_group_size,
            hidden_num_groups,
            outlier_k,
            scale_bytes_len,
            min_bytes_len,
            idx_bytes_len,
            val_bytes_len
        );
        thread_sum += h_val * coeff_row[hidden_i];
    }

    __shared__ float shared[M3_SCORE_THREADS];
    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(q_head) * past_len + token_idx] = shared[0] * softmax_scale;
    }
}


__global__ void grouped_asym_int2_score_from_hidden_coeffs_body_no_rope_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    const int past_len,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int num_heads,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    const int local_token = token_local_indices[token_idx];
    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(q_head) * past_len + token_idx] = 0.0f;
        }
        return;
    }

    const int subgroup_size = hidden_group_size;
    const int groups_per_tile = blockDim.x / subgroup_size;
    const int subgroup_idx = threadIdx.x / subgroup_size;
    const int lane = threadIdx.x % subgroup_size;

    const uint8_t* payload = payloads + static_cast<int64_t>(chunk_idx) * payload_stride;
    const __half* scale_ptr = reinterpret_cast<const __half*>(payload);
    const __half* min_ptr = reinterpret_cast<const __half*>(payload + scale_bytes_len);
    const uint8_t* packed_base = payload + scale_bytes_len + min_bytes_len + idx_bytes_len + val_bytes_len;
    const int64_t token_group_offset = static_cast<int64_t>(local_token) * hidden_num_groups;
    const int64_t token_packed_offset = static_cast<int64_t>(local_token) * (hidden_dim >> 2);
    const int packed_group_bytes = hidden_group_size >> 2;
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(q_head) * hidden_dim;

    __shared__ float shared_qcoeff[M3_SCORE_THREADS];
    __shared__ float shared_coeff[M3_SCORE_THREADS];

    float partial_sum = 0.0f;
    for (int group_base = 0; group_base < hidden_num_groups; group_base += groups_per_tile) {
        const int group = group_base + subgroup_idx;
        float qcoeff = 0.0f;
        float coeff = 0.0f;

        if (group < hidden_num_groups) {
            const int dim = group * hidden_group_size + lane;
            coeff = coeff_row[dim];
            const uint8_t packed_byte = packed_base[
                token_packed_offset + static_cast<int64_t>(group) * packed_group_bytes + (lane >> 2)
            ];
            const uint8_t q = m3_unpack_uint2_code(packed_byte, lane & 3);
            qcoeff = static_cast<float>(q) * coeff;
        }

        shared_qcoeff[threadIdx.x] = qcoeff;
        shared_coeff[threadIdx.x] = coeff;
        __syncthreads();

        for (int stride = subgroup_size >> 1; stride > 0; stride >>= 1) {
            if (lane < stride && group < hidden_num_groups) {
                shared_qcoeff[threadIdx.x] += shared_qcoeff[threadIdx.x + stride];
                shared_coeff[threadIdx.x] += shared_coeff[threadIdx.x + stride];
            }
            __syncthreads();
        }

        if (lane == 0 && group < hidden_num_groups) {
            const int64_t group_offset = token_group_offset + group;
            const float scale = __half2float(scale_ptr[group_offset]);
            const float min_val = __half2float(min_ptr[group_offset]);
            partial_sum += scale * shared_qcoeff[threadIdx.x] + min_val * shared_coeff[threadIdx.x];
        }
        __syncthreads();
    }

    shared_qcoeff[threadIdx.x] = (lane == 0) ? partial_sum : 0.0f;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_qcoeff[threadIdx.x] += shared_qcoeff[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(q_head) * past_len + token_idx] = shared_qcoeff[0];
    }
}

__global__ void grouped_asym_int2_score_from_hidden_coeffs_outlier_correction_no_rope_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    const int past_len,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    const int local_token = token_local_indices[token_idx];
    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(q_head) * past_len + token_idx] = 0.0f;
        }
        return;
    }

    const uint8_t* payload = payloads + static_cast<int64_t>(chunk_idx) * payload_stride;
    const __half* scale_ptr = reinterpret_cast<const __half*>(payload);
    const __half* min_ptr = reinterpret_cast<const __half*>(payload + scale_bytes_len);
    const int16_t* idx_ptr = reinterpret_cast<const int16_t*>(payload + scale_bytes_len + min_bytes_len);
    const __half* val_ptr = reinterpret_cast<const __half*>(payload + scale_bytes_len + min_bytes_len + idx_bytes_len);
    const uint8_t* packed_base = payload + scale_bytes_len + min_bytes_len + idx_bytes_len + val_bytes_len;
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(q_head) * hidden_dim;

    const int64_t token_outlier_offset = static_cast<int64_t>(local_token) * outlier_k;
    const int64_t token_packed_offset = static_cast<int64_t>(local_token) * (hidden_dim >> 2);

    float thread_sum = 0.0f;
    for (int k = threadIdx.x; k < outlier_k; k += blockDim.x) {
        const int dim = static_cast<int>(idx_ptr[token_outlier_offset + k]);
        if (dim < 0 || dim >= hidden_dim) {
            continue;
        }

        const int group = dim / hidden_group_size;
        const int64_t group_offset = static_cast<int64_t>(local_token) * hidden_num_groups + group;
        const uint8_t packed_byte = packed_base[token_packed_offset + (dim >> 2)];
        const uint8_t q = m3_unpack_uint2_code(packed_byte, dim & 3);
        const float body_val = static_cast<float>(q) * __half2float(scale_ptr[group_offset]) + __half2float(min_ptr[group_offset]);
        const float outlier_val = __half2float(val_ptr[token_outlier_offset + k]);
        thread_sum += (outlier_val - body_val) * coeff_row[dim];
    }

    __shared__ float shared[M3_SCORE_THREADS];
    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(q_head) * past_len + token_idx] = shared[0];
    }
}

__global__ void grouped_asym_int2_add_scale_scores_kernel(
    const float* __restrict__ body_scores,
    const float* __restrict__ outlier_scores,
    float* __restrict__ scores,
    const int64_t total,
    const float softmax_scale,
    const bool has_outlier_scores
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= total) {
        return;
    }

    float acc = body_scores[linear];
    if (has_outlier_scores) {
        acc += outlier_scores[linear];
    }
    scores[linear] = acc * softmax_scale;
}


__global__ void grouped_asym_int2_score_ds_int4_wk_asym_no_rope_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int* __restrict__ token_starts,
    const int* __restrict__ token_lens,
    const __half* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    float* __restrict__ scores,
    const int num_chunks,
    const int past_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int wk_group_size,
    const int wk_num_groups,
    const float softmax_scale,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || token_idx >= past_len) {
        return;
    }

    int chunk_idx = -1;
    int local_token = -1;

    for (int c = 0; c < num_chunks; ++c) {
        const int start = token_starts[c];
        const int len = token_lens[c];

        if (token_idx >= start && token_idx < start + len) {
            chunk_idx = c;
            local_token = token_idx - start;
            break;
        }
    }

    if (chunk_idx < 0 || local_token < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(q_head) * past_len + token_idx] = 0.0f;
        }
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int kv_base = kv_head * head_dim;

    const uint8_t* payload =
        payloads + static_cast<int64_t>(chunk_idx) * payload_stride;

    float thread_sum = 0.0f;

    for (int hidden_i = threadIdx.x; hidden_i < hidden_dim; hidden_i += blockDim.x) {
        const float h_val = m3_dequant_grouped_asym_int2_outlier(
            payload,
            local_token,
            hidden_i,
            chunk_tokens,
            hidden_dim,
            hidden_group_size,
            hidden_num_groups,
            outlier_k,
            scale_bytes_len,
            min_bytes_len,
            idx_bytes_len,
            val_bytes_len
        );

        float projected_query_weight = 0.0f;

        for (int d = 0; d < head_dim; ++d) {
            const float q_d = __half2float(
                q[static_cast<int64_t>(q_head) * head_dim + d]
            );
            const int wk_row = kv_base + d;

            const float w = m4_dequant_wk_ds_uint4_asym(
                wk_q_packed,
                wk_scale,
                wk_min,
                wk_row,
                hidden_i,
                hidden_dim,
                wk_group_size,
                wk_num_groups
            );

            projected_query_weight += q_d * w;
        }

        thread_sum += h_val * projected_query_weight;
    }

    __shared__ float shared[M3_SCORE_THREADS];

    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M3_SCORE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(q_head) * past_len + token_idx] =
            shared[0] * softmax_scale;
    }
}

void validate_m4_score_common_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& token_positions,
    const torch::Tensor& q_rope,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    CHECK_CUDA(payloads);
    CHECK_CUDA(token_starts);
    CHECK_CUDA(token_lens);
    CHECK_CUDA(token_positions);
    CHECK_CUDA(q_rope);
    CHECK_CUDA(wk_q_packed);
    CHECK_CUDA(cos);
    CHECK_CUDA(sin);

    CHECK_CONTIGUOUS(payloads);
    CHECK_CONTIGUOUS(token_starts);
    CHECK_CONTIGUOUS(token_lens);
    CHECK_CONTIGUOUS(token_positions);
    CHECK_CONTIGUOUS(q_rope);
    CHECK_CONTIGUOUS(wk_q_packed);
    CHECK_CONTIGUOUS(cos);
    CHECK_CONTIGUOUS(sin);

    CHECK_DTYPE(payloads, torch::kUInt8);
    CHECK_DTYPE(token_starts, torch::kInt32);
    CHECK_DTYPE(token_lens, torch::kInt32);
    CHECK_DTYPE(token_positions, torch::kInt64);
    CHECK_DTYPE(q_rope, torch::kFloat16);
    CHECK_DTYPE(wk_q_packed, torch::kUInt8);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);

    TORCH_CHECK(payloads.dim() == 2, "payloads must be [num_chunks, payload_bytes]");
    TORCH_CHECK(q_rope.dim() == 2, "q_rope must be [num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed.dim() == 2, "wk_q_packed must be [out_dim, hidden_dim / 2]");
    TORCH_CHECK(cos.dim() == 2, "cos must be [rope_len, head_dim]");
    TORCH_CHECK(sin.dim() == 2, "sin must be [rope_len, head_dim]");

    TORCH_CHECK(past_len > 0, "past_len must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(hidden_group_size > 0, "hidden_group_size must be > 0");
    TORCH_CHECK(wk_group_size > 0, "wk_group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");

    TORCH_CHECK(hidden_dim % 2 == 0, "hidden_dim must be divisible by 2 for W_K int4 packing");
    TORCH_CHECK(hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for hidden int2 packing");
    TORCH_CHECK(hidden_dim % hidden_group_size == 0, "hidden_dim must be divisible by hidden_group_size");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even for Llama rotate_half");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t out_dim = num_key_value_heads * head_dim;

    TORCH_CHECK(q_rope.size(0) == num_heads, "q_rope num_heads mismatch");
    TORCH_CHECK(q_rope.size(1) == head_dim, "q_rope head_dim mismatch");
    TORCH_CHECK(wk_q_packed.size(0) == out_dim, "wk_q_packed output dim mismatch");
    TORCH_CHECK(wk_q_packed.size(1) == hidden_dim / 2, "wk_q_packed hidden dim mismatch");
    TORCH_CHECK(cos.size(1) == head_dim, "cos head_dim mismatch");
    TORCH_CHECK(sin.size(1) == head_dim, "sin head_dim mismatch");
    TORCH_CHECK(token_starts.numel() == payloads.size(0), "token_starts size mismatch");
    TORCH_CHECK(token_lens.numel() == payloads.size(0), "token_lens size mismatch");
    TORCH_CHECK(token_positions.numel() >= past_len, "token_positions must cover past_len");

    TORCH_CHECK(
        payloads.get_device() == q_rope.get_device()
        && payloads.get_device() == wk_q_packed.get_device()
        && payloads.get_device() == cos.get_device()
        && payloads.get_device() == sin.get_device(),
        "all CUDA tensors must be on the same device"
    );
}


void validate_m4_score_batched_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& token_positions,
    const torch::Tensor& q_rope,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    CHECK_CUDA(payloads);
    CHECK_CUDA(token_starts);
    CHECK_CUDA(token_lens);
    CHECK_CUDA(token_positions);
    CHECK_CUDA(q_rope);
    CHECK_CUDA(wk_q_packed);
    CHECK_CUDA(cos);
    CHECK_CUDA(sin);

    CHECK_CONTIGUOUS(payloads);
    CHECK_CONTIGUOUS(token_starts);
    CHECK_CONTIGUOUS(token_lens);
    CHECK_CONTIGUOUS(token_positions);
    CHECK_CONTIGUOUS(q_rope);
    CHECK_CONTIGUOUS(wk_q_packed);
    CHECK_CONTIGUOUS(cos);
    CHECK_CONTIGUOUS(sin);

    CHECK_DTYPE(payloads, torch::kUInt8);
    CHECK_DTYPE(token_starts, torch::kInt32);
    CHECK_DTYPE(token_lens, torch::kInt32);
    CHECK_DTYPE(token_positions, torch::kInt64);
    CHECK_DTYPE(q_rope, torch::kFloat16);
    CHECK_DTYPE(wk_q_packed, torch::kUInt8);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);

    TORCH_CHECK(payloads.dim() == 3, "payloads must be [batch_size, num_chunks, payload_bytes]");
    TORCH_CHECK(token_starts.dim() == 2, "token_starts must be [batch_size, num_chunks]");
    TORCH_CHECK(token_lens.dim() == 2, "token_lens must be [batch_size, num_chunks]");
    TORCH_CHECK(token_positions.dim() == 2, "token_positions must be [batch_size, past_len]");
    TORCH_CHECK(q_rope.dim() == 3, "q_rope must be [batch_size, num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed.dim() == 2, "wk_q_packed must be [out_dim, hidden_dim / 2]");
    TORCH_CHECK(cos.dim() == 2, "cos must be [rope_len, head_dim]");
    TORCH_CHECK(sin.dim() == 2, "sin must be [rope_len, head_dim]");

    TORCH_CHECK(past_len > 0, "past_len must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(hidden_group_size > 0, "hidden_group_size must be > 0");
    TORCH_CHECK(wk_group_size > 0, "wk_group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");

    TORCH_CHECK(hidden_dim % 2 == 0, "hidden_dim must be divisible by 2 for W_K int4 packing");
    TORCH_CHECK(hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for hidden int2 packing");
    TORCH_CHECK(hidden_dim % hidden_group_size == 0, "hidden_dim must be divisible by hidden_group_size");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even for Llama rotate_half");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t batch_size = payloads.size(0);
    const int64_t num_chunks = payloads.size(1);
    const int64_t out_dim = num_key_value_heads * head_dim;

    TORCH_CHECK(batch_size > 0, "batch_size must be > 0");
    TORCH_CHECK(q_rope.size(0) == batch_size, "q_rope batch size mismatch");
    TORCH_CHECK(token_starts.size(0) == batch_size, "token_starts batch size mismatch");
    TORCH_CHECK(token_lens.size(0) == batch_size, "token_lens batch size mismatch");
    TORCH_CHECK(token_positions.size(0) == batch_size, "token_positions batch size mismatch");
    TORCH_CHECK(token_starts.size(1) == num_chunks, "token_starts num_chunks mismatch");
    TORCH_CHECK(token_lens.size(1) == num_chunks, "token_lens num_chunks mismatch");
    TORCH_CHECK(token_positions.size(1) >= past_len, "token_positions must cover past_len");
    TORCH_CHECK(q_rope.size(1) == num_heads, "q_rope num_heads mismatch");
    TORCH_CHECK(q_rope.size(2) == head_dim, "q_rope head_dim mismatch");
    TORCH_CHECK(wk_q_packed.size(0) == out_dim, "wk_q_packed output dim mismatch");
    TORCH_CHECK(wk_q_packed.size(1) == hidden_dim / 2, "wk_q_packed hidden dim mismatch");
    TORCH_CHECK(cos.size(1) == head_dim, "cos head_dim mismatch");
    TORCH_CHECK(sin.size(1) == head_dim, "sin head_dim mismatch");

    TORCH_CHECK(
        payloads.get_device() == token_starts.get_device()
        && payloads.get_device() == token_lens.get_device()
        && payloads.get_device() == token_positions.get_device()
        && payloads.get_device() == q_rope.get_device()
        && payloads.get_device() == wk_q_packed.get_device()
        && payloads.get_device() == cos.get_device()
        && payloads.get_device() == sin.get_device(),
        "all CUDA tensors must be on the same device"
    );
}

void validate_m4_score_batched_groupdot_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& token_positions,
    const torch::Tensor& q_rope,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_qsum,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    validate_m4_score_batched_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        cos,
        sin,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    CHECK_CUDA(wk_qsum);
    CHECK_CONTIGUOUS(wk_qsum);
    CHECK_DTYPE(wk_qsum, torch::kInt32);

    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t wk_num_groups = hidden_dim / wk_group_size;

    TORCH_CHECK(hidden_group_size == 128, "groupdot M4 currently requires hidden_group_size == 128");
    TORCH_CHECK(outlier_k == 0, "groupdot M4 currently requires outlier_k == 0");
    TORCH_CHECK(wk_group_size == 128, "groupdot M4 currently requires wk_group_size == 128");
    TORCH_CHECK(hidden_dim % 128 == 0, "groupdot M4 currently requires hidden_dim % 128 == 0");
    TORCH_CHECK(head_dim <= M3_SCORE_THREADS, "groupdot M4 currently requires head_dim <= 256");
    TORCH_CHECK(wk_qsum.dim() == 2, "wk_qsum must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_qsum.size(0) == out_dim, "wk_qsum output dim mismatch");
    TORCH_CHECK(wk_qsum.size(1) == wk_num_groups, "wk_qsum group dim mismatch");
    TORCH_CHECK(wk_qsum.get_device() == payloads.get_device(), "wk_qsum must be on the same CUDA device as payloads");
}


void validate_m4_score_batched_groupdot_reordered_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& token_positions,
    const torch::Tensor& q_rope,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    CHECK_CUDA(payloads);
    CHECK_CUDA(token_starts);
    CHECK_CUDA(token_lens);
    CHECK_CUDA(token_positions);
    CHECK_CUDA(q_rope);
    CHECK_CUDA(wk_q_packed_reordered);
    CHECK_CUDA(wk_scale_reordered);
    CHECK_CUDA(wk_min_reordered);
    CHECK_CUDA(wk_qsum_reordered);
    CHECK_CUDA(cos);
    CHECK_CUDA(sin);

    CHECK_CONTIGUOUS(payloads);
    CHECK_CONTIGUOUS(token_starts);
    CHECK_CONTIGUOUS(token_lens);
    CHECK_CONTIGUOUS(token_positions);
    CHECK_CONTIGUOUS(q_rope);
    CHECK_CONTIGUOUS(wk_q_packed_reordered);
    CHECK_CONTIGUOUS(wk_scale_reordered);
    CHECK_CONTIGUOUS(wk_min_reordered);
    CHECK_CONTIGUOUS(wk_qsum_reordered);
    CHECK_CONTIGUOUS(cos);
    CHECK_CONTIGUOUS(sin);

    CHECK_DTYPE(payloads, torch::kUInt8);
    CHECK_DTYPE(token_starts, torch::kInt32);
    CHECK_DTYPE(token_lens, torch::kInt32);
    CHECK_DTYPE(token_positions, torch::kInt64);
    CHECK_DTYPE(q_rope, torch::kFloat16);
    CHECK_DTYPE(wk_q_packed_reordered, torch::kUInt8);
    CHECK_DTYPE(wk_scale_reordered, torch::kFloat16);
    CHECK_DTYPE(wk_min_reordered, torch::kFloat16);
    CHECK_DTYPE(wk_qsum_reordered, torch::kInt32);
    CHECK_DTYPE(cos, torch::kFloat16);
    CHECK_DTYPE(sin, torch::kFloat16);

    TORCH_CHECK(payloads.dim() == 3, "payloads must be [batch_size, num_chunks, payload_bytes]");
    TORCH_CHECK(token_starts.dim() == 2, "token_starts must be [batch_size, num_chunks]");
    TORCH_CHECK(token_lens.dim() == 2, "token_lens must be [batch_size, num_chunks]");
    TORCH_CHECK(token_positions.dim() == 2, "token_positions must be [batch_size, past_len]");
    TORCH_CHECK(q_rope.dim() == 3, "q_rope must be [batch_size, num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed_reordered.dim() == 4, "wk_q_packed_reordered must be [num_key_value_heads, hidden_dim / wk_group_size, wk_group_size / 2, head_dim]");
    TORCH_CHECK(wk_scale_reordered.dim() == 3, "wk_scale_reordered must be [num_key_value_heads, hidden_dim / wk_group_size, head_dim]");
    TORCH_CHECK(wk_min_reordered.dim() == 3, "wk_min_reordered must be [num_key_value_heads, hidden_dim / wk_group_size, head_dim]");
    TORCH_CHECK(wk_qsum_reordered.dim() == 3, "wk_qsum_reordered must be [num_key_value_heads, hidden_dim / wk_group_size, head_dim]");
    TORCH_CHECK(cos.dim() == 2, "cos must be [rope_len, head_dim]");
    TORCH_CHECK(sin.dim() == 2, "sin must be [rope_len, head_dim]");

    TORCH_CHECK(past_len > 0, "past_len must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(hidden_group_size > 0, "hidden_group_size must be > 0");
    TORCH_CHECK(wk_group_size > 0, "wk_group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");

    TORCH_CHECK(hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for hidden int2 packing");
    TORCH_CHECK(hidden_dim % hidden_group_size == 0, "hidden_dim must be divisible by hidden_group_size");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even for Llama rotate_half");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t batch_size = payloads.size(0);
    const int64_t num_groups = hidden_dim / wk_group_size;
    const int64_t group_bytes = wk_group_size / 2;

    TORCH_CHECK(hidden_group_size == 128, "groupdot reordered M4 currently requires hidden_group_size == 128");
    TORCH_CHECK(outlier_k == 0, "groupdot reordered M4 currently requires outlier_k == 0");
    TORCH_CHECK(wk_group_size == 128, "groupdot reordered M4 currently requires wk_group_size == 128");
    TORCH_CHECK(hidden_dim % 128 == 0, "groupdot reordered M4 currently requires hidden_dim % 128 == 0");
    TORCH_CHECK(group_bytes == 64, "groupdot reordered M4 currently requires group_bytes == 64");
    TORCH_CHECK(head_dim <= M3_SCORE_THREADS, "groupdot reordered M4 currently requires head_dim <= 256");

    TORCH_CHECK(token_starts.size(0) == batch_size, "token_starts batch mismatch");
    TORCH_CHECK(token_lens.size(0) == batch_size, "token_lens batch mismatch");
    TORCH_CHECK(token_positions.size(0) == batch_size, "token_positions batch mismatch");
    TORCH_CHECK(q_rope.size(0) == batch_size, "q_rope batch mismatch");
    TORCH_CHECK(token_starts.size(1) == payloads.size(1), "token_starts num_chunks mismatch");
    TORCH_CHECK(token_lens.size(1) == payloads.size(1), "token_lens num_chunks mismatch");
    TORCH_CHECK(token_positions.size(1) >= past_len, "token_positions must cover past_len");
    TORCH_CHECK(q_rope.size(1) == num_heads, "q_rope num_heads mismatch");
    TORCH_CHECK(q_rope.size(2) == head_dim, "q_rope head_dim mismatch");
    TORCH_CHECK(cos.size(1) == head_dim, "cos head_dim mismatch");
    TORCH_CHECK(sin.size(1) == head_dim, "sin head_dim mismatch");

    TORCH_CHECK(
        wk_q_packed_reordered.size(0) == num_key_value_heads
        && wk_q_packed_reordered.size(1) == num_groups
        && wk_q_packed_reordered.size(2) == group_bytes
        && wk_q_packed_reordered.size(3) == head_dim,
        "wk_q_packed_reordered shape mismatch"
    );
    TORCH_CHECK(
        wk_scale_reordered.size(0) == num_key_value_heads
        && wk_scale_reordered.size(1) == num_groups
        && wk_scale_reordered.size(2) == head_dim,
        "wk_scale_reordered shape mismatch"
    );
    TORCH_CHECK(
        wk_min_reordered.size(0) == num_key_value_heads
        && wk_min_reordered.size(1) == num_groups
        && wk_min_reordered.size(2) == head_dim,
        "wk_min_reordered shape mismatch"
    );
    TORCH_CHECK(
        wk_qsum_reordered.size(0) == num_key_value_heads
        && wk_qsum_reordered.size(1) == num_groups
        && wk_qsum_reordered.size(2) == head_dim,
        "wk_qsum_reordered shape mismatch"
    );

    TORCH_CHECK(
        payloads.get_device() == token_starts.get_device()
        && payloads.get_device() == token_lens.get_device()
        && payloads.get_device() == token_positions.get_device()
        && payloads.get_device() == q_rope.get_device()
        && payloads.get_device() == wk_q_packed_reordered.get_device()
        && payloads.get_device() == wk_scale_reordered.get_device()
        && payloads.get_device() == wk_min_reordered.get_device()
        && payloads.get_device() == wk_qsum_reordered.get_device()
        && payloads.get_device() == cos.get_device()
        && payloads.get_device() == sin.get_device(),
        "all CUDA tensors must be on the same device"
    );
}


void validate_m4_score_no_rope_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& q,
    const torch::Tensor& wk_q_packed,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    CHECK_CUDA(payloads);
    CHECK_CUDA(token_starts);
    CHECK_CUDA(token_lens);
    CHECK_CUDA(q);
    CHECK_CUDA(wk_q_packed);

    CHECK_CONTIGUOUS(payloads);
    CHECK_CONTIGUOUS(token_starts);
    CHECK_CONTIGUOUS(token_lens);
    CHECK_CONTIGUOUS(q);
    CHECK_CONTIGUOUS(wk_q_packed);

    CHECK_DTYPE(payloads, torch::kUInt8);
    CHECK_DTYPE(token_starts, torch::kInt32);
    CHECK_DTYPE(token_lens, torch::kInt32);
    CHECK_DTYPE(q, torch::kFloat16);
    CHECK_DTYPE(wk_q_packed, torch::kUInt8);

    TORCH_CHECK(payloads.dim() == 2, "payloads must be [num_chunks, payload_bytes]");
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(wk_q_packed.dim() == 2, "wk_q_packed must be [out_dim, hidden_dim / 2]");

    TORCH_CHECK(past_len > 0, "past_len must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(hidden_group_size > 0, "hidden_group_size must be > 0");
    TORCH_CHECK(wk_group_size > 0, "wk_group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");

    TORCH_CHECK(hidden_dim % 2 == 0, "hidden_dim must be divisible by 2 for W_K int4 packing");
    TORCH_CHECK(hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for hidden int2 packing");
    TORCH_CHECK(hidden_dim % hidden_group_size == 0, "hidden_dim must be divisible by hidden_group_size");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t out_dim = num_key_value_heads * head_dim;

    TORCH_CHECK(q.size(0) == num_heads, "q num_heads mismatch");
    TORCH_CHECK(q.size(1) == head_dim, "q head_dim mismatch");
    TORCH_CHECK(wk_q_packed.size(0) == out_dim, "wk_q_packed output dim mismatch");
    TORCH_CHECK(wk_q_packed.size(1) == hidden_dim / 2, "wk_q_packed hidden dim mismatch");
    TORCH_CHECK(token_starts.numel() == payloads.size(0), "token_starts size mismatch");
    TORCH_CHECK(token_lens.numel() == payloads.size(0), "token_lens size mismatch");

    TORCH_CHECK(
        payloads.get_device() == q.get_device()
        && payloads.get_device() == wk_q_packed.get_device(),
        "all CUDA tensors must be on the same device"
    );
}

void infer_m4_payload_layout(
    const torch::Tensor& payloads,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int* inferred_chunk_tokens,
    int64_t* hidden_num_groups,
    int64_t* scale_bytes_len,
    int64_t* min_bytes_len,
    int64_t* idx_bytes_len,
    int64_t* val_bytes_len
) {
    *hidden_num_groups = hidden_dim / hidden_group_size;

    const int64_t bytes_per_token =
        (*hidden_num_groups) * 2
        + (*hidden_num_groups) * 2
        + outlier_k * 2
        + outlier_k * 2
        + hidden_dim / 4;

    TORCH_CHECK(bytes_per_token > 0, "invalid bytes_per_token");

    TORCH_CHECK(
        payloads.size(1) % bytes_per_token == 0,
        "payload byte length is not divisible by inferred bytes_per_token"
    );

    *inferred_chunk_tokens =
        static_cast<int>(payloads.size(1) / bytes_per_token);

    *scale_bytes_len =
        static_cast<int64_t>(*inferred_chunk_tokens) * (*hidden_num_groups) * 2;

    *min_bytes_len =
        static_cast<int64_t>(*inferred_chunk_tokens) * (*hidden_num_groups) * 2;

    *idx_bytes_len =
        static_cast<int64_t>(*inferred_chunk_tokens) * outlier_k * 2;

    *val_bytes_len =
        static_cast<int64_t>(*inferred_chunk_tokens) * outlier_k * 2;
}

}  // namespace

torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    validate_m4_score_common_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        cos,
        sin,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    CHECK_CUDA(wk_scale);
    CHECK_CUDA(wk_min);
    CHECK_CONTIGUOUS(wk_scale);
    CHECK_CONTIGUOUS(wk_min);
    CHECK_DTYPE(wk_scale, torch::kFloat16);
    CHECK_DTYPE(wk_min, torch::kFloat16);

    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t wk_num_groups = hidden_dim / wk_group_size;

    TORCH_CHECK(wk_scale.dim() == 2, "wk_scale must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_min.dim() == 2, "wk_min must be [out_dim, hidden_dim / wk_group_size]");

    TORCH_CHECK(wk_scale.size(0) == out_dim, "wk_scale output dim mismatch");
    TORCH_CHECK(wk_scale.size(1) == wk_num_groups, "wk_scale group dim mismatch");
    TORCH_CHECK(wk_min.size(0) == out_dim, "wk_min output dim mismatch");
    TORCH_CHECK(wk_min.size(1) == wk_num_groups, "wk_min group dim mismatch");

    TORCH_CHECK(
        wk_scale.get_device() == payloads.get_device()
        && wk_min.get_device() == payloads.get_device(),
        "wk_scale and wk_min must be on the same CUDA device as payloads"
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto scores = torch::empty(
        {num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());

    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len)
    );

    grouped_asym_int2_score_ds_int4_wk_asym_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_starts.data_ptr<int>(),
        token_lens.data_ptr<int>(),
        token_positions.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(q_rope.data_ptr<at::Half>()),
        wk_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int>(payloads.size(0)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(wk_num_groups),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return scores;
}


torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_batched_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    validate_m4_score_batched_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        cos,
        sin,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    CHECK_CUDA(wk_scale);
    CHECK_CUDA(wk_min);
    CHECK_CONTIGUOUS(wk_scale);
    CHECK_CONTIGUOUS(wk_min);
    CHECK_DTYPE(wk_scale, torch::kFloat16);
    CHECK_DTYPE(wk_min, torch::kFloat16);

    const int64_t batch_size = payloads.size(0);
    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t wk_num_groups = hidden_dim / wk_group_size;

    TORCH_CHECK(hidden_group_size == 128, "batched M4 currently requires hidden_group_size == 128");
    TORCH_CHECK(outlier_k == 0, "batched M4 currently requires outlier_k == 0");
    TORCH_CHECK(wk_group_size == 128, "batched M4 currently requires wk_group_size == 128");

    TORCH_CHECK(wk_scale.dim() == 2, "wk_scale must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_min.dim() == 2, "wk_min must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_scale.size(0) == out_dim, "wk_scale output dim mismatch");
    TORCH_CHECK(wk_scale.size(1) == wk_num_groups, "wk_scale group dim mismatch");
    TORCH_CHECK(wk_min.size(0) == out_dim, "wk_min output dim mismatch");
    TORCH_CHECK(wk_min.size(1) == wk_num_groups, "wk_min group dim mismatch");
    TORCH_CHECK(
        wk_scale.get_device() == payloads.get_device()
        && wk_min.get_device() == payloads.get_device(),
        "wk_scale and wk_min must be on the same CUDA device as payloads"
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads.select(0, 0),
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto scores = torch::empty(
        {batch_size, num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());

    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len),
        static_cast<unsigned int>(batch_size)
    );

    grouped_asym_int2_score_ds_int4_wk_asym_batched_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        static_cast<int64_t>(payloads.stride(1)),
        token_starts.data_ptr<int>(),
        static_cast<int64_t>(token_starts.stride(0)),
        token_lens.data_ptr<int>(),
        static_cast<int64_t>(token_lens.stride(0)),
        token_positions.data_ptr<int64_t>(),
        static_cast<int64_t>(token_positions.stride(0)),
        reinterpret_cast<const __half*>(q_rope.data_ptr<at::Half>()),
        static_cast<int64_t>(q_rope.stride(0)),
        static_cast<int64_t>(q_rope.stride(1)),
        wk_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int64_t>(scores.stride(0)),
        static_cast<int64_t>(scores.stride(1)),
        static_cast<int>(batch_size),
        static_cast<int>(payloads.size(1)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(wk_num_groups),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return scores;
}

torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_batched_groupdot_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor wk_qsum,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    validate_m4_score_batched_groupdot_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed,
        wk_qsum,
        cos,
        sin,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    CHECK_CUDA(wk_scale);
    CHECK_CUDA(wk_min);
    CHECK_CUDA(wk_qsum);
    CHECK_CONTIGUOUS(wk_scale);
    CHECK_CONTIGUOUS(wk_min);
    CHECK_CONTIGUOUS(wk_qsum);
    CHECK_DTYPE(wk_scale, torch::kFloat16);
    CHECK_DTYPE(wk_min, torch::kFloat16);
    CHECK_DTYPE(wk_qsum, torch::kInt32);

    const int64_t batch_size = payloads.size(0);
    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t wk_num_groups = hidden_dim / wk_group_size;

    TORCH_CHECK(wk_scale.dim() == 2, "wk_scale must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_min.dim() == 2, "wk_min must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_qsum.dim() == 2, "wk_qsum must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_scale.size(0) == out_dim, "wk_scale output dim mismatch");
    TORCH_CHECK(wk_scale.size(1) == wk_num_groups, "wk_scale group dim mismatch");
    TORCH_CHECK(wk_min.size(0) == out_dim, "wk_min output dim mismatch");
    TORCH_CHECK(wk_min.size(1) == wk_num_groups, "wk_min group dim mismatch");
    TORCH_CHECK(wk_qsum.size(0) == out_dim, "wk_qsum output dim mismatch");
    TORCH_CHECK(wk_qsum.size(1) == wk_num_groups, "wk_qsum group dim mismatch");
    TORCH_CHECK(
        wk_scale.get_device() == payloads.get_device()
        && wk_min.get_device() == payloads.get_device()
        && wk_qsum.get_device() == payloads.get_device(),
        "wk_scale, wk_min, and wk_qsum must be on the same CUDA device as payloads"
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads.select(0, 0),
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto scores = torch::empty(
        {batch_size, num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len),
        static_cast<unsigned int>(batch_size)
    );

    grouped_asym_int2_score_ds_int4_wk_asym_batched_groupdot_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        static_cast<int64_t>(payloads.stride(1)),
        token_starts.data_ptr<int>(),
        static_cast<int64_t>(token_starts.stride(0)),
        token_lens.data_ptr<int>(),
        static_cast<int64_t>(token_lens.stride(0)),
        token_positions.data_ptr<int64_t>(),
        static_cast<int64_t>(token_positions.stride(0)),
        reinterpret_cast<const __half*>(q_rope.data_ptr<at::Half>()),
        static_cast<int64_t>(q_rope.stride(0)),
        static_cast<int64_t>(q_rope.stride(1)),
        wk_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>()),
        wk_qsum.data_ptr<int>(),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int64_t>(scores.stride(0)),
        static_cast<int64_t>(scores.stride(1)),
        static_cast<int>(batch_size),
        static_cast<int>(payloads.size(1)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(wk_num_groups),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return scores;
}


torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_batched_groupdot_reordered_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    validate_m4_score_batched_groupdot_reordered_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        cos,
        sin,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    const int64_t batch_size = payloads.size(0);
    const c10::cuda::CUDAGuard device_guard(payloads.device());

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads.select(0, 0),
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto scores = torch::empty(
        {batch_size, num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len),
        static_cast<unsigned int>(batch_size)
    );

    grouped_asym_int2_score_ds_int4_wk_asym_batched_groupdot_reordered_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        static_cast<int64_t>(payloads.stride(1)),
        token_starts.data_ptr<int>(),
        static_cast<int64_t>(token_starts.stride(0)),
        token_lens.data_ptr<int>(),
        static_cast<int64_t>(token_lens.stride(0)),
        token_positions.data_ptr<int64_t>(),
        static_cast<int64_t>(token_positions.stride(0)),
        reinterpret_cast<const __half*>(q_rope.data_ptr<at::Half>()),
        static_cast<int64_t>(q_rope.stride(0)),
        static_cast<int64_t>(q_rope.stride(1)),
        wk_q_packed_reordered.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
        wk_qsum_reordered.data_ptr<int>(),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int64_t>(scores.stride(0)),
        static_cast<int64_t>(scores.stride(1)),
        static_cast<int>(batch_size),
        static_cast<int>(payloads.size(1)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return scores;
}


torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_positions,
    torch::Tensor q_rope,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    validate_m4_score_batched_groupdot_reordered_args(
        payloads,
        token_starts,
        token_lens,
        token_positions,
        q_rope,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        cos,
        sin,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    const int64_t batch_size = payloads.size(0);
    const c10::cuda::CUDAGuard device_guard(payloads.device());

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads.select(0, 0),
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto scores = torch::empty(
        {batch_size, num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len),
        static_cast<unsigned int>(batch_size)
    );

    grouped_asym_int2_score_ds_int4_wk_asym_batched_groupdot_reordered_dp4a_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        static_cast<int64_t>(payloads.stride(1)),
        token_starts.data_ptr<int>(),
        static_cast<int64_t>(token_starts.stride(0)),
        token_lens.data_ptr<int>(),
        static_cast<int64_t>(token_lens.stride(0)),
        token_positions.data_ptr<int64_t>(),
        static_cast<int64_t>(token_positions.stride(0)),
        reinterpret_cast<const __half*>(q_rope.data_ptr<at::Half>()),
        static_cast<int64_t>(q_rope.stride(0)),
        static_cast<int64_t>(q_rope.stride(1)),
        wk_q_packed_reordered.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
        wk_qsum_reordered.data_ptr<int>(),
        reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int64_t>(scores.stride(0)),
        static_cast<int64_t>(scores.stride(1)),
        static_cast<int>(batch_size),
        static_cast<int>(payloads.size(1)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return scores;
}


torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_no_rope_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor q,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    validate_m4_score_no_rope_args(
        payloads,
        token_starts,
        token_lens,
        q,
        wk_q_packed,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    CHECK_CUDA(wk_scale);
    CHECK_CUDA(wk_min);
    CHECK_CONTIGUOUS(wk_scale);
    CHECK_CONTIGUOUS(wk_min);
    CHECK_DTYPE(wk_scale, torch::kFloat16);
    CHECK_DTYPE(wk_min, torch::kFloat16);

    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t wk_num_groups = hidden_dim / wk_group_size;

    TORCH_CHECK(wk_scale.dim() == 2, "wk_scale must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_min.dim() == 2, "wk_min must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_scale.size(0) == out_dim, "wk_scale output dim mismatch");
    TORCH_CHECK(wk_scale.size(1) == wk_num_groups, "wk_scale group dim mismatch");
    TORCH_CHECK(wk_min.size(0) == out_dim, "wk_min output dim mismatch");
    TORCH_CHECK(wk_min.size(1) == wk_num_groups, "wk_min group dim mismatch");
    TORCH_CHECK(
        wk_scale.get_device() == payloads.get_device()
        && wk_min.get_device() == payloads.get_device(),
        "wk_scale and wk_min must be on the same CUDA device as payloads"
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto scores = torch::empty(
        {num_heads, past_len},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len)
    );

    grouped_asym_int2_score_ds_int4_wk_asym_no_rope_kernel<<<
        grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_starts.data_ptr<int>(),
        token_lens.data_ptr<int>(),
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        wk_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>()),
        scores.data_ptr<float>(),
        static_cast<int>(payloads.size(0)),
        static_cast<int>(past_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(wk_num_groups),
        static_cast<float>(softmax_scale),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}


enum GroupedAsymInt2CoeffBackend : int64_t {
    kGroupedCoeffBackendReference = 0,
    kGroupedCoeffBackendBodySplit = 1,
    kGroupedCoeffBackendFastK0 = 2,
};

struct GroupedAsymInt2CoeffPayloadLayout {
    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;
    int64_t wk_num_groups = 0;
};

struct GroupedAsymInt2CoeffTimingBreakdown {
    double grouped_coeff_total_ms = 0.0;
    double grouped_coeff_hidden_coeff_ms = 0.0;
    double grouped_coeff_int2_body_ms = 0.0;
    double grouped_coeff_outlier_correction_ms = 0.0;
    double grouped_coeff_add_scale_ms = 0.0;
    double grouped_coeff_lookup_ms = 0.0;

    py::dict to_dict() const {
        py::dict out;
        out["grouped_coeff_total_ms"] = grouped_coeff_total_ms;
        out["grouped_coeff_hidden_coeff_ms"] = grouped_coeff_hidden_coeff_ms;
        out["grouped_coeff_int2_body_ms"] = grouped_coeff_int2_body_ms;
        out["grouped_coeff_outlier_correction_ms"] = grouped_coeff_outlier_correction_ms;
        out["grouped_coeff_add_scale_ms"] = grouped_coeff_add_scale_ms;
        out["grouped_coeff_lookup_ms"] = grouped_coeff_lookup_ms;
        return out;
    }
};

inline bool grouped_coeff_backend_uses_split(int64_t coeff_backend) {
    return coeff_backend == kGroupedCoeffBackendBodySplit || coeff_backend == kGroupedCoeffBackendFastK0;
}

inline bool grouped_coeff_group_size_supported(int64_t hidden_group_size) {
    return hidden_group_size > 0
        && hidden_group_size <= M3_SCORE_THREADS
        && (M3_SCORE_THREADS % hidden_group_size) == 0
        && (hidden_group_size & (hidden_group_size - 1)) == 0;
}

void validate_m4_coeff_token_lookup_args(
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    int64_t past_len,
    const torch::Tensor& payloads
) {
    CHECK_CUDA(token_chunk_indices);
    CHECK_CUDA(token_local_indices);
    CHECK_CONTIGUOUS(token_chunk_indices);
    CHECK_CONTIGUOUS(token_local_indices);
    CHECK_DTYPE(token_chunk_indices, torch::kInt32);
    CHECK_DTYPE(token_local_indices, torch::kInt32);
    TORCH_CHECK(token_chunk_indices.dim() == 1, "token_chunk_indices must be [past_len]");
    TORCH_CHECK(token_local_indices.dim() == 1, "token_local_indices must be [past_len]");
    TORCH_CHECK(token_chunk_indices.numel() == past_len, "token_chunk_indices length mismatch");
    TORCH_CHECK(token_local_indices.numel() == past_len, "token_local_indices length mismatch");
    TORCH_CHECK(
        token_chunk_indices.get_device() == payloads.get_device()
            && token_local_indices.get_device() == payloads.get_device(),
        "token lookup tensors must be on the same CUDA device as payloads"
    );
}

inline void grouped_coeff_check_cuda_runtime(cudaError_t status, const char* action) {
    TORCH_CHECK(status == cudaSuccess, action, " failed: ", cudaGetErrorString(status));
}

class GroupedCoeffScopedCudaEventTimer {
public:
    explicit GroupedCoeffScopedCudaEventTimer(cudaStream_t stream) : stream_(stream) {
        grouped_coeff_check_cuda_runtime(cudaEventCreateWithFlags(&start_, cudaEventDefault), "cudaEventCreate(start)");
        grouped_coeff_check_cuda_runtime(cudaEventCreateWithFlags(&end_, cudaEventDefault), "cudaEventCreate(end)");
    }

    ~GroupedCoeffScopedCudaEventTimer() {
        if (start_ != nullptr) {
            (void)cudaEventDestroy(start_);
        }
        if (end_ != nullptr) {
            (void)cudaEventDestroy(end_);
        }
    }

    void start_sync() {
        grouped_coeff_check_cuda_runtime(cudaStreamSynchronize(stream_), "cudaStreamSynchronize(start)");
        grouped_coeff_check_cuda_runtime(cudaEventRecord(start_, stream_), "cudaEventRecord(start)");
    }

    double stop_sync_ms() {
        grouped_coeff_check_cuda_runtime(cudaEventRecord(end_, stream_), "cudaEventRecord(end)");
        grouped_coeff_check_cuda_runtime(cudaEventSynchronize(end_), "cudaEventSynchronize(end)");
        float elapsed_ms = 0.0f;
        grouped_coeff_check_cuda_runtime(cudaEventElapsedTime(&elapsed_ms, start_, end_), "cudaEventElapsedTime");
        return static_cast<double>(elapsed_ms);
    }

private:
    cudaStream_t stream_;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t end_ = nullptr;
};

template <typename Fn>
auto grouped_coeff_run_profiled_phase(cudaStream_t stream, double* sink_ms, Fn&& fn) -> decltype(fn()) {
    GroupedCoeffScopedCudaEventTimer timer(stream);
    timer.start_sync();
    auto out = std::forward<Fn>(fn)();
    if (sink_ms != nullptr) {
        *sink_ms = timer.stop_sync_ms();
    }
    return out;
}

GroupedAsymInt2CoeffPayloadLayout validate_grouped_coeff_common_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& q,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    validate_m4_score_no_rope_args(
        payloads,
        token_starts,
        token_lens,
        q,
        wk_q_packed,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    CHECK_CUDA(wk_scale);
    CHECK_CUDA(wk_min);
    CHECK_CONTIGUOUS(wk_scale);
    CHECK_CONTIGUOUS(wk_min);
    CHECK_DTYPE(wk_scale, torch::kFloat16);
    CHECK_DTYPE(wk_min, torch::kFloat16);

    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t wk_num_groups = hidden_dim / wk_group_size;

    TORCH_CHECK(wk_scale.dim() == 2, "wk_scale must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_min.dim() == 2, "wk_min must be [out_dim, hidden_dim / wk_group_size]");
    TORCH_CHECK(wk_scale.size(0) == out_dim, "wk_scale output dim mismatch");
    TORCH_CHECK(wk_scale.size(1) == wk_num_groups, "wk_scale group dim mismatch");
    TORCH_CHECK(wk_min.size(0) == out_dim, "wk_min output dim mismatch");
    TORCH_CHECK(wk_min.size(1) == wk_num_groups, "wk_min group dim mismatch");
    TORCH_CHECK(
        wk_scale.get_device() == payloads.get_device()
        && wk_min.get_device() == payloads.get_device(),
        "wk_scale and wk_min must be on the same CUDA device as payloads"
    );

    GroupedAsymInt2CoeffPayloadLayout layout;
    layout.wk_num_groups = wk_num_groups;
    infer_m4_payload_layout(
        payloads,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &layout.inferred_chunk_tokens,
        &layout.hidden_num_groups,
        &layout.scale_bytes_len,
        &layout.min_bytes_len,
        &layout.idx_bytes_len,
        &layout.val_bytes_len
    );
    return layout;
}

GroupedAsymInt2CoeffPayloadLayout validate_grouped_coeff_backend_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& q,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    int64_t coeff_backend
) {
    TORCH_CHECK(
        coeff_backend == kGroupedCoeffBackendReference
            || coeff_backend == kGroupedCoeffBackendBodySplit
            || coeff_backend == kGroupedCoeffBackendFastK0,
        "unsupported grouped coeff backend: ", coeff_backend
    );

    auto layout = validate_grouped_coeff_common_args(
        payloads,
        token_starts,
        token_lens,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    if (grouped_coeff_backend_uses_split(coeff_backend)) {
        validate_m4_coeff_token_lookup_args(
            token_chunk_indices,
            token_local_indices,
            past_len,
            payloads
        );
        TORCH_CHECK(
            grouped_coeff_group_size_supported(hidden_group_size),
            "grouped coeff split backend currently requires hidden_group_size to be a power-of-two divisor of ",
            M3_SCORE_THREADS,
            "; got ",
            hidden_group_size
        );
    }

    if (coeff_backend == kGroupedCoeffBackendFastK0) {
        TORCH_CHECK(
            outlier_k == 0,
            "HS_GROUPED_ASYM_INT2_COEFF_BACKEND=fast-k0 requires outlier_k == 0; got outlier_k=",
            outlier_k
        );
    }

    return layout;
}

torch::Tensor launch_grouped_coeff_hidden_coeffs(
    const torch::Tensor& q,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    int64_t wk_num_groups
) {
    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto hidden_coeffs = torch::empty(
        {num_heads, hidden_dim},
        torch::TensorOptions().dtype(torch::kFloat32).device(q.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    const int kv_group_size = static_cast<int>(num_heads / num_key_value_heads);
    const int64_t coeff_total = num_heads * hidden_dim;
    const dim3 coeff_grid(static_cast<unsigned int>((coeff_total + THREADS - 1) / THREADS));

    grouped_asym_int2_project_query_wk_hidden_ds_int4_kernel<<<
        coeff_grid,
        THREADS,
        0,
        stream
    >>>(
        q_f32.data_ptr<float>(),
        wk_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>()),
        hidden_coeffs.data_ptr<float>(),
        static_cast<int>(num_heads),
        static_cast<int>(head_dim),
        static_cast<int>(hidden_dim),
        static_cast<int>(wk_group_size),
        static_cast<int>(wk_num_groups),
        kv_group_size
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return hidden_coeffs;
}

torch::Tensor launch_grouped_coeff_reference_scores(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& hidden_coeffs,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    double softmax_scale,
    const GroupedAsymInt2CoeffPayloadLayout& layout
) {
    auto scores = torch::empty(
        {num_heads, past_len},
        torch::TensorOptions().dtype(torch::kFloat32).device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 score_grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len)
    );

    grouped_asym_int2_score_from_hidden_coeffs_no_rope_kernel<<<
        score_grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_starts.data_ptr<int>(),
        token_lens.data_ptr<int>(),
        hidden_coeffs.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(payloads.size(0)),
        static_cast<int>(past_len),
        layout.inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(layout.hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        static_cast<float>(softmax_scale),
        layout.scale_bytes_len,
        layout.min_bytes_len,
        layout.idx_bytes_len,
        layout.val_bytes_len
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

torch::Tensor launch_grouped_coeff_body_scores(
    const torch::Tensor& payloads,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& hidden_coeffs,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t num_heads,
    const GroupedAsymInt2CoeffPayloadLayout& layout
) {
    auto scores = torch::empty(
        {num_heads, past_len},
        torch::TensorOptions().dtype(torch::kFloat32).device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 score_grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len)
    );

    grouped_asym_int2_score_from_hidden_coeffs_body_no_rope_kernel<<<
        score_grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_chunk_indices.data_ptr<int>(),
        token_local_indices.data_ptr<int>(),
        hidden_coeffs.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(past_len),
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(layout.hidden_num_groups),
        static_cast<int>(num_heads),
        layout.scale_bytes_len,
        layout.min_bytes_len,
        layout.idx_bytes_len,
        layout.val_bytes_len
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

torch::Tensor launch_grouped_coeff_outlier_scores(
    const torch::Tensor& payloads,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& hidden_coeffs,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    const GroupedAsymInt2CoeffPayloadLayout& layout
) {
    auto scores = torch::zeros(
        {num_heads, past_len},
        torch::TensorOptions().dtype(torch::kFloat32).device(payloads.device())
    );
    if (outlier_k <= 0) {
        return scores;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    const dim3 score_grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(past_len)
    );

    grouped_asym_int2_score_from_hidden_coeffs_outlier_correction_no_rope_kernel<<<
        score_grid,
        M3_SCORE_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_chunk_indices.data_ptr<int>(),
        token_local_indices.data_ptr<int>(),
        hidden_coeffs.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(past_len),
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(layout.hidden_num_groups),
        static_cast<int>(outlier_k),
        static_cast<int>(num_heads),
        layout.scale_bytes_len,
        layout.min_bytes_len,
        layout.idx_bytes_len,
        layout.val_bytes_len
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

torch::Tensor launch_grouped_coeff_add_scale_scores(
    const torch::Tensor& body_scores,
    const torch::Tensor* outlier_scores,
    int64_t num_heads,
    int64_t past_len,
    double softmax_scale
) {
    auto scores = torch::empty_like(body_scores);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(body_scores.get_device());
    const int64_t total = num_heads * past_len;
    const dim3 grid(static_cast<unsigned int>((total + THREADS - 1) / THREADS));
    const bool has_outlier_scores = outlier_scores != nullptr;

    grouped_asym_int2_add_scale_scores_kernel<<<
        grid,
        THREADS,
        0,
        stream
    >>>(
        body_scores.data_ptr<float>(),
        has_outlier_scores ? outlier_scores->data_ptr<float>() : nullptr,
        scores.data_ptr<float>(),
        total,
        static_cast<float>(softmax_scale),
        has_outlier_scores
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_no_rope_coeff_int2_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor q,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale
) {
    auto layout = validate_grouped_coeff_common_args(
        payloads,
        token_starts,
        token_lens,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());
    auto hidden_coeffs = launch_grouped_coeff_hidden_coeffs(
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        layout.wk_num_groups
    );
    return launch_grouped_coeff_reference_scores(
        payloads,
        token_starts,
        token_lens,
        hidden_coeffs,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        softmax_scale,
        layout
    );
}

torch::Tensor grouped_asym_int2_outlier_score_ds_int4_wk_asym_no_rope_coeff_int2_backend_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor q,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    int64_t coeff_backend
) {
    auto layout = validate_grouped_coeff_backend_args(
        payloads,
        token_starts,
        token_lens,
        token_chunk_indices,
        token_local_indices,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        coeff_backend
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());
    auto hidden_coeffs = launch_grouped_coeff_hidden_coeffs(
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        layout.wk_num_groups
    );

    if (coeff_backend == kGroupedCoeffBackendReference) {
        return launch_grouped_coeff_reference_scores(
            payloads,
            token_starts,
            token_lens,
            hidden_coeffs,
            past_len,
            hidden_dim,
            hidden_group_size,
            outlier_k,
            num_heads,
            softmax_scale,
            layout
        );
    }

    auto body_scores = launch_grouped_coeff_body_scores(
        payloads,
        token_chunk_indices,
        token_local_indices,
        hidden_coeffs,
        past_len,
        hidden_dim,
        hidden_group_size,
        num_heads,
        layout
    );

    if (coeff_backend == kGroupedCoeffBackendFastK0 || outlier_k == 0) {
        return launch_grouped_coeff_add_scale_scores(
            body_scores,
            nullptr,
            num_heads,
            past_len,
            softmax_scale
        );
    }

    auto outlier_scores = launch_grouped_coeff_outlier_scores(
        payloads,
        token_chunk_indices,
        token_local_indices,
        hidden_coeffs,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        layout
    );
    return launch_grouped_coeff_add_scale_scores(
        body_scores,
        &outlier_scores,
        num_heads,
        past_len,
        softmax_scale
    );
}

std::tuple<torch::Tensor, py::dict> grouped_asym_int2_outlier_score_ds_int4_wk_asym_no_rope_coeff_int2_profiled_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor q,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    int64_t coeff_backend
) {
    auto layout = validate_grouped_coeff_backend_args(
        payloads,
        token_starts,
        token_lens,
        token_chunk_indices,
        token_local_indices,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        coeff_backend
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());
    GroupedAsymInt2CoeffTimingBreakdown timing;

    auto scores = grouped_coeff_run_profiled_phase(stream, &timing.grouped_coeff_total_ms, [&]() {
        auto hidden_coeffs = grouped_coeff_run_profiled_phase(stream, &timing.grouped_coeff_hidden_coeff_ms, [&]() {
            return launch_grouped_coeff_hidden_coeffs(
                q,
                wk_q_packed,
                wk_scale,
                wk_min,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                wk_group_size,
                layout.wk_num_groups
            );
        });

        if (coeff_backend == kGroupedCoeffBackendReference) {
            return grouped_coeff_run_profiled_phase(stream, &timing.grouped_coeff_int2_body_ms, [&]() {
                return launch_grouped_coeff_reference_scores(
                    payloads,
                    token_starts,
                    token_lens,
                    hidden_coeffs,
                    past_len,
                    hidden_dim,
                    hidden_group_size,
                    outlier_k,
                    num_heads,
                    softmax_scale,
                    layout
                );
            });
        }

        auto body_scores = grouped_coeff_run_profiled_phase(stream, &timing.grouped_coeff_int2_body_ms, [&]() {
            return launch_grouped_coeff_body_scores(
                payloads,
                token_chunk_indices,
                token_local_indices,
                hidden_coeffs,
                past_len,
                hidden_dim,
                hidden_group_size,
                num_heads,
                layout
            );
        });

        torch::Tensor outlier_scores;
        const torch::Tensor* outlier_ptr = nullptr;
        if (coeff_backend != kGroupedCoeffBackendFastK0 && outlier_k > 0) {
            outlier_scores = grouped_coeff_run_profiled_phase(stream, &timing.grouped_coeff_outlier_correction_ms, [&]() {
                return launch_grouped_coeff_outlier_scores(
                    payloads,
                    token_chunk_indices,
                    token_local_indices,
                    hidden_coeffs,
                    past_len,
                    hidden_dim,
                    hidden_group_size,
                    outlier_k,
                    num_heads,
                    layout
                );
            });
            outlier_ptr = &outlier_scores;
        }

        return grouped_coeff_run_profiled_phase(stream, &timing.grouped_coeff_add_scale_ms, [&]() {
            return launch_grouped_coeff_add_scale_scores(
                body_scores,
                outlier_ptr,
                num_heads,
                past_len,
                softmax_scale
            );
        });
    });

    return std::make_tuple(scores, timing.to_dict());
}

std::tuple<torch::Tensor, torch::Tensor> grouped_asym_int2_outlier_score_ds_int4_wk_asym_no_rope_coeff_int2_split_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor q,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    int64_t past_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    const int64_t coeff_backend = (outlier_k == 0) ? kGroupedCoeffBackendFastK0 : kGroupedCoeffBackendBodySplit;
    auto layout = validate_grouped_coeff_backend_args(
        payloads,
        token_starts,
        token_lens,
        token_chunk_indices,
        token_local_indices,
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        coeff_backend
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());
    auto hidden_coeffs = launch_grouped_coeff_hidden_coeffs(
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        layout.wk_num_groups
    );
    auto body_scores = launch_grouped_coeff_body_scores(
        payloads,
        token_chunk_indices,
        token_local_indices,
        hidden_coeffs,
        past_len,
        hidden_dim,
        hidden_group_size,
        num_heads,
        layout
    );
    auto outlier_scores = launch_grouped_coeff_outlier_scores(
        payloads,
        token_chunk_indices,
        token_local_indices,
        hidden_coeffs,
        past_len,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        num_heads,
        layout
    );
    return std::make_tuple(body_scores, outlier_scores);
}


namespace {

constexpr int M5_WEIGHTED_HIDDEN_THREADS = 128;

__global__ void grouped_asym_int2_weighted_hidden_sum_kernel(
    const uint8_t* __restrict__ payloads,
    const int64_t payload_stride,
    const int* __restrict__ token_starts,
    const int* __restrict__ token_lens,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    const int num_chunks,
    const int num_heads,
    const int encoded_len,
    const int chunk_tokens,
    const int hidden_dim,
    const int hidden_group_size,
    const int hidden_num_groups,
    const int outlier_k,
    const int64_t scale_bytes_len,
    const int64_t min_bytes_len,
    const int64_t idx_bytes_len,
    const int64_t val_bytes_len
) {
    const int head = static_cast<int>(blockIdx.x);
    const int hidden_tile = static_cast<int>(blockIdx.y);
    const int dim = hidden_tile * blockDim.x + static_cast<int>(threadIdx.x);

    if (head >= num_heads || dim >= hidden_dim) {
        return;
    }

    float acc = 0.0f;

    for (int c = 0; c < num_chunks; ++c) {
        const int token_start = token_starts[c];
        const int token_len = token_lens[c];

        const uint8_t* payload =
            payloads + static_cast<int64_t>(c) * payload_stride;

        for (int local_token = 0; local_token < token_len; ++local_token) {
            const int token_idx = token_start + local_token;

            if (token_idx < 0 || token_idx >= encoded_len) {
                continue;
            }

            const float a =
                alpha[static_cast<int64_t>(head) * encoded_len + token_idx];

            const float h_val = m3_dequant_grouped_asym_int2_outlier(
                payload,
                local_token,
                dim,
                chunk_tokens,
                hidden_dim,
                hidden_group_size,
                hidden_num_groups,
                outlier_k,
                scale_bytes_len,
                min_bytes_len,
                idx_bytes_len,
                val_bytes_len
            );

            acc += a * h_val;
        }
    }

    out[static_cast<int64_t>(head) * hidden_dim + dim] = acc;
}

void validate_m5_weighted_hidden_sum_args(
    const torch::Tensor& payloads,
    const torch::Tensor& token_starts,
    const torch::Tensor& token_lens,
    const torch::Tensor& alpha,
    int64_t encoded_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k
) {
    CHECK_CUDA(payloads);
    CHECK_CUDA(token_starts);
    CHECK_CUDA(token_lens);
    CHECK_CUDA(alpha);

    CHECK_CONTIGUOUS(payloads);
    CHECK_CONTIGUOUS(token_starts);
    CHECK_CONTIGUOUS(token_lens);
    CHECK_CONTIGUOUS(alpha);

    CHECK_DTYPE(payloads, torch::kUInt8);
    CHECK_DTYPE(token_starts, torch::kInt32);
    CHECK_DTYPE(token_lens, torch::kInt32);
    CHECK_DTYPE(alpha, torch::kFloat32);

    TORCH_CHECK(payloads.dim() == 2, "payloads must be [num_chunks, payload_bytes]");
    TORCH_CHECK(token_starts.dim() == 1, "token_starts must be 1D");
    TORCH_CHECK(token_lens.dim() == 1, "token_lens must be 1D");
    TORCH_CHECK(alpha.dim() == 2, "alpha must be [num_heads, encoded_len]");

    TORCH_CHECK(encoded_len > 0, "encoded_len must be > 0");
    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(hidden_group_size > 0, "hidden_group_size must be > 0");
    TORCH_CHECK(outlier_k >= 0, "outlier_k must be >= 0");

    TORCH_CHECK(hidden_dim % 4 == 0, "hidden_dim must be divisible by 4");
    TORCH_CHECK(
        hidden_dim % hidden_group_size == 0,
        "hidden_dim must be divisible by hidden_group_size"
    );

    TORCH_CHECK(
        token_starts.numel() == payloads.size(0),
        "token_starts size mismatch"
    );

    TORCH_CHECK(
        token_lens.numel() == payloads.size(0),
        "token_lens size mismatch"
    );

    TORCH_CHECK(
        alpha.size(1) == encoded_len,
        "alpha second dimension must equal encoded_len"
    );

    TORCH_CHECK(
        payloads.get_device() == token_starts.get_device()
        && payloads.get_device() == token_lens.get_device()
        && payloads.get_device() == alpha.get_device(),
        "all CUDA tensors must be on the same device"
    );
}

}  // namespace

torch::Tensor grouped_asym_int2_outlier_weighted_hidden_sum_cuda(
    torch::Tensor payloads,
    torch::Tensor token_starts,
    torch::Tensor token_lens,
    torch::Tensor alpha,
    int64_t encoded_len,
    int64_t hidden_dim,
    int64_t hidden_group_size,
    int64_t outlier_k
) {
    validate_m5_weighted_hidden_sum_args(
        payloads,
        token_starts,
        token_lens,
        alpha,
        encoded_len,
        hidden_dim,
        hidden_group_size,
        outlier_k
    );

    const c10::cuda::CUDAGuard device_guard(payloads.device());

    const int64_t num_heads = alpha.size(0);

    int inferred_chunk_tokens = 0;
    int64_t hidden_num_groups = 0;
    int64_t scale_bytes_len = 0;
    int64_t min_bytes_len = 0;
    int64_t idx_bytes_len = 0;
    int64_t val_bytes_len = 0;

    infer_m4_payload_layout(
        payloads,
        hidden_dim,
        hidden_group_size,
        outlier_k,
        &inferred_chunk_tokens,
        &hidden_num_groups,
        &scale_bytes_len,
        &min_bytes_len,
        &idx_bytes_len,
        &val_bytes_len
    );

    auto out = torch::empty(
        {num_heads, hidden_dim},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(payloads.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payloads.get_device());

    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(
            (hidden_dim + M5_WEIGHTED_HIDDEN_THREADS - 1)
            / M5_WEIGHTED_HIDDEN_THREADS
        )
    );

    grouped_asym_int2_weighted_hidden_sum_kernel<<<
        grid,
        M5_WEIGHTED_HIDDEN_THREADS,
        0,
        stream
    >>>(
        payloads.data_ptr<uint8_t>(),
        static_cast<int64_t>(payloads.stride(0)),
        token_starts.data_ptr<int>(),
        token_lens.data_ptr<int>(),
        alpha.data_ptr<float>(),
        out.data_ptr<float>(),
        static_cast<int>(payloads.size(0)),
        static_cast<int>(num_heads),
        static_cast<int>(encoded_len),
        inferred_chunk_tokens,
        static_cast<int>(hidden_dim),
        static_cast<int>(hidden_group_size),
        static_cast<int>(hidden_num_groups),
        static_cast<int>(outlier_k),
        scale_bytes_len,
        min_bytes_len,
        idx_bytes_len,
        val_bytes_len
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

namespace {

constexpr int M5C_WEIGHTED_VALUE_THREADS = 256;

__global__ void grouped_asym_int2_weighted_hidden_to_value_ds_int4_kernel(
    const float* __restrict__ z_hidden,
    const uint8_t* __restrict__ v_q_packed,
    const __half* __restrict__ v_scale,
    const __half* __restrict__ v_min,
    float* __restrict__ out,
    const int hidden_dim,
    const int num_heads,
    const int num_key_value_heads,
    const int head_dim,
    const int v_group_size,
    const int v_num_groups
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y);

    if (q_head >= num_heads || d >= head_dim) {
        return;
    }

    const int kv_group_size = num_heads / num_key_value_heads;
    const int kv_head = q_head / kv_group_size;
    const int v_row = kv_head * head_dim + d;

    float thread_sum = 0.0f;

    for (int hidden_i = threadIdx.x; hidden_i < hidden_dim; hidden_i += blockDim.x) {
        const float z = z_hidden[static_cast<int64_t>(q_head) * hidden_dim + hidden_i];

        const float w = m4_dequant_wk_ds_uint4_asym(
            v_q_packed,
            v_scale,
            v_min,
            v_row,
            hidden_i,
            hidden_dim,
            v_group_size,
            v_num_groups
        );

        thread_sum += z * w;
    }

    __shared__ float shared[M5C_WEIGHTED_VALUE_THREADS];

    shared[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = M5C_WEIGHTED_VALUE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[static_cast<int64_t>(q_head) * head_dim + d] = shared[0];
    }
}

void validate_m5c_weighted_hidden_to_value_ds_int4_args(
    const torch::Tensor& z_hidden,
    const torch::Tensor& v_q_packed,
    const torch::Tensor& v_scale,
    const torch::Tensor& v_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t v_group_size
) {
    CHECK_CUDA(z_hidden);
    CHECK_CUDA(v_q_packed);
    CHECK_CUDA(v_scale);
    CHECK_CUDA(v_min);

    CHECK_CONTIGUOUS(z_hidden);
    CHECK_CONTIGUOUS(v_q_packed);
    CHECK_CONTIGUOUS(v_scale);
    CHECK_CONTIGUOUS(v_min);

    CHECK_DTYPE(z_hidden, torch::kFloat32);
    CHECK_DTYPE(v_q_packed, torch::kUInt8);
    CHECK_DTYPE(v_scale, torch::kFloat16);
    CHECK_DTYPE(v_min, torch::kFloat16);

    TORCH_CHECK(z_hidden.dim() == 2, "z_hidden must be [num_heads, hidden_dim]");
    TORCH_CHECK(v_q_packed.dim() == 2, "v_q_packed must be [out_dim, hidden_dim / 2]");
    TORCH_CHECK(v_scale.dim() == 2, "v_scale must be [out_dim, hidden_dim / group_size]");
    TORCH_CHECK(v_min.dim() == 2, "v_min must be [out_dim, hidden_dim / group_size]");

    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");
    TORCH_CHECK(v_group_size > 0, "v_group_size must be > 0");

    TORCH_CHECK(hidden_dim % 2 == 0, "hidden_dim must be divisible by 2 for INT4 packing");
    TORCH_CHECK(hidden_dim % v_group_size == 0, "hidden_dim must be divisible by v_group_size");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t out_dim = num_key_value_heads * head_dim;
    const int64_t v_num_groups = hidden_dim / v_group_size;

    TORCH_CHECK(z_hidden.size(0) == num_heads, "z_hidden num_heads mismatch");
    TORCH_CHECK(z_hidden.size(1) == hidden_dim, "z_hidden hidden_dim mismatch");

    TORCH_CHECK(v_q_packed.size(0) == out_dim, "v_q_packed output dim mismatch");
    TORCH_CHECK(v_q_packed.size(1) == hidden_dim / 2, "v_q_packed hidden dim mismatch");

    TORCH_CHECK(v_scale.size(0) == out_dim, "v_scale output dim mismatch");
    TORCH_CHECK(v_scale.size(1) == v_num_groups, "v_scale group dim mismatch");
    TORCH_CHECK(v_min.size(0) == out_dim, "v_min output dim mismatch");
    TORCH_CHECK(v_min.size(1) == v_num_groups, "v_min group dim mismatch");

    TORCH_CHECK(
        z_hidden.get_device() == v_q_packed.get_device()
        && z_hidden.get_device() == v_scale.get_device()
        && z_hidden.get_device() == v_min.get_device(),
        "all CUDA tensors must be on the same device"
    );
}

}  // namespace

torch::Tensor grouped_asym_int2_outlier_weighted_hidden_to_value_ds_int4_cuda(
    torch::Tensor z_hidden,
    torch::Tensor v_q_packed,
    torch::Tensor v_scale,
    torch::Tensor v_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t v_group_size
) {
    validate_m5c_weighted_hidden_to_value_ds_int4_args(
        z_hidden,
        v_q_packed,
        v_scale,
        v_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        v_group_size
    );

    const c10::cuda::CUDAGuard device_guard(z_hidden.device());

    const int64_t v_num_groups = hidden_dim / v_group_size;

    auto out = torch::empty(
        {num_heads, head_dim},
        torch::TensorOptions()
            .dtype(torch::kFloat32)
            .device(z_hidden.device())
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(z_hidden.get_device());

    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(head_dim)
    );

    grouped_asym_int2_weighted_hidden_to_value_ds_int4_kernel<<<
        grid,
        M5C_WEIGHTED_VALUE_THREADS,
        0,
        stream
    >>>(
        z_hidden.data_ptr<float>(),
        v_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(v_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_min.data_ptr<at::Half>()),
        out.data_ptr<float>(),
        static_cast<int>(hidden_dim),
        static_cast<int>(num_heads),
        static_cast<int>(num_key_value_heads),
        static_cast<int>(head_dim),
        static_cast<int>(v_group_size),
        static_cast<int>(v_num_groups)
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
