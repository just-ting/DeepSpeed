#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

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