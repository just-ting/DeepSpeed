#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>
#include <torch/extension.h>

#include <atomic>
#include <cstdint>
#include <type_traits>
#include <vector>

#define BRW4A2_CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define BRW4A2_CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define BRW4A2_CHECK_DTYPE(x, dt) TORCH_CHECK((x).dtype() == (dt), #x " has incorrect dtype")

namespace block_rescue_w4a2 {

constexpr int kBlockSize = 64;
constexpr int kRescueK = 1;

extern std::atomic<int64_t> g_block_w4a2_payload_offset_dtype_int32_calls;
extern std::atomic<int64_t> g_block_w4a2_payload_offset_dtype_int64_calls;
extern std::atomic<int64_t> g_block_w4a2_payload_offset_runtime_cast_count;
extern std::atomic<int64_t> g_block_w4a2_transient_native_staging_build_calls;
extern std::atomic<int64_t> g_block_w4a2_transient_native_staging_bytes_total;
extern std::atomic<int64_t> g_block_w4a2_transient_native_staging_time_us;

template <typename OffsetT>
inline void record_payload_offset_dtype_dispatch() {
    if (std::is_same<OffsetT, int32_t>::value) {
        g_block_w4a2_payload_offset_dtype_int32_calls.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_block_w4a2_payload_offset_dtype_int64_calls.fetch_add(1, std::memory_order_relaxed);
}

#define BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, ...) \
    [&]() { \
        const auto _offset_scalar_type = (payload_offsets).scalar_type(); \
        if (_offset_scalar_type == at::kInt) { \
            using OffsetT = int32_t; \
            ::block_rescue_w4a2::record_payload_offset_dtype_dispatch<OffsetT>(); \
            return (__VA_ARGS__)(); \
        } \
        if (_offset_scalar_type == at::kLong) { \
            using OffsetT = int64_t; \
            ::block_rescue_w4a2::record_payload_offset_dtype_dispatch<OffsetT>(); \
            return (__VA_ARGS__)(); \
        } \
        TORCH_CHECK(false, "payload_offsets must be int32 or int64"); \
    }()

struct MetadataShape {
    int num_chunks;
    int num_token_blocks;
    int num_dim_blocks;
};

struct BatchMetadataShape {
    int batch_size;
    int num_chunks;
    int num_token_blocks;
    int num_dim_blocks;
};

inline MetadataShape validate_block_rescue_metadata_args(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
    const torch::Tensor& payload_lengths,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    const torch::Tensor& int4_scale_offsets,
    const torch::Tensor& int4_min_offsets,
    const torch::Tensor& int4_payload_offsets,
    const torch::Tensor& int2_scale_offsets,
    const torch::Tensor& int2_min_offsets,
    const torch::Tensor& int2_payload_offsets,
    const torch::Tensor& int4_block_ordinals,
    const torch::Tensor& int2_block_ordinals,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len
) {
    BRW4A2_CHECK_CUDA(payload_arena);
    BRW4A2_CHECK_CUDA(payload_offsets);
    BRW4A2_CHECK_CUDA(payload_lengths);
    BRW4A2_CHECK_CUDA(token_chunk_indices);
    BRW4A2_CHECK_CUDA(token_local_indices);
    BRW4A2_CHECK_CUDA(rescue_indices_offsets);
    BRW4A2_CHECK_CUDA(rescue_values_offsets);
    BRW4A2_CHECK_CUDA(int4_scale_offsets);
    BRW4A2_CHECK_CUDA(int4_min_offsets);
    BRW4A2_CHECK_CUDA(int4_payload_offsets);
    BRW4A2_CHECK_CUDA(int2_scale_offsets);
    BRW4A2_CHECK_CUDA(int2_min_offsets);
    BRW4A2_CHECK_CUDA(int2_payload_offsets);
    BRW4A2_CHECK_CUDA(int4_block_ordinals);
    BRW4A2_CHECK_CUDA(int2_block_ordinals);

    BRW4A2_CHECK_CONTIGUOUS(payload_arena);
    BRW4A2_CHECK_CONTIGUOUS(payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(payload_lengths);
    BRW4A2_CHECK_CONTIGUOUS(token_chunk_indices);
    BRW4A2_CHECK_CONTIGUOUS(token_local_indices);
    BRW4A2_CHECK_CONTIGUOUS(rescue_indices_offsets);
    BRW4A2_CHECK_CONTIGUOUS(rescue_values_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int2_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int2_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int2_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_block_ordinals);
    BRW4A2_CHECK_CONTIGUOUS(int2_block_ordinals);

    BRW4A2_CHECK_DTYPE(payload_arena, torch::kUInt8);
    TORCH_CHECK(
        payload_offsets.dtype() == torch::kInt32 || payload_offsets.dtype() == torch::kInt64,
        "payload_offsets must be int32 or int64"
    );
    BRW4A2_CHECK_DTYPE(payload_lengths, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_chunk_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_local_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(rescue_indices_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(rescue_values_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_block_ordinals, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_block_ordinals, torch::kInt32);

    TORCH_CHECK(payload_arena.dim() == 1, "payload_arena must be a 1D uint8 arena");
    TORCH_CHECK(payload_offsets.dim() == 1, "payload_offsets must be 1D");
    TORCH_CHECK(payload_lengths.dim() == 1, "payload_lengths must be 1D");
    TORCH_CHECK(token_chunk_indices.dim() == 1, "token_chunk_indices must be 1D");
    TORCH_CHECK(token_local_indices.dim() == 1, "token_local_indices must be 1D");
    TORCH_CHECK(int4_block_ordinals.dim() == 3, "int4_block_ordinals must be [num_chunks, num_token_blocks, num_dim_blocks]");
    TORCH_CHECK(int2_block_ordinals.sizes() == int4_block_ordinals.sizes(), "int2_block_ordinals shape mismatch");

    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(chunk_tokens > 0, "chunk_tokens must be > 0");
    TORCH_CHECK(encoded_len > 0, "encoded_len must be > 0");
    TORCH_CHECK(hidden_dim % kBlockSize == 0, "hidden_dim must be divisible by 64");
    TORCH_CHECK(chunk_tokens % kBlockSize == 0, "chunk_tokens must be divisible by 64");

    const int64_t num_chunks = payload_offsets.size(0);
    TORCH_CHECK(payload_lengths.numel() == num_chunks, "payload_lengths size mismatch");
    TORCH_CHECK(rescue_indices_offsets.numel() == num_chunks, "rescue_indices_offsets size mismatch");
    TORCH_CHECK(rescue_values_offsets.numel() == num_chunks, "rescue_values_offsets size mismatch");
    TORCH_CHECK(int4_scale_offsets.numel() == num_chunks, "int4_scale_offsets size mismatch");
    TORCH_CHECK(int4_min_offsets.numel() == num_chunks, "int4_min_offsets size mismatch");
    TORCH_CHECK(int4_payload_offsets.numel() == num_chunks, "int4_payload_offsets size mismatch");
    TORCH_CHECK(int2_scale_offsets.numel() == num_chunks, "int2_scale_offsets size mismatch");
    TORCH_CHECK(int2_min_offsets.numel() == num_chunks, "int2_min_offsets size mismatch");
    TORCH_CHECK(int2_payload_offsets.numel() == num_chunks, "int2_payload_offsets size mismatch");
    TORCH_CHECK(int4_block_ordinals.size(0) == num_chunks, "int4_block_ordinals chunk mismatch");

    TORCH_CHECK(token_chunk_indices.numel() == encoded_len, "token_chunk_indices length mismatch");
    TORCH_CHECK(token_local_indices.numel() == encoded_len, "token_local_indices length mismatch");

    TORCH_CHECK(
        payload_arena.get_device() == payload_offsets.get_device()
            && payload_arena.get_device() == payload_lengths.get_device()
            && payload_arena.get_device() == token_chunk_indices.get_device()
            && payload_arena.get_device() == token_local_indices.get_device()
            && payload_arena.get_device() == rescue_indices_offsets.get_device()
            && payload_arena.get_device() == rescue_values_offsets.get_device()
            && payload_arena.get_device() == int4_scale_offsets.get_device()
            && payload_arena.get_device() == int4_min_offsets.get_device()
            && payload_arena.get_device() == int4_payload_offsets.get_device()
            && payload_arena.get_device() == int2_scale_offsets.get_device()
            && payload_arena.get_device() == int2_min_offsets.get_device()
            && payload_arena.get_device() == int2_payload_offsets.get_device()
            && payload_arena.get_device() == int4_block_ordinals.get_device()
            && payload_arena.get_device() == int2_block_ordinals.get_device(),
        "all metadata tensors must be on the same CUDA device"
    );

    const int64_t num_token_blocks = int4_block_ordinals.size(1);
    const int64_t num_dim_blocks = int4_block_ordinals.size(2);
    TORCH_CHECK(num_token_blocks * kBlockSize == chunk_tokens, "chunk_tokens / 64 does not match int4_block_ordinals");
    TORCH_CHECK(num_dim_blocks * kBlockSize == hidden_dim, "hidden_dim / 64 does not match int4_block_ordinals");

    return MetadataShape{
        static_cast<int>(num_chunks),
        static_cast<int>(num_token_blocks),
        static_cast<int>(num_dim_blocks),
    };
}

inline BatchMetadataShape validate_block_rescue_metadata_batch_shape_args(
    const torch::Tensor& device_anchor,
    const torch::Tensor& payload_offsets,
    const torch::Tensor& payload_lengths,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    const torch::Tensor& int4_scale_offsets,
    const torch::Tensor& int4_min_offsets,
    const torch::Tensor& int4_payload_offsets,
    const torch::Tensor& int2_scale_offsets,
    const torch::Tensor& int2_min_offsets,
    const torch::Tensor& int2_payload_offsets,
    const torch::Tensor& int4_block_ordinals,
    const torch::Tensor& int2_block_ordinals,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len
) {
    BRW4A2_CHECK_CUDA(device_anchor);
    BRW4A2_CHECK_CUDA(payload_offsets);
    BRW4A2_CHECK_CUDA(payload_lengths);
    BRW4A2_CHECK_CUDA(token_chunk_indices);
    BRW4A2_CHECK_CUDA(token_local_indices);
    BRW4A2_CHECK_CUDA(rescue_indices_offsets);
    BRW4A2_CHECK_CUDA(rescue_values_offsets);
    BRW4A2_CHECK_CUDA(int4_scale_offsets);
    BRW4A2_CHECK_CUDA(int4_min_offsets);
    BRW4A2_CHECK_CUDA(int4_payload_offsets);
    BRW4A2_CHECK_CUDA(int2_scale_offsets);
    BRW4A2_CHECK_CUDA(int2_min_offsets);
    BRW4A2_CHECK_CUDA(int2_payload_offsets);
    BRW4A2_CHECK_CUDA(int4_block_ordinals);
    BRW4A2_CHECK_CUDA(int2_block_ordinals);

    BRW4A2_CHECK_CONTIGUOUS(device_anchor);
    BRW4A2_CHECK_CONTIGUOUS(payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(payload_lengths);
    BRW4A2_CHECK_CONTIGUOUS(token_chunk_indices);
    BRW4A2_CHECK_CONTIGUOUS(token_local_indices);
    BRW4A2_CHECK_CONTIGUOUS(rescue_indices_offsets);
    BRW4A2_CHECK_CONTIGUOUS(rescue_values_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int2_scale_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int2_min_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int2_payload_offsets);
    BRW4A2_CHECK_CONTIGUOUS(int4_block_ordinals);
    BRW4A2_CHECK_CONTIGUOUS(int2_block_ordinals);

    TORCH_CHECK(
        payload_offsets.dtype() == torch::kInt32 || payload_offsets.dtype() == torch::kInt64,
        "payload_offsets must be int32 or int64"
    );
    BRW4A2_CHECK_DTYPE(payload_lengths, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_chunk_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(token_local_indices, torch::kInt32);
    BRW4A2_CHECK_DTYPE(rescue_indices_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(rescue_values_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_scale_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_min_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_payload_offsets, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int4_block_ordinals, torch::kInt32);
    BRW4A2_CHECK_DTYPE(int2_block_ordinals, torch::kInt32);

    TORCH_CHECK(payload_offsets.dim() == 2, "payload_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(payload_lengths.dim() == 2, "payload_lengths must be [batch_size, num_chunks]");
    TORCH_CHECK(token_chunk_indices.dim() == 2, "token_chunk_indices must be [batch_size, encoded_len]");
    TORCH_CHECK(token_local_indices.dim() == 2, "token_local_indices must be [batch_size, encoded_len]");
    TORCH_CHECK(
        rescue_indices_offsets.dim() == 2,
        "rescue_indices_offsets must be [batch_size, num_chunks]"
    );
    TORCH_CHECK(
        rescue_values_offsets.dim() == 2,
        "rescue_values_offsets must be [batch_size, num_chunks]"
    );
    TORCH_CHECK(int4_scale_offsets.dim() == 2, "int4_scale_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(int4_min_offsets.dim() == 2, "int4_min_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(int4_payload_offsets.dim() == 2, "int4_payload_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(int2_scale_offsets.dim() == 2, "int2_scale_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(int2_min_offsets.dim() == 2, "int2_min_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(int2_payload_offsets.dim() == 2, "int2_payload_offsets must be [batch_size, num_chunks]");
    TORCH_CHECK(
        int4_block_ordinals.dim() == 4,
        "int4_block_ordinals must be [batch_size, num_chunks, num_token_blocks, num_dim_blocks]"
    );
    TORCH_CHECK(int2_block_ordinals.sizes() == int4_block_ordinals.sizes(), "int2_block_ordinals shape mismatch");

    TORCH_CHECK(hidden_dim > 0, "hidden_dim must be > 0");
    TORCH_CHECK(chunk_tokens > 0, "chunk_tokens must be > 0");
    TORCH_CHECK(encoded_len > 0, "encoded_len must be > 0");
    TORCH_CHECK(hidden_dim % kBlockSize == 0, "hidden_dim must be divisible by 64");
    TORCH_CHECK(chunk_tokens % kBlockSize == 0, "chunk_tokens must be divisible by 64");

    const int64_t batch_size = payload_offsets.size(0);
    const int64_t num_chunks = payload_offsets.size(1);
    TORCH_CHECK(batch_size > 0, "batch_size must be > 0");
    TORCH_CHECK(num_chunks > 0, "num_chunks must be > 0");
    TORCH_CHECK(
        payload_lengths.size(0) == batch_size && payload_lengths.size(1) == num_chunks,
        "payload_lengths shape mismatch"
    );
    TORCH_CHECK(
        rescue_indices_offsets.size(0) == batch_size && rescue_indices_offsets.size(1) == num_chunks,
        "rescue_indices_offsets shape mismatch"
    );
    TORCH_CHECK(
        rescue_values_offsets.size(0) == batch_size && rescue_values_offsets.size(1) == num_chunks,
        "rescue_values_offsets shape mismatch"
    );
    TORCH_CHECK(
        int4_scale_offsets.size(0) == batch_size && int4_scale_offsets.size(1) == num_chunks,
        "int4_scale_offsets shape mismatch"
    );
    TORCH_CHECK(
        int4_min_offsets.size(0) == batch_size && int4_min_offsets.size(1) == num_chunks,
        "int4_min_offsets shape mismatch"
    );
    TORCH_CHECK(
        int4_payload_offsets.size(0) == batch_size && int4_payload_offsets.size(1) == num_chunks,
        "int4_payload_offsets shape mismatch"
    );
    TORCH_CHECK(
        int2_scale_offsets.size(0) == batch_size && int2_scale_offsets.size(1) == num_chunks,
        "int2_scale_offsets shape mismatch"
    );
    TORCH_CHECK(
        int2_min_offsets.size(0) == batch_size && int2_min_offsets.size(1) == num_chunks,
        "int2_min_offsets shape mismatch"
    );
    TORCH_CHECK(
        int2_payload_offsets.size(0) == batch_size && int2_payload_offsets.size(1) == num_chunks,
        "int2_payload_offsets shape mismatch"
    );
    TORCH_CHECK(token_chunk_indices.size(0) == batch_size, "token_chunk_indices batch mismatch");
    TORCH_CHECK(token_local_indices.size(0) == batch_size, "token_local_indices batch mismatch");
    TORCH_CHECK(token_chunk_indices.size(1) == encoded_len, "token_chunk_indices encoded_len mismatch");
    TORCH_CHECK(token_local_indices.size(1) == encoded_len, "token_local_indices encoded_len mismatch");
    TORCH_CHECK(int4_block_ordinals.size(0) == batch_size, "int4_block_ordinals batch mismatch");
    TORCH_CHECK(int4_block_ordinals.size(1) == num_chunks, "int4_block_ordinals chunk mismatch");

    TORCH_CHECK(
        device_anchor.get_device() == payload_offsets.get_device()
            && device_anchor.get_device() == payload_lengths.get_device()
            && device_anchor.get_device() == token_chunk_indices.get_device()
            && device_anchor.get_device() == token_local_indices.get_device()
            && device_anchor.get_device() == rescue_indices_offsets.get_device()
            && device_anchor.get_device() == rescue_values_offsets.get_device()
            && device_anchor.get_device() == int4_scale_offsets.get_device()
            && device_anchor.get_device() == int4_min_offsets.get_device()
            && device_anchor.get_device() == int4_payload_offsets.get_device()
            && device_anchor.get_device() == int2_scale_offsets.get_device()
            && device_anchor.get_device() == int2_min_offsets.get_device()
            && device_anchor.get_device() == int2_payload_offsets.get_device()
            && device_anchor.get_device() == int4_block_ordinals.get_device()
            && device_anchor.get_device() == int2_block_ordinals.get_device(),
        "all metadata tensors must be on the same CUDA device"
    );

    const int64_t num_token_blocks = int4_block_ordinals.size(2);
    const int64_t num_dim_blocks = int4_block_ordinals.size(3);
    TORCH_CHECK(num_token_blocks * kBlockSize == chunk_tokens, "chunk_tokens / 64 does not match int4_block_ordinals");
    TORCH_CHECK(num_dim_blocks * kBlockSize == hidden_dim, "hidden_dim / 64 does not match int4_block_ordinals");

    return BatchMetadataShape{
        static_cast<int>(batch_size),
        static_cast<int>(num_chunks),
        static_cast<int>(num_token_blocks),
        static_cast<int>(num_dim_blocks),
    };
}

inline BatchMetadataShape validate_block_rescue_metadata_batch_args(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
    const torch::Tensor& payload_lengths,
    const torch::Tensor& token_chunk_indices,
    const torch::Tensor& token_local_indices,
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    const torch::Tensor& int4_scale_offsets,
    const torch::Tensor& int4_min_offsets,
    const torch::Tensor& int4_payload_offsets,
    const torch::Tensor& int2_scale_offsets,
    const torch::Tensor& int2_min_offsets,
    const torch::Tensor& int2_payload_offsets,
    const torch::Tensor& int4_block_ordinals,
    const torch::Tensor& int2_block_ordinals,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len
) {
    BRW4A2_CHECK_CUDA(payload_arena);
    BRW4A2_CHECK_CONTIGUOUS(payload_arena);
    BRW4A2_CHECK_DTYPE(payload_arena, torch::kUInt8);
    TORCH_CHECK(payload_arena.dim() == 1, "payload_arena must be a 1D uint8 arena");
    return validate_block_rescue_metadata_batch_shape_args(
        payload_arena,
        payload_offsets,
        payload_lengths,
        token_chunk_indices,
        token_local_indices,
        rescue_indices_offsets,
        rescue_values_offsets,
        int4_scale_offsets,
        int4_min_offsets,
        int4_payload_offsets,
        int2_scale_offsets,
        int2_min_offsets,
        int2_payload_offsets,
        int4_block_ordinals,
        int2_block_ordinals,
        hidden_dim,
        chunk_tokens,
        encoded_len
    );
}

inline void validate_ds_int4_projection_args(
    const torch::Tensor& q_packed,
    const torch::Tensor& q_scale,
    const torch::Tensor& q_min,
    int64_t hidden_dim,
    int64_t out_dim,
    int64_t group_size
) {
    BRW4A2_CHECK_CUDA(q_packed);
    BRW4A2_CHECK_CUDA(q_scale);
    BRW4A2_CHECK_CUDA(q_min);
    BRW4A2_CHECK_CONTIGUOUS(q_packed);
    BRW4A2_CHECK_CONTIGUOUS(q_scale);
    BRW4A2_CHECK_CONTIGUOUS(q_min);
    BRW4A2_CHECK_DTYPE(q_packed, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(q_scale, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(q_min, torch::kFloat16);

    TORCH_CHECK(group_size > 0, "group_size must be > 0");
    TORCH_CHECK(hidden_dim % 2 == 0, "hidden_dim must be divisible by 2 for INT4 packing");
    TORCH_CHECK(hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size");
    TORCH_CHECK(q_packed.dim() == 2, "q_packed must be [out_dim, hidden_dim / 2]");
    TORCH_CHECK(q_scale.dim() == 2, "q_scale must be [out_dim, hidden_dim / group_size]");
    TORCH_CHECK(q_min.dim() == 2, "q_min must be [out_dim, hidden_dim / group_size]");
    TORCH_CHECK(q_packed.size(0) == out_dim, "q_packed output dim mismatch");
    TORCH_CHECK(q_packed.size(1) == hidden_dim / 2, "q_packed hidden dim mismatch");
    TORCH_CHECK(q_scale.size(0) == out_dim, "q_scale output dim mismatch");
    TORCH_CHECK(q_min.size(0) == out_dim, "q_min output dim mismatch");
    TORCH_CHECK(q_scale.size(1) == hidden_dim / group_size, "q_scale group dim mismatch");
    TORCH_CHECK(q_min.size(1) == hidden_dim / group_size, "q_min group dim mismatch");
    TORCH_CHECK(
        q_packed.get_device() == q_scale.get_device() && q_packed.get_device() == q_min.get_device(),
        "projection descriptor tensors must be on the same CUDA device"
    );
}

__device__ __forceinline__ uint8_t read_uint4_packed(const uint8_t* packed, int flat_idx) {
    const uint8_t byte = packed[flat_idx >> 1];
    return (flat_idx & 1) == 0 ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0F);
}

__device__ __forceinline__ uint8_t read_uint2_packed(const uint8_t* packed, int flat_idx) {
    const uint8_t byte = packed[flat_idx >> 2];
    switch (flat_idx & 0x03) {
        case 0:
            return static_cast<uint8_t>((byte >> 6) & 0x03);
        case 1:
            return static_cast<uint8_t>((byte >> 4) & 0x03);
        case 2:
            return static_cast<uint8_t>((byte >> 2) & 0x03);
        default:
            return static_cast<uint8_t>(byte & 0x03);
    }
}

__device__ __forceinline__ int16_t load_int16_from_bytes(const uint8_t* base, int element_idx) {
    const int byte_offset = element_idx * 2;
    const uint16_t lo = static_cast<uint16_t>(base[byte_offset]);
    const uint16_t hi = static_cast<uint16_t>(base[byte_offset + 1]);
    return static_cast<int16_t>(lo | (hi << 8));
}

__device__ __forceinline__ float load_fp16_from_bytes(const uint8_t* base, int element_idx) {
    const int byte_offset = element_idx * 2;
    const uint16_t lo = static_cast<uint16_t>(base[byte_offset]);
    const uint16_t hi = static_cast<uint16_t>(base[byte_offset + 1]);
    return __half2float(__ushort_as_half(static_cast<unsigned short>(lo | (hi << 8))));
}

__device__ __forceinline__ float dequant_ds_int4_weight(
    const uint8_t* q_packed,
    const __half* q_scale,
    const __half* q_min,
    int row,
    int hidden_idx,
    int hidden_dim,
    int group_size,
    int num_groups
) {
    const int group_idx = hidden_idx / group_size;
    const int row_offset = row * (hidden_dim >> 1);
    const uint8_t q = read_uint4_packed(q_packed + row_offset, hidden_idx);
    const float scale = __half2float(q_scale[row * num_groups + group_idx]);
    const float min_val = __half2float(q_min[row * num_groups + group_idx]);
    return static_cast<float>(q) / scale + min_val;
}

template <typename OffsetT>
__device__ __forceinline__ float load_block_rescue_base_hidden_value(
    const uint8_t* payload_arena,
    const OffsetT* payload_offsets,
    const int32_t* token_chunk_indices,
    const int32_t* token_local_indices,
    const int32_t* int4_scale_offsets,
    const int32_t* int4_min_offsets,
    const int32_t* int4_payload_offsets,
    const int32_t* int2_scale_offsets,
    const int32_t* int2_min_offsets,
    const int32_t* int2_payload_offsets,
    const int32_t* int4_block_ordinals,
    const int32_t* int2_block_ordinals,
    int token_idx,
    int dim,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        return 0.0f;
    }

    const int local_token = token_local_indices[token_idx];
    const uintptr_t payload_offset = static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* payload = payload_arena + payload_offset;

    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token % kBlockSize;
    const int dim_block = dim / kBlockSize;
    const int dim_in_block = dim % kBlockSize;
    const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
    const int flat_idx = token_in_block * kBlockSize + dim_in_block;

    const int hot_ordinal = int4_block_ordinals[ordinal_index];
    if (hot_ordinal >= 0) {
        const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
        const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
        const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
        const int group_idx = token_in_block;
        const uint8_t q = read_uint4_packed(
            hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2),
            flat_idx
        );
        const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + group_idx);
        const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + group_idx);
        return static_cast<float>(q) / scale + min_val;
    }

    const int cold_ordinal = int2_block_ordinals[ordinal_index];
    const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
    const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
    const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
    const int group_idx = token_in_block;
    const uint8_t q = read_uint2_packed(
        cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4),
        flat_idx
    );
    const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + group_idx);
    const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + group_idx);
    return static_cast<float>(q) * scale + min_val;
}

__device__ __forceinline__ uint32_t brw4a2_pack_q2_u8x4_and_sum(
    const uint8_t q2_packed,
    int* qsum
) {
    const uint32_t q2_0 = static_cast<uint32_t>(read_uint2_packed(&q2_packed, 0));
    const uint32_t q2_1 = static_cast<uint32_t>(read_uint2_packed(&q2_packed, 1));
    const uint32_t q2_2 = static_cast<uint32_t>(read_uint2_packed(&q2_packed, 2));
    const uint32_t q2_3 = static_cast<uint32_t>(read_uint2_packed(&q2_packed, 3));
    *qsum = static_cast<int>(q2_0 + q2_1 + q2_2 + q2_3);
    return q2_0 | (q2_1 << 8) | (q2_2 << 16) | (q2_3 << 24);
}

__device__ __forceinline__ uint32_t brw4a2_pack_w4_u8x4(
    const uint8_t wk_byte0,
    const uint8_t wk_byte1
) {
    const uint32_t qw_0 = static_cast<uint32_t>((wk_byte0 >> 4) & 0x0f);
    const uint32_t qw_1 = static_cast<uint32_t>(wk_byte0 & 0x0f);
    const uint32_t qw_2 = static_cast<uint32_t>((wk_byte1 >> 4) & 0x0f);
    const uint32_t qw_3 = static_cast<uint32_t>(wk_byte1 & 0x0f);
    return qw_0 | (qw_1 << 8) | (qw_2 << 16) | (qw_3 << 24);
}

__device__ __forceinline__ int brw4a2_dot4_q2_w4_dp4a(
    int acc,
    const uint32_t packed_q2_u8x4,
    const uint8_t wk_byte0,
    const uint8_t wk_byte1
) {
    const uint32_t packed_qw_u8x4 = brw4a2_pack_w4_u8x4(wk_byte0, wk_byte1);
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

template <typename OffsetT>
__device__ __forceinline__ float load_block_rescue_hidden_value(
    const uint8_t* payload_arena,
    const OffsetT* payload_offsets,
    const int32_t* token_chunk_indices,
    const int32_t* token_local_indices,
    const int32_t* rescue_indices_offsets,
    const int32_t* rescue_values_offsets,
    const int32_t* int4_scale_offsets,
    const int32_t* int4_min_offsets,
    const int32_t* int4_payload_offsets,
    const int32_t* int2_scale_offsets,
    const int32_t* int2_min_offsets,
    const int32_t* int2_payload_offsets,
    const int32_t* int4_block_ordinals,
    const int32_t* int2_block_ordinals,
    int token_idx,
    int dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        return 0.0f;
    }

    const int local_token = token_local_indices[token_idx];
    const uintptr_t payload_offset = static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* payload = payload_arena + payload_offset;

    const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
    const int rescue_base = local_token * rescue_k;
    for (int rescue_idx = 0; rescue_idx < rescue_k; ++rescue_idx) {
        if (static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base + rescue_idx)) == dim) {
            return load_fp16_from_bytes(rescue_values, rescue_base + rescue_idx);
        }
    }

    return load_block_rescue_base_hidden_value(
        payload_arena,
        payload_offsets,
        token_chunk_indices,
        token_local_indices,
        int4_scale_offsets,
        int4_min_offsets,
        int4_payload_offsets,
        int2_scale_offsets,
        int2_min_offsets,
        int2_payload_offsets,
        int4_block_ordinals,
        int2_block_ordinals,
        token_idx,
        dim,
        num_token_blocks,
        num_dim_blocks
    );
}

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
);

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
);

torch::Tensor block_rescue_w4a2_project_hidden_to_output_ds_int4_cuda(
    torch::Tensor hidden,
    torch::Tensor q_packed,
    torch::Tensor q_scale,
    torch::Tensor q_min,
    int64_t hidden_dim,
    int64_t out_dim,
    int64_t group_size
);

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
);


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
);

torch::Tensor block_rescue_w4a2_scores_from_hidden_coeffs_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_hot_rescue_from_hidden_coeffs_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_hot_from_hidden_coeffs_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_hot_int4_score_tensor_ab_cuda_debug(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor sampled_heads,
    torch::Tensor sampled_tokens,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
);

torch::Tensor block_rescue_w4a2_hot_int4_score_intdot_tiled_v1_debug(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor sampled_heads,
    torch::Tensor sampled_tokens,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
);

torch::Tensor block_rescue_w4a2_hot_int4_score_intdot_compact_v1_debug(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor hot_dim_group_list,
    torch::Tensor hot_ordinal_list,
    torch::Tensor hidden_qsum,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    torch::Tensor sampled_heads,
    torch::Tensor sampled_tokens,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim
);

torch::Tensor block_rescue_w4a2_scores_rescue_from_hidden_coeffs_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_rescue_from_hidden_coeffs_batch_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_cold_from_hidden_coeffs_int2_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_cold_from_compact_native_tile_hidden_coeffs_int2_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_cold_from_compact_head_tile_hidden_coeffs_int2_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t heads_per_cta
);

torch::Tensor block_rescue_w4a2_scores_cold_from_compact_native_tile_hidden_coeffs_int2_batch_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_cold_from_native_hidden_coeffs_int2_cuda(
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_hot_from_native_hidden_coeffs_int4_cuda(
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t hot_k
);

torch::Tensor block_rescue_w4a2_scores_hot_from_compact_native_tile_hidden_coeffs_int4_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_hot_from_compact_head_tile_hidden_coeffs_int4_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t heads_per_cta
);

torch::Tensor block_rescue_w4a2_scores_hot_from_compact_native_tile_hidden_coeffs_int4_batch_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_scores_cold_ds_int4_wk_reordered_reference_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
);

torch::Tensor block_rescue_w4a2_scores_cold_ds_int4_wk_reordered_dp4a_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
);

enum BlockRescueW4A2RopeScoreBackend : int64_t {
    kRopeScoreBackendReferenceQHead = 0,
    kRopeScoreBackendKvHeadTile = 1,
    kRopeScoreBackendRopeCoeffReference = 2,
    kRopeScoreBackendRopeCoeffHeadTile = 3,
    kRopeScoreBackendRopePackedCoeffHeadTile = 4,
    kRopeScoreBackendRopePackedCoeffHeadTileV2 = 5,
    kRopeScoreBackendRopePackedCoeffHeadTileV2B = 6,
};

struct BlockRescueW4A2RopeScoreTimingBreakdown {
    double score_total_ms = 0.0;
    double score_validate_ms = 0.0;
    double block_w4a2_rope_score_reference_qhead_ms = 0.0;
    double block_w4a2_rope_score_kvhead_tile_ms = 0.0;
    double block_w4a2_rope_score_rope_coeff_reference_ms = 0.0;
    double block_w4a2_rope_score_rope_coeff_head_tile_ms = 0.0;
    double block_w4a2_rope_score_rope_packed_coeff_head_tile_ms = 0.0;
    double block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms = 0.0;
    double block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms = 0.0;
    double q_rope_prepare_ms = 0.0;
    double wk_dequant_or_tile_ms = 0.0;
    double hidden_tile_decode_ms = 0.0;
    double rescue_correction_ms = 0.0;
    int64_t block_w4a2_rope_score_backend = static_cast<int64_t>(kRopeScoreBackendReferenceQHead);
};

torch::Tensor block_rescue_w4a2_score_wk_int4_rope_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q_raw,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor token_positions,
    torch::Tensor current_position_ids,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t rescue_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    torch::Tensor wk_q_packed_reordered = torch::Tensor(),
    torch::Tensor wk_scale_reordered = torch::Tensor(),
    torch::Tensor wk_min_reordered = torch::Tensor(),
    torch::Tensor wk_qsum_reordered = torch::Tensor(),
    int64_t rope_score_backend = static_cast<int64_t>(kRopeScoreBackendReferenceQHead)
);

torch::Tensor block_rescue_w4a2_score_wk_int4_rope_batch_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q_batch,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor token_positions,
    torch::Tensor current_position_ids,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t rescue_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    torch::Tensor wk_q_packed_reordered = torch::Tensor(),
    torch::Tensor wk_scale_reordered = torch::Tensor(),
    torch::Tensor wk_min_reordered = torch::Tensor(),
    torch::Tensor wk_qsum_reordered = torch::Tensor(),
    int64_t rope_score_backend = static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
);

torch::Tensor block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_cuda(
    torch::Tensor payload_arena_ptrs,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q_batch,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor token_positions,
    torch::Tensor current_position_ids,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t rescue_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    torch::Tensor wk_q_packed_reordered = torch::Tensor(),
    torch::Tensor wk_scale_reordered = torch::Tensor(),
    torch::Tensor wk_min_reordered = torch::Tensor(),
    torch::Tensor wk_qsum_reordered = torch::Tensor(),
    int64_t rope_score_backend = static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
);

torch::Tensor block_rescue_w4a2_debug_rope_packed_dot_compare_cuda(
    torch::Tensor hidden_rows,
    torch::Tensor wk_group_bases,
    torch::Tensor out_dims,
    int64_t mode
);

torch::Tensor block_rescue_w4a2_score_wk_int4_rope_impl_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q_raw,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor token_positions,
    torch::Tensor current_position_ids,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t rescue_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t rope_score_backend,
    BlockRescueW4A2RopeScoreTimingBreakdown* timing_breakdown
);

torch::Tensor block_rescue_w4a2_score_wk_int4_rope_batch_impl_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q_batch,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor token_positions,
    torch::Tensor current_position_ids,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t rescue_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t rope_score_backend,
    BlockRescueW4A2RopeScoreTimingBreakdown* timing_breakdown
);

torch::Tensor block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_impl_cuda(
    torch::Tensor payload_arena_ptrs,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor q_batch,
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor token_positions,
    torch::Tensor current_position_ids,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t rescue_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    double softmax_scale,
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t rope_score_backend,
    BlockRescueW4A2RopeScoreTimingBreakdown* timing_breakdown
);

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    bool rescue_approx = false
);

std::vector<torch::Tensor> block_rescue_w4a2_build_weighted_hidden_native_staging_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor seq_block_chunk_indices,
    torch::Tensor seq_block_local_block_indices,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t encoded_len,
    int64_t rescue_k,
    int64_t hot_k
);

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_optimized_cuda(
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t encoded_len,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    int64_t hot_backend_code
);

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_optimized_compact_native_tile_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    int64_t hot_backend_code
);

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_block_optimized_transient_native_staging_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    torch::Tensor alpha,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    int64_t hot_backend_code
);

torch::Tensor block_rescue_w4a2_materialize_hidden_cuda(
    torch::Tensor payload_arena,
    torch::Tensor payload_offsets,
    torch::Tensor payload_lengths,
    torch::Tensor token_chunk_indices,
    torch::Tensor token_local_indices,
    torch::Tensor rescue_indices_offsets,
    torch::Tensor rescue_values_offsets,
    torch::Tensor int4_scale_offsets,
    torch::Tensor int4_min_offsets,
    torch::Tensor int4_payload_offsets,
    torch::Tensor int2_scale_offsets,
    torch::Tensor int2_min_offsets,
    torch::Tensor int2_payload_offsets,
    torch::Tensor int4_block_ordinals,
    torch::Tensor int2_block_ordinals,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len
);

}  // namespace block_rescue_w4a2
