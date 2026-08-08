#include "block_rescue_w4a2_common.cuh"

#include <c10/cuda/CUDAMacros.h>

namespace block_rescue_w4a2 {

namespace {

constexpr int kThreads = 256;
constexpr int kColdGroupSize = 64;
constexpr int kColdActPackedBytes = kColdGroupSize / 4;
constexpr int kColdWkPackedBytes = kColdGroupSize / 2;
constexpr int kColdCoeffThreads = kBlockSize;
constexpr int kNativeColdScoreTokenTile = 16;
constexpr int kNativeColdScoreThreads = kNativeColdScoreTokenTile * kColdActPackedBytes;
constexpr int kNativeHotScoreTokenTile = 4;
constexpr int kNativeHotScoreDimBytes = kBlockSize / 2;
constexpr int kNativeHotScoreThreads = kNativeHotScoreTokenTile * kNativeHotScoreDimBytes;
constexpr int kWeightedHiddenBlockThreads = 256;
constexpr int kWeightedHiddenThreadsPerDim = kWeightedHiddenBlockThreads / kBlockSize;

__device__ __forceinline__ uint8_t reorder_q2_byte_to_low_bits(uint8_t src) {
    return static_cast<uint8_t>(((src >> 6) & 0x03) | ((src >> 2) & 0x0c) | ((src << 2) & 0x30) | ((src << 6) & 0xc0));
}

__device__ __forceinline__ uint8_t swap_q4_nibbles(uint8_t src) {
    return static_cast<uint8_t>((src << 4) | (src >> 4));
}

static_assert(
    kWeightedHiddenThreadsPerDim * kBlockSize == kWeightedHiddenBlockThreads,
    "weighted hidden block kernel requires an integer number of thread groups per dim block"
);
static_assert(
    kNativeColdScoreThreads == 64 ||
    kNativeColdScoreThreads == 128 ||
    kNativeColdScoreThreads == 256, 
    "native cold score kernel expects 64, 128, or 256 threads");
static_assert(
    kNativeHotScoreThreads == 128 ||
    kNativeHotScoreThreads == 256 ||
    kNativeHotScoreThreads == 512,
    "native hot score kernel expects 128, 256, or 512 threads"
);

void validate_q_and_reordered_wk_args(
    const torch::Tensor& q,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    BRW4A2_CHECK_CUDA(q);
    BRW4A2_CHECK_CUDA(wk_q_packed_reordered);
    BRW4A2_CHECK_CUDA(wk_scale_reordered);
    BRW4A2_CHECK_CUDA(wk_min_reordered);
    BRW4A2_CHECK_CUDA(wk_qsum_reordered);
    BRW4A2_CHECK_CONTIGUOUS(q);
    BRW4A2_CHECK_CONTIGUOUS(wk_q_packed_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_scale_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_min_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_qsum_reordered);
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kFloat32, "q must be fp16 or fp32");
    BRW4A2_CHECK_DTYPE(wk_q_packed_reordered, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(wk_scale_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_min_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_qsum_reordered, torch::kInt32);
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(q.size(0) == num_heads, "q num_heads mismatch");
    TORCH_CHECK(q.size(1) == head_dim, "q head_dim mismatch");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");

    const int64_t num_groups = hidden_dim / wk_group_size;
    const int64_t group_bytes = wk_group_size / 2;
    TORCH_CHECK(
        wk_q_packed_reordered.dim() == 4
            && wk_q_packed_reordered.size(0) == num_key_value_heads
            && wk_q_packed_reordered.size(1) == num_groups
            && wk_q_packed_reordered.size(2) == group_bytes
            && wk_q_packed_reordered.size(3) == head_dim,
        "wk_q_packed_reordered must be [num_kv_heads, num_groups, wk_group_size/2, head_dim]"
    );
    TORCH_CHECK(
        wk_scale_reordered.dim() == 3
            && wk_scale_reordered.size(0) == num_key_value_heads
            && wk_scale_reordered.size(1) == num_groups
            && wk_scale_reordered.size(2) == head_dim,
        "wk_scale_reordered must be [num_kv_heads, num_groups, head_dim]"
    );
    TORCH_CHECK(wk_min_reordered.sizes() == wk_scale_reordered.sizes(), "wk_min_reordered shape mismatch");
    TORCH_CHECK(wk_qsum_reordered.sizes() == wk_scale_reordered.sizes(), "wk_qsum_reordered shape mismatch");
    TORCH_CHECK(
        q.get_device() == wk_q_packed_reordered.get_device()
            && q.get_device() == wk_scale_reordered.get_device()
            && q.get_device() == wk_min_reordered.get_device()
            && q.get_device() == wk_qsum_reordered.get_device(),
        "q and reordered wk descriptors must be on the same CUDA device"
    );
}

void validate_hidden_coeffs_args(
    const torch::Tensor& hidden_coeffs,
    const torch::Tensor& payload_arena,
    int64_t hidden_dim
) {
    BRW4A2_CHECK_CUDA(hidden_coeffs);
    BRW4A2_CHECK_CONTIGUOUS(hidden_coeffs);
    BRW4A2_CHECK_DTYPE(hidden_coeffs, torch::kFloat32);
    TORCH_CHECK(hidden_coeffs.dim() == 2, "hidden_coeffs must be [num_heads, hidden_dim]");
    TORCH_CHECK(hidden_coeffs.size(1) == hidden_dim, "hidden_coeffs hidden_dim mismatch");
    TORCH_CHECK(
        hidden_coeffs.get_device() == payload_arena.get_device(),
        "hidden_coeffs and payload_arena must be on the same CUDA device"
    );
}

void validate_hidden_coeffs_batch_args(
    const torch::Tensor& hidden_coeffs,
    const torch::Tensor& payload_arena,
    int64_t batch_size,
    int64_t hidden_dim
) {
    BRW4A2_CHECK_CUDA(hidden_coeffs);
    BRW4A2_CHECK_CONTIGUOUS(hidden_coeffs);
    BRW4A2_CHECK_DTYPE(hidden_coeffs, torch::kFloat32);
    TORCH_CHECK(hidden_coeffs.dim() == 3, "hidden_coeffs must be [batch_size, num_heads, hidden_dim]");
    TORCH_CHECK(hidden_coeffs.size(0) == batch_size, "hidden_coeffs batch_size mismatch");
    TORCH_CHECK(hidden_coeffs.size(2) == hidden_dim, "hidden_coeffs hidden_dim mismatch");
    TORCH_CHECK(
        hidden_coeffs.get_device() == payload_arena.get_device(),
        "hidden_coeffs and payload_arena must be on the same CUDA device"
    );
}

void validate_native_cold_staging_args(
    const torch::Tensor& cold_q2,
    const torch::Tensor& cold_scale,
    const torch::Tensor& cold_min,
    const torch::Tensor& hidden_coeffs,
    int64_t hidden_dim,
    int64_t encoded_len
) {
    BRW4A2_CHECK_CUDA(cold_q2);
    BRW4A2_CHECK_CUDA(cold_scale);
    BRW4A2_CHECK_CUDA(cold_min);
    BRW4A2_CHECK_CONTIGUOUS(cold_q2);
    BRW4A2_CHECK_CONTIGUOUS(cold_scale);
    BRW4A2_CHECK_CONTIGUOUS(cold_min);
    BRW4A2_CHECK_DTYPE(cold_q2, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(cold_scale, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(cold_min, torch::kFloat16);

    TORCH_CHECK(cold_q2.dim() == 4, "cold_q2 must be [seq_token_blocks, num_dim_blocks, 64, 16]");
    TORCH_CHECK(cold_scale.dim() == 3, "cold_scale must be [seq_token_blocks, num_dim_blocks, 64]");
    TORCH_CHECK(cold_min.sizes() == cold_scale.sizes(), "cold_min shape mismatch");
    TORCH_CHECK(cold_q2.size(0) == cold_scale.size(0), "cold_q2 seq block mismatch");
    TORCH_CHECK(cold_q2.size(1) == cold_scale.size(1), "cold_q2 dim block mismatch");
    TORCH_CHECK(cold_q2.size(2) == kBlockSize, "cold_q2 token block must be 64");
    TORCH_CHECK(cold_q2.size(3) == kColdActPackedBytes, "cold_q2 inner byte dim must be 16");
    TORCH_CHECK(cold_scale.size(2) == kBlockSize, "cold_scale token block must be 64");
    TORCH_CHECK(hidden_dim % kBlockSize == 0, "hidden_dim must be divisible by 64");
    TORCH_CHECK(cold_q2.size(1) * kBlockSize == hidden_dim, "cold staging hidden_dim mismatch");
    TORCH_CHECK(
        cold_q2.size(0) == (encoded_len + kBlockSize - 1) / kBlockSize,
        "cold staging seq block mismatch"
    );
    TORCH_CHECK(
        cold_q2.get_device() == cold_scale.get_device() && cold_q2.get_device() == cold_min.get_device(),
        "cold native staging tensors must be on the same CUDA device"
    );

    validate_hidden_coeffs_args(hidden_coeffs, cold_q2, hidden_dim);
}

void validate_native_hot_staging_args(
    const torch::Tensor& hot_q4,
    const torch::Tensor& hot_scale,
    const torch::Tensor& hot_min,
    const torch::Tensor& hot_dim_block_ids,
    const torch::Tensor& hidden_coeffs,
    int64_t hidden_dim,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t hot_k
) {
    BRW4A2_CHECK_CUDA(hot_q4);
    BRW4A2_CHECK_CUDA(hot_scale);
    BRW4A2_CHECK_CUDA(hot_min);
    BRW4A2_CHECK_CUDA(hot_dim_block_ids);
    BRW4A2_CHECK_CONTIGUOUS(hot_q4);
    BRW4A2_CHECK_CONTIGUOUS(hot_scale);
    BRW4A2_CHECK_CONTIGUOUS(hot_min);
    BRW4A2_CHECK_CONTIGUOUS(hot_dim_block_ids);
    BRW4A2_CHECK_DTYPE(hot_q4, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(hot_scale, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(hot_min, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(hot_dim_block_ids, torch::kInt32);

    TORCH_CHECK(hot_q4.dim() == 4, "hot_q4 must be [seq_token_blocks, hot_k, 64, 32]");
    TORCH_CHECK(hot_scale.dim() == 3, "hot_scale must be [seq_token_blocks, hot_k, 64]");
    TORCH_CHECK(hot_min.sizes() == hot_scale.sizes(), "hot_min shape mismatch");
    TORCH_CHECK(hot_dim_block_ids.dim() == 2, "hot_dim_block_ids must be [seq_token_blocks, hot_k]");
    TORCH_CHECK(hidden_dim % kBlockSize == 0, "hidden_dim must be divisible by 64");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(hot_k >= 0, "hot_k must be >= 0");
    TORCH_CHECK(hot_q4.size(0) == hot_scale.size(0), "hot_q4 seq block mismatch");
    TORCH_CHECK(hot_q4.size(1) == hot_scale.size(1), "hot_q4 hot_k mismatch");
    TORCH_CHECK(hot_q4.size(2) == kBlockSize, "hot_q4 token block must be 64");
    TORCH_CHECK(hot_q4.size(3) == kNativeHotScoreDimBytes, "hot_q4 inner byte dim must be 32");
    TORCH_CHECK(hot_scale.size(2) == kBlockSize, "hot_scale token block must be 64");
    TORCH_CHECK(hot_q4.size(0) == hot_dim_block_ids.size(0), "hot_q4 seq block id mismatch");
    TORCH_CHECK(hot_q4.size(1) == hot_dim_block_ids.size(1), "hot_q4 hot slot id mismatch");
    TORCH_CHECK(hot_q4.size(1) == hot_k, "hot staging hot_k mismatch");
    TORCH_CHECK(hidden_coeffs.size(0) == num_heads, "hidden_coeffs num_heads mismatch");
    TORCH_CHECK(
        hot_q4.size(0) == (encoded_len + kBlockSize - 1) / kBlockSize,
        "hot staging seq block mismatch"
    );
    TORCH_CHECK(
        hot_q4.get_device() == hot_scale.get_device()
            && hot_q4.get_device() == hot_min.get_device()
            && hot_q4.get_device() == hot_dim_block_ids.get_device(),
        "hot native staging tensors must be on the same CUDA device"
    );

    validate_hidden_coeffs_args(hidden_coeffs, hot_q4, hidden_dim);
}

template <typename OffsetT>
__global__ void scores_from_hidden_coeffs_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);

    float acc = 0.0f;
    for (int dim = 0; dim < hidden_dim; ++dim) {
        const float hidden_val = load_block_rescue_hidden_value(
            payload_arena,
            payload_offsets,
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
            token_idx,
            dim,
            num_token_blocks,
            num_dim_blocks,
            rescue_k
        );
        acc += hidden_coeffs[head_idx * hidden_dim + dim] * hidden_val;
    }
    scores[linear] = acc;
}

template <typename OffsetT>
__global__ void scores_hot_from_hidden_coeffs_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        scores[linear] = 0.0f;
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token % kBlockSize;
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
    const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
    const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
    (void)rescue_indices_offsets;
    (void)rescue_values_offsets;
    (void)int2_scale_offsets;
    (void)int2_min_offsets;
    (void)int2_payload_offsets;
    (void)int2_block_ordinals;
    (void)rescue_k;

    float acc = 0.0f;
    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
        const int hot_ordinal = int4_block_ordinals[ordinal_index];
        if (hot_ordinal < 0) {
            continue;
        }

        const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
        const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
        const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
        const int flat_base = token_in_block * kBlockSize;
        const int dim_base = dim_block * kBlockSize;
        const float* coeff_block = coeff_row + dim_base;
        #pragma unroll
        for (int dim_in_block = 0; dim_in_block < kBlockSize; ++dim_in_block) {
            const uint8_t q = read_uint4_packed(block_payload, flat_base + dim_in_block);
            const float hidden_val = static_cast<float>(q) / scale + min_val;
            acc += coeff_block[dim_in_block] * hidden_val;
        }
    }

    scores[linear] = acc;
}

template <typename OffsetT>
__global__ void scores_rescue_from_hidden_coeffs_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        scores[linear] = 0.0f;
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
    (void)int4_block_ordinals;

    float acc = 0.0f;
    const int rescue_base = local_token * rescue_k;
    const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base));
    if (rescue_dim >= 0 && rescue_dim < hidden_dim) {
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base);
        const float base_val = load_block_rescue_base_hidden_value(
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
            rescue_dim,
            num_token_blocks,
            num_dim_blocks
        );
        acc += coeff_row[rescue_dim] * (rescue_val - base_val);
    }

    scores[linear] = acc;
}

template <typename OffsetT>
__global__ void scores_rescue_from_hidden_coeffs_batch_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int batch_size,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_chunks,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(batch_size) * num_heads * encoded_len;
    if (linear >= total) {
        return;
    }

    const int64_t heads_tokens = static_cast<int64_t>(num_heads) * encoded_len;
    const int batch_idx = static_cast<int>(linear / heads_tokens);
    const int64_t rem = linear - static_cast<int64_t>(batch_idx) * heads_tokens;
    const int head_idx = static_cast<int>(rem / encoded_len);
    const int token_idx = static_cast<int>(rem - static_cast<int64_t>(head_idx) * encoded_len);

    const OffsetT* payload_offsets_b = payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* token_chunk_indices_b = token_chunk_indices + static_cast<int64_t>(batch_idx) * encoded_len;
    const int32_t* token_local_indices_b = token_local_indices + static_cast<int64_t>(batch_idx) * encoded_len;
    const int32_t* rescue_indices_offsets_b = rescue_indices_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* rescue_values_offsets_b = rescue_values_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_min_offsets_b = int4_min_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int2_min_offsets_b = int2_min_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals
        + static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals
        + static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const int chunk_idx = token_chunk_indices_b[token_idx];
    if (chunk_idx < 0) {
        scores[linear] = 0.0f;
        return;
    }

    const int local_token = token_local_indices_b[token_idx];
    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
    const uint8_t* rescue_indices = payload + rescue_indices_offsets_b[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets_b[chunk_idx];
    const float* coeff_row = hidden_coeffs
        + (static_cast<int64_t>(batch_idx) * num_heads + head_idx) * hidden_dim;

    float acc = 0.0f;
    const int rescue_base = local_token * rescue_k;
    const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base));
    if (rescue_dim >= 0 && rescue_dim < hidden_dim) {
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base);
        const float base_val = load_block_rescue_base_hidden_value(
            payload_arena,
            payload_offsets_b,
            token_chunk_indices_b,
            token_local_indices_b,
            int4_scale_offsets_b,
            int4_min_offsets_b,
            int4_payload_offsets_b,
            int2_scale_offsets_b,
            int2_min_offsets_b,
            int2_payload_offsets_b,
            int4_block_ordinals_b,
            int2_block_ordinals_b,
            token_idx,
            rescue_dim,
            num_token_blocks,
            num_dim_blocks
        );
        acc += coeff_row[rescue_dim] * (rescue_val - base_val);
    }

    scores[linear] = acc;
}

template <typename OffsetT>
__global__ void scores_hot_rescue_from_hidden_coeffs_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        scores[linear] = 0.0f;
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token % kBlockSize;
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
    const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
    const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
    const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;

    float acc = 0.0f;
    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
        const int hot_ordinal = int4_block_ordinals[ordinal_index];
        if (hot_ordinal < 0) {
            continue;
        }

        const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
        const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
        const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
        const int flat_base = token_in_block * kBlockSize;
        const int dim_base = dim_block * kBlockSize;
        const float* coeff_block = coeff_row + dim_base;
        #pragma unroll
        for (int dim_in_block = 0; dim_in_block < kBlockSize; ++dim_in_block) {
            const uint8_t q = read_uint4_packed(block_payload, flat_base + dim_in_block);
            const float hidden_val = static_cast<float>(q) / scale + min_val;
            acc += coeff_block[dim_in_block] * hidden_val;
        }
    }

    const int rescue_base = local_token * rescue_k;
    const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base));
    if (rescue_dim >= 0 && rescue_dim < hidden_dim) {
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base);
        const float base_val = load_block_rescue_base_hidden_value(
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
            rescue_dim,
            num_token_blocks,
            num_dim_blocks
        );
        acc += coeff_row[rescue_dim] * (rescue_val - base_val);
    }

    scores[linear] = acc;
}

template <typename OffsetT>
__global__ void scores_cold_from_hidden_coeffs_int2_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x);
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    const int dim_in_block = static_cast<int>(threadIdx.x);
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);
    const int64_t score_index = linear;
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        if (dim_in_block == 0) {
            scores[score_index] = 0.0f;
        }
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token % kBlockSize;
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
    const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
    const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;

    __shared__ float act_group_scale;
    __shared__ float act_group_min;
    __shared__ float shared[kColdCoeffThreads];

    float thread_sum = 0.0f;
    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
        const int cold_ordinal = int2_block_ordinals[ordinal_index];
        if (cold_ordinal < 0) {
            continue;
        }

        if (dim_in_block == 0) {
            act_group_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
            act_group_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
        }
        __syncthreads();

        const uint8_t* act_group_base = (
            cold_payload
            + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4)
            + static_cast<int64_t>(token_in_block) * kColdActPackedBytes
        );
        const int dim = dim_block * kBlockSize + dim_in_block;
        const uint8_t q = read_uint2_packed(act_group_base, dim_in_block);
        thread_sum += coeff_row[dim] * (static_cast<float>(q) * act_group_scale + act_group_min);
        __syncthreads();
    }

    shared[dim_in_block] = thread_sum;
    __syncthreads();
    for (int stride = kColdCoeffThreads >> 1; stride > 0; stride >>= 1) {
        if (dim_in_block < stride) {
            shared[dim_in_block] += shared[dim_in_block + stride];
        }
        __syncthreads();
    }
    if (dim_in_block == 0) {
        scores[score_index] = shared[0];
    }
}

__global__ void scores_cold_from_native_hidden_coeffs_int2_kernel(
    const uint8_t* __restrict__ cold_q2,
    const __half* __restrict__ cold_scale,
    const __half* __restrict__ cold_min,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_dim_blocks
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kColdActPackedBytes;
    const int dim_byte = tid % kColdActPackedBytes;
    const int token_idx = token_tile * kNativeColdScoreTokenTile + token_lane;

    float acc = 0.0f;
    if (head_idx < num_heads && token_idx < encoded_len) {
        const int seq_block_idx = token_idx / kBlockSize;
        const int token_in_block = token_idx % kBlockSize;
        const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
        for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
            const int dim_base = dim_block * kBlockSize + dim_byte * 4;
            const int64_t meta_idx = (
                (static_cast<int64_t>(seq_block_idx) * num_dim_blocks + dim_block) * kBlockSize
                + token_in_block
            );
            const uint8_t qbyte = cold_q2[meta_idx * kColdActPackedBytes + dim_byte];
            const float scale = __half2float(cold_scale[meta_idx]);
            const float min_val = __half2float(cold_min[meta_idx]);
            const float c0 = coeff_row[dim_base + 0];
            const float c1 = coeff_row[dim_base + 1];
            const float c2 = coeff_row[dim_base + 2];
            const float c3 = coeff_row[dim_base + 3];
            const float q0 = static_cast<float>(qbyte & 0x03);
            const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
            const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
            const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
            acc += scale * (c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3)
                + min_val * (c0 + c1 + c2 + c3);
        }
    }

    const unsigned mask = __activemask();
    acc += __shfl_xor_sync(mask, acc, 8, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 4, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 2, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 1, kColdActPackedBytes);

    if (dim_byte == 0 && head_idx < num_heads && token_idx < encoded_len) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = acc;
    }
}

__global__ void scores_hot_from_native_hidden_coeffs_int4_kernel(
    const uint8_t* __restrict__ hot_q4,
    const __half* __restrict__ hot_scale,
    const __half* __restrict__ hot_min,
    const int32_t* __restrict__ hot_dim_block_ids,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int hot_k
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kNativeHotScoreDimBytes;
    const int dim_byte = tid % kNativeHotScoreDimBytes;
    const int token_idx = token_tile * kNativeHotScoreTokenTile + token_lane;

    float acc = 0.0f;
    if (head_idx < num_heads && token_idx < encoded_len) {
        const int seq_block_idx = token_idx / kBlockSize;
        const int token_in_block = token_idx % kBlockSize;
        const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
        for (int hot_slot = 0; hot_slot < hot_k; ++hot_slot) {
            const int64_t slot_index = static_cast<int64_t>(seq_block_idx) * hot_k + hot_slot;
            const int dim_block = static_cast<int>(hot_dim_block_ids[slot_index]);
            if (dim_block < 0) {
                continue;
            }

            const int dim_base = dim_block * kBlockSize + dim_byte * 2;
            const int64_t meta_idx = (slot_index * kBlockSize + token_in_block);
            const uint8_t qbyte = hot_q4[meta_idx * kNativeHotScoreDimBytes + dim_byte];
            const float scale = __half2float(hot_scale[meta_idx]);
            const float min_val = __half2float(hot_min[meta_idx]);
            const float c0 = coeff_row[dim_base + 0];
            const float c1 = coeff_row[dim_base + 1];
            const float q0 = static_cast<float>(qbyte & 0x0F);
            const float q1 = static_cast<float>((qbyte >> 4) & 0x0F);
            acc += (c0 * q0 + c1 * q1) / scale + min_val * (c0 + c1);
        }
    }

    const unsigned mask = __activemask();
    acc += __shfl_xor_sync(mask, acc, 16, 32);
    acc += __shfl_xor_sync(mask, acc, 8, 32);
    acc += __shfl_xor_sync(mask, acc, 4, 32);
    acc += __shfl_xor_sync(mask, acc, 2, 32);
    acc += __shfl_xor_sync(mask, acc, 1, 32);

    if (dim_byte == 0 && head_idx < num_heads && token_idx < encoded_len) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = acc;
    }
}

template <typename OffsetT>
__global__ void scores_cold_from_compact_native_tile_hidden_coeffs_int2_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kColdActPackedBytes;
    const int dim_byte = tid % kColdActPackedBytes;
    const int token_idx = token_tile * kNativeColdScoreTokenTile + token_lane;

    float acc = 0.0f;
    if (head_idx < num_heads && token_idx < encoded_len) {
        const int chunk_idx = token_chunk_indices[token_idx];
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices[token_idx];
            const int token_block = local_token / kBlockSize;
            const int token_in_block = local_token % kBlockSize;
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
            const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
            const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
            const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
            for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
                const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                const int cold_ordinal = int2_block_ordinals[ordinal_index];
                if (cold_ordinal < 0) {
                    continue;
                }
                const int dim_base = dim_block * kBlockSize + dim_byte * 4;
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t qbyte = reorder_q2_byte_to_low_bits(
                    block_payload[token_in_block * kColdActPackedBytes + dim_byte]
                );
                const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                const float c0 = coeff_row[dim_base + 0];
                const float c1 = coeff_row[dim_base + 1];
                const float c2 = coeff_row[dim_base + 2];
                const float c3 = coeff_row[dim_base + 3];
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
                acc += scale * (c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3)
                    + min_val * (c0 + c1 + c2 + c3);
            }
        }
    }

    const unsigned mask = __activemask();
    acc += __shfl_xor_sync(mask, acc, 8, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 4, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 2, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 1, kColdActPackedBytes);

    if (dim_byte == 0 && head_idx < num_heads && token_idx < encoded_len) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = acc;
    }
}

template <int HeadGroup, typename OffsetT>
__global__ void scores_cold_from_compact_head_tile_hidden_coeffs_int2_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int head_base = head_group_idx * HeadGroup;
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kColdActPackedBytes;
    const int dim_byte = tid % kColdActPackedBytes;
    const int token_idx = token_tile * kNativeColdScoreTokenTile + token_lane;

    float acc[HeadGroup];
#pragma unroll
    for (int local_head = 0; local_head < HeadGroup; ++local_head) {
        acc[local_head] = 0.0f;
    }

    if (token_idx < encoded_len) {
        const int chunk_idx = token_chunk_indices[token_idx];
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices[token_idx];
            const int token_block = local_token / kBlockSize;
            const int token_in_block = local_token % kBlockSize;
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
            const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
            const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
            for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
                const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                const int cold_ordinal = int2_block_ordinals[ordinal_index];
                if (cold_ordinal < 0) {
                    continue;
                }
                const int dim_base = dim_block * kBlockSize + dim_byte * 4;
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t qbyte = reorder_q2_byte_to_low_bits(
                    block_payload[token_in_block * kColdActPackedBytes + dim_byte]
                );
                const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
#pragma unroll
                for (int local_head = 0; local_head < HeadGroup; ++local_head) {
                    const int head_idx = head_base + local_head;
                    if (head_idx >= num_heads) {
                        continue;
                    }
                    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
                    const float c0 = coeff_row[dim_base + 0];
                    const float c1 = coeff_row[dim_base + 1];
                    const float c2 = coeff_row[dim_base + 2];
                    const float c3 = coeff_row[dim_base + 3];
                    acc[local_head] += scale * (c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3)
                        + min_val * (c0 + c1 + c2 + c3);
                }
            }
        }
    }

    const unsigned mask = __activemask();
#pragma unroll
    for (int local_head = 0; local_head < HeadGroup; ++local_head) {
        float acc_value = acc[local_head];
        acc_value += __shfl_xor_sync(mask, acc_value, 8, kColdActPackedBytes);
        acc_value += __shfl_xor_sync(mask, acc_value, 4, kColdActPackedBytes);
        acc_value += __shfl_xor_sync(mask, acc_value, 2, kColdActPackedBytes);
        acc_value += __shfl_xor_sync(mask, acc_value, 1, kColdActPackedBytes);
        acc[local_head] = acc_value;
    }

    if (dim_byte == 0 && token_idx < encoded_len) {
#pragma unroll
        for (int local_head = 0; local_head < HeadGroup; ++local_head) {
            const int head_idx = head_base + local_head;
            if (head_idx < num_heads) {
                scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = acc[local_head];
            }
        }
    }
}

template <typename OffsetT>
__global__ void scores_cold_from_compact_native_tile_hidden_coeffs_int2_batch_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_chunks,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kColdActPackedBytes;
    const int dim_byte = tid % kColdActPackedBytes;
    const int token_idx = token_tile * kNativeColdScoreTokenTile + token_lane;

    const OffsetT* payload_offsets_b = payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* token_chunk_indices_b = token_chunk_indices + static_cast<int64_t>(batch_idx) * encoded_len;
    const int32_t* token_local_indices_b = token_local_indices + static_cast<int64_t>(batch_idx) * encoded_len;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int2_min_offsets_b = int2_min_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals
        + static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const float* coeff_row = hidden_coeffs
        + (static_cast<int64_t>(batch_idx) * num_heads + head_idx) * hidden_dim;

    float acc = 0.0f;
    if (head_idx < num_heads && token_idx < encoded_len) {
        const int chunk_idx = token_chunk_indices_b[token_idx];
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices_b[token_idx];
            const int token_block = local_token / kBlockSize;
            const int token_in_block = local_token % kBlockSize;
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
            const uint8_t* cold_scale = payload + int2_scale_offsets_b[chunk_idx];
            const uint8_t* cold_min = payload + int2_min_offsets_b[chunk_idx];
            const uint8_t* cold_payload = payload + int2_payload_offsets_b[chunk_idx];
            for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
                const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                const int cold_ordinal = int2_block_ordinals_b[ordinal_index];
                if (cold_ordinal < 0) {
                    continue;
                }
                const int dim_base = dim_block * kBlockSize + dim_byte * 4;
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t qbyte = reorder_q2_byte_to_low_bits(
                    block_payload[token_in_block * kColdActPackedBytes + dim_byte]
                );
                const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                const float c0 = coeff_row[dim_base + 0];
                const float c1 = coeff_row[dim_base + 1];
                const float c2 = coeff_row[dim_base + 2];
                const float c3 = coeff_row[dim_base + 3];
                const float q0 = static_cast<float>(qbyte & 0x03);
                const float q1 = static_cast<float>((qbyte >> 2) & 0x03);
                const float q2 = static_cast<float>((qbyte >> 4) & 0x03);
                const float q3 = static_cast<float>((qbyte >> 6) & 0x03);
                acc += scale * (c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3)
                    + min_val * (c0 + c1 + c2 + c3);
            }
        }
    }

    const unsigned mask = __activemask();
    acc += __shfl_xor_sync(mask, acc, 8, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 4, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 2, kColdActPackedBytes);
    acc += __shfl_xor_sync(mask, acc, 1, kColdActPackedBytes);

    if (dim_byte == 0 && head_idx < num_heads && token_idx < encoded_len) {
        scores[(static_cast<int64_t>(batch_idx) * num_heads + head_idx) * encoded_len + token_idx] = acc;
    }
}

template <typename OffsetT>
__global__ void scores_hot_from_compact_native_tile_hidden_coeffs_int4_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kNativeHotScoreDimBytes;
    const int dim_byte = tid % kNativeHotScoreDimBytes;
    const int token_idx = token_tile * kNativeHotScoreTokenTile + token_lane;

    float acc = 0.0f;
    if (head_idx < num_heads && token_idx < encoded_len) {
        const int chunk_idx = token_chunk_indices[token_idx];
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices[token_idx];
            const int token_block = local_token / kBlockSize;
            const int token_in_block = local_token % kBlockSize;
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
            const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
            const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
            const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
            for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
                const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                const int hot_ordinal = int4_block_ordinals[ordinal_index];
                if (hot_ordinal < 0) {
                    continue;
                }
                const int dim_base = dim_block * kBlockSize + dim_byte * 2;
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t qbyte = swap_q4_nibbles(
                    block_payload[token_in_block * kNativeHotScoreDimBytes + dim_byte]
                );
                const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
                const float c0 = coeff_row[dim_base + 0];
                const float c1 = coeff_row[dim_base + 1];
                const float q0 = static_cast<float>(qbyte & 0x0F);
                const float q1 = static_cast<float>((qbyte >> 4) & 0x0F);
                acc += (c0 * q0 + c1 * q1) / scale + min_val * (c0 + c1);
            }
        }
    }

    const unsigned mask = __activemask();
    acc += __shfl_xor_sync(mask, acc, 16, 32);
    acc += __shfl_xor_sync(mask, acc, 8, 32);
    acc += __shfl_xor_sync(mask, acc, 4, 32);
    acc += __shfl_xor_sync(mask, acc, 2, 32);
    acc += __shfl_xor_sync(mask, acc, 1, 32);

    if (dim_byte == 0 && head_idx < num_heads && token_idx < encoded_len) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = acc;
    }
}

template <int HeadGroup, typename OffsetT>
__global__ void scores_hot_from_compact_head_tile_hidden_coeffs_int4_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int head_base = head_group_idx * HeadGroup;
    const int token_tile = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kNativeHotScoreDimBytes;
    const int dim_byte = tid % kNativeHotScoreDimBytes;
    const int token_idx = token_tile * kNativeHotScoreTokenTile + token_lane;

    float acc[HeadGroup];
#pragma unroll
    for (int local_head = 0; local_head < HeadGroup; ++local_head) {
        acc[local_head] = 0.0f;
    }

    if (token_idx < encoded_len) {
        const int chunk_idx = token_chunk_indices[token_idx];
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices[token_idx];
            const int token_block = local_token / kBlockSize;
            const int token_in_block = local_token % kBlockSize;
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
            const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
            const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
            for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
                const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                const int hot_ordinal = int4_block_ordinals[ordinal_index];
                if (hot_ordinal < 0) {
                    continue;
                }
                const int dim_base = dim_block * kBlockSize + dim_byte * 2;
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t qbyte = swap_q4_nibbles(
                    block_payload[token_in_block * kNativeHotScoreDimBytes + dim_byte]
                );
                const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
                const float q0 = static_cast<float>(qbyte & 0x0F);
                const float q1 = static_cast<float>((qbyte >> 4) & 0x0F);
#pragma unroll
                for (int local_head = 0; local_head < HeadGroup; ++local_head) {
                    const int head_idx = head_base + local_head;
                    if (head_idx >= num_heads) {
                        continue;
                    }
                    const float* coeff_row = hidden_coeffs + static_cast<int64_t>(head_idx) * hidden_dim;
                    const float c0 = coeff_row[dim_base + 0];
                    const float c1 = coeff_row[dim_base + 1];
                    acc[local_head] += (c0 * q0 + c1 * q1) / scale + min_val * (c0 + c1);
                }
            }
        }
    }

    const unsigned mask = __activemask();
#pragma unroll
    for (int local_head = 0; local_head < HeadGroup; ++local_head) {
        float acc_value = acc[local_head];
        acc_value += __shfl_xor_sync(mask, acc_value, 16, 32);
        acc_value += __shfl_xor_sync(mask, acc_value, 8, 32);
        acc_value += __shfl_xor_sync(mask, acc_value, 4, 32);
        acc_value += __shfl_xor_sync(mask, acc_value, 2, 32);
        acc_value += __shfl_xor_sync(mask, acc_value, 1, 32);
        acc[local_head] = acc_value;
    }

    if (dim_byte == 0 && token_idx < encoded_len) {
#pragma unroll
        for (int local_head = 0; local_head < HeadGroup; ++local_head) {
            const int head_idx = head_base + local_head;
            if (head_idx < num_heads) {
                scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = acc[local_head];
            }
        }
    }
}

template <typename OffsetT>
__global__ void scores_hot_from_compact_native_tile_hidden_coeffs_int4_batch_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const float* __restrict__ hidden_coeffs,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_chunks,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int token_lane = tid / kNativeHotScoreDimBytes;
    const int dim_byte = tid % kNativeHotScoreDimBytes;
    const int token_idx = token_tile * kNativeHotScoreTokenTile + token_lane;

    const OffsetT* payload_offsets_b = payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* token_chunk_indices_b = token_chunk_indices + static_cast<int64_t>(batch_idx) * encoded_len;
    const int32_t* token_local_indices_b = token_local_indices + static_cast<int64_t>(batch_idx) * encoded_len;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_min_offsets_b = int4_min_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + static_cast<int64_t>(batch_idx) * num_chunks;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals
        + static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const float* coeff_row = hidden_coeffs
        + (static_cast<int64_t>(batch_idx) * num_heads + head_idx) * hidden_dim;

    float acc = 0.0f;
    if (head_idx < num_heads && token_idx < encoded_len) {
        const int chunk_idx = token_chunk_indices_b[token_idx];
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices_b[token_idx];
            const int token_block = local_token / kBlockSize;
            const int token_in_block = local_token % kBlockSize;
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
            const uint8_t* hot_scale = payload + int4_scale_offsets_b[chunk_idx];
            const uint8_t* hot_min = payload + int4_min_offsets_b[chunk_idx];
            const uint8_t* hot_payload = payload + int4_payload_offsets_b[chunk_idx];
            for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
                const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                const int hot_ordinal = int4_block_ordinals_b[ordinal_index];
                if (hot_ordinal < 0) {
                    continue;
                }
                const int dim_base = dim_block * kBlockSize + dim_byte * 2;
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t qbyte = swap_q4_nibbles(
                    block_payload[token_in_block * kNativeHotScoreDimBytes + dim_byte]
                );
                const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
                const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
                const float c0 = coeff_row[dim_base + 0];
                const float c1 = coeff_row[dim_base + 1];
                const float q0 = static_cast<float>(qbyte & 0x0F);
                const float q1 = static_cast<float>((qbyte >> 4) & 0x0F);
                acc += (c0 * q0 + c1 * q1) / scale + min_val * (c0 + c1);
            }
        }
    }

    const unsigned mask = __activemask();
    acc += __shfl_xor_sync(mask, acc, 16, 32);
    acc += __shfl_xor_sync(mask, acc, 8, 32);
    acc += __shfl_xor_sync(mask, acc, 4, 32);
    acc += __shfl_xor_sync(mask, acc, 2, 32);
    acc += __shfl_xor_sync(mask, acc, 1, 32);

    if (dim_byte == 0 && head_idx < num_heads && token_idx < encoded_len) {
        scores[(static_cast<int64_t>(batch_idx) * num_heads + head_idx) * encoded_len + token_idx] = acc;
    }
}

template <typename OffsetT>
__global__ void weighted_hidden_sum_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * hidden_dim;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / hidden_dim);
    const int dim = static_cast<int>(linear - static_cast<int64_t>(head_idx) * hidden_dim);

    float acc = 0.0f;
    for (int token_idx = 0; token_idx < encoded_len; ++token_idx) {
        const float hidden_val = load_block_rescue_hidden_value(
            payload_arena,
            payload_offsets,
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
            token_idx,
            dim,
            num_token_blocks,
            num_dim_blocks,
            rescue_k
        );
        acc += alpha[head_idx * encoded_len + token_idx] * hidden_val;
    }
    out[linear] = acc;
}

template <typename OffsetT>
__global__ void weighted_hidden_sum_block_body_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    bool rescue_approx
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int dim_block = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int dim_in_block = tid & (kBlockSize - 1);
    const int token_sub_lane = tid / kBlockSize;
    if (head_idx >= num_heads || dim_block >= num_dim_blocks) {
        return;
    }

    __shared__ float shared_alpha[kBlockSize];
    __shared__ int shared_chunk_idx[kBlockSize];
    __shared__ int shared_token_in_block[kBlockSize];
    __shared__ int shared_hot_ordinal[kBlockSize];
    __shared__ int shared_cold_ordinal[kBlockSize];
    __shared__ float shared_scale[kBlockSize];
    __shared__ float shared_min[kBlockSize];
    __shared__ float shared_beta[kBlockSize];
    __shared__ float shared_gamma_contrib[kBlockSize];
    __shared__ int shared_rescue_local_dim[kBlockSize];
    __shared__ float shared_rescue_value[kBlockSize];
    __shared__ float shared_tile_gamma;
    __shared__ float shared_partial[kWeightedHiddenBlockThreads];

    float acc = 0.0f;
    const int block_dim_start = dim_block * kBlockSize;
    const int block_dim_end = block_dim_start + kBlockSize;
    const int dim = block_dim_start + dim_in_block;

    for (int tile_start = 0; tile_start < encoded_len; tile_start += kBlockSize) {
        if (tid < kBlockSize) {
            const int token_idx = tile_start + tid;
            shared_alpha[tid] = 0.0f;
            shared_chunk_idx[tid] = -1;
            shared_token_in_block[tid] = 0;
            shared_hot_ordinal[tid] = -1;
            shared_cold_ordinal[tid] = -1;
            shared_scale[tid] = 0.0f;
            shared_min[tid] = 0.0f;
            shared_beta[tid] = 0.0f;
            shared_gamma_contrib[tid] = 0.0f;
            shared_rescue_local_dim[tid] = -1;
            shared_rescue_value[tid] = 0.0f;

            if (token_idx < encoded_len) {
                const float alpha_val = alpha[static_cast<int64_t>(head_idx) * encoded_len + token_idx];
                shared_alpha[tid] = alpha_val;
                const int chunk_idx = token_chunk_indices[token_idx];
                shared_chunk_idx[tid] = chunk_idx;
                if (chunk_idx >= 0) {
                    const int local_token = token_local_indices[token_idx];
                    const int token_block = local_token / kBlockSize;
                    const int token_in_block = local_token % kBlockSize;
                    const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
                    const int hot_ordinal = int4_block_ordinals[ordinal_index];
                    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
                    shared_token_in_block[tid] = token_in_block;
                    shared_hot_ordinal[tid] = hot_ordinal;
                    if (hot_ordinal >= 0) {
                        const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
                        const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
                        const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
                        const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
                        shared_scale[tid] = scale;
                        shared_min[tid] = min_val;
                        shared_beta[tid] = alpha_val / scale;
                        shared_gamma_contrib[tid] = alpha_val * min_val;
                    } else {
                        const int cold_ordinal = int2_block_ordinals[ordinal_index];
                        shared_cold_ordinal[tid] = cold_ordinal;
                        if (cold_ordinal >= 0) {
                            const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
                            const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
                            const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                            const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                            shared_scale[tid] = scale;
                            shared_min[tid] = min_val;
                            shared_beta[tid] = alpha_val * scale;
                            shared_gamma_contrib[tid] = alpha_val * min_val;
                        }
                    }

                    if (rescue_k > 0) {
                        const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
                        const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
                        const int rescue_base = local_token * rescue_k;
                        for (int rescue_idx = 0; rescue_idx < rescue_k; ++rescue_idx) {
                            const int rescue_dim = static_cast<int>(
                                load_int16_from_bytes(rescue_indices, rescue_base + rescue_idx)
                            );
                            if (rescue_dim >= block_dim_start && rescue_dim < block_dim_end) {
                                shared_rescue_local_dim[tid] = rescue_dim - block_dim_start;
                                shared_rescue_value[tid] = load_fp16_from_bytes(rescue_values, rescue_base + rescue_idx);
                                break;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float tile_gamma = 0.0f;
            #pragma unroll
            for (int token_offset = 0; token_offset < kBlockSize; ++token_offset) {
                tile_gamma += shared_gamma_contrib[token_offset];
            }
            shared_tile_gamma = tile_gamma;
        }
        __syncthreads();

        #pragma unroll
        for (int token_offset = token_sub_lane; token_offset < kBlockSize; token_offset += kWeightedHiddenThreadsPerDim) {
            if (tile_start + token_offset >= encoded_len) {
                continue;
            }
            const int chunk_idx = shared_chunk_idx[token_offset];
            if (chunk_idx < 0) {
                continue;
            }
            const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
            const int token_in_block = shared_token_in_block[token_offset];
            const int flat_idx = token_in_block * kBlockSize + dim_in_block;
            float base_val = 0.0f;
            const int hot_ordinal = shared_hot_ordinal[token_offset];
            if (hot_ordinal >= 0) {
                const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t q = read_uint4_packed(block_payload, flat_idx);
                acc += shared_beta[token_offset] * static_cast<float>(q);
                if (shared_rescue_local_dim[token_offset] == dim_in_block) {
                    base_val = static_cast<float>(q) / shared_scale[token_offset] + shared_min[token_offset];
                }
            } else {
                const int cold_ordinal = shared_cold_ordinal[token_offset];
                if (cold_ordinal < 0) {
                    continue;
                }
                const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t q = read_uint2_packed(block_payload, flat_idx);
                acc += shared_beta[token_offset] * static_cast<float>(q);
                if (shared_rescue_local_dim[token_offset] == dim_in_block) {
                    base_val = static_cast<float>(q) * shared_scale[token_offset] + shared_min[token_offset];
                }
            }
            if (shared_rescue_local_dim[token_offset] == dim_in_block) {
                const float rescue_delta = rescue_approx
                    ? shared_rescue_value[token_offset]
                    : (shared_rescue_value[token_offset] - base_val);
                acc += shared_alpha[token_offset] * rescue_delta;
            }
        }
        if (token_sub_lane == 0) {
            acc += shared_tile_gamma;
        }
        __syncthreads();
    }

    shared_partial[tid] = acc;
    __syncthreads();

    if (tid < kBlockSize) {
        float sum = shared_partial[tid];
        #pragma unroll
        for (int group = 1; group < kWeightedHiddenThreadsPerDim; ++group) {
            sum += shared_partial[tid + group * kBlockSize];
        }
        out[static_cast<int64_t>(head_idx) * hidden_dim + dim] = sum;
    }
}

template <typename OffsetT>
__global__ void weighted_hidden_sum_rescue_correction_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ rescue_indices_offsets,
    const int32_t* __restrict__ rescue_values_offsets,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(num_heads) * encoded_len;
    if (linear >= total) {
        return;
    }

    const int head_idx = static_cast<int>(linear / encoded_len);
    const int token_idx = static_cast<int>(linear - static_cast<int64_t>(head_idx) * encoded_len);
    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
    const int rescue_base = local_token * rescue_k;
    const float alpha_val = alpha[static_cast<int64_t>(head_idx) * encoded_len + token_idx];
    if (alpha_val == 0.0f) {
        return;
    }

    for (int rescue_idx = 0; rescue_idx < rescue_k; ++rescue_idx) {
        const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base + rescue_idx));
        if (rescue_dim < 0 || rescue_dim >= hidden_dim) {
            continue;
        }
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base + rescue_idx);
        const float base_val = load_block_rescue_base_hidden_value(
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
            rescue_dim,
            num_token_blocks,
            num_dim_blocks
        );
        const float delta = alpha_val * (rescue_val - base_val);
        atomicAdd(out + static_cast<int64_t>(head_idx) * hidden_dim + rescue_dim, delta);
    }
}

template <typename OffsetT>
__global__ void scores_cold_ds_int4_wk_reordered_reference_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int num_key_value_heads,
    int head_dim,
    int num_key_value_groups
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (head_idx >= num_heads || token_idx >= encoded_len) {
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = 0.0f;
        }
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token % kBlockSize;
    const int kv_head = head_idx / num_key_value_groups;
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
    const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
    const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];

    __shared__ float shared[kThreads];
    float thread_sum = 0.0f;

    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
        const int cold_ordinal = int2_block_ordinals[ordinal_index];
        if (cold_ordinal < 0) {
            continue;
        }

        const float act_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
        const float act_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
        const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
        const int flat_base = token_in_block * kBlockSize;

        if (d < head_dim) {
            const int64_t wk_group_index = static_cast<int64_t>(kv_head) * num_dim_blocks + dim_block;
            const uint8_t* wk_group_base = wk_q_packed_reordered + (wk_group_index * kColdWkPackedBytes) * head_dim;
            const __half* wk_scale_group_base = wk_scale_reordered + wk_group_index * head_dim;
            const __half* wk_min_group_base = wk_min_reordered + wk_group_index * head_dim;
            const int* wk_qsum_group_base = wk_qsum_reordered + wk_group_index * head_dim;
            const uint8_t* wk_byte_ptr = wk_group_base + d;
            const int wk_pair_stride = head_dim << 1;

            int dot_q2_qw = 0;
            int act_qsum = 0;
            for (int byte_i = 0; byte_i < kColdActPackedBytes; ++byte_i) {
                const uint8_t act_byte = block_payload[(flat_base >> 2) + byte_i];
                const uint8_t q2_0 = static_cast<uint8_t>((act_byte >> 6) & 0x03u);
                const uint8_t q2_1 = static_cast<uint8_t>((act_byte >> 4) & 0x03u);
                const uint8_t q2_2 = static_cast<uint8_t>((act_byte >> 2) & 0x03u);
                const uint8_t q2_3 = static_cast<uint8_t>(act_byte & 0x03u);
                const uint8_t wk_byte0 = wk_byte_ptr[0];
                const uint8_t wk_byte1 = wk_byte_ptr[head_dim];
                dot_q2_qw += static_cast<int>(q2_0) * static_cast<int>((wk_byte0 >> 4) & 0x0f);
                dot_q2_qw += static_cast<int>(q2_1) * static_cast<int>(wk_byte0 & 0x0f);
                dot_q2_qw += static_cast<int>(q2_2) * static_cast<int>((wk_byte1 >> 4) & 0x0f);
                dot_q2_qw += static_cast<int>(q2_3) * static_cast<int>(wk_byte1 & 0x0f);
                act_qsum += static_cast<int>(q2_0 + q2_1 + q2_2 + q2_3);
                wk_byte_ptr += wk_pair_stride;
            }

            const float wk_scale_val = __half2float(wk_scale_group_base[d]);
            const float wk_min_val = __half2float(wk_min_group_base[d]);
            const int wk_sum_val = wk_qsum_group_base[d];
            const float inv_wk_scale = 1.0f / wk_scale_val;
            // DeepSpeed INT4 weights dequantize as w = q / scale + min.
            // Cold INT2 activations dequantize as h = q * scale + min.
            const float group_dot =
                (act_scale * inv_wk_scale) * static_cast<float>(dot_q2_qw)
                + (act_scale * wk_min_val) * static_cast<float>(act_qsum)
                + (act_min * inv_wk_scale) * static_cast<float>(wk_sum_val)
                + (act_min * wk_min_val) * static_cast<float>(kColdGroupSize);
            thread_sum += q[static_cast<int64_t>(head_idx) * head_dim + d] * group_dot;
        }
    }

    shared[threadIdx.x] = thread_sum;
    __syncthreads();
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = shared[0];
    }
}

template <typename OffsetT>
__global__ void scores_cold_ds_int4_wk_reordered_dp4a_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int2_block_ordinals,
    const float* __restrict__ q,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    float* __restrict__ scores,
    int num_heads,
    int encoded_len,
    int hidden_dim,
    int num_token_blocks,
    int num_dim_blocks,
    int num_key_value_heads,
    int head_dim,
    int num_key_value_groups
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_idx = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (head_idx >= num_heads || token_idx >= encoded_len) {
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        if (threadIdx.x == 0) {
            scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = 0.0f;
        }
        return;
    }

    const int local_token = token_local_indices[token_idx];
    const int token_block = local_token / kBlockSize;
    const int token_in_block = local_token % kBlockSize;
    const int kv_head = head_idx / num_key_value_groups;
    const uint8_t* payload = payload_arena + payload_offsets[chunk_idx];
    const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
    const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
    const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];

    __shared__ uint32_t act_group_q2_u8x4[kColdActPackedBytes];
    __shared__ float act_group_scale;
    __shared__ float act_group_min;
    __shared__ int act_group_qsum;
    __shared__ float shared[kThreads];

    float thread_sum = 0.0f;

    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        const int ordinal_index = (chunk_idx * num_token_blocks + token_block) * num_dim_blocks + dim_block;
        const int cold_ordinal = int2_block_ordinals[ordinal_index];
        if (cold_ordinal < 0) {
            continue;
        }

        const uint8_t* act_group_base = (
            cold_payload
            + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4)
            + static_cast<int64_t>(token_in_block) * kColdActPackedBytes
        );
        int qsum = 0;
        if (threadIdx.x < kColdActPackedBytes) {
            act_group_q2_u8x4[threadIdx.x] = brw4a2_pack_q2_u8x4_and_sum(act_group_base[threadIdx.x], &qsum);
        }
        if (threadIdx.x < 32) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qsum += __shfl_down_sync(0xffffffffu, qsum, offset);
            }
            if (threadIdx.x == 0) {
                act_group_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                act_group_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                act_group_qsum = qsum;
            }
        }
        __syncthreads();

        if (d < head_dim) {
            const int64_t wk_group_index = static_cast<int64_t>(kv_head) * num_dim_blocks + dim_block;
            const uint8_t* wk_group_base = wk_q_packed_reordered + (wk_group_index * kColdWkPackedBytes) * head_dim;
            const __half* wk_scale_group_base = wk_scale_reordered + wk_group_index * head_dim;
            const __half* wk_min_group_base = wk_min_reordered + wk_group_index * head_dim;
            const int* wk_qsum_group_base = wk_qsum_reordered + wk_group_index * head_dim;
            const uint8_t* wk_byte_ptr = wk_group_base + d;
            const int wk_pair_stride = head_dim << 1;

            int dot_q2_qw = 0;
            #pragma unroll
            for (int byte_i = 0; byte_i < kColdActPackedBytes; ++byte_i) {
                const uint8_t wk_byte0 = wk_byte_ptr[0];
                const uint8_t wk_byte1 = wk_byte_ptr[head_dim];
                dot_q2_qw = brw4a2_dot4_q2_w4_dp4a(
                    dot_q2_qw,
                    act_group_q2_u8x4[byte_i],
                    wk_byte0,
                    wk_byte1
                );
                wk_byte_ptr += wk_pair_stride;
            }

            const float wk_scale_val = __half2float(wk_scale_group_base[d]);
            const float wk_min_val = __half2float(wk_min_group_base[d]);
            const int wk_sum_val = wk_qsum_group_base[d];
            const float inv_wk_scale = 1.0f / wk_scale_val;
            const float group_dot =
                (act_group_scale * inv_wk_scale) * static_cast<float>(dot_q2_qw)
                + (act_group_scale * wk_min_val) * static_cast<float>(act_group_qsum)
                + (act_group_min * inv_wk_scale) * static_cast<float>(wk_sum_val)
                + (act_group_min * wk_min_val) * static_cast<float>(kColdGroupSize);
            thread_sum += q[static_cast<int64_t>(head_idx) * head_dim + d] * group_dot;
        }
        __syncthreads();
    }

    shared[threadIdx.x] = thread_sum;
    __syncthreads();
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = shared[0];
    }
}

}  // namespace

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;

    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const int64_t total = num_heads * encoded_len;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_from_hidden_coeffs_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;

    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const int64_t total = num_heads * encoded_len;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_hot_rescue_from_hidden_coeffs_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;

    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const int64_t total = num_heads * encoded_len;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_hot_from_hidden_coeffs_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;

    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const int64_t total = num_heads * encoded_len;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_rescue_from_hidden_coeffs_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_batch_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_batch_args(hidden_coeffs, payload_arena, meta.batch_size, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(1);
    auto scores = torch::zeros(
        {meta.batch_size, num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const int64_t total = static_cast<int64_t>(meta.batch_size) * num_heads * encoded_len;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_rescue_from_hidden_coeffs_batch_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            meta.batch_size,
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_chunks,
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads * encoded_len)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_cold_from_hidden_coeffs_int2_kernel<OffsetT><<<grid, kColdCoeffThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

torch::Tensor block_rescue_w4a2_scores_cold_from_native_hidden_coeffs_int2_cuda(
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hidden_coeffs,
    int64_t hidden_dim,
    int64_t encoded_len
) {
    validate_native_cold_staging_args(
        cold_q2,
        cold_scale,
        cold_min,
        hidden_coeffs,
        hidden_dim,
        encoded_len
    );

    const int64_t num_heads = hidden_coeffs.size(0);
    const int num_dim_blocks = static_cast<int>(cold_q2.size(1));
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(cold_q2.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(cold_q2.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(cold_q2.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((encoded_len + kNativeColdScoreTokenTile - 1) / kNativeColdScoreTokenTile)
    );

    scores_cold_from_native_hidden_coeffs_int2_kernel<<<grid, kNativeColdScoreThreads, 0, stream>>>(
        cold_q2.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(cold_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cold_min.data_ptr<at::Half>()),
        hidden_coeffs.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(encoded_len),
        static_cast<int>(hidden_dim),
        static_cast<int>(num_heads),
        num_dim_blocks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    validate_native_hot_staging_args(
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hidden_coeffs,
        hidden_dim,
        encoded_len,
        num_heads,
        hot_k
    );

    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(hot_q4.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(hot_q4.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hot_q4.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((encoded_len + kNativeHotScoreTokenTile - 1) / kNativeHotScoreTokenTile)
    );

    scores_hot_from_native_hidden_coeffs_int4_kernel<<<grid, kNativeHotScoreThreads, 0, stream>>>(
        hot_q4.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(hot_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(hot_min.data_ptr<at::Half>()),
        hot_dim_block_ids.data_ptr<int32_t>(),
        hidden_coeffs.data_ptr<float>(),
        scores.data_ptr<float>(),
        static_cast<int>(encoded_len),
        static_cast<int>(hidden_dim),
        static_cast<int>(num_heads),
        static_cast<int>(hot_k)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((encoded_len + kNativeColdScoreTokenTile - 1) / kNativeColdScoreTokenTile)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_cold_from_compact_native_tile_hidden_coeffs_int2_kernel<OffsetT><<<grid, kNativeColdScoreThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            static_cast<int>(num_heads),
            meta.num_token_blocks,
            meta.num_dim_blocks
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);
    TORCH_CHECK(
        heads_per_cta == 1 || heads_per_cta == 2 || heads_per_cta == 4 || heads_per_cta == 8,
        "scores_cold_from_compact_head_tile_hidden_coeffs_int2 expects heads_per_cta in {1,2,4,8}, got ",
        heads_per_cta
    );

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>((num_heads + heads_per_cta - 1) / heads_per_cta),
        static_cast<unsigned int>((encoded_len + kNativeColdScoreTokenTile - 1) / kNativeColdScoreTokenTile)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        switch (heads_per_cta) {
            case 1:
                scores_cold_from_compact_head_tile_hidden_coeffs_int2_kernel<1, OffsetT><<<grid, kNativeColdScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int2_scale_offsets.data_ptr<int32_t>(),
                    int2_min_offsets.data_ptr<int32_t>(),
                    int2_payload_offsets.data_ptr<int32_t>(),
                    int2_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            case 2:
                scores_cold_from_compact_head_tile_hidden_coeffs_int2_kernel<2, OffsetT><<<grid, kNativeColdScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int2_scale_offsets.data_ptr<int32_t>(),
                    int2_min_offsets.data_ptr<int32_t>(),
                    int2_payload_offsets.data_ptr<int32_t>(),
                    int2_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            case 4:
                scores_cold_from_compact_head_tile_hidden_coeffs_int2_kernel<4, OffsetT><<<grid, kNativeColdScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int2_scale_offsets.data_ptr<int32_t>(),
                    int2_min_offsets.data_ptr<int32_t>(),
                    int2_payload_offsets.data_ptr<int32_t>(),
                    int2_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            case 8:
                scores_cold_from_compact_head_tile_hidden_coeffs_int2_kernel<8, OffsetT><<<grid, kNativeColdScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int2_scale_offsets.data_ptr<int32_t>(),
                    int2_min_offsets.data_ptr<int32_t>(),
                    int2_payload_offsets.data_ptr<int32_t>(),
                    int2_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            default:
                TORCH_CHECK(false, "unsupported heads_per_cta for cold head-tile kernel: ", heads_per_cta);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_batch_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_batch_args(hidden_coeffs, payload_arena, meta.batch_size, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(1);
    auto scores = torch::zeros(
        {meta.batch_size, num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((encoded_len + kNativeColdScoreTokenTile - 1) / kNativeColdScoreTokenTile),
        static_cast<unsigned int>(meta.batch_size)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_cold_from_compact_native_tile_hidden_coeffs_int2_batch_kernel<OffsetT><<<grid, kNativeColdScoreThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            static_cast<int>(num_heads),
            meta.num_chunks,
            meta.num_token_blocks,
            meta.num_dim_blocks
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((encoded_len + kNativeHotScoreTokenTile - 1) / kNativeHotScoreTokenTile)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_hot_from_compact_native_tile_hidden_coeffs_int4_kernel<OffsetT><<<grid, kNativeHotScoreThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            static_cast<int>(num_heads),
            meta.num_token_blocks,
            meta.num_dim_blocks
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_args(hidden_coeffs, payload_arena, hidden_dim);
    TORCH_CHECK(
        heads_per_cta == 1 || heads_per_cta == 2 || heads_per_cta == 4 || heads_per_cta == 8,
        "scores_hot_from_compact_head_tile_hidden_coeffs_int4 expects heads_per_cta in {1,2,4,8}, got ",
        heads_per_cta
    );

    const int64_t num_heads = hidden_coeffs.size(0);
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>((num_heads + heads_per_cta - 1) / heads_per_cta),
        static_cast<unsigned int>((encoded_len + kNativeHotScoreTokenTile - 1) / kNativeHotScoreTokenTile)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        switch (heads_per_cta) {
            case 1:
                scores_hot_from_compact_head_tile_hidden_coeffs_int4_kernel<1, OffsetT><<<grid, kNativeHotScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int4_scale_offsets.data_ptr<int32_t>(),
                    int4_min_offsets.data_ptr<int32_t>(),
                    int4_payload_offsets.data_ptr<int32_t>(),
                    int4_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            case 2:
                scores_hot_from_compact_head_tile_hidden_coeffs_int4_kernel<2, OffsetT><<<grid, kNativeHotScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int4_scale_offsets.data_ptr<int32_t>(),
                    int4_min_offsets.data_ptr<int32_t>(),
                    int4_payload_offsets.data_ptr<int32_t>(),
                    int4_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            case 4:
                scores_hot_from_compact_head_tile_hidden_coeffs_int4_kernel<4, OffsetT><<<grid, kNativeHotScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int4_scale_offsets.data_ptr<int32_t>(),
                    int4_min_offsets.data_ptr<int32_t>(),
                    int4_payload_offsets.data_ptr<int32_t>(),
                    int4_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            case 8:
                scores_hot_from_compact_head_tile_hidden_coeffs_int4_kernel<8, OffsetT><<<grid, kNativeHotScoreThreads, 0, stream>>>(
                    payload_arena.data_ptr<uint8_t>(),
                    payload_offsets.data_ptr<OffsetT>(),
                    token_chunk_indices.data_ptr<int32_t>(),
                    token_local_indices.data_ptr<int32_t>(),
                    int4_scale_offsets.data_ptr<int32_t>(),
                    int4_min_offsets.data_ptr<int32_t>(),
                    int4_payload_offsets.data_ptr<int32_t>(),
                    int4_block_ordinals.data_ptr<int32_t>(),
                    hidden_coeffs.data_ptr<float>(),
                    scores.data_ptr<float>(),
                    static_cast<int>(encoded_len),
                    static_cast<int>(hidden_dim),
                    static_cast<int>(num_heads),
                    meta.num_token_blocks,
                    meta.num_dim_blocks
                );
                break;
            default:
                TORCH_CHECK(false, "unsupported heads_per_cta for hot head-tile kernel: ", heads_per_cta);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_batch_args(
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
    (void)outlier_k;
    validate_hidden_coeffs_batch_args(hidden_coeffs, payload_arena, meta.batch_size, hidden_dim);

    const int64_t num_heads = hidden_coeffs.size(1);
    auto scores = torch::zeros(
        {meta.batch_size, num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((encoded_len + kNativeHotScoreTokenTile - 1) / kNativeHotScoreTokenTile),
        static_cast<unsigned int>(meta.batch_size)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_hot_from_compact_native_tile_hidden_coeffs_int4_batch_kernel<OffsetT><<<grid, kNativeHotScoreThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            hidden_coeffs.data_ptr<float>(),
            scores.data_ptr<float>(),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            static_cast<int>(num_heads),
            meta.num_chunks,
            meta.num_token_blocks,
            meta.num_dim_blocks
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;

    BRW4A2_CHECK_CUDA(alpha);
    BRW4A2_CHECK_CONTIGUOUS(alpha);
    TORCH_CHECK(alpha.dim() == 2, "alpha must be [num_heads, encoded_len]");
    TORCH_CHECK(alpha.size(1) == encoded_len, "alpha encoded_len mismatch");
    TORCH_CHECK(alpha.get_device() == payload_arena.get_device(), "alpha and payload_arena must be on the same device");

    auto alpha_f32 = alpha.to(torch::kFloat32).contiguous();
    const int64_t num_heads = alpha_f32.size(0);
    auto out = torch::zeros(
        {num_heads, hidden_dim},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const int64_t total = num_heads * hidden_dim;
    const dim3 grid(static_cast<unsigned int>((total + kThreads - 1) / kThreads));
    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        weighted_hidden_sum_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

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
    bool rescue_approx
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;

    BRW4A2_CHECK_CUDA(alpha);
    BRW4A2_CHECK_CONTIGUOUS(alpha);
    TORCH_CHECK(alpha.dim() == 2, "alpha must be [num_heads, encoded_len]");
    TORCH_CHECK(alpha.size(1) == encoded_len, "alpha encoded_len mismatch");
    TORCH_CHECK(alpha.get_device() == payload_arena.get_device(), "alpha and payload_arena must be on the same device");

    auto alpha_f32 = alpha.to(torch::kFloat32).contiguous();
    const int64_t num_heads = alpha_f32.size(0);
    auto out = torch::zeros(
        {num_heads, hidden_dim},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());

    const dim3 body_grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(meta.num_dim_blocks)
    );
    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        weighted_hidden_sum_block_body_kernel<OffsetT><<<body_grid, kWeightedHiddenBlockThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            rescue_indices_offsets.data_ptr<int32_t>(),
            rescue_values_offsets.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            alpha_f32.data_ptr<float>(),
            out.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            kRescueK,
            rescue_approx
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    TORCH_CHECK(wk_group_size == kColdGroupSize, "cold reordered score requires wk_group_size == 64");
    validate_q_and_reordered_wk_args(
        q,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(encoded_len)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_cold_ds_int4_wk_reordered_reference_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            q_f32.data_ptr<float>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            static_cast<int>(num_key_value_heads),
            static_cast<int>(head_dim),
            static_cast<int>(num_heads / num_key_value_heads)
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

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
) {
    const auto meta = validate_block_rescue_metadata_args(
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
    (void)outlier_k;
    TORCH_CHECK(wk_group_size == kColdGroupSize, "cold reordered dp4a score requires wk_group_size == 64");
    validate_q_and_reordered_wk_args(
        q,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );

    auto q_f32 = q.to(torch::kFloat32).contiguous();
    auto scores = torch::zeros(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const dim3 grid(
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>(encoded_len)
    );

    BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
        scores_cold_ds_int4_wk_reordered_dp4a_kernel<OffsetT><<<grid, kThreads, 0, stream>>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            q_f32.data_ptr<float>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            scores.data_ptr<float>(),
            static_cast<int>(num_heads),
            static_cast<int>(encoded_len),
            static_cast<int>(hidden_dim),
            meta.num_token_blocks,
            meta.num_dim_blocks,
            static_cast<int>(num_key_value_heads),
            static_cast<int>(head_dim),
            static_cast<int>(num_heads / num_key_value_heads)
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}

}  // namespace block_rescue_w4a2
