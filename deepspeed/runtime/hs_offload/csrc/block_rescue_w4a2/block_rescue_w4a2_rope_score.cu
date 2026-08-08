#include "block_rescue_w4a2_common.cuh"

#include <c10/cuda/CUDAMacros.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace block_rescue_w4a2 {
namespace {

constexpr int kRopeScoreThreads = 256;
constexpr int kRopeScoreTokenTile = kBlockSize;
constexpr int kRopeScoreHeadTile = 32;
constexpr int kRopeCoeffHeadTileOutTile = 8;
constexpr int kRopePackedHiddenRowBytes = kBlockSize / 2;
constexpr int kRopePackedColdRowBytes = kBlockSize / 4;

__device__ __forceinline__ const uint8_t* rope_payload_arena_from_ptr_table(
    const int64_t* __restrict__ payload_arena_ptrs,
    int batch_idx
) {
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(payload_arena_ptrs[batch_idx]));
}

__device__ __forceinline__ uint8_t rope_reorder_q2_byte_to_low_bits(uint8_t src) {
    return static_cast<uint8_t>(((src >> 6) & 0x03) | ((src >> 2) & 0x0c) | ((src << 2) & 0x30) | ((src << 6) & 0xc0));
}

__device__ __forceinline__ uint8_t rope_swap_q4_nibbles(uint8_t src) {
    return static_cast<uint8_t>((src << 4) | (src >> 4));
}

bool rope_position_validation_enabled() {
    const char* raw = std::getenv("HS_BLOCK_W4A2_ROPE_VALIDATE");
    if (raw == nullptr) {
        return true;
    }
    const std::string value(raw);
    return value == "1" || value == "true" || value == "TRUE";
}

int rope_coeff_head_tile_heads_per_cta_from_env() {
    const char* raw = std::getenv("HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA");
    if (raw == nullptr) {
        return 4;
    }
    try {
        return std::stoi(std::string(raw));
    } catch (...) {
        return -1;
    }
}

int rope_coeff_head_tile_token_tile_from_env() {
    const char* raw = std::getenv("HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE");
    if (raw == nullptr) {
        return 16;
    }
    try {
        return std::stoi(std::string(raw));
    } catch (...) {
        return -1;
    }
}

bool rope_valid_coeff_head_tile_heads_per_cta(int heads_per_cta) {
    return heads_per_cta == 1 || heads_per_cta == 2 || heads_per_cta == 4 || heads_per_cta == 8;
}

bool rope_valid_coeff_head_tile_token_tile(int token_tile) {
    return token_tile == 16 || token_tile == 32;
}

bool rope_packed_dot_backend_uses_dp4a() {
    const char* raw = std::getenv("HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND");
    if (raw == nullptr || std::string(raw).empty()) {
        return true;
    }
    const std::string value(raw);
    if (value == "dp4a" || value == "DP4A") {
        return true;
    }
    if (value == "scalar" || value == "SCALAR") {
        return false;
    }
    TORCH_CHECK(
        false,
        "HS_BLOCK_W4A2_ROPE_PACKED_DOT_BACKEND must be 'scalar' or 'dp4a', got '",
        value,
        "'."
    );
    return true;
}

bool rope_backend_uses_kvhead_tile(int64_t rope_score_backend) {
    return rope_score_backend == static_cast<int64_t>(kRopeScoreBackendKvHeadTile);
}

bool rope_backend_uses_coeff_head_tile(int64_t rope_score_backend) {
    return rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopeCoeffHeadTile);
}

bool rope_backend_uses_packed_coeff_head_tile_v2(int64_t rope_score_backend) {
    return rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2);
}

bool rope_backend_uses_packed_coeff_head_tile_v2b(int64_t rope_score_backend) {
    return rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2B);
}

bool rope_backend_uses_packed_coeff_head_tile(int64_t rope_score_backend) {
    return rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
        || rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)
        || rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend);
}

bool rope_backend_uses_tiled_backend(int64_t rope_score_backend) {
    return rope_backend_uses_kvhead_tile(rope_score_backend)
        || rope_backend_uses_coeff_head_tile(rope_score_backend)
        || rope_backend_uses_packed_coeff_head_tile(rope_score_backend);
}

bool rope_backend_uses_reference_path(int64_t rope_score_backend) {
    return !rope_backend_uses_tiled_backend(rope_score_backend);
}

const char* rope_backend_name(int64_t rope_score_backend) {
    switch (rope_score_backend) {
        case static_cast<int64_t>(kRopeScoreBackendReferenceQHead):
            return "reference-qhead";
        case static_cast<int64_t>(kRopeScoreBackendKvHeadTile):
            return "kvhead-tile";
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffReference):
            return "rope-coeff-reference";
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffHeadTile):
            return "rope-coeff-head-tile";
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile):
            return "rope-packed-coeff-head-tile";
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2):
            return "rope-packed-coeff-head-tile-v2";
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2B):
            return "rope-packed-coeff-head-tile-v2b";
        default:
            return "unknown";
    }
}

bool rope_supported_head_group(int64_t head_group) {
    return head_group == 1 || head_group == 2 || head_group == 4 || head_group == 8;
}

int64_t rope_offset_item_to_int64(const torch::Tensor& offsets, int64_t idx) {
    TORCH_CHECK(offsets.dim() == 1, "[BlockW4A2RoPE] expected a 1D rescue offset tensor.");
    TORCH_CHECK(idx >= 0 && idx < offsets.size(0), "[BlockW4A2RoPE] rescue offset index out of range.");
    if (offsets.scalar_type() == at::kInt) {
        return static_cast<int64_t>(offsets[idx].item<int32_t>());
    }
    if (offsets.scalar_type() == at::kLong) {
        return offsets[idx].item<int64_t>();
    }
    TORCH_CHECK(
        false,
        "[BlockW4A2RoPE] expected rescue offset tensor dtype int32 or int64, got scalar_type=",
        static_cast<int>(offsets.scalar_type())
    );
}

int64_t infer_rope_score_rescue_k(
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    int64_t chunk_tokens
) {
    TORCH_CHECK(chunk_tokens > 0, "[BlockW4A2RoPE] chunk_tokens must be positive.");
    TORCH_CHECK(
        rescue_indices_offsets.numel() > 0 && rescue_values_offsets.numel() > 0,
        "[BlockW4A2RoPE] rescue offset tensors must be non-empty when encoded_len > 0."
    );
    const int64_t rescue_indices_offset0 = rope_offset_item_to_int64(rescue_indices_offsets, 0);
    const int64_t rescue_values_offset0 = rope_offset_item_to_int64(rescue_values_offsets, 0);
    const int64_t rescue_span_bytes = rescue_values_offset0 - rescue_indices_offset0;
    TORCH_CHECK(
        rescue_span_bytes >= 0,
        "[BlockW4A2RoPE] invalid rescue payload span: rescue_values_offsets[0]=",
        rescue_values_offset0,
        ", rescue_indices_offsets[0]=",
        rescue_indices_offset0,
        "."
    );
    const int64_t rescue_bytes_per_token = chunk_tokens * 2;
    TORCH_CHECK(
        rescue_span_bytes % rescue_bytes_per_token == 0,
        "[BlockW4A2RoPE] invalid rescue payload span: rescue_span_bytes=",
        rescue_span_bytes,
        ", chunk_tokens=",
        chunk_tokens,
        ", expected a multiple of ",
        rescue_bytes_per_token,
        "."
    );
    return rescue_span_bytes / rescue_bytes_per_token;
}

template <typename ScalarT>
__device__ __forceinline__ float rope_load_scalar(const ScalarT* ptr, int64_t idx);

template <>
__device__ __forceinline__ float rope_load_scalar<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float rope_load_scalar<__half>(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

template <typename PosT>
__device__ __forceinline__ int64_t rope_load_position(const PosT* ptr, int idx) {
    return static_cast<int64_t>(ptr[idx]);
}

template <typename ScalarT>
const ScalarT* rope_tensor_data_ptr(const torch::Tensor& tensor);

template <>
const float* rope_tensor_data_ptr<float>(const torch::Tensor& tensor) {
    return tensor.data_ptr<float>();
}

template <>
const __half* rope_tensor_data_ptr<__half>(const torch::Tensor& tensor) {
    return reinterpret_cast<const __half*>(tensor.data_ptr<at::Half>());
}

template <typename QScalarT, typename RopeScalarT>
__device__ __forceinline__ float rope_relative_query_value(
    const QScalarT* __restrict__ q_raw,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    int head_idx,
    int head_dim,
    int out_dim,
    int64_t current_pos,
    int64_t token_pos
) {
    const int64_t q_base = static_cast<int64_t>(head_idx) * head_dim;
    const int half_dim = head_dim >> 1;
    const int rotate_offset = out_dim < half_dim ? out_dim + half_dim : out_dim - half_dim;
    const float q_val = rope_load_scalar(q_raw, q_base + out_dim);
    const float q_rot_src = rope_load_scalar(q_raw, q_base + rotate_offset);
    const float q_rot = out_dim < half_dim ? -q_rot_src : q_rot_src;
    const int64_t rope_current_idx = current_pos * head_dim + out_dim;
    const int64_t rope_token_idx = token_pos * head_dim + out_dim;
    const float cos_q = rope_load_scalar(cos, rope_current_idx);
    const float sin_q = rope_load_scalar(sin, rope_current_idx);
    const float cos_t = rope_load_scalar(cos, rope_token_idx);
    const float sin_t = rope_load_scalar(sin, rope_token_idx);
    const float cos_delta = cos_q * cos_t + sin_q * sin_t;
    const float sin_delta = sin_q * cos_t - cos_q * sin_t;
    return q_val * cos_delta + q_rot * sin_delta;
}

__device__ __forceinline__ int rope_sum_q2_byte(uint8_t qbyte) {
    return static_cast<int>(qbyte & 0x03)
        + static_cast<int>((qbyte >> 2) & 0x03)
        + static_cast<int>((qbyte >> 4) & 0x03)
        + static_cast<int>((qbyte >> 6) & 0x03);
}

__device__ __forceinline__ uint32_t rope_pack_hot_hidden_u8x4(uint8_t hbyte0, uint8_t hbyte1) {
    const uint32_t h0 = static_cast<uint32_t>(hbyte0 & 0x0f);
    const uint32_t h1 = static_cast<uint32_t>((hbyte0 >> 4) & 0x0f);
    const uint32_t h2 = static_cast<uint32_t>(hbyte1 & 0x0f);
    const uint32_t h3 = static_cast<uint32_t>((hbyte1 >> 4) & 0x0f);
    return h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
}

__device__ __forceinline__ uint32_t rope_pack_cold_hidden_u8x4(uint8_t qbyte) {
    const uint32_t h0 = static_cast<uint32_t>(qbyte & 0x03);
    const uint32_t h1 = static_cast<uint32_t>((qbyte >> 2) & 0x03);
    const uint32_t h2 = static_cast<uint32_t>((qbyte >> 4) & 0x03);
    const uint32_t h3 = static_cast<uint32_t>((qbyte >> 6) & 0x03);
    return h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
}

__device__ __forceinline__ int rope_dp4a_u8x4(int acc, uint32_t lhs_u8x4, uint32_t rhs_u8x4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(static_cast<int>(lhs_u8x4), static_cast<int>(rhs_u8x4), acc);
#else
    acc += static_cast<int>(lhs_u8x4 & 0xffu) * static_cast<int>(rhs_u8x4 & 0xffu);
    acc += static_cast<int>((lhs_u8x4 >> 8) & 0xffu) * static_cast<int>((rhs_u8x4 >> 8) & 0xffu);
    acc += static_cast<int>((lhs_u8x4 >> 16) & 0xffu) * static_cast<int>((rhs_u8x4 >> 16) & 0xffu);
    acc += static_cast<int>((lhs_u8x4 >> 24) & 0xffu) * static_cast<int>((rhs_u8x4 >> 24) & 0xffu);
    return acc;
#endif
}

__device__ __forceinline__ int rope_hot_packed_dot_from_shared(
    const uint8_t* __restrict__ hidden_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int pair_idx = 0; pair_idx < kBlockSize / 2; ++pair_idx) {
        const uint8_t hbyte = hidden_row[pair_idx];
        const int h0 = static_cast<int>(hbyte & 0x0f);
        const int h1 = static_cast<int>((hbyte >> 4) & 0x0f);
        const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
        const int w0 = static_cast<int>((wbyte >> 4) & 0x0f);
        const int w1 = static_cast<int>(wbyte & 0x0f);
        dot_hq_wq += h0 * w0 + h1 * w1;
    }
    return dot_hq_wq;
}

__device__ __forceinline__ int rope_hot_packed_dot_from_shared_dp4a(
    const uint8_t* __restrict__ hidden_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int pair_idx = 0; pair_idx < kBlockSize / 2; pair_idx += 2) {
        const uint8_t hbyte0 = hidden_row[pair_idx];
        const uint8_t hbyte1 = hidden_row[pair_idx + 1];
        const uint8_t wbyte0 = wk_group_base[pair_idx * head_dim + out_dim];
        const uint8_t wbyte1 = wk_group_base[(pair_idx + 1) * head_dim + out_dim];
        dot_hq_wq = rope_dp4a_u8x4(
            dot_hq_wq,
            rope_pack_hot_hidden_u8x4(hbyte0, hbyte1),
            brw4a2_pack_w4_u8x4(wbyte0, wbyte1)
        );
    }
    return dot_hq_wq;
}

__device__ __forceinline__ int rope_cold_packed_dot_from_shared(
    const uint8_t* __restrict__ hidden_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int pair_idx = 0; pair_idx < kBlockSize / 2; ++pair_idx) {
        const uint8_t qbyte = hidden_row[pair_idx >> 1];
        const int q_shift = (pair_idx & 0x01) * 4;
        const int h0 = static_cast<int>((qbyte >> q_shift) & 0x03);
        const int h1 = static_cast<int>((qbyte >> (q_shift + 2)) & 0x03);
        const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
        const int w0 = static_cast<int>((wbyte >> 4) & 0x0f);
        const int w1 = static_cast<int>(wbyte & 0x0f);
        dot_hq_wq += h0 * w0 + h1 * w1;
    }
    return dot_hq_wq;
}

__device__ __forceinline__ int rope_cold_packed_dot_from_shared_dp4a(
    const uint8_t* __restrict__ hidden_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int qbyte_idx = 0; qbyte_idx < kBlockSize / 4; ++qbyte_idx) {
        const int pair_idx = qbyte_idx * 2;
        const uint8_t qbyte = hidden_row[qbyte_idx];
        const uint8_t wbyte0 = wk_group_base[pair_idx * head_dim + out_dim];
        const uint8_t wbyte1 = wk_group_base[(pair_idx + 1) * head_dim + out_dim];
        dot_hq_wq = rope_dp4a_u8x4(
            dot_hq_wq,
            rope_pack_cold_hidden_u8x4(qbyte),
            brw4a2_pack_w4_u8x4(wbyte0, wbyte1)
        );
    }
    return dot_hq_wq;
}

template <bool UseDP4A>
__device__ __forceinline__ int rope_hot_packed_dot_from_shared_t(
    const uint8_t* __restrict__ hidden_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    if constexpr (UseDP4A) {
        return rope_hot_packed_dot_from_shared_dp4a(hidden_row, wk_group_base, head_dim, out_dim);
    } else {
        return rope_hot_packed_dot_from_shared(hidden_row, wk_group_base, head_dim, out_dim);
    }
}

template <bool UseDP4A>
__device__ __forceinline__ int rope_cold_packed_dot_from_shared_t(
    const uint8_t* __restrict__ hidden_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    if constexpr (UseDP4A) {
        return rope_cold_packed_dot_from_shared_dp4a(hidden_row, wk_group_base, head_dim, out_dim);
    } else {
        return rope_cold_packed_dot_from_shared(hidden_row, wk_group_base, head_dim, out_dim);
    }
}

__device__ __forceinline__ int rope_hot_packed_sum_from_payload_row(
    const uint8_t* __restrict__ token_row
) {
    int sum_hq = 0;
    for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
        const uint8_t qbyte = rope_swap_q4_nibbles(token_row[byte_idx]);
        sum_hq += static_cast<int>(qbyte & 0x0f) + static_cast<int>((qbyte >> 4) & 0x0f);
    }
    return sum_hq;
}

__device__ __forceinline__ int rope_cold_packed_sum_from_payload_row(
    const uint8_t* __restrict__ token_row
) {
    int sum_hq = 0;
    for (int byte_idx = 0; byte_idx < kRopePackedColdRowBytes; ++byte_idx) {
        const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(token_row[byte_idx]);
        sum_hq += rope_sum_q2_byte(qbyte);
    }
    return sum_hq;
}

__device__ __forceinline__ int rope_hot_packed_dot_from_payload_row(
    const uint8_t* __restrict__ token_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int pair_idx = 0; pair_idx < kBlockSize / 2; ++pair_idx) {
        const uint8_t hbyte = rope_swap_q4_nibbles(token_row[pair_idx]);
        const int h0 = static_cast<int>(hbyte & 0x0f);
        const int h1 = static_cast<int>((hbyte >> 4) & 0x0f);
        const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
        const int w0 = static_cast<int>((wbyte >> 4) & 0x0f);
        const int w1 = static_cast<int>(wbyte & 0x0f);
        dot_hq_wq += h0 * w0 + h1 * w1;
    }
    return dot_hq_wq;
}

__device__ __forceinline__ int rope_hot_packed_dot_from_payload_row_dp4a(
    const uint8_t* __restrict__ token_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int pair_idx = 0; pair_idx < kBlockSize / 2; pair_idx += 2) {
        const uint8_t hbyte0 = rope_swap_q4_nibbles(token_row[pair_idx]);
        const uint8_t hbyte1 = rope_swap_q4_nibbles(token_row[pair_idx + 1]);
        const uint8_t wbyte0 = wk_group_base[pair_idx * head_dim + out_dim];
        const uint8_t wbyte1 = wk_group_base[(pair_idx + 1) * head_dim + out_dim];
        dot_hq_wq = rope_dp4a_u8x4(
            dot_hq_wq,
            rope_pack_hot_hidden_u8x4(hbyte0, hbyte1),
            brw4a2_pack_w4_u8x4(wbyte0, wbyte1)
        );
    }
    return dot_hq_wq;
}

__device__ __forceinline__ int rope_cold_packed_dot_from_payload_row(
    const uint8_t* __restrict__ token_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int pair_idx = 0; pair_idx < kBlockSize / 2; ++pair_idx) {
        const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(token_row[pair_idx >> 1]);
        const int q_shift = (pair_idx & 0x01) * 4;
        const int h0 = static_cast<int>((qbyte >> q_shift) & 0x03);
        const int h1 = static_cast<int>((qbyte >> (q_shift + 2)) & 0x03);
        const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
        const int w0 = static_cast<int>((wbyte >> 4) & 0x0f);
        const int w1 = static_cast<int>(wbyte & 0x0f);
        dot_hq_wq += h0 * w0 + h1 * w1;
    }
    return dot_hq_wq;
}

__device__ __forceinline__ int rope_cold_packed_dot_from_payload_row_dp4a(
    const uint8_t* __restrict__ token_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    int dot_hq_wq = 0;
    for (int qbyte_idx = 0; qbyte_idx < kBlockSize / 4; ++qbyte_idx) {
        const int pair_idx = qbyte_idx * 2;
        const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(token_row[qbyte_idx]);
        const uint8_t wbyte0 = wk_group_base[pair_idx * head_dim + out_dim];
        const uint8_t wbyte1 = wk_group_base[(pair_idx + 1) * head_dim + out_dim];
        dot_hq_wq = rope_dp4a_u8x4(
            dot_hq_wq,
            rope_pack_cold_hidden_u8x4(qbyte),
            brw4a2_pack_w4_u8x4(wbyte0, wbyte1)
        );
    }
    return dot_hq_wq;
}

template <bool UseDP4A>
__device__ __forceinline__ int rope_hot_packed_dot_from_payload_row_t(
    const uint8_t* __restrict__ token_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    if constexpr (UseDP4A) {
        return rope_hot_packed_dot_from_payload_row_dp4a(token_row, wk_group_base, head_dim, out_dim);
    } else {
        return rope_hot_packed_dot_from_payload_row(token_row, wk_group_base, head_dim, out_dim);
    }
}

template <bool UseDP4A>
__device__ __forceinline__ int rope_cold_packed_dot_from_payload_row_t(
    const uint8_t* __restrict__ token_row,
    const uint8_t* __restrict__ wk_group_base,
    int head_dim,
    int out_dim
) {
    if constexpr (UseDP4A) {
        return rope_cold_packed_dot_from_payload_row_dp4a(token_row, wk_group_base, head_dim, out_dim);
    } else {
        return rope_cold_packed_dot_from_payload_row(token_row, wk_group_base, head_dim, out_dim);
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_reference_kernel(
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
    const QScalarT* __restrict__ q_raw,
    const uint8_t* __restrict__ wk_q_packed,
    const __half* __restrict__ wk_scale,
    const __half* __restrict__ wk_min,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int wk_group_size,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k
) {
    const int token_idx = static_cast<int>(blockIdx.x);
    const int head_idx = static_cast<int>(blockIdx.y);
    if (token_idx >= encoded_len || head_idx >= num_heads) {
        return;
    }

    const int num_key_value_groups = num_heads / num_key_value_heads;
    const int kv_head_idx = head_idx / num_key_value_groups;
    const int row_base = kv_head_idx * head_dim;
    const int64_t current_pos = rope_load_position(current_position_ids, 0);
    const int64_t token_pos = rope_load_position(token_positions, token_idx);

    float acc = 0.0f;
    const int64_t total = static_cast<int64_t>(head_dim) * hidden_dim;
    for (int64_t linear = threadIdx.x; linear < total; linear += blockDim.x) {
        const int out_dim = static_cast<int>(linear / hidden_dim);
        const int hidden_idx = static_cast<int>(linear - static_cast<int64_t>(out_dim) * hidden_dim);
        const float q_rel = rope_relative_query_value(
            q_raw,
            cos,
            sin,
            head_idx,
            head_dim,
            out_dim,
            current_pos,
            token_pos
        );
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
            hidden_idx,
            num_token_blocks,
            num_dim_blocks,
            rescue_k
        );
        const float weight_val = dequant_ds_int4_weight(
            wk_q_packed,
            wk_scale,
            wk_min,
            row_base + out_dim,
            hidden_idx,
            hidden_dim,
            wk_group_size,
            num_groups
        );
        acc += q_rel * hidden_val * weight_val;
    }

    __shared__ float shared[kRopeScoreThreads];
    shared[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = shared[0];
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
// GQA-aware kvhead-tile body kernel: each block owns one kv head and reuses the transient K tile across the query-head group that shares it.
__global__ void score_wk_int4_rope_kvhead_tile_base_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const QScalarT* __restrict__ q_raw,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group
) {
    const int seq_block_idx = static_cast<int>(blockIdx.x);
    const int kv_head_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int token_idx_base = seq_block_idx * kRopeScoreTokenTile;
    if (token_idx_base >= encoded_len || kv_head_idx >= num_key_value_heads) {
        return;
    }

    const int valid_tokens = min(kRopeScoreTokenTile, encoded_len - token_idx_base);
    const int chunk_idx = token_chunk_indices[token_idx_base];
    if (chunk_idx < 0) {
        return;
    }
    const int local_block_idx = token_local_indices[token_idx_base] / kBlockSize;
    const int ordinal_base = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks;
    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
    const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
    const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
    const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
    const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
    const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
    const int64_t current_pos = rope_load_position(current_position_ids, 0);

    __shared__ float shared_hidden_tile[kRopeScoreTokenTile * kBlockSize];
    __shared__ float shared_hidden_sum[kRopeScoreTokenTile];
    __shared__ float shared_k_tile[kRopeScoreTokenTile * kRopeScoreHeadTile];

    float score_acc0 = 0.0f;
    float score_acc1 = 0.0f;
    const int token0 = lane;
    const int token1 = lane + 32;
    const int64_t token_pos0 = token0 < valid_tokens ? rope_load_position(token_positions, token_idx_base + token0) : 0;
    const int64_t token_pos1 = token1 < valid_tokens ? rope_load_position(token_positions, token_idx_base + token1) : 0;

    for (int head_tile_start = 0; head_tile_start < head_dim; head_tile_start += kRopeScoreHeadTile) {
        for (int linear = tid; linear < valid_tokens * kRopeScoreHeadTile; linear += blockDim.x) {
            shared_k_tile[linear] = 0.0f;
        }
        __syncthreads();

        for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
            const int hot_ordinal = int4_block_ordinals[ordinal_base + dim_block];
            const int cold_ordinal = hot_ordinal < 0 ? int2_block_ordinals[ordinal_base + dim_block] : -1;
            for (int linear = tid; linear < valid_tokens * kBlockSize; linear += blockDim.x) {
                const int token_in_block = linear / kBlockSize;
                const int dim_in_block = linear % kBlockSize;
                float hidden_val = 0.0f;
                if (hot_ordinal >= 0) {
                    const int dim_byte = dim_in_block >> 1;
                    const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                    const uint8_t qbyte = rope_swap_q4_nibbles(block_payload[token_in_block * (kBlockSize / 2) + dim_byte]);
                    const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_in_block);
                    const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_in_block);
                    const float q = static_cast<float>((dim_in_block & 1) == 0 ? (qbyte & 0x0f) : ((qbyte >> 4) & 0x0f));
                    hidden_val = q / scale + min_val;
                } else if (cold_ordinal >= 0) {
                    const int dim_byte = dim_in_block >> 2;
                    const int q_shift = (dim_in_block & 0x03) * 2;
                    const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                    const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(block_payload[token_in_block * (kBlockSize / 4) + dim_byte]);
                    const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_in_block);
                    const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_in_block);
                    const float q = static_cast<float>((qbyte >> q_shift) & 0x03);
                    hidden_val = scale * q + min_val;
                }
                shared_hidden_tile[linear] = hidden_val;
            }
            __syncthreads();

            for (int token_in_block = tid; token_in_block < valid_tokens; token_in_block += blockDim.x) {
                float hidden_sum = 0.0f;
                const int hidden_base = token_in_block * kBlockSize;
                for (int dim_in_block = 0; dim_in_block < kBlockSize; ++dim_in_block) {
                    hidden_sum += shared_hidden_tile[hidden_base + dim_in_block];
                }
                shared_hidden_sum[token_in_block] = hidden_sum;
            }
            __syncthreads();

            const int64_t wk_group_index = (static_cast<int64_t>(kv_head_idx) * num_groups + dim_block);
            const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * (kBlockSize / 2) * head_dim;
            const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
            const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;
            for (int linear = tid; linear < valid_tokens * kRopeScoreHeadTile; linear += blockDim.x) {
                const int token_in_block = linear / kRopeScoreHeadTile;
                const int out_local = linear % kRopeScoreHeadTile;
                const int out_dim = head_tile_start + out_local;
                if (out_dim >= head_dim) {
                    continue;
                }
                float dot_q = 0.0f;
                const int hidden_base = token_in_block * kBlockSize;
                for (int pair_idx = 0; pair_idx < kBlockSize / 2; ++pair_idx) {
                    const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
                    const float h0 = shared_hidden_tile[hidden_base + pair_idx * 2 + 0];
                    const float h1 = shared_hidden_tile[hidden_base + pair_idx * 2 + 1];
                    dot_q += h0 * static_cast<float>((wbyte >> 4) & 0x0f);
                    dot_q += h1 * static_cast<float>(wbyte & 0x0f);
                }
                const float scale = __half2float(wk_scale_group[out_dim]);
                const float min_val = __half2float(wk_min_group[out_dim]);
                shared_k_tile[linear] += dot_q / scale + min_val * shared_hidden_sum[token_in_block];
            }
            __syncthreads();
        }

        if (warp < head_group) {
            const int query_head_idx = kv_head_idx * head_group + warp;
            if (query_head_idx < num_heads) {
                for (int out_local = 0; out_local < kRopeScoreHeadTile; ++out_local) {
                    const int out_dim = head_tile_start + out_local;
                    if (out_dim >= head_dim) {
                        break;
                    }
                    if (token0 < valid_tokens) {
                        score_acc0 += rope_relative_query_value(
                            q_raw,
                            cos,
                            sin,
                            query_head_idx,
                            head_dim,
                            out_dim,
                            current_pos,
                            token_pos0
                        ) * shared_k_tile[token0 * kRopeScoreHeadTile + out_local];
                    }
                    if (token1 < valid_tokens) {
                        score_acc1 += rope_relative_query_value(
                            q_raw,
                            cos,
                            sin,
                            query_head_idx,
                            head_dim,
                            out_dim,
                            current_pos,
                            token_pos1
                        ) * shared_k_tile[token1 * kRopeScoreHeadTile + out_local];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp < head_group) {
        const int query_head_idx = kv_head_idx * head_group + warp;
        if (query_head_idx < num_heads) {
            if (token0 < valid_tokens) {
                scores[static_cast<int64_t>(query_head_idx) * encoded_len + token_idx_base + token0] = score_acc0;
            }
            if (token1 < valid_tokens) {
                scores[static_cast<int64_t>(query_head_idx) * encoded_len + token_idx_base + token1] = score_acc1;
            }
        }
    }
}


template <int HeadsPerCTA, int TokenTile, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_coeff_head_tile_base_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const QScalarT* __restrict__ q_raw,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks
) {
    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int token_tile_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int head_base = head_group_idx * HeadsPerCTA;
    const int token_idx_base = token_tile_idx * TokenTile;
    if (head_base >= num_heads || token_idx_base >= encoded_len) {
        return;
    }

    const int valid_heads = min(HeadsPerCTA, num_heads - head_base);
    const int valid_tokens = min(TokenTile, encoded_len - token_idx_base);
    const int chunk_idx = token_chunk_indices[token_idx_base];
    if (chunk_idx < 0) {
        return;
    }
    const int local_token_base = token_local_indices[token_idx_base];
    const int local_block_idx = local_token_base / kBlockSize;
    const int token_block_row_base = local_token_base % kBlockSize;
    const int ordinal_base = (chunk_idx * num_token_blocks + local_block_idx) * num_dim_blocks;
    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
    const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
    const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
    const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
    const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
    const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
    const int64_t current_pos = rope_load_position(current_position_ids, 0);

    __shared__ float shared_hidden_tile[TokenTile * kBlockSize];
    __shared__ float shared_hidden_sum[TokenTile];
    __shared__ float shared_k_tile[HeadsPerCTA * TokenTile * kRopeCoeffHeadTileOutTile];
    __shared__ int64_t shared_token_pos[TokenTile];

    for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
        shared_token_pos[token_local] = rope_load_position(token_positions, token_idx_base + token_local);
    }
    __syncthreads();

    const int score_pair_count = valid_heads * valid_tokens;
    const bool is_score_thread = tid < score_pair_count;
    const int score_head_local = is_score_thread ? (tid / valid_tokens) : 0;
    const int score_token_local = is_score_thread ? (tid % valid_tokens) : 0;
    const int score_head_idx = head_base + score_head_local;
    const int score_token_idx = token_idx_base + score_token_local;
    const int64_t score_token_pos = is_score_thread ? shared_token_pos[score_token_local] : 0;
    float score_acc = 0.0f;

    for (int head_tile_start = 0; head_tile_start < head_dim; head_tile_start += kRopeCoeffHeadTileOutTile) {
        for (int linear = tid; linear < valid_heads * valid_tokens * kRopeCoeffHeadTileOutTile; linear += blockDim.x) {
            shared_k_tile[linear] = 0.0f;
        }
        __syncthreads();

        for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
            const int hot_ordinal = int4_block_ordinals[ordinal_base + dim_block];
            const int cold_ordinal = hot_ordinal < 0 ? int2_block_ordinals[ordinal_base + dim_block] : -1;
            for (int linear = tid; linear < valid_tokens * kBlockSize; linear += blockDim.x) {
                const int token_in_tile = linear / kBlockSize;
                const int dim_in_block = linear % kBlockSize;
                const int token_block_row = token_block_row_base + token_in_tile;
                float hidden_val = 0.0f;
                if (hot_ordinal >= 0) {
                    const int dim_byte = dim_in_block >> 1;
                    const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                    const uint8_t qbyte = rope_swap_q4_nibbles(
                        block_payload[token_block_row * (kBlockSize / 2) + dim_byte]
                    );
                    const float scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_block_row);
                    const float min_val = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_block_row);
                    const float q = static_cast<float>((dim_in_block & 1) == 0 ? (qbyte & 0x0f) : ((qbyte >> 4) & 0x0f));
                    hidden_val = q / scale + min_val;
                } else if (cold_ordinal >= 0) {
                    const int dim_byte = dim_in_block >> 2;
                    const int q_shift = (dim_in_block & 0x03) * 2;
                    const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                    const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(
                        block_payload[token_block_row * (kBlockSize / 4) + dim_byte]
                    );
                    const float scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_block_row);
                    const float min_val = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_block_row);
                    const float q = static_cast<float>((qbyte >> q_shift) & 0x03);
                    hidden_val = scale * q + min_val;
                }
                shared_hidden_tile[linear] = hidden_val;
            }
            __syncthreads();

            for (int token_in_tile = tid; token_in_tile < valid_tokens; token_in_tile += blockDim.x) {
                float hidden_sum = 0.0f;
                const int hidden_base = token_in_tile * kBlockSize;
                for (int dim_in_block = 0; dim_in_block < kBlockSize; ++dim_in_block) {
                    hidden_sum += shared_hidden_tile[hidden_base + dim_in_block];
                }
                shared_hidden_sum[token_in_tile] = hidden_sum;
            }
            __syncthreads();

            for (int linear = tid; linear < valid_heads * valid_tokens * kRopeCoeffHeadTileOutTile; linear += blockDim.x) {
                int rem = linear;
                const int head_local = rem / (valid_tokens * kRopeCoeffHeadTileOutTile);
                rem -= head_local * valid_tokens * kRopeCoeffHeadTileOutTile;
                const int token_local = rem / kRopeCoeffHeadTileOutTile;
                const int out_local = rem % kRopeCoeffHeadTileOutTile;
                const int out_dim = head_tile_start + out_local;
                if (out_dim >= head_dim) {
                    continue;
                }

                const int head_idx = head_base + head_local;
                const int64_t wk_group_index = static_cast<int64_t>(head_idx) * num_groups + dim_block;
                const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * (kBlockSize / 2) * head_dim;
                const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
                const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;
                float dot_q = 0.0f;
                const int hidden_base = token_local * kBlockSize;
                for (int pair_idx = 0; pair_idx < kBlockSize / 2; ++pair_idx) {
                    const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
                    const float h0 = shared_hidden_tile[hidden_base + pair_idx * 2 + 0];
                    const float h1 = shared_hidden_tile[hidden_base + pair_idx * 2 + 1];
                    dot_q += h0 * static_cast<float>((wbyte >> 4) & 0x0f);
                    dot_q += h1 * static_cast<float>(wbyte & 0x0f);
                }
                const float scale = __half2float(wk_scale_group[out_dim]);
                const float min_val = __half2float(wk_min_group[out_dim]);
                shared_k_tile[linear] += dot_q / scale + min_val * shared_hidden_sum[token_local];
            }
            __syncthreads();
        }

        if (is_score_thread) {
            const int k_base = (score_head_local * TokenTile + score_token_local) * kRopeCoeffHeadTileOutTile;
            for (int out_local = 0; out_local < kRopeCoeffHeadTileOutTile; ++out_local) {
                const int out_dim = head_tile_start + out_local;
                if (out_dim >= head_dim) {
                    break;
                }
                score_acc += rope_relative_query_value(
                    q_raw,
                    cos,
                    sin,
                    score_head_idx,
                    head_dim,
                    out_dim,
                    current_pos,
                    score_token_pos
                ) * shared_k_tile[k_base + out_local];
            }
        }
        __syncthreads();
    }

    if (is_score_thread) {
        scores[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = score_acc;
    }
}

template <int ThreadsPerPair>
__device__ __forceinline__ float rope_pair_shuffle_reduce_sum(float value, int tid) {
    static_assert(
        ThreadsPerPair == 1 || ThreadsPerPair == 2 || ThreadsPerPair == 4 ||
        ThreadsPerPair == 8 || ThreadsPerPair == 16,
        "ThreadsPerPair must be a power-of-two subwarp size"
    );
    if constexpr (ThreadsPerPair == 1) {
        return value;
    }
    const int warp_lane = tid & 31;
    const int group_lane = warp_lane & (ThreadsPerPair - 1);
    const int group_start = warp_lane - group_lane;
    const unsigned int group_mask = ((1u << ThreadsPerPair) - 1u) << group_start;
#pragma unroll
    for (int offset = ThreadsPerPair >> 1; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(group_mask, value, offset, ThreadsPerPair);
    }
    return value;
}

template <int HeadsPerCTA, int TokenTile, bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_packed_coeff_head_tile_base_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_raw,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group,
    bool use_pair_shuffle_reduction
) {
    constexpr int ScorePairsPerCTA = HeadsPerCTA * TokenTile;
    constexpr int ThreadsPerPair = kRopeScoreThreads / ScorePairsPerCTA;
    static_assert(ScorePairsPerCTA > 0, "score pair count must be positive");
    static_assert(kRopeScoreThreads % ScorePairsPerCTA == 0, "kRopeScoreThreads must divide score pairs per CTA");

    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int token_tile_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int head_base = head_group_idx * HeadsPerCTA;
    const int token_idx_base = token_tile_idx * TokenTile;
    if (head_base >= num_heads || token_idx_base >= encoded_len) {
        return;
    }

    const int valid_heads = min(HeadsPerCTA, num_heads - head_base);
    const int valid_tokens = min(TokenTile, encoded_len - token_idx_base);
    const int64_t current_pos = rope_load_position(current_position_ids, 0);

    __shared__ uint8_t shared_hidden_bytes[TokenTile * kRopePackedHiddenRowBytes];
    __shared__ int shared_hidden_mode[TokenTile];
    __shared__ float shared_h_a[TokenTile];
    __shared__ float shared_h_b[TokenTile];
    __shared__ int shared_sum_hq[TokenTile];
    __shared__ float shared_score_partials[kRopeScoreThreads];
    __shared__ int64_t shared_token_pos[TokenTile];
    __shared__ int shared_chunk_idx[TokenTile];
    __shared__ int shared_token_block_row[TokenTile];
    __shared__ int64_t shared_ordinal_base[TokenTile];
    extern __shared__ float shared_q_rel[];

    for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
        const int token_idx = token_idx_base + token_local;
        const int chunk_idx = token_chunk_indices[token_idx];
        shared_chunk_idx[token_local] = chunk_idx;
        shared_token_pos[token_local] = rope_load_position(token_positions, token_idx);
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices[token_idx];
            const int local_block_idx = local_token / kBlockSize;
            shared_token_block_row[token_local] = local_token % kBlockSize;
            shared_ordinal_base[token_local] =
                (static_cast<int64_t>(chunk_idx) * num_token_blocks + local_block_idx) * num_dim_blocks;
        } else {
            shared_token_block_row[token_local] = 0;
            shared_ordinal_base[token_local] = 0;
        }
    }
    __syncthreads();

    const int score_pair_idx = tid / ThreadsPerPair;
    const int pair_lane = tid % ThreadsPerPair;
    const int score_head_local = score_pair_idx / TokenTile;
    const int score_token_local = score_pair_idx % TokenTile;
    const bool is_score_thread = score_head_local < valid_heads && score_token_local < valid_tokens;
    const int score_head_idx = head_base + score_head_local;
    const int score_token_idx = token_idx_base + score_token_local;
    const int score_chunk_idx = is_score_thread ? shared_chunk_idx[score_token_local] : -1;
    const int64_t score_ordinal_base = is_score_thread ? shared_ordinal_base[score_token_local] : 0;
    const int64_t score_token_pos = is_score_thread ? shared_token_pos[score_token_local] : 0;
    const int score_kv_head_idx = is_score_thread ? (score_head_idx / head_group) : 0;

    const int q_rel_count = valid_heads * valid_tokens * head_dim;

    for (int linear = tid; linear < q_rel_count; linear += blockDim.x) {
        const int out_dim = linear % head_dim;
        const int tmp = linear / head_dim;
        const int token_local = tmp % valid_tokens;
        const int head_local = tmp / valid_tokens;

        const int head_idx = head_base + head_local;
        const int64_t token_pos = shared_token_pos[token_local];

        const int cache_idx =
            (head_local * TokenTile + token_local) * head_dim + out_dim;

        shared_q_rel[cache_idx] = rope_relative_query_value(
            q_raw,
            cos,
            sin,
            head_idx,
            head_dim,
            out_dim,
            current_pos,
            token_pos
        );
    }

    __syncthreads();

    float score_acc = 0.0f;
    // Keep packed-hidden traffic dim-block-major: stage each token row once, then let ThreadsPerPair lanes sweep out_dim.
    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
            const int chunk_idx = shared_chunk_idx[token_local];
            const int token_block_row = shared_token_block_row[token_local];
            const int64_t ordinal_base = shared_ordinal_base[token_local];
            uint8_t* shared_row = shared_hidden_bytes + token_local * kRopePackedHiddenRowBytes;
            shared_hidden_mode[token_local] = 0;
            shared_h_a[token_local] = 0.0f;
            shared_h_b[token_local] = 0.0f;
            shared_sum_hq[token_local] = 0;
            for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
                shared_row[byte_idx] = 0;
            }
            if (chunk_idx < 0) {
                continue;
            }

            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const int hot_ordinal = int4_block_ordinals[ordinal_base + dim_block];
            const int cold_ordinal = hot_ordinal < 0 ? int2_block_ordinals[ordinal_base + dim_block] : -1;
            if (hot_ordinal >= 0) {
                const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
                const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
                const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
                const float h_scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedHiddenRowBytes;
                int sum_hq = 0;
                for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
                    const uint8_t qbyte = rope_swap_q4_nibbles(token_row[byte_idx]);
                    shared_row[byte_idx] = qbyte;
                    sum_hq += static_cast<int>(qbyte & 0x0f) + static_cast<int>((qbyte >> 4) & 0x0f);
                }
                shared_hidden_mode[token_local] = 1;
                shared_h_a[token_local] = 1.0f / h_scale;
                shared_h_b[token_local] = h_min;
                shared_sum_hq[token_local] = sum_hq;
            } else if (cold_ordinal >= 0) {
                const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
                const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
                const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
                const float h_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedColdRowBytes;
                int sum_hq = 0;
                for (int byte_idx = 0; byte_idx < kRopePackedColdRowBytes; ++byte_idx) {
                    const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(token_row[byte_idx]);
                    shared_row[byte_idx] = qbyte;
                    sum_hq += rope_sum_q2_byte(qbyte);
                }
                shared_hidden_mode[token_local] = 2;
                shared_h_a[token_local] = h_scale;
                shared_h_b[token_local] = h_min;
                shared_sum_hq[token_local] = sum_hq;
            }
        }
        __syncthreads();

        if (is_score_thread && score_chunk_idx >= 0) {
            const int hidden_mode = shared_hidden_mode[score_token_local];
            if (hidden_mode != 0) {
                const uint8_t* shared_row = shared_hidden_bytes + score_token_local * kRopePackedHiddenRowBytes;
                const float h_a = shared_h_a[score_token_local];
                const float h_b = shared_h_b[score_token_local];
                const int sum_hq = shared_sum_hq[score_token_local];
                const int64_t wk_group_index = static_cast<int64_t>(score_kv_head_idx) * num_groups + dim_block;
                const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * kRopePackedHiddenRowBytes * head_dim;
                const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
                const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;
                const int* wk_qsum_group = wk_qsum_reordered + wk_group_index * head_dim;
                for (int out_dim = pair_lane; out_dim < head_dim; out_dim += ThreadsPerPair) {
                    const int dot_hq_wq = hidden_mode == 1
                        ? rope_hot_packed_dot_from_shared_t<UseDP4A>(shared_row, wk_group_base, head_dim, out_dim)
                        : rope_cold_packed_dot_from_shared_t<UseDP4A>(shared_row, wk_group_base, head_dim, out_dim);
                    const int q_rel_cache_idx = (score_head_local * TokenTile + score_token_local) * head_dim + out_dim;
                    const float q_rel = shared_q_rel[q_rel_cache_idx];
                    const float w_scale = __half2float(wk_scale_group[out_dim]);
                    const float w_min = __half2float(wk_min_group[out_dim]);
                    const float w_a = 1.0f / w_scale;
                    const float block_k_contrib =
                        h_a * w_a * static_cast<float>(dot_hq_wq)
                        + h_a * w_min * static_cast<float>(sum_hq)
                        + h_b * w_a * static_cast<float>(wk_qsum_group[out_dim])
                        + h_b * w_min * static_cast<float>(kBlockSize);
                    score_acc += q_rel * block_k_contrib;
                }
            }
        }
        __syncthreads();
    }

    if (use_pair_shuffle_reduction) {
        float reduced_score = is_score_thread ? score_acc : 0.0f;
        reduced_score = rope_pair_shuffle_reduce_sum<ThreadsPerPair>(reduced_score, tid);
        if (is_score_thread && pair_lane == 0) {
            scores[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = reduced_score;
        }
    } else {
        shared_score_partials[tid] = is_score_thread ? score_acc : 0.0f;
        __syncthreads();
        for (int stride = ThreadsPerPair >> 1; stride > 0; stride >>= 1) {
            if (is_score_thread && pair_lane < stride) {
                shared_score_partials[tid] += shared_score_partials[tid + stride];
            }
            __syncthreads();
        }
        if (is_score_thread && pair_lane == 0) {
            scores[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = shared_score_partials[tid];
        }
    }
}


template <int HeadsPerCTA, int TokenTile, bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_packed_coeff_head_tile_batch_base_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_batch,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int batch_size,
    int num_chunks,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group,
    bool use_pair_shuffle_reduction
) {
    constexpr int ScorePairsPerCTA = HeadsPerCTA * TokenTile;
    constexpr int ThreadsPerPair = kRopeScoreThreads / ScorePairsPerCTA;
    static_assert(ScorePairsPerCTA > 0, "score pair count must be positive");
    static_assert(kRopeScoreThreads % ScorePairsPerCTA == 0, "kRopeScoreThreads must divide score pairs per CTA");

    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int token_tile_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int head_base = head_group_idx * HeadsPerCTA;
    const int token_idx_base = token_tile_idx * TokenTile;
    if (batch_idx >= batch_size || head_base >= num_heads || token_idx_base >= encoded_len) {
        return;
    }

    const int64_t metadata_batch_offset = static_cast<int64_t>(batch_idx) * num_chunks;
    const int64_t token_batch_offset = static_cast<int64_t>(batch_idx) * encoded_len;
    const int64_t ordinal_batch_offset =
        static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const OffsetT* payload_offsets_b = payload_offsets + metadata_batch_offset;
    const int32_t* token_chunk_indices_b = token_chunk_indices + token_batch_offset;
    const int32_t* token_local_indices_b = token_local_indices + token_batch_offset;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + metadata_batch_offset;
    const int32_t* int4_min_offsets_b = int4_min_offsets + metadata_batch_offset;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + metadata_batch_offset;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + metadata_batch_offset;
    const int32_t* int2_min_offsets_b = int2_min_offsets + metadata_batch_offset;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + metadata_batch_offset;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals + ordinal_batch_offset;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals + ordinal_batch_offset;
    const QScalarT* q_raw = q_batch + static_cast<int64_t>(batch_idx) * num_heads * head_dim;
    const PosT* token_positions_b = token_positions + token_batch_offset;
    const PosT* current_position_ids_b = current_position_ids + batch_idx;
    float* scores_b = scores + static_cast<int64_t>(batch_idx) * num_heads * encoded_len;

    const int valid_heads = min(HeadsPerCTA, num_heads - head_base);
    const int valid_tokens = min(TokenTile, encoded_len - token_idx_base);
    const int64_t current_pos = rope_load_position(current_position_ids_b, 0);

    __shared__ uint8_t shared_hidden_bytes[TokenTile * kRopePackedHiddenRowBytes];
    __shared__ int shared_hidden_mode[TokenTile];
    __shared__ float shared_h_a[TokenTile];
    __shared__ float shared_h_b[TokenTile];
    __shared__ int shared_sum_hq[TokenTile];
    __shared__ float shared_score_partials[kRopeScoreThreads];
    __shared__ int64_t shared_token_pos[TokenTile];
    __shared__ int shared_chunk_idx[TokenTile];
    __shared__ int shared_token_block_row[TokenTile];
    __shared__ int64_t shared_ordinal_base[TokenTile];
    extern __shared__ float shared_q_rel[];

    for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
        const int token_idx = token_idx_base + token_local;
        const int chunk_idx = token_chunk_indices_b[token_idx];
        shared_chunk_idx[token_local] = chunk_idx;
        shared_token_pos[token_local] = rope_load_position(token_positions_b, token_idx);
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices_b[token_idx];
            const int local_block_idx = local_token / kBlockSize;
            shared_token_block_row[token_local] = local_token % kBlockSize;
            shared_ordinal_base[token_local] =
                (static_cast<int64_t>(chunk_idx) * num_token_blocks + local_block_idx) * num_dim_blocks;
        } else {
            shared_token_block_row[token_local] = 0;
            shared_ordinal_base[token_local] = 0;
        }
    }
    __syncthreads();

    const int score_pair_idx = tid / ThreadsPerPair;
    const int pair_lane = tid % ThreadsPerPair;
    const int score_head_local = score_pair_idx / TokenTile;
    const int score_token_local = score_pair_idx % TokenTile;
    const bool is_score_thread = score_head_local < valid_heads && score_token_local < valid_tokens;
    const int score_head_idx = head_base + score_head_local;
    const int score_token_idx = token_idx_base + score_token_local;
    const int score_chunk_idx = is_score_thread ? shared_chunk_idx[score_token_local] : -1;
    const int64_t score_ordinal_base = is_score_thread ? shared_ordinal_base[score_token_local] : 0;
    const int score_kv_head_idx = is_score_thread ? (score_head_idx / head_group) : 0;

    const int q_rel_count = valid_heads * valid_tokens * head_dim;

    for (int linear = tid; linear < q_rel_count; linear += blockDim.x) {
        const int out_dim = linear % head_dim;
        const int tmp = linear / head_dim;
        const int token_local = tmp % valid_tokens;
        const int head_local = tmp / valid_tokens;

        const int head_idx = head_base + head_local;
        const int64_t token_pos = shared_token_pos[token_local];

        const int cache_idx =
            (head_local * TokenTile + token_local) * head_dim + out_dim;

        shared_q_rel[cache_idx] = rope_relative_query_value(
            q_raw,
            cos,
            sin,
            head_idx,
            head_dim,
            out_dim,
            current_pos,
            token_pos
        );
    }

    __syncthreads();

    float score_acc = 0.0f;
    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
            const int chunk_idx = shared_chunk_idx[token_local];
            const int token_block_row = shared_token_block_row[token_local];
            const int64_t ordinal_base = shared_ordinal_base[token_local];
            uint8_t* shared_row = shared_hidden_bytes + token_local * kRopePackedHiddenRowBytes;
            shared_hidden_mode[token_local] = 0;
            shared_h_a[token_local] = 0.0f;
            shared_h_b[token_local] = 0.0f;
            shared_sum_hq[token_local] = 0;
            for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
                shared_row[byte_idx] = 0;
            }
            if (chunk_idx < 0) {
                continue;
            }

            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
            const int hot_ordinal = int4_block_ordinals_b[ordinal_base + dim_block];
            const int cold_ordinal = hot_ordinal < 0 ? int2_block_ordinals_b[ordinal_base + dim_block] : -1;
            if (hot_ordinal >= 0) {
                const uint8_t* hot_scale = payload + int4_scale_offsets_b[chunk_idx];
                const uint8_t* hot_min = payload + int4_min_offsets_b[chunk_idx];
                const uint8_t* hot_payload = payload + int4_payload_offsets_b[chunk_idx];
                const float h_scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedHiddenRowBytes;
                int sum_hq = 0;
                for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
                    const uint8_t qbyte = rope_swap_q4_nibbles(token_row[byte_idx]);
                    shared_row[byte_idx] = qbyte;
                    sum_hq += static_cast<int>(qbyte & 0x0f) + static_cast<int>((qbyte >> 4) & 0x0f);
                }
                shared_hidden_mode[token_local] = 1;
                shared_h_a[token_local] = 1.0f / h_scale;
                shared_h_b[token_local] = h_min;
                shared_sum_hq[token_local] = sum_hq;
            } else if (cold_ordinal >= 0) {
                const uint8_t* cold_scale = payload + int2_scale_offsets_b[chunk_idx];
                const uint8_t* cold_min = payload + int2_min_offsets_b[chunk_idx];
                const uint8_t* cold_payload = payload + int2_payload_offsets_b[chunk_idx];
                const float h_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedColdRowBytes;
                int sum_hq = 0;
                for (int byte_idx = 0; byte_idx < kRopePackedColdRowBytes; ++byte_idx) {
                    const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(token_row[byte_idx]);
                    shared_row[byte_idx] = qbyte;
                    sum_hq += rope_sum_q2_byte(qbyte);
                }
                shared_hidden_mode[token_local] = 2;
                shared_h_a[token_local] = h_scale;
                shared_h_b[token_local] = h_min;
                shared_sum_hq[token_local] = sum_hq;
            }
        }
        __syncthreads();

        if (is_score_thread && score_chunk_idx >= 0) {
            const int hidden_mode = shared_hidden_mode[score_token_local];
            if (hidden_mode != 0) {
                const uint8_t* shared_row = shared_hidden_bytes + score_token_local * kRopePackedHiddenRowBytes;
                const float h_a = shared_h_a[score_token_local];
                const float h_b = shared_h_b[score_token_local];
                const int sum_hq = shared_sum_hq[score_token_local];
                const int64_t wk_group_index = static_cast<int64_t>(score_kv_head_idx) * num_groups + dim_block;
                const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * kRopePackedHiddenRowBytes * head_dim;
                const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
                const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;
                const int* wk_qsum_group = wk_qsum_reordered + wk_group_index * head_dim;
                for (int out_dim = pair_lane; out_dim < head_dim; out_dim += ThreadsPerPair) {
                    const int dot_hq_wq = hidden_mode == 1
                        ? rope_hot_packed_dot_from_shared_t<UseDP4A>(shared_row, wk_group_base, head_dim, out_dim)
                        : rope_cold_packed_dot_from_shared_t<UseDP4A>(shared_row, wk_group_base, head_dim, out_dim);
                    const int q_rel_cache_idx = (score_head_local * TokenTile + score_token_local) * head_dim + out_dim;
                    const float q_rel = shared_q_rel[q_rel_cache_idx];
                    const float w_scale = __half2float(wk_scale_group[out_dim]);
                    const float w_min = __half2float(wk_min_group[out_dim]);
                    const float w_a = 1.0f / w_scale;
                    const float block_k_contrib =
                        h_a * w_a * static_cast<float>(dot_hq_wq)
                        + h_a * w_min * static_cast<float>(sum_hq)
                        + h_b * w_a * static_cast<float>(wk_qsum_group[out_dim])
                        + h_b * w_min * static_cast<float>(kBlockSize);
                    score_acc += q_rel * block_k_contrib;
                }
            }
        }
        __syncthreads();
    }

    if (use_pair_shuffle_reduction) {
        float reduced_score = is_score_thread ? score_acc : 0.0f;
        reduced_score = rope_pair_shuffle_reduce_sum<ThreadsPerPair>(reduced_score, tid);
        if (is_score_thread && pair_lane == 0) {
            scores_b[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = reduced_score;
        }
    } else {
        shared_score_partials[tid] = is_score_thread ? score_acc : 0.0f;
        __syncthreads();
        for (int stride = ThreadsPerPair >> 1; stride > 0; stride >>= 1) {
            if (is_score_thread && pair_lane < stride) {
                shared_score_partials[tid] += shared_score_partials[tid + stride];
            }
            __syncthreads();
        }
        if (is_score_thread && pair_lane == 0) {
            scores_b[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = shared_score_partials[tid];
        }
    }
}

template <int HeadsPerCTA, int TokenTile, bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_packed_coeff_head_tile_batch_multi_arena_base_kernel(
    const int64_t* __restrict__ payload_arena_ptrs,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_batch,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int batch_size,
    int num_chunks,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group,
    bool use_pair_shuffle_reduction
) {
    constexpr int ScorePairsPerCTA = HeadsPerCTA * TokenTile;
    constexpr int ThreadsPerPair = kRopeScoreThreads / ScorePairsPerCTA;
    static_assert(ScorePairsPerCTA > 0, "score pair count must be positive");
    static_assert(kRopeScoreThreads % ScorePairsPerCTA == 0, "kRopeScoreThreads must divide score pairs per CTA");

    const int head_group_idx = static_cast<int>(blockIdx.x);
    const int token_tile_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int head_base = head_group_idx * HeadsPerCTA;
    const int token_idx_base = token_tile_idx * TokenTile;
    if (batch_idx >= batch_size || head_base >= num_heads || token_idx_base >= encoded_len) {
        return;
    }

    const int64_t metadata_batch_offset = static_cast<int64_t>(batch_idx) * num_chunks;
    const int64_t token_batch_offset = static_cast<int64_t>(batch_idx) * encoded_len;
    const int64_t ordinal_batch_offset =
        static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const OffsetT* payload_offsets_b = payload_offsets + metadata_batch_offset;
    const int32_t* token_chunk_indices_b = token_chunk_indices + token_batch_offset;
    const int32_t* token_local_indices_b = token_local_indices + token_batch_offset;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + metadata_batch_offset;
    const int32_t* int4_min_offsets_b = int4_min_offsets + metadata_batch_offset;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + metadata_batch_offset;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + metadata_batch_offset;
    const int32_t* int2_min_offsets_b = int2_min_offsets + metadata_batch_offset;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + metadata_batch_offset;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals + ordinal_batch_offset;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals + ordinal_batch_offset;
    const QScalarT* q_raw = q_batch + static_cast<int64_t>(batch_idx) * num_heads * head_dim;
    const uint8_t* payload_arena_b = rope_payload_arena_from_ptr_table(payload_arena_ptrs, batch_idx);
    const PosT* token_positions_b = token_positions + token_batch_offset;
    const PosT* current_position_ids_b = current_position_ids + batch_idx;
    float* scores_b = scores + static_cast<int64_t>(batch_idx) * num_heads * encoded_len;

    const int valid_heads = min(HeadsPerCTA, num_heads - head_base);
    const int valid_tokens = min(TokenTile, encoded_len - token_idx_base);
    const int64_t current_pos = rope_load_position(current_position_ids_b, 0);

    __shared__ uint8_t shared_hidden_bytes[TokenTile * kRopePackedHiddenRowBytes];
    __shared__ int shared_hidden_mode[TokenTile];
    __shared__ float shared_h_a[TokenTile];
    __shared__ float shared_h_b[TokenTile];
    __shared__ int shared_sum_hq[TokenTile];
    __shared__ float shared_score_partials[kRopeScoreThreads];
    __shared__ int64_t shared_token_pos[TokenTile];
    __shared__ int shared_chunk_idx[TokenTile];
    __shared__ int shared_token_block_row[TokenTile];
    __shared__ int64_t shared_ordinal_base[TokenTile];
    extern __shared__ float shared_q_rel[];

    for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
        const int token_idx = token_idx_base + token_local;
        const int chunk_idx = token_chunk_indices_b[token_idx];
        shared_chunk_idx[token_local] = chunk_idx;
        shared_token_pos[token_local] = rope_load_position(token_positions_b, token_idx);
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices_b[token_idx];
            const int local_block_idx = local_token / kBlockSize;
            shared_token_block_row[token_local] = local_token % kBlockSize;
            shared_ordinal_base[token_local] =
                (static_cast<int64_t>(chunk_idx) * num_token_blocks + local_block_idx) * num_dim_blocks;
        } else {
            shared_token_block_row[token_local] = 0;
            shared_ordinal_base[token_local] = 0;
        }
    }
    __syncthreads();

    const int score_pair_idx = tid / ThreadsPerPair;
    const int pair_lane = tid % ThreadsPerPair;
    const int score_head_local = score_pair_idx / TokenTile;
    const int score_token_local = score_pair_idx % TokenTile;
    const bool is_score_thread = score_head_local < valid_heads && score_token_local < valid_tokens;
    const int score_head_idx = head_base + score_head_local;
    const int score_token_idx = token_idx_base + score_token_local;
    const int score_chunk_idx = is_score_thread ? shared_chunk_idx[score_token_local] : -1;
    const int64_t score_ordinal_base = is_score_thread ? shared_ordinal_base[score_token_local] : 0;
    const int score_kv_head_idx = is_score_thread ? (score_head_idx / head_group) : 0;

    const int q_rel_count = valid_heads * valid_tokens * head_dim;

    for (int linear = tid; linear < q_rel_count; linear += blockDim.x) {
        const int out_dim = linear % head_dim;
        const int tmp = linear / head_dim;
        const int token_local = tmp % valid_tokens;
        const int head_local = tmp / valid_tokens;

        const int head_idx = head_base + head_local;
        const int64_t token_pos = shared_token_pos[token_local];

        const int cache_idx =
            (head_local * TokenTile + token_local) * head_dim + out_dim;

        shared_q_rel[cache_idx] = rope_relative_query_value(
            q_raw,
            cos,
            sin,
            head_idx,
            head_dim,
            out_dim,
            current_pos,
            token_pos
        );
    }

    __syncthreads();

    float score_acc = 0.0f;
    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        for (int token_local = tid; token_local < valid_tokens; token_local += blockDim.x) {
            const int chunk_idx = shared_chunk_idx[token_local];
            const int token_block_row = shared_token_block_row[token_local];
            const int64_t ordinal_base = shared_ordinal_base[token_local];
            uint8_t* shared_row = shared_hidden_bytes + token_local * kRopePackedHiddenRowBytes;
            shared_hidden_mode[token_local] = 0;
            shared_h_a[token_local] = 0.0f;
            shared_h_b[token_local] = 0.0f;
            shared_sum_hq[token_local] = 0;
            for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
                shared_row[byte_idx] = 0;
            }
            if (chunk_idx < 0) {
                continue;
            }

            const uint8_t* payload = payload_arena_b + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
            const int hot_ordinal = int4_block_ordinals_b[ordinal_base + dim_block];
            const int cold_ordinal = hot_ordinal < 0 ? int2_block_ordinals_b[ordinal_base + dim_block] : -1;
            if (hot_ordinal >= 0) {
                const uint8_t* hot_scale = payload + int4_scale_offsets_b[chunk_idx];
                const uint8_t* hot_min = payload + int4_min_offsets_b[chunk_idx];
                const uint8_t* hot_payload = payload + int4_payload_offsets_b[chunk_idx];
                const float h_scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedHiddenRowBytes;
                int sum_hq = 0;
                for (int byte_idx = 0; byte_idx < kRopePackedHiddenRowBytes; ++byte_idx) {
                    const uint8_t qbyte = rope_swap_q4_nibbles(token_row[byte_idx]);
                    shared_row[byte_idx] = qbyte;
                    sum_hq += static_cast<int>(qbyte & 0x0f) + static_cast<int>((qbyte >> 4) & 0x0f);
                }
                shared_hidden_mode[token_local] = 1;
                shared_h_a[token_local] = 1.0f / h_scale;
                shared_h_b[token_local] = h_min;
                shared_sum_hq[token_local] = sum_hq;
            } else if (cold_ordinal >= 0) {
                const uint8_t* cold_scale = payload + int2_scale_offsets_b[chunk_idx];
                const uint8_t* cold_min = payload + int2_min_offsets_b[chunk_idx];
                const uint8_t* cold_payload = payload + int2_payload_offsets_b[chunk_idx];
                const float h_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedColdRowBytes;
                int sum_hq = 0;
                for (int byte_idx = 0; byte_idx < kRopePackedColdRowBytes; ++byte_idx) {
                    const uint8_t qbyte = rope_reorder_q2_byte_to_low_bits(token_row[byte_idx]);
                    shared_row[byte_idx] = qbyte;
                    sum_hq += rope_sum_q2_byte(qbyte);
                }
                shared_hidden_mode[token_local] = 2;
                shared_h_a[token_local] = h_scale;
                shared_h_b[token_local] = h_min;
                shared_sum_hq[token_local] = sum_hq;
            }
        }
        __syncthreads();

        if (is_score_thread && score_chunk_idx >= 0) {
            const int hidden_mode = shared_hidden_mode[score_token_local];
            if (hidden_mode != 0) {
                const uint8_t* shared_row = shared_hidden_bytes + score_token_local * kRopePackedHiddenRowBytes;
                const float h_a = shared_h_a[score_token_local];
                const float h_b = shared_h_b[score_token_local];
                const int sum_hq = shared_sum_hq[score_token_local];
                const int64_t wk_group_index = static_cast<int64_t>(score_kv_head_idx) * num_groups + dim_block;
                const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * kRopePackedHiddenRowBytes * head_dim;
                const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
                const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;
                const int* wk_qsum_group = wk_qsum_reordered + wk_group_index * head_dim;
                for (int out_dim = pair_lane; out_dim < head_dim; out_dim += ThreadsPerPair) {
                    const int dot_hq_wq = hidden_mode == 1
                        ? rope_hot_packed_dot_from_shared_t<UseDP4A>(shared_row, wk_group_base, head_dim, out_dim)
                        : rope_cold_packed_dot_from_shared_t<UseDP4A>(shared_row, wk_group_base, head_dim, out_dim);
                    const int q_rel_cache_idx = (score_head_local * TokenTile + score_token_local) * head_dim + out_dim;
                    const float q_rel = shared_q_rel[q_rel_cache_idx];
                    const float w_scale = __half2float(wk_scale_group[out_dim]);
                    const float w_min = __half2float(wk_min_group[out_dim]);
                    const float w_a = 1.0f / w_scale;
                    const float block_k_contrib =
                        h_a * w_a * static_cast<float>(dot_hq_wq)
                        + h_a * w_min * static_cast<float>(sum_hq)
                        + h_b * w_a * static_cast<float>(wk_qsum_group[out_dim])
                        + h_b * w_min * static_cast<float>(kBlockSize);
                    score_acc += q_rel * block_k_contrib;
                }
            }
        }
        __syncthreads();
    }

    if (use_pair_shuffle_reduction) {
        float reduced_score = is_score_thread ? score_acc : 0.0f;
        reduced_score = rope_pair_shuffle_reduce_sum<ThreadsPerPair>(reduced_score, tid);
        if (is_score_thread && pair_lane == 0) {
            scores_b[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = reduced_score;
        }
    } else {
        shared_score_partials[tid] = is_score_thread ? score_acc : 0.0f;
        __syncthreads();
        for (int stride = ThreadsPerPair >> 1; stride > 0; stride >>= 1) {
            if (is_score_thread && pair_lane < stride) {
                shared_score_partials[tid] += shared_score_partials[tid + stride];
            }
            __syncthreads();
        }
        if (is_score_thread && pair_lane == 0) {
            scores_b[static_cast<int64_t>(score_head_idx) * encoded_len + score_token_idx] = shared_score_partials[tid];
        }
    }
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__device__ __forceinline__ float rope_packed_coeff_head_tile_v2_score_pair(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_raw,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    int token_idx,
    int head_idx,
    int encoded_len,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group,
    bool pair_valid
) {
    constexpr unsigned int kWarpMask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float score_acc = 0.0f;

    int chunk_idx = -1;
    int token_block_row = 0;
    int64_t ordinal_base = 0;
    int64_t token_pos = 0;
    int64_t current_pos = 0;
    int kv_head_idx = 0;
    if (pair_valid) {
        chunk_idx = token_chunk_indices[token_idx];
        current_pos = rope_load_position(current_position_ids, 0);
        token_pos = rope_load_position(token_positions, token_idx);
        kv_head_idx = head_idx / head_group;
        if (chunk_idx >= 0) {
            const int local_token = token_local_indices[token_idx];
            const int local_block_idx = local_token / kBlockSize;
            token_block_row = local_token % kBlockSize;
            ordinal_base =
                (static_cast<int64_t>(chunk_idx) * num_token_blocks + local_block_idx) * num_dim_blocks;
        }
    }

    for (int dim_block = 0; dim_block < num_dim_blocks; ++dim_block) {
        int hidden_mode = 0;
        float h_a = 0.0f;
        float h_b = 0.0f;
        int sum_hq = 0;
        unsigned long long token_row_addr = 0ull;

        if (pair_valid && chunk_idx >= 0 && lane == 0) {
            const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
            const int hot_ordinal = int4_block_ordinals[ordinal_base + dim_block];
            const int cold_ordinal = hot_ordinal < 0 ? int2_block_ordinals[ordinal_base + dim_block] : -1;
            if (hot_ordinal >= 0) {
                const uint8_t* hot_scale = payload + int4_scale_offsets[chunk_idx];
                const uint8_t* hot_min = payload + int4_min_offsets[chunk_idx];
                const uint8_t* hot_payload = payload + int4_payload_offsets[chunk_idx];
                const float h_scale = load_fp16_from_bytes(hot_scale, hot_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(hot_min, hot_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = hot_payload + static_cast<int64_t>(hot_ordinal) * (kBlockSize * kBlockSize / 2);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedHiddenRowBytes;
                hidden_mode = 1;
                h_a = 1.0f / h_scale;
                h_b = h_min;
                sum_hq = rope_hot_packed_sum_from_payload_row(token_row);
                token_row_addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(token_row));
            } else if (cold_ordinal >= 0) {
                const uint8_t* cold_scale = payload + int2_scale_offsets[chunk_idx];
                const uint8_t* cold_min = payload + int2_min_offsets[chunk_idx];
                const uint8_t* cold_payload = payload + int2_payload_offsets[chunk_idx];
                const float h_scale = load_fp16_from_bytes(cold_scale, cold_ordinal * kBlockSize + token_block_row);
                const float h_min = load_fp16_from_bytes(cold_min, cold_ordinal * kBlockSize + token_block_row);
                const uint8_t* block_payload = cold_payload + static_cast<int64_t>(cold_ordinal) * (kBlockSize * kBlockSize / 4);
                const uint8_t* token_row = block_payload + static_cast<int64_t>(token_block_row) * kRopePackedColdRowBytes;
                hidden_mode = 2;
                h_a = h_scale;
                h_b = h_min;
                sum_hq = rope_cold_packed_sum_from_payload_row(token_row);
                token_row_addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(token_row));
            }
        }

        hidden_mode = __shfl_sync(kWarpMask, hidden_mode, 0);
        h_a = __shfl_sync(kWarpMask, h_a, 0);
        h_b = __shfl_sync(kWarpMask, h_b, 0);
        sum_hq = __shfl_sync(kWarpMask, sum_hq, 0);
        token_row_addr = __shfl_sync(kWarpMask, token_row_addr, 0);

        if (pair_valid && hidden_mode != 0) {
            const uint8_t* token_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(token_row_addr));
            const int64_t wk_group_index = static_cast<int64_t>(kv_head_idx) * num_groups + dim_block;
            const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * kRopePackedHiddenRowBytes * head_dim;
            const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
            const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;
            const int* wk_qsum_group = wk_qsum_reordered + wk_group_index * head_dim;
            for (int out_dim = lane; out_dim < head_dim; out_dim += 32) {
                const int dot_hq_wq = hidden_mode == 1
                    ? rope_hot_packed_dot_from_payload_row_t<UseDP4A>(token_row, wk_group_base, head_dim, out_dim)
                    : rope_cold_packed_dot_from_payload_row_t<UseDP4A>(token_row, wk_group_base, head_dim, out_dim);
                const float q_rel = rope_relative_query_value(
                    q_raw,
                    cos,
                    sin,
                    head_idx,
                    head_dim,
                    out_dim,
                    current_pos,
                    token_pos
                );
                const float w_scale = __half2float(wk_scale_group[out_dim]);
                const float w_min = __half2float(wk_min_group[out_dim]);
                const float w_a = 1.0f / w_scale;
                const float block_k_contrib =
                    h_a * w_a * static_cast<float>(dot_hq_wq)
                    + h_a * w_min * static_cast<float>(sum_hq)
                    + h_b * w_a * static_cast<float>(wk_qsum_group[out_dim])
                    + h_b * w_min * static_cast<float>(kBlockSize);
                score_acc += q_rel * block_k_contrib;
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        score_acc += __shfl_down_sync(kWarpMask, score_acc, offset);
    }
    return score_acc;
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_packed_coeff_head_tile_v2_base_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_raw,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group
) {
    constexpr int WarpsPerCTA = kRopeScoreThreads / 32;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t pair_linear = static_cast<int64_t>(blockIdx.x) * WarpsPerCTA + warp_id;
    const int64_t total_pairs = static_cast<int64_t>(num_heads) * encoded_len;
    const bool pair_valid = pair_linear < total_pairs;
    const int head_idx = pair_valid ? static_cast<int>(pair_linear / encoded_len) : 0;
    const int token_idx = pair_valid ? static_cast<int>(pair_linear - static_cast<int64_t>(head_idx) * encoded_len) : 0;

    const float score_acc = rope_packed_coeff_head_tile_v2_score_pair<UseDP4A>(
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
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        q_raw,
        token_positions,
        current_position_ids,
        cos,
        sin,
        token_idx,
        head_idx,
        encoded_len,
        head_dim,
        num_groups,
        num_token_blocks,
        num_dim_blocks,
        head_group,
        pair_valid
    );
    if (pair_valid && lane == 0) {
        scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = score_acc;
    }
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_packed_coeff_head_tile_v2_batch_base_kernel(
    const uint8_t* __restrict__ payload_arena,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_batch,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int batch_size,
    int num_chunks,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group
) {
    constexpr int WarpsPerCTA = kRopeScoreThreads / 32;
    const int batch_idx = static_cast<int>(blockIdx.z);
    if (batch_idx >= batch_size) {
        return;
    }
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t pair_linear = static_cast<int64_t>(blockIdx.x) * WarpsPerCTA + warp_id;
    const int64_t total_pairs = static_cast<int64_t>(num_heads) * encoded_len;
    const bool pair_valid = pair_linear < total_pairs;
    const int head_idx = pair_valid ? static_cast<int>(pair_linear / encoded_len) : 0;
    const int token_idx = pair_valid ? static_cast<int>(pair_linear - static_cast<int64_t>(head_idx) * encoded_len) : 0;

    const int64_t metadata_batch_offset = static_cast<int64_t>(batch_idx) * num_chunks;
    const int64_t token_batch_offset = static_cast<int64_t>(batch_idx) * encoded_len;
    const int64_t ordinal_batch_offset =
        static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const OffsetT* payload_offsets_b = payload_offsets + metadata_batch_offset;
    const int32_t* token_chunk_indices_b = token_chunk_indices + token_batch_offset;
    const int32_t* token_local_indices_b = token_local_indices + token_batch_offset;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + metadata_batch_offset;
    const int32_t* int4_min_offsets_b = int4_min_offsets + metadata_batch_offset;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + metadata_batch_offset;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + metadata_batch_offset;
    const int32_t* int2_min_offsets_b = int2_min_offsets + metadata_batch_offset;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + metadata_batch_offset;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals + ordinal_batch_offset;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals + ordinal_batch_offset;
    const QScalarT* q_raw = q_batch + static_cast<int64_t>(batch_idx) * num_heads * head_dim;
    const PosT* token_positions_b = token_positions + token_batch_offset;
    const PosT* current_position_ids_b = current_position_ids + batch_idx;
    float* scores_b = scores + static_cast<int64_t>(batch_idx) * num_heads * encoded_len;

    const float score_acc = rope_packed_coeff_head_tile_v2_score_pair<UseDP4A>(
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
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        q_raw,
        token_positions_b,
        current_position_ids_b,
        cos,
        sin,
        token_idx,
        head_idx,
        encoded_len,
        head_dim,
        num_groups,
        num_token_blocks,
        num_dim_blocks,
        head_group,
        pair_valid
    );
    if (pair_valid && lane == 0) {
        scores_b[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = score_acc;
    }
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_packed_coeff_head_tile_v2_batch_multi_arena_base_kernel(
    const int64_t* __restrict__ payload_arena_ptrs,
    const OffsetT* __restrict__ payload_offsets,
    const int32_t* __restrict__ token_chunk_indices,
    const int32_t* __restrict__ token_local_indices,
    const int32_t* __restrict__ int4_scale_offsets,
    const int32_t* __restrict__ int4_min_offsets,
    const int32_t* __restrict__ int4_payload_offsets,
    const int32_t* __restrict__ int2_scale_offsets,
    const int32_t* __restrict__ int2_min_offsets,
    const int32_t* __restrict__ int2_payload_offsets,
    const int32_t* __restrict__ int4_block_ordinals,
    const int32_t* __restrict__ int2_block_ordinals,
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const int* __restrict__ wk_qsum_reordered,
    const QScalarT* __restrict__ q_batch,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int batch_size,
    int num_chunks,
    int encoded_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int head_group
) {
    constexpr int WarpsPerCTA = kRopeScoreThreads / 32;
    const int batch_idx = static_cast<int>(blockIdx.z);
    if (batch_idx >= batch_size) {
        return;
    }
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t pair_linear = static_cast<int64_t>(blockIdx.x) * WarpsPerCTA + warp_id;
    const int64_t total_pairs = static_cast<int64_t>(num_heads) * encoded_len;
    const bool pair_valid = pair_linear < total_pairs;
    const int head_idx = pair_valid ? static_cast<int>(pair_linear / encoded_len) : 0;
    const int token_idx = pair_valid ? static_cast<int>(pair_linear - static_cast<int64_t>(head_idx) * encoded_len) : 0;

    const int64_t metadata_batch_offset = static_cast<int64_t>(batch_idx) * num_chunks;
    const int64_t token_batch_offset = static_cast<int64_t>(batch_idx) * encoded_len;
    const int64_t ordinal_batch_offset =
        static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const uint8_t* payload_arena_b = rope_payload_arena_from_ptr_table(payload_arena_ptrs, batch_idx);
    const OffsetT* payload_offsets_b = payload_offsets + metadata_batch_offset;
    const int32_t* token_chunk_indices_b = token_chunk_indices + token_batch_offset;
    const int32_t* token_local_indices_b = token_local_indices + token_batch_offset;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + metadata_batch_offset;
    const int32_t* int4_min_offsets_b = int4_min_offsets + metadata_batch_offset;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + metadata_batch_offset;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + metadata_batch_offset;
    const int32_t* int2_min_offsets_b = int2_min_offsets + metadata_batch_offset;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + metadata_batch_offset;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals + ordinal_batch_offset;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals + ordinal_batch_offset;
    const QScalarT* q_raw = q_batch + static_cast<int64_t>(batch_idx) * num_heads * head_dim;
    const PosT* token_positions_b = token_positions + token_batch_offset;
    const PosT* current_position_ids_b = current_position_ids + batch_idx;
    float* scores_b = scores + static_cast<int64_t>(batch_idx) * num_heads * encoded_len;

    const float score_acc = rope_packed_coeff_head_tile_v2_score_pair<UseDP4A>(
        payload_arena_b,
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
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        q_raw,
        token_positions_b,
        current_position_ids_b,
        cos,
        sin,
        token_idx,
        head_idx,
        encoded_len,
        head_dim,
        num_groups,
        num_token_blocks,
        num_dim_blocks,
        head_group,
        pair_valid
    );
    if (pair_valid && lane == 0) {
        scores_b[static_cast<int64_t>(head_idx) * encoded_len + token_idx] = score_acc;
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_rescue_correction_kernel(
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
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const QScalarT* __restrict__ q_raw,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int token_in_tile = static_cast<int>(threadIdx.x);
    const int token_idx = token_tile * kRopeScoreTokenTile + token_in_tile;
    if (head_idx >= num_heads || token_idx >= encoded_len) {
        return;
    }

    const int chunk_idx = token_chunk_indices[token_idx];
    if (chunk_idx < 0) {
        return;
    }
    const int kv_head_idx = head_idx / head_group;
    // Main BlockW4A2 encoded body score path is GQA-aware kvhead-tile; sparse rescue correction may remain query-head-wise because rescue_k is small.
    const int local_token = token_local_indices[token_idx];
    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets[chunk_idx]);
    const uint8_t* rescue_indices = payload + rescue_indices_offsets[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets[chunk_idx];
    const int rescue_base = local_token * rescue_k;
    const int64_t current_pos = rope_load_position(current_position_ids, 0);
    const int64_t token_pos = rope_load_position(token_positions, token_idx);

    float correction = 0.0f;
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
        const float rescue_delta = rescue_val - base_val;
        if (rescue_delta == 0.0f) {
            continue;
        }

        const int group_idx = rescue_dim / kBlockSize;
        const int pair_idx = (rescue_dim % kBlockSize) >> 1;
        const bool use_hi_nibble = (rescue_dim & 1) == 0;
        const int64_t wk_group_index = (static_cast<int64_t>(kv_head_idx) * num_groups + group_idx);
        const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * (kBlockSize / 2) * head_dim;
        const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
        const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;

        float hidden_coeff = 0.0f;
        for (int out_dim = 0; out_dim < head_dim; ++out_dim) {
            const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
            const float wq = static_cast<float>(use_hi_nibble ? ((wbyte >> 4) & 0x0f) : (wbyte & 0x0f));
            const float scale = __half2float(wk_scale_group[out_dim]);
            const float min_val = __half2float(wk_min_group[out_dim]);
            const float weight = wq / scale + min_val;
            hidden_coeff += rope_relative_query_value(
                q_raw,
                cos,
                sin,
                head_idx,
                head_dim,
                out_dim,
                current_pos,
                token_pos
            ) * weight;
        }
        correction += rescue_delta * hidden_coeff;
    }

    scores[static_cast<int64_t>(head_idx) * encoded_len + token_idx] += correction;
}


template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_rescue_correction_batch_kernel(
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
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const QScalarT* __restrict__ q_batch,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int batch_size,
    int num_chunks,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int token_in_tile = static_cast<int>(threadIdx.x);
    const int token_idx = token_tile * kRopeScoreTokenTile + token_in_tile;
    if (batch_idx >= batch_size || head_idx >= num_heads || token_idx >= encoded_len) {
        return;
    }

    const int64_t metadata_batch_offset = static_cast<int64_t>(batch_idx) * num_chunks;
    const int64_t token_batch_offset = static_cast<int64_t>(batch_idx) * encoded_len;
    const int64_t ordinal_batch_offset =
        static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const OffsetT* payload_offsets_b = payload_offsets + metadata_batch_offset;
    const int32_t* token_chunk_indices_b = token_chunk_indices + token_batch_offset;
    const int32_t* token_local_indices_b = token_local_indices + token_batch_offset;
    const int32_t* rescue_indices_offsets_b = rescue_indices_offsets + metadata_batch_offset;
    const int32_t* rescue_values_offsets_b = rescue_values_offsets + metadata_batch_offset;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + metadata_batch_offset;
    const int32_t* int4_min_offsets_b = int4_min_offsets + metadata_batch_offset;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + metadata_batch_offset;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + metadata_batch_offset;
    const int32_t* int2_min_offsets_b = int2_min_offsets + metadata_batch_offset;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + metadata_batch_offset;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals + ordinal_batch_offset;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals + ordinal_batch_offset;
    const QScalarT* q_raw = q_batch + static_cast<int64_t>(batch_idx) * num_heads * head_dim;
    const PosT* token_positions_b = token_positions + token_batch_offset;
    const PosT* current_position_ids_b = current_position_ids + batch_idx;
    float* scores_b = scores + static_cast<int64_t>(batch_idx) * num_heads * encoded_len;

    const int chunk_idx = token_chunk_indices_b[token_idx];
    if (chunk_idx < 0) {
        return;
    }
    const int kv_head_idx = head_idx / head_group;
    const int local_token = token_local_indices_b[token_idx];
    const uint8_t* payload = payload_arena + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
    const uint8_t* rescue_indices = payload + rescue_indices_offsets_b[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets_b[chunk_idx];
    const int rescue_base = local_token * rescue_k;
    const int64_t current_pos = rope_load_position(current_position_ids_b, 0);
    const int64_t token_pos = rope_load_position(token_positions_b, token_idx);

    float correction = 0.0f;
    for (int rescue_idx = 0; rescue_idx < rescue_k; ++rescue_idx) {
        const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base + rescue_idx));
        if (rescue_dim < 0 || rescue_dim >= hidden_dim) {
            continue;
        }
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base + rescue_idx);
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
        const float rescue_delta = rescue_val - base_val;
        if (rescue_delta == 0.0f) {
            continue;
        }

        const int group_idx = rescue_dim / kBlockSize;
        const int pair_idx = (rescue_dim % kBlockSize) >> 1;
        const bool use_hi_nibble = (rescue_dim & 1) == 0;
        const int64_t wk_group_index = (static_cast<int64_t>(kv_head_idx) * num_groups + group_idx);
        const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * (kBlockSize / 2) * head_dim;
        const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
        const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;

        float hidden_coeff = 0.0f;
        for (int out_dim = 0; out_dim < head_dim; ++out_dim) {
            const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
            const float wq = static_cast<float>(use_hi_nibble ? ((wbyte >> 4) & 0x0f) : (wbyte & 0x0f));
            const float scale = __half2float(wk_scale_group[out_dim]);
            const float min_val = __half2float(wk_min_group[out_dim]);
            const float weight = wq / scale + min_val;
            hidden_coeff += rope_relative_query_value(
                q_raw,
                cos,
                sin,
                head_idx,
                head_dim,
                out_dim,
                current_pos,
                token_pos
            ) * weight;
        }
        correction += rescue_delta * hidden_coeff;
    }

    scores_b[static_cast<int64_t>(head_idx) * encoded_len + token_idx] += correction;
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
__global__ void score_wk_int4_rope_rescue_correction_batch_multi_arena_kernel(
    const int64_t* __restrict__ payload_arena_ptrs,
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
    const uint8_t* __restrict__ wk_q_packed_reordered,
    const __half* __restrict__ wk_scale_reordered,
    const __half* __restrict__ wk_min_reordered,
    const QScalarT* __restrict__ q_batch,
    const PosT* __restrict__ token_positions,
    const PosT* __restrict__ current_position_ids,
    const RopeScalarT* __restrict__ cos,
    const RopeScalarT* __restrict__ sin,
    float* __restrict__ scores,
    int batch_size,
    int num_chunks,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group
) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int token_tile = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int token_in_tile = static_cast<int>(threadIdx.x);
    const int token_idx = token_tile * kRopeScoreTokenTile + token_in_tile;
    if (batch_idx >= batch_size || head_idx >= num_heads || token_idx >= encoded_len) {
        return;
    }

    const int64_t metadata_batch_offset = static_cast<int64_t>(batch_idx) * num_chunks;
    const int64_t token_batch_offset = static_cast<int64_t>(batch_idx) * encoded_len;
    const int64_t ordinal_batch_offset =
        static_cast<int64_t>(batch_idx) * num_chunks * num_token_blocks * num_dim_blocks;
    const OffsetT* payload_offsets_b = payload_offsets + metadata_batch_offset;
    const int32_t* token_chunk_indices_b = token_chunk_indices + token_batch_offset;
    const int32_t* token_local_indices_b = token_local_indices + token_batch_offset;
    const int32_t* rescue_indices_offsets_b = rescue_indices_offsets + metadata_batch_offset;
    const int32_t* rescue_values_offsets_b = rescue_values_offsets + metadata_batch_offset;
    const int32_t* int4_scale_offsets_b = int4_scale_offsets + metadata_batch_offset;
    const int32_t* int4_min_offsets_b = int4_min_offsets + metadata_batch_offset;
    const int32_t* int4_payload_offsets_b = int4_payload_offsets + metadata_batch_offset;
    const int32_t* int2_scale_offsets_b = int2_scale_offsets + metadata_batch_offset;
    const int32_t* int2_min_offsets_b = int2_min_offsets + metadata_batch_offset;
    const int32_t* int2_payload_offsets_b = int2_payload_offsets + metadata_batch_offset;
    const int32_t* int4_block_ordinals_b = int4_block_ordinals + ordinal_batch_offset;
    const int32_t* int2_block_ordinals_b = int2_block_ordinals + ordinal_batch_offset;
    const QScalarT* q_raw = q_batch + static_cast<int64_t>(batch_idx) * num_heads * head_dim;
    const PosT* token_positions_b = token_positions + token_batch_offset;
    const PosT* current_position_ids_b = current_position_ids + batch_idx;
    float* scores_b = scores + static_cast<int64_t>(batch_idx) * num_heads * encoded_len;

    const uint8_t* payload_arena_b = rope_payload_arena_from_ptr_table(payload_arena_ptrs, batch_idx);
    const int chunk_idx = token_chunk_indices_b[token_idx];
    if (chunk_idx < 0) {
        return;
    }
    const int kv_head_idx = head_idx / head_group;
    const int local_token = token_local_indices_b[token_idx];
    const uint8_t* payload = payload_arena_b + static_cast<uintptr_t>(payload_offsets_b[chunk_idx]);
    const uint8_t* rescue_indices = payload + rescue_indices_offsets_b[chunk_idx];
    const uint8_t* rescue_values = payload + rescue_values_offsets_b[chunk_idx];
    const int rescue_base = local_token * rescue_k;
    const int64_t current_pos = rope_load_position(current_position_ids_b, 0);
    const int64_t token_pos = rope_load_position(token_positions_b, token_idx);

    float correction = 0.0f;
    for (int rescue_idx = 0; rescue_idx < rescue_k; ++rescue_idx) {
        const int rescue_dim = static_cast<int>(load_int16_from_bytes(rescue_indices, rescue_base + rescue_idx));
        if (rescue_dim < 0 || rescue_dim >= hidden_dim) {
            continue;
        }
        const float rescue_val = load_fp16_from_bytes(rescue_values, rescue_base + rescue_idx);
        const float base_val = load_block_rescue_base_hidden_value(
            payload_arena_b,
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
        const float rescue_delta = rescue_val - base_val;
        if (rescue_delta == 0.0f) {
            continue;
        }

        const int group_idx = rescue_dim / kBlockSize;
        const int pair_idx = (rescue_dim % kBlockSize) >> 1;
        const bool use_hi_nibble = (rescue_dim & 1) == 0;
        const int64_t wk_group_index = (static_cast<int64_t>(kv_head_idx) * num_groups + group_idx);
        const uint8_t* wk_group_base = wk_q_packed_reordered + wk_group_index * (kBlockSize / 2) * head_dim;
        const __half* wk_scale_group = wk_scale_reordered + wk_group_index * head_dim;
        const __half* wk_min_group = wk_min_reordered + wk_group_index * head_dim;

        float hidden_coeff = 0.0f;
        for (int out_dim = 0; out_dim < head_dim; ++out_dim) {
            const uint8_t wbyte = wk_group_base[pair_idx * head_dim + out_dim];
            const float wq = static_cast<float>(use_hi_nibble ? ((wbyte >> 4) & 0x0f) : (wbyte & 0x0f));
            const float scale = __half2float(wk_scale_group[out_dim]);
            const float min_val = __half2float(wk_min_group[out_dim]);
            const float weight = wq / scale + min_val;
            hidden_coeff += rope_relative_query_value(
                q_raw,
                cos,
                sin,
                head_idx,
                head_dim,
                out_dim,
                current_pos,
                token_pos
            ) * weight;
        }
        correction += rescue_delta * hidden_coeff;
    }

    scores_b[static_cast<int64_t>(head_idx) * encoded_len + token_idx] += correction;
}

void validate_rope_score_args(
    const torch::Tensor& q_raw,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    bool validate_positions
) {
    BRW4A2_CHECK_CUDA(q_raw);
    BRW4A2_CHECK_CUDA(token_positions);
    BRW4A2_CHECK_CUDA(current_position_ids);
    BRW4A2_CHECK_CUDA(cos);
    BRW4A2_CHECK_CUDA(sin);
    BRW4A2_CHECK_CONTIGUOUS(q_raw);
    BRW4A2_CHECK_CONTIGUOUS(token_positions);
    BRW4A2_CHECK_CONTIGUOUS(current_position_ids);
    BRW4A2_CHECK_CONTIGUOUS(cos);
    BRW4A2_CHECK_CONTIGUOUS(sin);
    TORCH_CHECK(q_raw.dtype() == torch::kFloat16 || q_raw.dtype() == torch::kFloat32, "q_raw must be fp16 or fp32");
    TORCH_CHECK(cos.dtype() == torch::kFloat16 || cos.dtype() == torch::kFloat32, "cos must be fp16 or fp32");
    TORCH_CHECK(sin.dtype() == torch::kFloat16 || sin.dtype() == torch::kFloat32, "sin must be fp16 or fp32");
    TORCH_CHECK(cos.dtype() == sin.dtype(), "cos and sin must have the same dtype");
    TORCH_CHECK(
        token_positions.dtype() == torch::kInt32 || token_positions.dtype() == torch::kInt64,
        "token_positions must be int32 or int64"
    );
    TORCH_CHECK(
        current_position_ids.dtype() == token_positions.dtype(),
        "current_position_ids dtype must match token_positions dtype"
    );
    TORCH_CHECK(q_raw.dim() == 2, "q_raw must be [num_heads, head_dim]");
    TORCH_CHECK(q_raw.size(0) == num_heads, "q_raw num_heads mismatch");
    TORCH_CHECK(q_raw.size(1) == head_dim, "q_raw head_dim mismatch");
    TORCH_CHECK(token_positions.dim() == 1, "token_positions must be [encoded_len]");
    TORCH_CHECK(token_positions.numel() == encoded_len, "token_positions encoded_len mismatch");
    TORCH_CHECK(current_position_ids.numel() == 1, "current_position_ids must contain exactly one decode position");
    TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2, "cos/sin must be [rope_seq_len, head_dim]");
    TORCH_CHECK(cos.sizes() == sin.sizes(), "cos/sin shape mismatch");
    TORCH_CHECK(cos.size(1) == head_dim, "cos head_dim mismatch");
    TORCH_CHECK(head_dim > 0 && head_dim % 2 == 0, "head_dim must be positive and even for LLaMA RoPE");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");
    TORCH_CHECK(
        q_raw.get_device() == token_positions.get_device()
            && q_raw.get_device() == current_position_ids.get_device()
            && q_raw.get_device() == cos.get_device()
            && q_raw.get_device() == sin.get_device(),
        "q_raw, positions, cos, and sin must be on the same CUDA device"
    );
    if (validate_positions) {
        if (encoded_len > 0) {
            const int64_t min_token_position = token_positions.min().item<int64_t>();
            const int64_t max_token_position = token_positions.max().item<int64_t>();
            TORCH_CHECK(min_token_position >= 0, "token_positions must be >= 0");
            TORCH_CHECK(max_token_position < cos.size(0), "token_positions.max() must be < cos.size(0)");
        }
        const int64_t current_position = current_position_ids.item<int64_t>();
        TORCH_CHECK(current_position >= 0, "current_position_ids[0] must be >= 0");
        TORCH_CHECK(current_position < cos.size(0), "current_position_ids[0] must be < cos.size(0)");
    }
}


void validate_rope_score_batch_args(
    const torch::Tensor& q_batch,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t batch_size,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    bool validate_positions
) {
    BRW4A2_CHECK_CUDA(q_batch);
    BRW4A2_CHECK_CUDA(token_positions);
    BRW4A2_CHECK_CUDA(current_position_ids);
    BRW4A2_CHECK_CUDA(cos);
    BRW4A2_CHECK_CUDA(sin);
    BRW4A2_CHECK_CONTIGUOUS(q_batch);
    BRW4A2_CHECK_CONTIGUOUS(token_positions);
    BRW4A2_CHECK_CONTIGUOUS(current_position_ids);
    BRW4A2_CHECK_CONTIGUOUS(cos);
    BRW4A2_CHECK_CONTIGUOUS(sin);
    TORCH_CHECK(q_batch.dtype() == torch::kFloat16 || q_batch.dtype() == torch::kFloat32, "q_batch must be fp16 or fp32");
    TORCH_CHECK(cos.dtype() == torch::kFloat16 || cos.dtype() == torch::kFloat32, "cos must be fp16 or fp32");
    TORCH_CHECK(sin.dtype() == torch::kFloat16 || sin.dtype() == torch::kFloat32, "sin must be fp16 or fp32");
    TORCH_CHECK(cos.dtype() == sin.dtype(), "cos and sin must have the same dtype");
    TORCH_CHECK(
        token_positions.dtype() == torch::kInt32 || token_positions.dtype() == torch::kInt64,
        "token_positions must be int32 or int64"
    );
    TORCH_CHECK(
        current_position_ids.dtype() == token_positions.dtype(),
        "current_position_ids dtype must match token_positions dtype"
    );
    TORCH_CHECK(q_batch.dim() == 3, "q_batch must be [batch_size, num_heads, head_dim]");
    TORCH_CHECK(q_batch.size(0) == batch_size, "q_batch batch_size mismatch");
    TORCH_CHECK(q_batch.size(1) == num_heads, "q_batch num_heads mismatch");
    TORCH_CHECK(q_batch.size(2) == head_dim, "q_batch head_dim mismatch");
    TORCH_CHECK(token_positions.dim() == 2, "token_positions must be [batch_size, encoded_len]");
    TORCH_CHECK(token_positions.size(0) == batch_size, "token_positions batch_size mismatch");
    TORCH_CHECK(token_positions.size(1) == encoded_len, "token_positions encoded_len mismatch");
    TORCH_CHECK(current_position_ids.dim() == 1, "current_position_ids must be [batch_size]");
    TORCH_CHECK(current_position_ids.numel() == batch_size, "current_position_ids batch_size mismatch");
    TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2, "cos/sin must be [rope_seq_len, head_dim]");
    TORCH_CHECK(cos.sizes() == sin.sizes(), "cos/sin shape mismatch");
    TORCH_CHECK(cos.size(1) == head_dim, "cos head_dim mismatch");
    TORCH_CHECK(head_dim > 0 && head_dim % 2 == 0, "head_dim must be positive and even for LLaMA RoPE");
    TORCH_CHECK(batch_size > 0, "batch_size must be > 0");
    TORCH_CHECK(encoded_len > 0, "encoded_len must be > 0 for RoPE batch score");
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");
    TORCH_CHECK(
        q_batch.get_device() == token_positions.get_device()
            && q_batch.get_device() == current_position_ids.get_device()
            && q_batch.get_device() == cos.get_device()
            && q_batch.get_device() == sin.get_device(),
        "q_batch, positions, cos, and sin must be on the same CUDA device"
    );
    if (validate_positions) {
        const int64_t min_token_position = token_positions.min().item<int64_t>();
        const int64_t max_token_position = token_positions.max().item<int64_t>();
        TORCH_CHECK(min_token_position >= 0, "token_positions must be >= 0");
        TORCH_CHECK(max_token_position < cos.size(0), "token_positions.max() must be < cos.size(0)");
        const int64_t min_current_position = current_position_ids.min().item<int64_t>();
        const int64_t max_current_position = current_position_ids.max().item<int64_t>();
        TORCH_CHECK(min_current_position >= 0, "current_position_ids must be >= 0");
        TORCH_CHECK(max_current_position < cos.size(0), "current_position_ids.max() must be < cos.size(0)");
    }
}

int64_t infer_rope_score_rescue_k_batch(
    const torch::Tensor& rescue_indices_offsets,
    const torch::Tensor& rescue_values_offsets,
    int64_t chunk_tokens
) {
    TORCH_CHECK(chunk_tokens > 0, "[BlockW4A2RoPEBatch] chunk_tokens must be positive.");
    TORCH_CHECK(
        rescue_indices_offsets.dim() == 2 && rescue_values_offsets.dim() == 2,
        "[BlockW4A2RoPEBatch] rescue offset tensors must be [batch_size, num_chunks]."
    );
    TORCH_CHECK(
        rescue_indices_offsets.sizes() == rescue_values_offsets.sizes(),
        "[BlockW4A2RoPEBatch] rescue offset tensor shape mismatch."
    );
    const int64_t batch_size = rescue_indices_offsets.size(0);
    const int64_t num_chunks = rescue_indices_offsets.size(1);
    TORCH_CHECK(batch_size > 0 && num_chunks > 0, "[BlockW4A2RoPEBatch] rescue offsets must be non-empty.");
    const auto rescue_indices_offsets_flat = rescue_indices_offsets.reshape({-1});
    const auto rescue_values_offsets_flat = rescue_values_offsets.reshape({-1});
    int64_t expected_rescue_k = -1;
    for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
        const int64_t flat_idx = batch_idx * num_chunks;
        const int64_t rescue_indices_offset0 = rope_offset_item_to_int64(rescue_indices_offsets_flat, flat_idx);
        const int64_t rescue_values_offset0 = rope_offset_item_to_int64(rescue_values_offsets_flat, flat_idx);
        const int64_t rescue_span_bytes = rescue_values_offset0 - rescue_indices_offset0;
        TORCH_CHECK(
            rescue_span_bytes >= 0,
            "[BlockW4A2RoPEBatch] invalid rescue payload span for batch=",
            batch_idx,
            ": rescue_values_offsets=",
            rescue_values_offset0,
            ", rescue_indices_offsets=",
            rescue_indices_offset0,
            "."
        );
        const int64_t rescue_bytes_per_token = chunk_tokens * 2;
        TORCH_CHECK(
            rescue_span_bytes % rescue_bytes_per_token == 0,
            "[BlockW4A2RoPEBatch] invalid rescue payload span: rescue_span_bytes=",
            rescue_span_bytes,
            ", chunk_tokens=",
            chunk_tokens,
            ", expected a multiple of ",
            rescue_bytes_per_token,
            "."
        );
        const int64_t rescue_k = rescue_span_bytes / rescue_bytes_per_token;
        if (expected_rescue_k < 0) {
            expected_rescue_k = rescue_k;
        }
        TORCH_CHECK(
            rescue_k == expected_rescue_k,
            "[BlockW4A2RoPEBatch] non-uniform rescue_k across batch: batch=",
            batch_idx,
            ", rescue_k=",
            rescue_k,
            ", expected=",
            expected_rescue_k,
            "."
        );
    }
    return expected_rescue_k;
}

void validate_rope_score_device_anchor_args(
    const torch::Tensor& device_anchor,
    const torch::Tensor& q_raw,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min
) {
    BRW4A2_CHECK_CUDA(device_anchor);
    BRW4A2_CHECK_CONTIGUOUS(device_anchor);
    TORCH_CHECK(
        device_anchor.get_device() == q_raw.get_device()
            && device_anchor.get_device() == token_positions.get_device()
            && device_anchor.get_device() == current_position_ids.get_device()
            && device_anchor.get_device() == cos.get_device()
            && device_anchor.get_device() == sin.get_device()
            && device_anchor.get_device() == wk_q_packed.get_device()
            && device_anchor.get_device() == wk_scale.get_device()
            && device_anchor.get_device() == wk_min.get_device(),
        "q_raw, token_positions, current_position_ids, cos, sin, device anchor, wk_q_packed, wk_scale, and wk_min must be on the same CUDA device"
    );
}

void validate_rope_score_device_args(
    const torch::Tensor& payload_arena,
    const torch::Tensor& q_raw,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min
) {
    BRW4A2_CHECK_DTYPE(payload_arena, torch::kUInt8);
    validate_rope_score_device_anchor_args(
        payload_arena,
        q_raw,
        token_positions,
        current_position_ids,
        cos,
        sin,
        wk_q_packed,
        wk_scale,
        wk_min
    );
}

void validate_rope_reordered_wk_args(
    const torch::Tensor& payload_arena,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    int64_t hidden_dim,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    BRW4A2_CHECK_CUDA(wk_q_packed_reordered);
    BRW4A2_CHECK_CUDA(wk_scale_reordered);
    BRW4A2_CHECK_CUDA(wk_min_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_q_packed_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_scale_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_min_reordered);
    BRW4A2_CHECK_DTYPE(wk_q_packed_reordered, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(wk_scale_reordered, torch::kFloat16);
    BRW4A2_CHECK_DTYPE(wk_min_reordered, torch::kFloat16);
    TORCH_CHECK(wk_group_size == kBlockSize, "tiled RoPE score backends require wk_group_size == 64");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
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
    TORCH_CHECK(
        payload_arena.get_device() == wk_q_packed_reordered.get_device()
            && payload_arena.get_device() == wk_scale_reordered.get_device()
            && payload_arena.get_device() == wk_min_reordered.get_device(),
        "reordered wk descriptor tensors must be on the same CUDA device as payload_arena"
    );
}

void validate_rope_reordered_wk_qsum_args(
    const torch::Tensor& payload_arena,
    const torch::Tensor& wk_qsum_reordered,
    int64_t hidden_dim,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size
) {
    BRW4A2_CHECK_CUDA(wk_qsum_reordered);
    BRW4A2_CHECK_CONTIGUOUS(wk_qsum_reordered);
    BRW4A2_CHECK_DTYPE(wk_qsum_reordered, torch::kInt32);
    TORCH_CHECK(wk_group_size == kBlockSize, "tiled RoPE score backends require wk_group_size == 64");
    TORCH_CHECK(hidden_dim % wk_group_size == 0, "hidden_dim must be divisible by wk_group_size");
    const int64_t num_groups = hidden_dim / wk_group_size;
    TORCH_CHECK(
        wk_qsum_reordered.dim() == 3
            && wk_qsum_reordered.size(0) == num_key_value_heads
            && wk_qsum_reordered.size(1) == num_groups
            && wk_qsum_reordered.size(2) == head_dim,
        "wk_qsum_reordered must be [num_kv_heads, num_groups, head_dim]"
    );
    TORCH_CHECK(
        payload_arena.get_device() == wk_qsum_reordered.get_device(),
        "wk_qsum_reordered must be on the same CUDA device as payload_arena"
    );
}

template <typename Fn>
double profile_cuda_section_ms(cudaStream_t stream, Fn&& fn) {
    cudaEvent_t start = nullptr;
    cudaEvent_t end = nullptr;
    TORCH_CHECK(cudaEventCreateWithFlags(&start, cudaEventDefault) == cudaSuccess, "cudaEventCreate(start) failed");
    TORCH_CHECK(cudaEventCreateWithFlags(&end, cudaEventDefault) == cudaSuccess, "cudaEventCreate(end) failed");
    TORCH_CHECK(cudaEventRecord(start, stream) == cudaSuccess, "cudaEventRecord(start) failed");
    fn();
    TORCH_CHECK(cudaEventRecord(end, stream) == cudaSuccess, "cudaEventRecord(end) failed");
    TORCH_CHECK(cudaEventSynchronize(end) == cudaSuccess, "cudaEventSynchronize(end) failed");
    float elapsed_ms = 0.0f;
    TORCH_CHECK(cudaEventElapsedTime(&elapsed_ms, start, end) == cudaSuccess, "cudaEventElapsedTime failed");
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(end);
    return static_cast<double>(elapsed_ms);
}

double duration_ms_since(const std::chrono::steady_clock::time_point& start_time) {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_time).count()
    ) / 1000.0;
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_reference_rope_score_kernel(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int wk_group_size,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    cudaStream_t stream
) {
    const dim3 grid(
        static_cast<unsigned int>(encoded_len),
        static_cast<unsigned int>(num_heads)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_raw);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    score_wk_int4_rope_reference_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<grid, kRopeScoreThreads, 0, stream>>>(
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
        q_ptr,
        wk_q_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min.data_ptr<at::Half>()),
        token_positions.data_ptr<PosT>(),
        current_position_ids.data_ptr<PosT>(),
        cos_ptr,
        sin_ptr,
        scores.data_ptr<float>(),
        hidden_dim,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        num_groups,
        num_token_blocks,
        num_dim_blocks,
        rescue_k
    );
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_native_tile_rope_score_kernels(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int encoded_len,
    int hidden_dim,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const dim3 base_grid(
        static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile),
        static_cast<unsigned int>(num_key_value_heads)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_raw);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_kvhead_tile_base_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<base_grid, kRopeScoreThreads, 0, stream>>>(
        payload_arena.data_ptr<uint8_t>(),
        payload_offsets.data_ptr<OffsetT>(),
        token_chunk_indices.data_ptr<int32_t>(),
        token_local_indices.data_ptr<int32_t>(),
        int4_scale_offsets.data_ptr<int32_t>(),
        int4_min_offsets.data_ptr<int32_t>(),
        int4_payload_offsets.data_ptr<int32_t>(),
        int2_scale_offsets.data_ptr<int32_t>(),
        int2_min_offsets.data_ptr<int32_t>(),
        int2_payload_offsets.data_ptr<int32_t>(),
        int4_block_ordinals.data_ptr<int32_t>(),
        int2_block_ordinals.data_ptr<int32_t>(),
        wk_q_packed_reordered.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
        q_ptr,
        token_positions.data_ptr<PosT>(),
        current_position_ids.data_ptr<PosT>(),
        cos_ptr,
        sin_ptr,
        scores.data_ptr<float>(),
        encoded_len,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        num_groups,
        num_token_blocks,
        num_dim_blocks,
        head_group
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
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
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            encoded_len,
            hidden_dim,
            num_heads,
            num_key_value_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            rescue_k,
            head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}


template <int HeadsPerCTA, int TokenTile, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_coeff_head_tile_kernels_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const dim3 base_grid(
        static_cast<unsigned int>((num_heads + HeadsPerCTA - 1) / HeadsPerCTA),
        static_cast<unsigned int>((encoded_len + TokenTile - 1) / TokenTile)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_raw);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_coeff_head_tile_base_kernel<HeadsPerCTA, TokenTile, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            0,
            stream
        >>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                1
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_coeff_head_tile_kernels(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
    const int token_tile = rope_coeff_head_tile_token_tile_from_env();
    TORCH_CHECK(
        rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
        "rope-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
        heads_per_cta
    );
    TORCH_CHECK(
        rope_valid_coeff_head_tile_token_tile(token_tile),
        "rope-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
        token_tile
    );
    TORCH_CHECK(
        num_heads == num_key_value_heads,
        "rope-coeff-head-tile currently supports MHA only: num_heads=",
        num_heads,
        ", num_key_value_heads=",
        num_key_value_heads
    );

    if (heads_per_cta == 1) {
        if (token_tile == 16) {
            launch_rope_coeff_head_tile_kernels_impl<1, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
                num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
            );
            return;
        }
        launch_rope_coeff_head_tile_kernels_impl<1, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }
    if (heads_per_cta == 2) {
        if (token_tile == 16) {
            launch_rope_coeff_head_tile_kernels_impl<2, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
                num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
            );
            return;
        }
        launch_rope_coeff_head_tile_kernels_impl<2, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }
    if (heads_per_cta == 4) {
        if (token_tile == 16) {
            launch_rope_coeff_head_tile_kernels_impl<4, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
                num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
            );
            return;
        }
        launch_rope_coeff_head_tile_kernels_impl<4, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }

    if (token_tile == 16) {
        launch_rope_coeff_head_tile_kernels_impl<8, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }
    launch_rope_coeff_head_tile_kernels_impl<8, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
        payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
        rescue_indices_offsets, rescue_values_offsets,
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
        int4_block_ordinals, int2_block_ordinals,
        q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
        token_positions, current_position_ids, cos, sin, scores,
        hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
        num_token_blocks, num_dim_blocks, rescue_k, stream, base_kernel_ms, rescue_kernel_ms
    );
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_v2_kernels_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    constexpr int WarpsPerCTA = kRopeScoreThreads / 32;
    const int64_t total_pairs = static_cast<int64_t>(num_heads) * encoded_len;
    const dim3 base_grid(static_cast<unsigned int>((total_pairs + WarpsPerCTA - 1) / WarpsPerCTA));
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_raw);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_packed_coeff_head_tile_v2_base_kernel<UseDP4A, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            0,
            stream
        >>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            head_group
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_v2_kernels(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    if (rope_packed_dot_backend_uses_dp4a()) {
        launch_rope_packed_coeff_head_tile_v2_kernels_impl<true, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, base_kernel_ms, rescue_kernel_ms
        );
    } else {
        launch_rope_packed_coeff_head_tile_v2_kernels_impl<false, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, base_kernel_ms, rescue_kernel_ms
        );
    }
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_v2_batch_kernels_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    constexpr int WarpsPerCTA = kRopeScoreThreads / 32;
    const int64_t total_pairs = static_cast<int64_t>(num_heads) * encoded_len;
    const dim3 base_grid(
        static_cast<unsigned int>((total_pairs + WarpsPerCTA - 1) / WarpsPerCTA),
        1u,
        static_cast<unsigned int>(batch_size)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_batch);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_packed_coeff_head_tile_v2_batch_base_kernel<UseDP4A, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            0,
            stream
        >>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            batch_size,
            num_chunks,
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            head_group
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile),
            static_cast<unsigned int>(batch_size)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_batch_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                batch_size,
                num_chunks,
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_v2_batch_kernels(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    if (rope_packed_dot_backend_uses_dp4a()) {
        launch_rope_packed_coeff_head_tile_v2_batch_kernels_impl<true, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, base_kernel_ms, rescue_kernel_ms
        );
    } else {
        launch_rope_packed_coeff_head_tile_v2_batch_kernels_impl<false, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, base_kernel_ms, rescue_kernel_ms
        );
    }
}

template <bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels_impl(
    const torch::Tensor& payload_arena_ptrs,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    constexpr int WarpsPerCTA = kRopeScoreThreads / 32;
    const int64_t total_pairs = static_cast<int64_t>(num_heads) * encoded_len;
    const dim3 base_grid(
        static_cast<unsigned int>((total_pairs + WarpsPerCTA - 1) / WarpsPerCTA),
        1u,
        static_cast<unsigned int>(batch_size)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_batch);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_packed_coeff_head_tile_v2_batch_multi_arena_base_kernel<UseDP4A, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            0,
            stream
        >>>(
            payload_arena_ptrs.data_ptr<int64_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            batch_size,
            num_chunks,
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            head_group
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile),
            static_cast<unsigned int>(batch_size)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_batch_multi_arena_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
                payload_arena_ptrs.data_ptr<int64_t>(),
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                batch_size,
                num_chunks,
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels(
    const torch::Tensor& payload_arena_ptrs,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    if (rope_packed_dot_backend_uses_dp4a()) {
        launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels_impl<true, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, base_kernel_ms, rescue_kernel_ms
        );
    } else {
        launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels_impl<false, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, base_kernel_ms, rescue_kernel_ms
        );
    }
}

template <int HeadsPerCTA, int TokenTile, bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_kernels_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const dim3 base_grid(
        static_cast<unsigned int>((num_heads + HeadsPerCTA - 1) / HeadsPerCTA),
        static_cast<unsigned int>((encoded_len + TokenTile - 1) / TokenTile)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_raw);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    const size_t q_rel_smem_bytes = static_cast<size_t>(HeadsPerCTA) * static_cast<size_t>(TokenTile) * static_cast<size_t>(head_dim) * sizeof(float);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_packed_coeff_head_tile_base_kernel<HeadsPerCTA, TokenTile, UseDP4A, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            q_rel_smem_bytes,
            stream
        >>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            head_group,
            use_pair_shuffle_reduction
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <int HeadsPerCTA, int TokenTile, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_kernels_impl_select_dot(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    if (rope_packed_dot_backend_uses_dp4a()) {
        launch_rope_packed_coeff_head_tile_kernels_impl<HeadsPerCTA, TokenTile, true, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
    } else {
        launch_rope_packed_coeff_head_tile_kernels_impl<HeadsPerCTA, TokenTile, false, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_kernels(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
    const int token_tile = rope_coeff_head_tile_token_tile_from_env();
    TORCH_CHECK(
        rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
        "rope-packed-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
        heads_per_cta
    );
    TORCH_CHECK(
        rope_valid_coeff_head_tile_token_tile(token_tile),
        "rope-packed-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
        token_tile
    );

    if (heads_per_cta == 1) {
        if (token_tile == 16) {
            launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<1, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
                num_token_blocks, num_dim_blocks, rescue_k, head_group,
                use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
            );
            return;
        }
        launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<1, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }
    if (heads_per_cta == 2) {
        if (token_tile == 16) {
            launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<2, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
                num_token_blocks, num_dim_blocks, rescue_k, head_group,
                use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
            );
            return;
        }
        launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<2, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }
    if (heads_per_cta == 4) {
        if (token_tile == 16) {
            launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<4, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
                num_token_blocks, num_dim_blocks, rescue_k, head_group,
                use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
            );
            return;
        }
        launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<4, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }

    if (token_tile == 16) {
        launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<8, 16, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
        return;
    }
    launch_rope_packed_coeff_head_tile_kernels_impl_select_dot<8, 32, OffsetT, PosT, QScalarT, RopeScalarT>(
        payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
        rescue_indices_offsets, rescue_values_offsets,
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
        int4_block_ordinals, int2_block_ordinals,
        q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
        token_positions, current_position_ids, cos, sin, scores,
        hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
        num_token_blocks, num_dim_blocks, rescue_k, head_group,
        use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
    );
}


template <int HeadsPerCTA, int TokenTile, bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_batch_kernels_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const dim3 base_grid(
        static_cast<unsigned int>((num_heads + HeadsPerCTA - 1) / HeadsPerCTA),
        static_cast<unsigned int>((encoded_len + TokenTile - 1) / TokenTile),
        static_cast<unsigned int>(batch_size)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_batch);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    const size_t q_rel_smem_bytes = static_cast<size_t>(HeadsPerCTA) * static_cast<size_t>(TokenTile) * static_cast<size_t>(head_dim) * sizeof(float);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_packed_coeff_head_tile_batch_base_kernel<HeadsPerCTA, TokenTile, UseDP4A, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            q_rel_smem_bytes,
            stream
        >>>(
            payload_arena.data_ptr<uint8_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            batch_size,
            num_chunks,
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            head_group,
            use_pair_shuffle_reduction
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile),
            static_cast<unsigned int>(batch_size)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_batch_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                batch_size,
                num_chunks,
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <int HeadsPerCTA, int TokenTile, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_batch_kernels_impl_select_dot(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    if (rope_packed_dot_backend_uses_dp4a()) {
        launch_rope_packed_coeff_head_tile_batch_kernels_impl<HeadsPerCTA, TokenTile, true, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
    } else {
        launch_rope_packed_coeff_head_tile_batch_kernels_impl<HeadsPerCTA, TokenTile, false, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_batch_kernels(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
    const int token_tile = rope_coeff_head_tile_token_tile_from_env();
    TORCH_CHECK(
        rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
        heads_per_cta
    );
    TORCH_CHECK(
        rope_valid_coeff_head_tile_token_tile(token_tile),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
        token_tile
    );

#define BRW4A2_LAUNCH_ROPE_PACKED_BATCH(HEADS, TOKENS) \
    launch_rope_packed_coeff_head_tile_batch_kernels_impl_select_dot<HEADS, TOKENS, OffsetT, PosT, QScalarT, RopeScalarT>( \
        payload_arena, payload_offsets, token_chunk_indices, token_local_indices, \
        rescue_indices_offsets, rescue_values_offsets, \
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets, \
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets, \
        int4_block_ordinals, int2_block_ordinals, \
        q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered, \
        token_positions, current_position_ids, cos, sin, scores, \
        batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups, \
        num_token_blocks, num_dim_blocks, rescue_k, head_group, \
        use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms \
    )

    if (heads_per_cta == 1) {
        if (token_tile == 16) {
            BRW4A2_LAUNCH_ROPE_PACKED_BATCH(1, 16);
            return;
        }
        BRW4A2_LAUNCH_ROPE_PACKED_BATCH(1, 32);
        return;
    }
    if (heads_per_cta == 2) {
        if (token_tile == 16) {
            BRW4A2_LAUNCH_ROPE_PACKED_BATCH(2, 16);
            return;
        }
        BRW4A2_LAUNCH_ROPE_PACKED_BATCH(2, 32);
        return;
    }
    if (heads_per_cta == 4) {
        if (token_tile == 16) {
            BRW4A2_LAUNCH_ROPE_PACKED_BATCH(4, 16);
            return;
        }
        BRW4A2_LAUNCH_ROPE_PACKED_BATCH(4, 32);
        return;
    }
    if (token_tile == 16) {
        BRW4A2_LAUNCH_ROPE_PACKED_BATCH(8, 16);
        return;
    }
    BRW4A2_LAUNCH_ROPE_PACKED_BATCH(8, 32);
#undef BRW4A2_LAUNCH_ROPE_PACKED_BATCH
}

template <int HeadsPerCTA, int TokenTile, bool UseDP4A, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels_impl(
    const torch::Tensor& payload_arena_ptrs,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const dim3 base_grid(
        static_cast<unsigned int>((num_heads + HeadsPerCTA - 1) / HeadsPerCTA),
        static_cast<unsigned int>((encoded_len + TokenTile - 1) / TokenTile),
        static_cast<unsigned int>(batch_size)
    );
    const QScalarT* q_ptr = rope_tensor_data_ptr<QScalarT>(q_batch);
    const RopeScalarT* cos_ptr = rope_tensor_data_ptr<RopeScalarT>(cos);
    const RopeScalarT* sin_ptr = rope_tensor_data_ptr<RopeScalarT>(sin);
    const size_t q_rel_smem_bytes = static_cast<size_t>(HeadsPerCTA) * static_cast<size_t>(TokenTile) * static_cast<size_t>(head_dim) * sizeof(float);
    auto launch_base_kernel = [&]() {
        score_wk_int4_rope_packed_coeff_head_tile_batch_multi_arena_base_kernel<HeadsPerCTA, TokenTile, UseDP4A, OffsetT, PosT, QScalarT, RopeScalarT><<<
            base_grid,
            kRopeScoreThreads,
            q_rel_smem_bytes,
            stream
        >>>(
            payload_arena_ptrs.data_ptr<int64_t>(),
            payload_offsets.data_ptr<OffsetT>(),
            token_chunk_indices.data_ptr<int32_t>(),
            token_local_indices.data_ptr<int32_t>(),
            int4_scale_offsets.data_ptr<int32_t>(),
            int4_min_offsets.data_ptr<int32_t>(),
            int4_payload_offsets.data_ptr<int32_t>(),
            int2_scale_offsets.data_ptr<int32_t>(),
            int2_min_offsets.data_ptr<int32_t>(),
            int2_payload_offsets.data_ptr<int32_t>(),
            int4_block_ordinals.data_ptr<int32_t>(),
            int2_block_ordinals.data_ptr<int32_t>(),
            wk_q_packed_reordered.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
            wk_qsum_reordered.data_ptr<int>(),
            q_ptr,
            token_positions.data_ptr<PosT>(),
            current_position_ids.data_ptr<PosT>(),
            cos_ptr,
            sin_ptr,
            scores.data_ptr<float>(),
            batch_size,
            num_chunks,
            encoded_len,
            num_heads,
            head_dim,
            num_groups,
            num_token_blocks,
            num_dim_blocks,
            head_group,
            use_pair_shuffle_reduction
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (base_kernel_ms != nullptr) {
        *base_kernel_ms = profile_cuda_section_ms(stream, launch_base_kernel);
    } else {
        launch_base_kernel();
    }

    if (rescue_kernel_ms != nullptr) {
        *rescue_kernel_ms = 0.0;
    }
    if (rescue_k > 0) {
        const dim3 rescue_grid(
            static_cast<unsigned int>(num_heads),
            static_cast<unsigned int>((encoded_len + kRopeScoreTokenTile - 1) / kRopeScoreTokenTile),
            static_cast<unsigned int>(batch_size)
        );
        auto launch_rescue_kernel = [&]() {
            score_wk_int4_rope_rescue_correction_batch_multi_arena_kernel<OffsetT, PosT, QScalarT, RopeScalarT><<<rescue_grid, kRopeScoreTokenTile, 0, stream>>>(
                payload_arena_ptrs.data_ptr<int64_t>(),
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
                wk_q_packed_reordered.data_ptr<uint8_t>(),
                reinterpret_cast<const __half*>(wk_scale_reordered.data_ptr<at::Half>()),
                reinterpret_cast<const __half*>(wk_min_reordered.data_ptr<at::Half>()),
                q_ptr,
                token_positions.data_ptr<PosT>(),
                current_position_ids.data_ptr<PosT>(),
                cos_ptr,
                sin_ptr,
                scores.data_ptr<float>(),
                batch_size,
                num_chunks,
                encoded_len,
                hidden_dim,
                num_heads,
                num_key_value_heads,
                head_dim,
                num_groups,
                num_token_blocks,
                num_dim_blocks,
                rescue_k,
                head_group
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (rescue_kernel_ms != nullptr) {
            *rescue_kernel_ms = profile_cuda_section_ms(stream, launch_rescue_kernel);
        } else {
            launch_rescue_kernel();
        }
    }
}

template <int HeadsPerCTA, int TokenTile, typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels_impl_select_dot(
    const torch::Tensor& payload_arena_ptrs,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    if (rope_packed_dot_backend_uses_dp4a()) {
        launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels_impl<HeadsPerCTA, TokenTile, true, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
    } else {
        launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels_impl<HeadsPerCTA, TokenTile, false, OffsetT, PosT, QScalarT, RopeScalarT>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups,
            num_token_blocks, num_dim_blocks, rescue_k, head_group,
            use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms
        );
    }
}

template <typename OffsetT, typename PosT, typename QScalarT, typename RopeScalarT>
void launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels(
    const torch::Tensor& payload_arena_ptrs,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    bool use_pair_shuffle_reduction,
    cudaStream_t stream,
    double* base_kernel_ms,
    double* rescue_kernel_ms
) {
    const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
    const int token_tile = rope_coeff_head_tile_token_tile_from_env();
    TORCH_CHECK(
        rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
        heads_per_cta
    );
    TORCH_CHECK(
        rope_valid_coeff_head_tile_token_tile(token_tile),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
        token_tile
    );

#define BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(HEADS, TOKENS) \
    launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels_impl_select_dot<HEADS, TOKENS, OffsetT, PosT, QScalarT, RopeScalarT>( \
        payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices, \
        rescue_indices_offsets, rescue_values_offsets, \
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets, \
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets, \
        int4_block_ordinals, int2_block_ordinals, \
        q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered, \
        token_positions, current_position_ids, cos, sin, scores, \
        batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim, num_groups, \
        num_token_blocks, num_dim_blocks, rescue_k, head_group, \
        use_pair_shuffle_reduction, stream, base_kernel_ms, rescue_kernel_ms \
    )

    if (heads_per_cta == 1) {
        if (token_tile == 16) {
            BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(1, 16);
            return;
        }
        BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(1, 32);
        return;
    }
    if (heads_per_cta == 2) {
        if (token_tile == 16) {
            BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(2, 16);
            return;
        }
        BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(2, 32);
        return;
    }
    if (heads_per_cta == 4) {
        if (token_tile == 16) {
            BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(4, 16);
            return;
        }
        BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(4, 32);
        return;
    }
    if (token_tile == 16) {
        BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(8, 16);
        return;
    }
    BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH(8, 32);
#undef BRW4A2_LAUNCH_ROPE_PACKED_MULTI_ARENA_BATCH
}

template <typename OffsetT, typename PosT>
void dispatch_rope_score_batch_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    int64_t rope_score_backend,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    cudaStream_t stream,
    double* native_tile_base_ms,
    double* native_tile_rescue_ms
) {
    TORCH_CHECK(
        rope_backend_uses_packed_coeff_head_tile(rope_score_backend),
        "batched block_rescue_w4a2 RoPE score currently supports only rope-packed-coeff-head-tile, got ",
        rope_score_backend,
        " (",
        rope_backend_name(rope_score_backend),
        ")"
    );
    const bool q_is_half = q_batch.dtype() == torch::kFloat16;
    const bool rope_is_half = cos.dtype() == torch::kFloat16;
    if (rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)) {
        if (q_is_half && rope_is_half) {
            launch_rope_packed_coeff_head_tile_v2_batch_kernels<OffsetT, PosT, __half, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (q_is_half && !rope_is_half) {
            launch_rope_packed_coeff_head_tile_v2_batch_kernels<OffsetT, PosT, __half, float>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (!q_is_half && rope_is_half) {
            launch_rope_packed_coeff_head_tile_v2_batch_kernels<OffsetT, PosT, float, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        launch_rope_packed_coeff_head_tile_v2_batch_kernels<OffsetT, PosT, float, float>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (q_is_half && rope_is_half) {
        launch_rope_packed_coeff_head_tile_batch_kernels<OffsetT, PosT, __half, __half>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (q_is_half && !rope_is_half) {
        launch_rope_packed_coeff_head_tile_batch_kernels<OffsetT, PosT, __half, float>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (!q_is_half && rope_is_half) {
        launch_rope_packed_coeff_head_tile_batch_kernels<OffsetT, PosT, float, __half>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    launch_rope_packed_coeff_head_tile_batch_kernels<OffsetT, PosT, float, float>(
        payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
        rescue_indices_offsets, rescue_values_offsets,
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
        int4_block_ordinals, int2_block_ordinals,
        q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
        token_positions, current_position_ids, cos, sin, scores,
        batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
        num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
        rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
        stream, native_tile_base_ms, native_tile_rescue_ms
    );
}

template <typename OffsetT, typename PosT>
void dispatch_rope_score_batch_multi_arena_impl(
    const torch::Tensor& payload_arena_ptrs,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_batch,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int batch_size,
    int num_chunks,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    int64_t rope_score_backend,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    cudaStream_t stream,
    double* native_tile_base_ms,
    double* native_tile_rescue_ms
) {
    TORCH_CHECK(
        rope_backend_uses_packed_coeff_head_tile(rope_score_backend),
        "multi-arena batched block_rescue_w4a2 RoPE score currently supports only rope-packed-coeff-head-tile, got ",
        rope_score_backend,
        " (",
        rope_backend_name(rope_score_backend),
        ")"
    );
    const bool q_is_half = q_batch.dtype() == torch::kFloat16;
    const bool rope_is_half = cos.dtype() == torch::kFloat16;
    if (rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)) {
        if (q_is_half && rope_is_half) {
            launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels<OffsetT, PosT, __half, __half>(
                payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (q_is_half && !rope_is_half) {
            launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels<OffsetT, PosT, __half, float>(
                payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (!q_is_half && rope_is_half) {
            launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels<OffsetT, PosT, float, __half>(
                payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        launch_rope_packed_coeff_head_tile_v2_batch_multi_arena_kernels<OffsetT, PosT, float, float>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (q_is_half && rope_is_half) {
        launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels<OffsetT, PosT, __half, __half>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (q_is_half && !rope_is_half) {
        launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels<OffsetT, PosT, __half, float>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (!q_is_half && rope_is_half) {
        launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels<OffsetT, PosT, float, __half>(
            payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    launch_rope_packed_coeff_head_tile_batch_multi_arena_kernels<OffsetT, PosT, float, float>(
        payload_arena_ptrs, payload_offsets, token_chunk_indices, token_local_indices,
        rescue_indices_offsets, rescue_values_offsets,
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
        int4_block_ordinals, int2_block_ordinals,
        q_batch, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
        token_positions, current_position_ids, cos, sin, scores,
        batch_size, num_chunks, hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
        num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
        rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
        stream, native_tile_base_ms, native_tile_rescue_ms
    );
}

template <typename OffsetT, typename PosT>
void dispatch_rope_score_impl(
    const torch::Tensor& payload_arena,
    const torch::Tensor& payload_offsets,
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
    const torch::Tensor& q_raw,
    const torch::Tensor& wk_q_packed,
    const torch::Tensor& wk_scale,
    const torch::Tensor& wk_min,
    const torch::Tensor& token_positions,
    const torch::Tensor& current_position_ids,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& scores,
    int hidden_dim,
    int encoded_len,
    int num_heads,
    int num_key_value_heads,
    int head_dim,
    int wk_group_size,
    int num_groups,
    int num_token_blocks,
    int num_dim_blocks,
    int rescue_k,
    int head_group,
    int64_t rope_score_backend,
    const torch::Tensor& wk_q_packed_reordered,
    const torch::Tensor& wk_scale_reordered,
    const torch::Tensor& wk_min_reordered,
    const torch::Tensor& wk_qsum_reordered,
    cudaStream_t stream,
    double* native_tile_base_ms,
    double* native_tile_rescue_ms
) {
    const bool q_is_half = q_raw.dtype() == torch::kFloat16;
    const bool rope_is_half = cos.dtype() == torch::kFloat16;
    if (rope_backend_uses_reference_path(rope_score_backend)) {
        if (q_is_half && rope_is_half) {
            launch_reference_rope_score_kernel<OffsetT, PosT, __half, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed, wk_scale, wk_min,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                wk_group_size, num_groups, num_token_blocks, num_dim_blocks, rescue_k, stream
            );
            return;
        }
        if (q_is_half && !rope_is_half) {
            launch_reference_rope_score_kernel<OffsetT, PosT, __half, float>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed, wk_scale, wk_min,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                wk_group_size, num_groups, num_token_blocks, num_dim_blocks, rescue_k, stream
            );
            return;
        }
        if (!q_is_half && rope_is_half) {
            launch_reference_rope_score_kernel<OffsetT, PosT, float, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed, wk_scale, wk_min,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                wk_group_size, num_groups, num_token_blocks, num_dim_blocks, rescue_k, stream
            );
            return;
        }
        launch_reference_rope_score_kernel<OffsetT, PosT, float, float>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed, wk_scale, wk_min,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            wk_group_size, num_groups, num_token_blocks, num_dim_blocks, rescue_k, stream
        );
        return;
    }

    if (rope_backend_uses_kvhead_tile(rope_score_backend)) {
        if (q_is_half && rope_is_half) {
            launch_native_tile_rope_score_kernels<OffsetT, PosT, __half, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                encoded_len, hidden_dim, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (q_is_half && !rope_is_half) {
            launch_native_tile_rope_score_kernels<OffsetT, PosT, __half, float>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                encoded_len, hidden_dim, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (!q_is_half && rope_is_half) {
            launch_native_tile_rope_score_kernels<OffsetT, PosT, float, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                encoded_len, hidden_dim, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        launch_native_tile_rope_score_kernels<OffsetT, PosT, float, float>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            encoded_len, hidden_dim, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }

    TORCH_CHECK(
        rope_backend_uses_coeff_head_tile(rope_score_backend)
            || rope_backend_uses_packed_coeff_head_tile(rope_score_backend),
        "unsupported block_rescue_w4a2 RoPE score backend in dispatch: ",
        rope_score_backend,
        " (",
        rope_backend_name(rope_score_backend),
        ")"
    );
    if (rope_backend_uses_packed_coeff_head_tile(rope_score_backend)) {
        if (rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)) {
            if (q_is_half && rope_is_half) {
                launch_rope_packed_coeff_head_tile_v2_kernels<OffsetT, PosT, __half, __half>(
                    payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                    rescue_indices_offsets, rescue_values_offsets,
                    int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                    int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                    int4_block_ordinals, int2_block_ordinals,
                    q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                    token_positions, current_position_ids, cos, sin, scores,
                    hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                    num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                    stream, native_tile_base_ms, native_tile_rescue_ms
                );
                return;
            }
            if (q_is_half && !rope_is_half) {
                launch_rope_packed_coeff_head_tile_v2_kernels<OffsetT, PosT, __half, float>(
                    payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                    rescue_indices_offsets, rescue_values_offsets,
                    int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                    int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                    int4_block_ordinals, int2_block_ordinals,
                    q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                    token_positions, current_position_ids, cos, sin, scores,
                    hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                    num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                    stream, native_tile_base_ms, native_tile_rescue_ms
                );
                return;
            }
            if (!q_is_half && rope_is_half) {
                launch_rope_packed_coeff_head_tile_v2_kernels<OffsetT, PosT, float, __half>(
                    payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                    rescue_indices_offsets, rescue_values_offsets,
                    int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                    int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                    int4_block_ordinals, int2_block_ordinals,
                    q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                    token_positions, current_position_ids, cos, sin, scores,
                    hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                    num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                    stream, native_tile_base_ms, native_tile_rescue_ms
                );
                return;
            }
            launch_rope_packed_coeff_head_tile_v2_kernels<OffsetT, PosT, float, float>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (q_is_half && rope_is_half) {
            launch_rope_packed_coeff_head_tile_kernels<OffsetT, PosT, __half, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (q_is_half && !rope_is_half) {
            launch_rope_packed_coeff_head_tile_kernels<OffsetT, PosT, __half, float>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        if (!q_is_half && rope_is_half) {
            launch_rope_packed_coeff_head_tile_kernels<OffsetT, PosT, float, __half>(
                payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
                rescue_indices_offsets, rescue_values_offsets,
                int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
                int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
                int4_block_ordinals, int2_block_ordinals,
                q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
                token_positions, current_position_ids, cos, sin, scores,
                hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
                num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
                rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
                stream, native_tile_base_ms, native_tile_rescue_ms
            );
            return;
        }
        launch_rope_packed_coeff_head_tile_kernels<OffsetT, PosT, float, float>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered, wk_qsum_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k, head_group,
            rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend),
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (q_is_half && rope_is_half) {
        launch_rope_coeff_head_tile_kernels<OffsetT, PosT, __half, __half>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k,
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (q_is_half && !rope_is_half) {
        launch_rope_coeff_head_tile_kernels<OffsetT, PosT, __half, float>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k,
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    if (!q_is_half && rope_is_half) {
        launch_rope_coeff_head_tile_kernels<OffsetT, PosT, float, __half>(
            payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
            rescue_indices_offsets, rescue_values_offsets,
            int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
            int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
            int4_block_ordinals, int2_block_ordinals,
            q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
            token_positions, current_position_ids, cos, sin, scores,
            hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
            num_groups, num_token_blocks, num_dim_blocks, rescue_k,
            stream, native_tile_base_ms, native_tile_rescue_ms
        );
        return;
    }
    launch_rope_coeff_head_tile_kernels<OffsetT, PosT, float, float>(
        payload_arena, payload_offsets, token_chunk_indices, token_local_indices,
        rescue_indices_offsets, rescue_values_offsets,
        int4_scale_offsets, int4_min_offsets, int4_payload_offsets,
        int2_scale_offsets, int2_min_offsets, int2_payload_offsets,
        int4_block_ordinals, int2_block_ordinals,
        q_raw, wk_q_packed_reordered, wk_scale_reordered, wk_min_reordered,
        token_positions, current_position_ids, cos, sin, scores,
        hidden_dim, encoded_len, num_heads, num_key_value_heads, head_dim,
        num_groups, num_token_blocks, num_dim_blocks, rescue_k,
        stream, native_tile_base_ms, native_tile_rescue_ms
    );
}



__global__ void rope_packed_dot_compare_kernel(
    const uint8_t* __restrict__ hidden_rows,
    const uint8_t* __restrict__ wk_group_bases,
    const int32_t* __restrict__ out_dims,
    int32_t* __restrict__ out,
    int num_cases,
    int head_dim,
    int mode
) {
    const int case_idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (case_idx >= num_cases) {
        return;
    }
    const uint8_t* hidden_row = hidden_rows + static_cast<int64_t>(case_idx) * kRopePackedHiddenRowBytes;
    const uint8_t* wk_group_base =
        wk_group_bases + static_cast<int64_t>(case_idx) * kRopePackedHiddenRowBytes * head_dim;
    const int out_dim = static_cast<int>(out_dims[case_idx]);
    const int scalar_dot = mode == 1
        ? rope_hot_packed_dot_from_shared(hidden_row, wk_group_base, head_dim, out_dim)
        : rope_cold_packed_dot_from_shared(hidden_row, wk_group_base, head_dim, out_dim);
    const int dp4a_dot = mode == 1
        ? rope_hot_packed_dot_from_shared_dp4a(hidden_row, wk_group_base, head_dim, out_dim)
        : rope_cold_packed_dot_from_shared_dp4a(hidden_row, wk_group_base, head_dim, out_dim);
    out[static_cast<int64_t>(case_idx) * 2] = scalar_dot;
    out[static_cast<int64_t>(case_idx) * 2 + 1] = dp4a_dot;
}

}  // namespace

torch::Tensor block_rescue_w4a2_debug_rope_packed_dot_compare_cuda(
    torch::Tensor hidden_rows,
    torch::Tensor wk_group_bases,
    torch::Tensor out_dims,
    int64_t mode
) {
    BRW4A2_CHECK_CUDA(hidden_rows);
    BRW4A2_CHECK_CUDA(wk_group_bases);
    BRW4A2_CHECK_CUDA(out_dims);
    BRW4A2_CHECK_CONTIGUOUS(hidden_rows);
    BRW4A2_CHECK_CONTIGUOUS(wk_group_bases);
    BRW4A2_CHECK_CONTIGUOUS(out_dims);
    BRW4A2_CHECK_DTYPE(hidden_rows, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(wk_group_bases, torch::kUInt8);
    BRW4A2_CHECK_DTYPE(out_dims, torch::kInt32);
    TORCH_CHECK(mode == 1 || mode == 2, "mode must be 1 (hot INT4) or 2 (cold INT2), got ", mode);
    TORCH_CHECK(hidden_rows.dim() == 2, "hidden_rows must be [num_cases, 32]");
    TORCH_CHECK(wk_group_bases.dim() == 3, "wk_group_bases must be [num_cases, 32, head_dim]");
    TORCH_CHECK(out_dims.dim() == 1, "out_dims must be [num_cases]");
    const int64_t num_cases = hidden_rows.size(0);
    TORCH_CHECK(num_cases <= 2147483647LL, "too many debug cases: ", num_cases);
    TORCH_CHECK(hidden_rows.size(1) == kRopePackedHiddenRowBytes, "hidden_rows second dim must be 32 packed bytes");
    TORCH_CHECK(wk_group_bases.size(0) == num_cases, "wk_group_bases case dim mismatch");
    TORCH_CHECK(wk_group_bases.size(1) == kRopePackedHiddenRowBytes, "wk_group_bases second dim must be 32 W_K packed bytes");
    TORCH_CHECK(wk_group_bases.size(2) > 0, "wk_group_bases head_dim must be positive");
    TORCH_CHECK(out_dims.numel() == num_cases, "out_dims length mismatch");
    TORCH_CHECK(
        hidden_rows.get_device() == wk_group_bases.get_device() && hidden_rows.get_device() == out_dims.get_device(),
        "hidden_rows, wk_group_bases, and out_dims must be on the same CUDA device"
    );

    auto out = torch::empty(
        {num_cases, 2},
        torch::TensorOptions().device(hidden_rows.device()).dtype(torch::kInt32)
    );
    if (num_cases == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(hidden_rows.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hidden_rows.get_device());
    const int threads = 128;
    const int blocks = static_cast<int>((num_cases + threads - 1) / threads);
    rope_packed_dot_compare_kernel<<<blocks, threads, 0, stream>>>(
        hidden_rows.data_ptr<uint8_t>(),
        wk_group_bases.data_ptr<uint8_t>(),
        out_dims.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(),
        static_cast<int>(num_cases),
        static_cast<int>(wk_group_bases.size(2)),
        static_cast<int>(mode)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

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
) {
    const auto total_start = std::chrono::steady_clock::now();
    const bool validate_positions = rope_position_validation_enabled();
    const int64_t head_group = num_heads / std::max<int64_t>(num_key_value_heads, 1);
    if (timing_breakdown != nullptr) {
        timing_breakdown->block_w4a2_rope_score_backend = rope_score_backend;
    }

    const auto validate_start = std::chrono::steady_clock::now();
    validate_rope_score_args(
        q_raw,
        token_positions,
        current_position_ids,
        cos,
        sin,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        validate_positions
    );
    const int64_t out_dim = num_key_value_heads * head_dim;
    validate_ds_int4_projection_args(wk_q_packed, wk_scale, wk_min, hidden_dim, out_dim, wk_group_size);
    validate_rope_score_device_args(
        payload_arena,
        q_raw,
        token_positions,
        current_position_ids,
        cos,
        sin,
        wk_q_packed,
        wk_scale,
        wk_min
    );
    TORCH_CHECK(
        rope_score_backend == static_cast<int64_t>(kRopeScoreBackendReferenceQHead)
            || rope_score_backend == static_cast<int64_t>(kRopeScoreBackendKvHeadTile)
            || rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopeCoeffReference)
            || rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopeCoeffHeadTile)
            || rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
            || rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2)
            || rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2B),
        "unsupported block_rescue_w4a2 RoPE score backend: ",
        rope_score_backend,
        " (",
        rope_backend_name(rope_score_backend),
        ")"
    );
    if (rope_backend_uses_kvhead_tile(rope_score_backend)) {
        TORCH_CHECK(
            rope_supported_head_group(head_group),
            "kvhead-tile RoPE score backend supports head_group in {1,2,4,8}, got ",
            head_group
        );
        validate_rope_reordered_wk_args(
            payload_arena,
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            hidden_dim,
            num_key_value_heads,
            head_dim,
            wk_group_size
        );
    } else if (rope_backend_uses_coeff_head_tile(rope_score_backend)) {
        const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
        const int token_tile = rope_coeff_head_tile_token_tile_from_env();
        TORCH_CHECK(
            rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
            "rope-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
            heads_per_cta
        );
        TORCH_CHECK(
            rope_valid_coeff_head_tile_token_tile(token_tile),
            "rope-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
            token_tile
        );
        TORCH_CHECK(
            num_heads == num_key_value_heads,
            "rope-coeff-head-tile currently supports MHA only: num_heads=",
            num_heads,
            ", num_key_value_heads=",
            num_key_value_heads
        );
        validate_rope_reordered_wk_args(
            payload_arena,
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            hidden_dim,
            num_key_value_heads,
            head_dim,
            wk_group_size
        );
    } else if (rope_backend_uses_packed_coeff_head_tile(rope_score_backend)) {
        const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
        const int token_tile = rope_coeff_head_tile_token_tile_from_env();
        TORCH_CHECK(
            rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
            "rope-packed-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
            heads_per_cta
        );
        TORCH_CHECK(
            rope_valid_coeff_head_tile_token_tile(token_tile),
            "rope-packed-coeff-head-tile requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
            token_tile
        );
        TORCH_CHECK(
            hidden_dim % kBlockSize == 0,
            "rope-packed-coeff-head-tile requires hidden_dim divisible by 64, got hidden_dim=",
            hidden_dim
        );
        TORCH_CHECK(
            wk_group_size == kBlockSize,
            "rope-packed-coeff-head-tile requires wk_group_size == 64, got wk_group_size=",
            wk_group_size
        );
        TORCH_CHECK(
            num_heads % num_key_value_heads == 0,
            "rope-packed-coeff-head-tile requires num_heads divisible by num_key_value_heads: num_heads=",
            num_heads,
            ", num_key_value_heads=",
            num_key_value_heads
        );
        TORCH_CHECK(
            head_group > 0,
            "rope-packed-coeff-head-tile requires head_group > 0, got head_group=",
            head_group
        );
        validate_rope_reordered_wk_args(
            payload_arena,
            wk_q_packed_reordered,
            wk_scale_reordered,
            wk_min_reordered,
            hidden_dim,
            num_key_value_heads,
            head_dim,
            wk_group_size
        );
        validate_rope_reordered_wk_qsum_args(
            payload_arena,
            wk_qsum_reordered,
            hidden_dim,
            num_key_value_heads,
            head_dim,
            wk_group_size
        );
    }
    if (timing_breakdown != nullptr) {
        timing_breakdown->score_validate_ms = duration_ms_since(validate_start);
    }

    auto scores = torch::empty(
        {num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );
    if (encoded_len == 0) {
        if (timing_breakdown != nullptr) {
            timing_breakdown->score_total_ms = duration_ms_since(total_start);
        }
        return scores;
    }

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

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const int num_groups = static_cast<int>(hidden_dim / wk_group_size);
    TORCH_CHECK(rescue_k >= 0, "[BlockW4A2RoPE] rescue_k must be non-negative, got ", rescue_k);
    const int64_t inferred_rescue_k = infer_rope_score_rescue_k(
        rescue_indices_offsets,
        rescue_values_offsets,
        chunk_tokens
    );
    TORCH_CHECK(
        inferred_rescue_k == rescue_k,
        "[BlockW4A2RoPE] rescue_k mismatch: passed=",
        rescue_k,
        ", inferred_from_payload=",
        inferred_rescue_k,
        ", outlier_k is not rescue_k"
    );
    const int rescue_count = static_cast<int>(rescue_k);

    double native_tile_base_ms = 0.0;
    double native_tile_rescue_ms = 0.0;
    auto launch_impl = [&]() {
        if (token_positions.scalar_type() == at::kLong) {
            BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
                dispatch_rope_score_impl<OffsetT, int64_t>(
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
                    q_raw,
                    wk_q_packed,
                    wk_scale,
                    wk_min,
                    token_positions,
                    current_position_ids,
                    cos,
                    sin,
                    scores,
                    static_cast<int>(hidden_dim),
                    static_cast<int>(encoded_len),
                    static_cast<int>(num_heads),
                    static_cast<int>(num_key_value_heads),
                    static_cast<int>(head_dim),
                    static_cast<int>(wk_group_size),
                    num_groups,
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    rescue_count,
                    static_cast<int>(head_group),
                    rope_score_backend,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    stream,
                    timing_breakdown != nullptr && rope_backend_uses_tiled_backend(rope_score_backend) ? &native_tile_base_ms : nullptr,
                    timing_breakdown != nullptr && rope_backend_uses_tiled_backend(rope_score_backend) ? &native_tile_rescue_ms : nullptr
                );
            });
        } else {
            BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
                dispatch_rope_score_impl<OffsetT, int32_t>(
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
                    q_raw,
                    wk_q_packed,
                    wk_scale,
                    wk_min,
                    token_positions,
                    current_position_ids,
                    cos,
                    sin,
                    scores,
                    static_cast<int>(hidden_dim),
                    static_cast<int>(encoded_len),
                    static_cast<int>(num_heads),
                    static_cast<int>(num_key_value_heads),
                    static_cast<int>(head_dim),
                    static_cast<int>(wk_group_size),
                    num_groups,
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    rescue_count,
                    static_cast<int>(head_group),
                    rope_score_backend,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    stream,
                    timing_breakdown != nullptr && rope_backend_uses_tiled_backend(rope_score_backend) ? &native_tile_base_ms : nullptr,
                    timing_breakdown != nullptr && rope_backend_uses_tiled_backend(rope_score_backend) ? &native_tile_rescue_ms : nullptr
                );
            });
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (timing_breakdown == nullptr) {
        launch_impl();
        if (softmax_scale != 1.0) {
            scores = scores.mul(static_cast<float>(softmax_scale));
        }
        return scores;
    }

    if (rope_backend_uses_tiled_backend(rope_score_backend)) {
        // Tiled RoPE score backends keep q/cos/sin in their original dtype and fuse tile decode + W_K projection.
        // There is no separate q_rope prepare kernel in these implementations.
        timing_breakdown->q_rope_prepare_ms = 0.0;
        timing_breakdown->hidden_tile_decode_ms = 0.0;
    }

    double kernel_ms = 0.0;
    if (rope_backend_uses_tiled_backend(rope_score_backend)) {
        launch_impl();
        kernel_ms = native_tile_base_ms + native_tile_rescue_ms;
        timing_breakdown->wk_dequant_or_tile_ms = native_tile_base_ms;
        timing_breakdown->hidden_tile_decode_ms = native_tile_base_ms;
        timing_breakdown->rescue_correction_ms = native_tile_rescue_ms;
    } else {
        kernel_ms = profile_cuda_section_ms(stream, launch_impl);
    }
    double scale_ms = 0.0;
    if (softmax_scale != 1.0) {
        scale_ms = profile_cuda_section_ms(stream, [&]() {
            scores = scores.mul(static_cast<float>(softmax_scale));
        });
    }
    if (rope_backend_uses_reference_path(rope_score_backend)) {
        if (rope_score_backend == static_cast<int64_t>(kRopeScoreBackendRopeCoeffReference)) {
            timing_breakdown->block_w4a2_rope_score_rope_coeff_reference_ms += kernel_ms + scale_ms;
        } else {
            timing_breakdown->block_w4a2_rope_score_reference_qhead_ms += kernel_ms + scale_ms;
        }
    } else if (rope_backend_uses_packed_coeff_head_tile(rope_score_backend)) {
        if (rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)) {
            timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms += kernel_ms + scale_ms;
        } else if (rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend)) {
            timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms += kernel_ms + scale_ms;
        } else {
            timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_ms += kernel_ms + scale_ms;
        }
    } else if (rope_backend_uses_coeff_head_tile(rope_score_backend)) {
        timing_breakdown->block_w4a2_rope_score_rope_coeff_head_tile_ms += kernel_ms + scale_ms;
    } else {
        timing_breakdown->block_w4a2_rope_score_kvhead_tile_ms += kernel_ms + scale_ms;
    }
    timing_breakdown->score_total_ms = duration_ms_since(total_start);
    return scores;
}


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
) {
    const auto total_start = std::chrono::steady_clock::now();
    const bool validate_positions = rope_position_validation_enabled();
    const int64_t head_group = num_heads / std::max<int64_t>(num_key_value_heads, 1);
    if (timing_breakdown != nullptr) {
        timing_breakdown->block_w4a2_rope_score_backend = rope_score_backend;
    }

    const auto validate_start = std::chrono::steady_clock::now();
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
    validate_rope_score_batch_args(
        q_batch,
        token_positions,
        current_position_ids,
        cos,
        sin,
        meta.batch_size,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        validate_positions
    );
    const int64_t out_dim = num_key_value_heads * head_dim;
    validate_ds_int4_projection_args(wk_q_packed, wk_scale, wk_min, hidden_dim, out_dim, wk_group_size);
    validate_rope_score_device_args(
        payload_arena,
        q_batch,
        token_positions,
        current_position_ids,
        cos,
        sin,
        wk_q_packed,
        wk_scale,
        wk_min
    );
    TORCH_CHECK(
        rope_backend_uses_packed_coeff_head_tile(rope_score_backend),
        "batched block_rescue_w4a2 RoPE score currently supports only rope-packed-coeff-head-tile family, got ",
        rope_score_backend,
        " (",
        rope_backend_name(rope_score_backend),
        ")"
    );
    const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
    const int token_tile = rope_coeff_head_tile_token_tile_from_env();
    TORCH_CHECK(
        rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
        heads_per_cta
    );
    TORCH_CHECK(
        rope_valid_coeff_head_tile_token_tile(token_tile),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
        token_tile
    );
    TORCH_CHECK(
        hidden_dim % kBlockSize == 0,
        "rope-packed-coeff-head-tile batch requires hidden_dim divisible by 64, got hidden_dim=",
        hidden_dim
    );
    TORCH_CHECK(
        wk_group_size == kBlockSize,
        "rope-packed-coeff-head-tile batch requires wk_group_size == 64, got wk_group_size=",
        wk_group_size
    );
    TORCH_CHECK(
        num_heads % num_key_value_heads == 0,
        "rope-packed-coeff-head-tile batch requires num_heads divisible by num_key_value_heads: num_heads=",
        num_heads,
        ", num_key_value_heads=",
        num_key_value_heads
    );
    TORCH_CHECK(
        head_group > 0,
        "rope-packed-coeff-head-tile batch requires head_group > 0, got head_group=",
        head_group
    );
    TORCH_CHECK(
        meta.batch_size <= 65535,
        "rope-packed-coeff-head-tile batch launch supports batch_size <= 65535, got ",
        meta.batch_size
    );
    validate_rope_reordered_wk_args(
        payload_arena,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        hidden_dim,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );
    validate_rope_reordered_wk_qsum_args(
        payload_arena,
        wk_qsum_reordered,
        hidden_dim,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );
    if (timing_breakdown != nullptr) {
        timing_breakdown->score_validate_ms = duration_ms_since(validate_start);
    }

    auto scores = torch::empty(
        {meta.batch_size, num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena.get_device());
    const int num_groups = static_cast<int>(hidden_dim / wk_group_size);
    TORCH_CHECK(rescue_k >= 0, "[BlockW4A2RoPEBatch] rescue_k must be non-negative, got ", rescue_k);
    const int64_t inferred_rescue_k = infer_rope_score_rescue_k_batch(
        rescue_indices_offsets,
        rescue_values_offsets,
        chunk_tokens
    );
    TORCH_CHECK(
        inferred_rescue_k == rescue_k,
        "[BlockW4A2RoPEBatch] rescue_k mismatch: passed=",
        rescue_k,
        ", inferred_from_payload=",
        inferred_rescue_k,
        ", outlier_k is not rescue_k"
    );
    const int rescue_count = static_cast<int>(rescue_k);

    double native_tile_base_ms = 0.0;
    double native_tile_rescue_ms = 0.0;
    auto launch_impl = [&]() {
        if (token_positions.scalar_type() == at::kLong) {
            BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
                dispatch_rope_score_batch_impl<OffsetT, int64_t>(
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
                    q_batch,
                    token_positions,
                    current_position_ids,
                    cos,
                    sin,
                    scores,
                    meta.batch_size,
                    meta.num_chunks,
                    static_cast<int>(hidden_dim),
                    static_cast<int>(encoded_len),
                    static_cast<int>(num_heads),
                    static_cast<int>(num_key_value_heads),
                    static_cast<int>(head_dim),
                    num_groups,
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    rescue_count,
                    static_cast<int>(head_group),
                    rope_score_backend,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    stream,
                    timing_breakdown != nullptr ? &native_tile_base_ms : nullptr,
                    timing_breakdown != nullptr ? &native_tile_rescue_ms : nullptr
                );
            });
        } else {
            BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
                dispatch_rope_score_batch_impl<OffsetT, int32_t>(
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
                    q_batch,
                    token_positions,
                    current_position_ids,
                    cos,
                    sin,
                    scores,
                    meta.batch_size,
                    meta.num_chunks,
                    static_cast<int>(hidden_dim),
                    static_cast<int>(encoded_len),
                    static_cast<int>(num_heads),
                    static_cast<int>(num_key_value_heads),
                    static_cast<int>(head_dim),
                    num_groups,
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    rescue_count,
                    static_cast<int>(head_group),
                    rope_score_backend,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    stream,
                    timing_breakdown != nullptr ? &native_tile_base_ms : nullptr,
                    timing_breakdown != nullptr ? &native_tile_rescue_ms : nullptr
                );
            });
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (timing_breakdown == nullptr) {
        launch_impl();
        if (softmax_scale != 1.0) {
            scores = scores.mul(static_cast<float>(softmax_scale));
        }
        return scores;
    }

    timing_breakdown->q_rope_prepare_ms = 0.0;
    timing_breakdown->hidden_tile_decode_ms = 0.0;
    launch_impl();
    const double kernel_ms = native_tile_base_ms + native_tile_rescue_ms;
    timing_breakdown->wk_dequant_or_tile_ms = native_tile_base_ms;
    timing_breakdown->hidden_tile_decode_ms = native_tile_base_ms;
    timing_breakdown->rescue_correction_ms = native_tile_rescue_ms;
    double scale_ms = 0.0;
    if (softmax_scale != 1.0) {
        scale_ms = profile_cuda_section_ms(stream, [&]() {
            scores = scores.mul(static_cast<float>(softmax_scale));
        });
    }
    if (rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)) {
        timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms += kernel_ms + scale_ms;
    } else if (rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend)) {
        timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms += kernel_ms + scale_ms;
    } else {
        timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_ms += kernel_ms + scale_ms;
    }
    timing_breakdown->score_total_ms = duration_ms_since(total_start);
    return scores;
}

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
) {
    const auto total_start = std::chrono::steady_clock::now();
    const bool validate_positions = rope_position_validation_enabled();
    const int64_t head_group = num_heads / std::max<int64_t>(num_key_value_heads, 1);
    if (timing_breakdown != nullptr) {
        timing_breakdown->block_w4a2_rope_score_backend = rope_score_backend;
    }

    const auto validate_start = std::chrono::steady_clock::now();
    BRW4A2_CHECK_CUDA(payload_arena_ptrs);
    BRW4A2_CHECK_CONTIGUOUS(payload_arena_ptrs);
    BRW4A2_CHECK_DTYPE(payload_arena_ptrs, torch::kInt64);
    TORCH_CHECK(payload_arena_ptrs.dim() == 1, "payload_arena_ptrs must be [batch_size]");
    const auto meta = validate_block_rescue_metadata_batch_shape_args(
        payload_arena_ptrs,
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
    TORCH_CHECK(
        payload_arena_ptrs.numel() == meta.batch_size,
        "payload_arena_ptrs length must match metadata batch_size: payload_arena_ptrs=",
        payload_arena_ptrs.numel(),
        ", batch_size=",
        meta.batch_size
    );
    validate_rope_score_batch_args(
        q_batch,
        token_positions,
        current_position_ids,
        cos,
        sin,
        meta.batch_size,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        validate_positions
    );
    const int64_t out_dim = num_key_value_heads * head_dim;
    validate_ds_int4_projection_args(wk_q_packed, wk_scale, wk_min, hidden_dim, out_dim, wk_group_size);
    validate_rope_score_device_anchor_args(
        payload_arena_ptrs,
        q_batch,
        token_positions,
        current_position_ids,
        cos,
        sin,
        wk_q_packed,
        wk_scale,
        wk_min
    );
    TORCH_CHECK(
        rope_backend_uses_packed_coeff_head_tile(rope_score_backend),
        "batched block_rescue_w4a2 RoPE score currently supports only rope-packed-coeff-head-tile family, got ",
        rope_score_backend,
        " (",
        rope_backend_name(rope_score_backend),
        ")"
    );
    const int heads_per_cta = rope_coeff_head_tile_heads_per_cta_from_env();
    const int token_tile = rope_coeff_head_tile_token_tile_from_env();
    TORCH_CHECK(
        rope_valid_coeff_head_tile_heads_per_cta(heads_per_cta),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_HEADS_PER_CTA in {1,2,4,8}, got ",
        heads_per_cta
    );
    TORCH_CHECK(
        rope_valid_coeff_head_tile_token_tile(token_tile),
        "rope-packed-coeff-head-tile batch requires HS_BLOCK_W4A2_ROPE_COEFF_TOKEN_TILE in {16,32}, got ",
        token_tile
    );
    TORCH_CHECK(
        hidden_dim % kBlockSize == 0,
        "rope-packed-coeff-head-tile batch requires hidden_dim divisible by 64, got hidden_dim=",
        hidden_dim
    );
    TORCH_CHECK(
        wk_group_size == kBlockSize,
        "rope-packed-coeff-head-tile batch requires wk_group_size == 64, got wk_group_size=",
        wk_group_size
    );
    TORCH_CHECK(
        num_heads % num_key_value_heads == 0,
        "rope-packed-coeff-head-tile batch requires num_heads divisible by num_key_value_heads: num_heads=",
        num_heads,
        ", num_key_value_heads=",
        num_key_value_heads
    );
    TORCH_CHECK(
        head_group > 0,
        "rope-packed-coeff-head-tile batch requires head_group > 0, got head_group=",
        head_group
    );
    TORCH_CHECK(
        meta.batch_size <= 65535,
        "rope-packed-coeff-head-tile batch launch supports batch_size <= 65535, got ",
        meta.batch_size
    );
    validate_rope_reordered_wk_args(
        payload_arena_ptrs,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        hidden_dim,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );
    validate_rope_reordered_wk_qsum_args(
        payload_arena_ptrs,
        wk_qsum_reordered,
        hidden_dim,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );
    if (timing_breakdown != nullptr) {
        timing_breakdown->score_validate_ms = duration_ms_since(validate_start);
    }

    auto scores = torch::empty(
        {meta.batch_size, num_heads, encoded_len},
        torch::TensorOptions().device(payload_arena_ptrs.device()).dtype(torch::kFloat32)
    );

    const c10::cuda::CUDAGuard device_guard(payload_arena_ptrs.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(payload_arena_ptrs.get_device());
    const int num_groups = static_cast<int>(hidden_dim / wk_group_size);
    TORCH_CHECK(rescue_k >= 0, "[BlockW4A2RoPEBatchMultiArena] rescue_k must be non-negative, got ", rescue_k);
    const int64_t inferred_rescue_k = infer_rope_score_rescue_k_batch(
        rescue_indices_offsets,
        rescue_values_offsets,
        chunk_tokens
    );
    TORCH_CHECK(
        inferred_rescue_k == rescue_k,
        "[BlockW4A2RoPEBatchMultiArena] rescue_k mismatch: passed=",
        rescue_k,
        ", inferred_from_payload=",
        inferred_rescue_k,
        ", outlier_k is not rescue_k"
    );
    const int rescue_count = static_cast<int>(rescue_k);

    double native_tile_base_ms = 0.0;
    double native_tile_rescue_ms = 0.0;
    auto launch_impl = [&]() {
        if (token_positions.scalar_type() == at::kLong) {
            BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
                dispatch_rope_score_batch_multi_arena_impl<OffsetT, int64_t>(
                    payload_arena_ptrs,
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
                    q_batch,
                    token_positions,
                    current_position_ids,
                    cos,
                    sin,
                    scores,
                    meta.batch_size,
                    meta.num_chunks,
                    static_cast<int>(hidden_dim),
                    static_cast<int>(encoded_len),
                    static_cast<int>(num_heads),
                    static_cast<int>(num_key_value_heads),
                    static_cast<int>(head_dim),
                    num_groups,
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    rescue_count,
                    static_cast<int>(head_group),
                    rope_score_backend,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    stream,
                    timing_breakdown != nullptr ? &native_tile_base_ms : nullptr,
                    timing_breakdown != nullptr ? &native_tile_rescue_ms : nullptr
                );
            });
        } else {
            BRW4A2_DISPATCH_PAYLOAD_OFFSETS(payload_offsets, OffsetT, [&]() {
                dispatch_rope_score_batch_multi_arena_impl<OffsetT, int32_t>(
                    payload_arena_ptrs,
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
                    q_batch,
                    token_positions,
                    current_position_ids,
                    cos,
                    sin,
                    scores,
                    meta.batch_size,
                    meta.num_chunks,
                    static_cast<int>(hidden_dim),
                    static_cast<int>(encoded_len),
                    static_cast<int>(num_heads),
                    static_cast<int>(num_key_value_heads),
                    static_cast<int>(head_dim),
                    num_groups,
                    meta.num_token_blocks,
                    meta.num_dim_blocks,
                    rescue_count,
                    static_cast<int>(head_group),
                    rope_score_backend,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    stream,
                    timing_breakdown != nullptr ? &native_tile_base_ms : nullptr,
                    timing_breakdown != nullptr ? &native_tile_rescue_ms : nullptr
                );
            });
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (timing_breakdown == nullptr) {
        launch_impl();
        if (softmax_scale != 1.0) {
            scores = scores.mul(static_cast<float>(softmax_scale));
        }
        return scores;
    }

    timing_breakdown->q_rope_prepare_ms = 0.0;
    timing_breakdown->hidden_tile_decode_ms = 0.0;
    launch_impl();
    const double kernel_ms = native_tile_base_ms + native_tile_rescue_ms;
    timing_breakdown->wk_dequant_or_tile_ms = native_tile_base_ms;
    timing_breakdown->hidden_tile_decode_ms = native_tile_base_ms;
    timing_breakdown->rescue_correction_ms = native_tile_rescue_ms;
    double scale_ms = 0.0;
    if (softmax_scale != 1.0) {
        scale_ms = profile_cuda_section_ms(stream, [&]() {
            scores = scores.mul(static_cast<float>(softmax_scale));
        });
    }
    if (rope_backend_uses_packed_coeff_head_tile_v2(rope_score_backend)) {
        timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms += kernel_ms + scale_ms;
    } else if (rope_backend_uses_packed_coeff_head_tile_v2b(rope_score_backend)) {
        timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms += kernel_ms + scale_ms;
    } else {
        timing_breakdown->block_w4a2_rope_score_rope_packed_coeff_head_tile_ms += kernel_ms + scale_ms;
    }
    timing_breakdown->score_total_ms = duration_ms_since(total_start);
    return scores;
}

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
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t rope_score_backend
) {
    return block_rescue_w4a2_score_wk_int4_rope_impl_cuda(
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
        q_raw,
        wk_q_packed,
        wk_scale,
        wk_min,
        token_positions,
        current_position_ids,
        cos,
        sin,
        hidden_dim,
        chunk_tokens,
        rescue_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        softmax_scale,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        rope_score_backend,
        nullptr
    );
}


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
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t rope_score_backend
) {
    return block_rescue_w4a2_score_wk_int4_rope_batch_impl_cuda(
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
        q_batch,
        wk_q_packed,
        wk_scale,
        wk_min,
        token_positions,
        current_position_ids,
        cos,
        sin,
        hidden_dim,
        chunk_tokens,
        rescue_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        softmax_scale,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        rope_score_backend,
        nullptr
    );
}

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
    torch::Tensor wk_q_packed_reordered,
    torch::Tensor wk_scale_reordered,
    torch::Tensor wk_min_reordered,
    torch::Tensor wk_qsum_reordered,
    int64_t rope_score_backend
) {
    return block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_impl_cuda(
        payload_arena_ptrs,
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
        q_batch,
        wk_q_packed,
        wk_scale,
        wk_min,
        token_positions,
        current_position_ids,
        cos,
        sin,
        hidden_dim,
        chunk_tokens,
        rescue_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        softmax_scale,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        rope_score_backend,
        nullptr
    );
}


}  // namespace block_rescue_w4a2
