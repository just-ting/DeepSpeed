#include <torch/extension.h>

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "block_rescue_w4a2_common.cuh"

namespace py = pybind11;

namespace block_rescue_w4a2 {

std::atomic<int64_t> g_block_w4a2_payload_offset_dtype_int32_calls{0};
std::atomic<int64_t> g_block_w4a2_payload_offset_dtype_int64_calls{0};
std::atomic<int64_t> g_block_w4a2_payload_offset_runtime_cast_count{0};
std::atomic<int64_t> g_block_w4a2_transient_native_staging_build_calls{0};
std::atomic<int64_t> g_block_w4a2_transient_native_staging_bytes_total{0};
std::atomic<int64_t> g_block_w4a2_transient_native_staging_time_us{0};
std::atomic<int64_t> g_weighted_hidden_block_cuda_calls{0};
std::atomic<int64_t> g_weighted_hidden_block_optimized_legacy_staging_calls{0};
std::atomic<int64_t> g_weighted_hidden_block_optimized_compact_native_tile_calls{0};
std::atomic<int64_t> g_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls{0};
std::atomic<bool> g_weighted_hidden_block_opt_compact_fallback_warned{false};

namespace {

void validate_qsum_descriptor(
    const torch::Tensor& qsum,
    const torch::Tensor& q_packed,
    const torch::Tensor& q_scale,
    int64_t out_dim,
    int64_t hidden_dim,
    int64_t group_size
) {
    BRW4A2_CHECK_CUDA(qsum);
    BRW4A2_CHECK_CONTIGUOUS(qsum);
    BRW4A2_CHECK_DTYPE(qsum, torch::kInt32);
    TORCH_CHECK(qsum.dim() == 2, "qsum must be [out_dim, num_groups]");
    const int64_t num_groups = hidden_dim / group_size;
    TORCH_CHECK(qsum.size(0) == out_dim, "qsum output dim mismatch");
    TORCH_CHECK(qsum.size(1) == num_groups, "qsum group dim mismatch");
    TORCH_CHECK(
        qsum.get_device() == q_packed.get_device() && qsum.get_device() == q_scale.get_device(),
        "qsum must be on the same CUDA device as the DeepSpeed INT4 descriptor"
    );
}

void validate_query_args(
    const torch::Tensor& q,
    int64_t num_heads,
    int64_t head_dim
) {
    BRW4A2_CHECK_CUDA(q);
    BRW4A2_CHECK_CONTIGUOUS(q);
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kFloat32, "q must be fp16 or fp32");
    TORCH_CHECK(q.dim() == 2, "q must be [num_heads, head_dim]");
    TORCH_CHECK(q.size(0) == num_heads, "q num_heads mismatch");
    TORCH_CHECK(q.size(1) == head_dim, "q head_dim mismatch");
}

void validate_query_batch_args(
    const torch::Tensor& q_batch,
    int64_t batch_size,
    int64_t num_heads,
    int64_t head_dim
) {
    BRW4A2_CHECK_CUDA(q_batch);
    BRW4A2_CHECK_CONTIGUOUS(q_batch);
    TORCH_CHECK(
        q_batch.dtype() == torch::kFloat16 || q_batch.dtype() == torch::kFloat32,
        "q_batch must be fp16 or fp32"
    );
    TORCH_CHECK(q_batch.dim() == 3, "q_batch must be [batch_size, num_heads, head_dim]");
    TORCH_CHECK(q_batch.size(0) == batch_size, "q_batch batch_size mismatch");
    TORCH_CHECK(q_batch.size(1) == num_heads, "q_batch num_heads mismatch");
    TORCH_CHECK(q_batch.size(2) == head_dim, "q_batch head_dim mismatch");
}

void validate_alpha_args(
    const torch::Tensor& alpha,
    int64_t num_heads,
    int64_t encoded_len
) {
    BRW4A2_CHECK_CUDA(alpha);
    BRW4A2_CHECK_CONTIGUOUS(alpha);
    TORCH_CHECK(
        alpha.dtype() == torch::kFloat16 || alpha.dtype() == torch::kBFloat16 || alpha.dtype() == torch::kFloat32,
        "alpha must be fp16, bf16, or fp32"
    );
    TORCH_CHECK(alpha.dim() == 2, "alpha must be [num_heads, encoded_len]");
    TORCH_CHECK(alpha.size(0) == num_heads, "alpha num_heads mismatch");
    TORCH_CHECK(alpha.size(1) == encoded_len, "alpha encoded_len mismatch");
}

inline bool tensor_has_values(const torch::Tensor& tensor) {
    return tensor.defined() && tensor.numel() > 0;
}

bool allow_block_opt_compact_fallback() {
    const char* raw = std::getenv("HS_BLOCK_W4A2_ALLOW_BLOCK_OPT_COMPACT_FALLBACK");
    if (raw == nullptr) {
        return false;
    }
    return std::string(raw) == "1" || std::string(raw) == "true" || std::string(raw) == "TRUE";
}

bool allow_transient_native_staging() {
    const char* raw = std::getenv("HS_BLOCK_W4A2_ALLOW_TRANSIENT_NATIVE_STAGING");
    if (raw == nullptr) {
        return false;
    }
    return std::string(raw) == "1" || std::string(raw) == "true" || std::string(raw) == "TRUE";
}

void warn_block_opt_compact_fallback_once(const char* why) {
    const bool already_warned = g_weighted_hidden_block_opt_compact_fallback_warned.exchange(true, std::memory_order_relaxed);
    if (!already_warned) {
        std::cerr
            << "[BlockW4A2] Falling back from compact-native-tile block-optimized weighted hidden sum to block backend: "
            << why
            << std::endl;
    }
}

enum BlockRescueW4A2ColdScoreBackend : int64_t {
    kColdScoreBackendReference = 0,
    kColdScoreBackendDp4a = 1,
    kColdScoreBackendCoeffInt2 = 2,
    kColdScoreBackendCoeffInt2NativeTile = 3,
    kColdScoreBackendCoeffInt2HeadTile = 4,
};

enum BlockRescueW4A2HotScoreBackend : int64_t {
    kHotScoreBackendCompact = 0,
    kHotScoreBackendNativeTile = 1,
    kHotScoreBackendHeadTile = 2,
};

enum BlockRescueW4A2ValueWvBackend : int64_t {
    kValueWvBackendReference = 0,
    kValueWvBackendParallel = 1,
};

enum BlockRescueW4A2ValueWeightedBackend : int64_t {
    kValueWeightedBackendReference = 0,
    kValueWeightedBackendBlock = 1,
    kValueWeightedBackendBlockOptimized = 2,
};

enum BlockRescueW4A2HotBackend : int64_t {
    kHotBackendAtomic = 0,
    kHotBackendDenseNoAtomic = 1,
    kHotBackendGroupedNoAtomic = 2,
};

constexpr int64_t kHotBackendUnset = -1;

bool is_supported_score_heads_per_cta(int64_t heads_per_cta) {
    return heads_per_cta == 1 || heads_per_cta == 2 || heads_per_cta == 4 || heads_per_cta == 8;
}

int64_t resolve_block_rescue_w4a2_hot_backend_code(int64_t hot_backend_code, bool hot_no_atomic) {
    if (hot_backend_code == kHotBackendUnset) {
        return hot_no_atomic ? static_cast<int64_t>(kHotBackendDenseNoAtomic)
                             : static_cast<int64_t>(kHotBackendAtomic);
    }
    TORCH_CHECK(
        hot_backend_code == static_cast<int64_t>(kHotBackendAtomic)
            || hot_backend_code == static_cast<int64_t>(kHotBackendDenseNoAtomic)
            || hot_backend_code == static_cast<int64_t>(kHotBackendGroupedNoAtomic),
        "unsupported block_rescue_w4a2 hot backend code: ",
        hot_backend_code
    );
    return hot_backend_code;
}

py::dict block_rescue_w4a2_get_debug_counters() {
    py::dict out;
    out["payload_offset_dtype_int32_calls"] = g_block_w4a2_payload_offset_dtype_int32_calls.load(std::memory_order_relaxed);
    out["payload_offset_dtype_int64_calls"] = g_block_w4a2_payload_offset_dtype_int64_calls.load(std::memory_order_relaxed);
    out["payload_offset_runtime_cast_count"] = g_block_w4a2_payload_offset_runtime_cast_count.load(std::memory_order_relaxed);
    out["transient_native_staging_build_calls"] = g_block_w4a2_transient_native_staging_build_calls.load(std::memory_order_relaxed);
    out["transient_native_staging_bytes_total"] = g_block_w4a2_transient_native_staging_bytes_total.load(std::memory_order_relaxed);
    out["transient_native_staging_time_us"] = g_block_w4a2_transient_native_staging_time_us.load(std::memory_order_relaxed);
    out["weighted_hidden_block_cuda_calls"] = g_weighted_hidden_block_cuda_calls.load(std::memory_order_relaxed);
    out["weighted_hidden_block_optimized_legacy_staging_calls"] = g_weighted_hidden_block_optimized_legacy_staging_calls.load(std::memory_order_relaxed);
    out["weighted_hidden_block_optimized_compact_native_tile_calls"] = g_weighted_hidden_block_optimized_compact_native_tile_calls.load(std::memory_order_relaxed);
    out["weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls"] = g_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls.load(std::memory_order_relaxed);
    return out;
}

void block_rescue_w4a2_reset_debug_counters() {
    g_block_w4a2_payload_offset_dtype_int32_calls.store(0, std::memory_order_relaxed);
    g_block_w4a2_payload_offset_dtype_int64_calls.store(0, std::memory_order_relaxed);
    g_block_w4a2_payload_offset_runtime_cast_count.store(0, std::memory_order_relaxed);
    g_block_w4a2_transient_native_staging_build_calls.store(0, std::memory_order_relaxed);
    g_block_w4a2_transient_native_staging_bytes_total.store(0, std::memory_order_relaxed);
    g_block_w4a2_transient_native_staging_time_us.store(0, std::memory_order_relaxed);
    g_weighted_hidden_block_cuda_calls.store(0, std::memory_order_relaxed);
    g_weighted_hidden_block_optimized_legacy_staging_calls.store(0, std::memory_order_relaxed);
    g_weighted_hidden_block_optimized_compact_native_tile_calls.store(0, std::memory_order_relaxed);
    g_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls.store(0, std::memory_order_relaxed);
    g_weighted_hidden_block_opt_compact_fallback_warned.store(false, std::memory_order_relaxed);
}

struct BlockRescueW4A2ScoreTimingBreakdown {
    double score_total_ms = 0.0;
    double score_validate_ms = 0.0;
    double score_hidden_coeff_ms = 0.0;
    double score_reference_from_hidden_coeff_ms = 0.0;
    double score_hot_from_hidden_coeff_ms = 0.0;
    double score_hot_compact_ms = 0.0;
    double score_hot_native_tile_ms = 0.0;
    double score_rescue_from_hidden_coeff_ms = 0.0;
    double score_hot_rescue_from_hidden_coeff_ms = 0.0;
    double score_cold_dp4a_ms = 0.0;
    double score_cold_coeff_int2_ms = 0.0;
    double score_cold_coeff_int2_native_tile_ms = 0.0;
    double score_add_hot_cold_ms = 0.0;
    double score_softmax_scale_ms = 0.0;

    py::dict to_dict() const {
        py::dict out;
        out["score_total_ms"] = score_total_ms;
        out["score_validate_ms"] = score_validate_ms;
        out["score_hidden_coeff_ms"] = score_hidden_coeff_ms;
        out["score_reference_from_hidden_coeff_ms"] = score_reference_from_hidden_coeff_ms;
        out["score_hot_from_hidden_coeff_ms"] = score_hot_from_hidden_coeff_ms;
        out["score_hot_compact_ms"] = score_hot_compact_ms;
        out["score_hot_native_tile_ms"] = score_hot_native_tile_ms;
        out["score_rescue_from_hidden_coeff_ms"] = score_rescue_from_hidden_coeff_ms;
        out["score_hot_rescue_from_hidden_coeff_ms"] = score_hot_rescue_from_hidden_coeff_ms;
        out["score_cold_dp4a_ms"] = score_cold_dp4a_ms;
        out["score_cold_coeff_int2_ms"] = score_cold_coeff_int2_ms;
        out["score_cold_coeff_int2_native_tile_ms"] = score_cold_coeff_int2_native_tile_ms;
        out["score_add_hot_cold_ms"] = score_add_hot_cold_ms;
        out["score_softmax_scale_ms"] = score_softmax_scale_ms;
        return out;
    }
};

struct BlockRescueW4A2ValueTimingBreakdown {
    double value_total_ms = 0.0;
    double value_validate_ms = 0.0;
    double value_weighted_hidden_sum_ms = 0.0;
    double value_wv_projection_ms = 0.0;
    double value_output_format_ms = 0.0;
    double value_other_ms = 0.0;

    py::dict to_dict() const {
        py::dict out;
        out["value_total_ms"] = value_total_ms;
        out["value_validate_ms"] = value_validate_ms;
        out["value_weighted_hidden_sum_ms"] = value_weighted_hidden_sum_ms;
        out["value_wv_projection_ms"] = value_wv_projection_ms;
        out["value_output_format_ms"] = value_output_format_ms;
        out["value_other_ms"] = value_other_ms;
        return out;
    }
};

inline void check_cuda_runtime(cudaError_t status, const char* action) {
    TORCH_CHECK(status == cudaSuccess, action, " failed: ", cudaGetErrorString(status));
}

class ScopedCudaEventTimer {
public:
    explicit ScopedCudaEventTimer(cudaStream_t stream) : stream_(stream) {
        check_cuda_runtime(cudaEventCreateWithFlags(&start_, cudaEventDefault), "cudaEventCreate(start)");
        check_cuda_runtime(cudaEventCreateWithFlags(&end_, cudaEventDefault), "cudaEventCreate(end)");
    }

    ~ScopedCudaEventTimer() {
        if (start_ != nullptr) {
            (void)cudaEventDestroy(start_);
        }
        if (end_ != nullptr) {
            (void)cudaEventDestroy(end_);
        }
    }

    void start_sync() {
        check_cuda_runtime(cudaStreamSynchronize(stream_), "cudaStreamSynchronize(start)");
        check_cuda_runtime(cudaEventRecord(start_, stream_), "cudaEventRecord(start)");
    }

    double stop_sync_ms() {
        check_cuda_runtime(cudaEventRecord(end_, stream_), "cudaEventRecord(end)");
        check_cuda_runtime(cudaEventSynchronize(end_), "cudaEventSynchronize(end)");
        float elapsed_ms = 0.0f;
        check_cuda_runtime(cudaEventElapsedTime(&elapsed_ms, start_, end_), "cudaEventElapsedTime");
        return static_cast<double>(elapsed_ms);
    }

private:
    cudaStream_t stream_;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t end_ = nullptr;
};

template <typename Fn>
auto run_profiled_cuda_phase(cudaStream_t stream, double* sink_ms, Fn&& fn) -> decltype(fn()) {
    ScopedCudaEventTimer timer(stream);
    timer.start_sync();
    auto out = std::forward<Fn>(fn)();
    if (sink_ms != nullptr) {
        *sink_ms = timer.stop_sync_ms();
    }
    return out;
}

template <typename Fn>
void run_profiled_cuda_phase_void(cudaStream_t stream, double* sink_ms, Fn&& fn) {
    ScopedCudaEventTimer timer(stream);
    timer.start_sync();
    std::forward<Fn>(fn)();
    if (sink_ms != nullptr) {
        *sink_ms = timer.stop_sync_ms();
    }
}

torch::Tensor block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_with_backend(
    torch::Tensor hidden,
    torch::Tensor q_packed,
    torch::Tensor q_scale,
    torch::Tensor q_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t group_size,
    int64_t value_wv_backend
) {
    if (value_wv_backend == kValueWvBackendReference) {
        return block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_cuda(
            hidden,
            q_packed,
            q_scale,
            q_min,
            hidden_dim,
            num_heads,
            num_key_value_heads,
            head_dim,
            group_size
        );
    }
    if (value_wv_backend == kValueWvBackendParallel) {
        return block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_parallel_cuda(
            hidden,
            q_packed,
            q_scale,
            q_min,
            hidden_dim,
            num_heads,
            num_key_value_heads,
            head_dim,
            group_size
        );
    }
    TORCH_CHECK(false, "unsupported block_rescue_w4a2 value W_V backend: ", value_wv_backend);
}

torch::Tensor block_rescue_w4a2_project_hidden_to_kv_output_ds_int4(
    torch::Tensor hidden,
    torch::Tensor q_packed,
    torch::Tensor q_scale,
    torch::Tensor q_min,
    int64_t hidden_dim,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t group_size,
    int64_t value_wv_backend
) {
    return block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_with_backend(
        hidden,
        q_packed,
        q_scale,
        q_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        group_size,
        value_wv_backend
    );
}

py::tuple block_rescue_w4a2_build_weighted_hidden_native_staging(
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
) {
    auto staged = block_rescue_w4a2_build_weighted_hidden_native_staging_cuda(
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
        seq_block_chunk_indices,
        seq_block_local_block_indices,
        hidden_dim,
        chunk_tokens,
        encoded_len,
        rescue_k,
        hot_k
    );
    TORCH_CHECK(staged.size() == 13, "expected 13 tensors from block_rescue_w4a2 native staging builder");
    return py::make_tuple(
        staged[0],
        staged[1],
        staged[2],
        staged[3],
        staged[4],
        staged[5],
        staged[6],
        staged[7],
        staged[8],
        staged[9],
        staged[10],
        staged[11],
        staged[12]
    );
}

torch::Tensor block_rescue_w4a2_weighted_hidden_sum_with_backend(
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
    int64_t value_weighted_backend,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    bool hot_no_atomic,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    int64_t hot_backend_code
) {
    if (value_weighted_backend == kValueWeightedBackendReference) {
        return block_rescue_w4a2_weighted_hidden_sum_cuda(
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
            alpha,
            hidden_dim,
            chunk_tokens,
            outlier_k,
            encoded_len
        );
    }
    if (value_weighted_backend == kValueWeightedBackendBlock) {
        g_weighted_hidden_block_cuda_calls.fetch_add(1, std::memory_order_relaxed);
        return block_rescue_w4a2_weighted_hidden_sum_block_cuda(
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
            alpha,
            hidden_dim,
            chunk_tokens,
            outlier_k,
            encoded_len
        );
    }
    if (value_weighted_backend == kValueWeightedBackendBlockOptimized) {
        const bool has_legacy_native_staging = tensor_has_values(cold_q2) || tensor_has_values(cold_scale) || tensor_has_values(cold_min)
            || tensor_has_values(hot_q4) || tensor_has_values(hot_scale) || tensor_has_values(hot_min)
            || tensor_has_values(hot_dim_block_ids) || tensor_has_values(hot_slot_by_dim_block)
            || tensor_has_values(rescue_dims) || tensor_has_values(rescue_values);
        if (has_legacy_native_staging) {
            TORCH_CHECK(
                tensor_has_values(cold_q2) && tensor_has_values(cold_scale) && tensor_has_values(cold_min)
                    && tensor_has_values(hot_q4) && tensor_has_values(hot_scale) && tensor_has_values(hot_min)
                    && tensor_has_values(hot_dim_block_ids) && tensor_has_values(hot_slot_by_dim_block)
                    && tensor_has_values(hot_group_offsets) && tensor_has_values(hot_group_entries)
                    && tensor_has_values(hot_active_dim_block_ids)
                    && tensor_has_values(rescue_dims) && tensor_has_values(rescue_values),
                "[BlockW4A2] legacy block-optimized native staging requires all staged tensors to be non-empty."
            );
            g_weighted_hidden_block_optimized_legacy_staging_calls.fetch_add(1, std::memory_order_relaxed);
            return block_rescue_w4a2_weighted_hidden_sum_block_optimized_cuda(
                cold_q2,
                cold_scale,
                cold_min,
                hot_q4,
                hot_scale,
                hot_min,
                hot_dim_block_ids,
                hot_slot_by_dim_block,
                hot_group_offsets,
                hot_group_entries,
                hot_active_dim_block_ids,
                rescue_dims,
                rescue_values,
                alpha,
                hidden_dim,
                encoded_len,
                head_group,
                rescue_approx,
                cold_nosync,
                resolve_block_rescue_w4a2_hot_backend_code(hot_backend_code, hot_no_atomic)
            );
        }
        const int64_t resolved_hot_backend_code = resolve_block_rescue_w4a2_hot_backend_code(hot_backend_code, hot_no_atomic);
        try {
            auto out = block_rescue_w4a2_weighted_hidden_sum_block_optimized_compact_native_tile_cuda(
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
                alpha,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len,
                head_group,
                rescue_approx,
                cold_nosync,
                resolved_hot_backend_code
            );
            g_weighted_hidden_block_optimized_compact_native_tile_calls.fetch_add(1, std::memory_order_relaxed);
            return out;
        } catch (const c10::Error& e) {
            if (allow_transient_native_staging()) {
                return block_rescue_w4a2_weighted_hidden_sum_block_optimized_transient_native_staging_cuda(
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
                    alpha,
                    hidden_dim,
                    chunk_tokens,
                    outlier_k,
                    encoded_len,
                    head_group,
                    rescue_approx,
                    cold_nosync,
                    resolved_hot_backend_code
                );
            }
            TORCH_CHECK(
                allow_block_opt_compact_fallback(),
                "BlockW4A2 block-optimized compact-native-tile value kernel is unavailable for this configuration; fallback is disabled. detail: ",
                e.what()
            );
            warn_block_opt_compact_fallback_once(e.what());
            g_weighted_hidden_block_optimized_compact_native_tile_fallback_to_block_calls.fetch_add(1, std::memory_order_relaxed);
            g_weighted_hidden_block_cuda_calls.fetch_add(1, std::memory_order_relaxed);
            return block_rescue_w4a2_weighted_hidden_sum_block_cuda(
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
                alpha,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len,
                rescue_approx
            );
        }
    }
    TORCH_CHECK(false, "unsupported block_rescue_w4a2 value weighted backend: ", value_weighted_backend);
}

torch::Tensor block_rescue_w4a2_weighted_hidden_sum(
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
    int64_t value_weighted_backend,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    bool hot_no_atomic,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    int64_t hot_backend_code
) {
    return block_rescue_w4a2_weighted_hidden_sum_with_backend(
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
        alpha,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len,
        value_weighted_backend,
        cold_q2,
        cold_scale,
        cold_min,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hot_slot_by_dim_block,
        rescue_dims,
        rescue_values,
        head_group,
        rescue_approx,
        cold_nosync,
        hot_no_atomic,
        hot_group_offsets,
        hot_group_entries,
        hot_active_dim_block_ids,
        hot_backend_code
    );
}

torch::Tensor block_rescue_w4a2_score_wk_int4_no_rope_impl(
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
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor wk_qsum,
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
    int64_t wk_group_size,
    int64_t cold_score_backend,
    double softmax_scale,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    int64_t hot_score_backend,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    int64_t heads_per_cta,
    BlockRescueW4A2ScoreTimingBreakdown* timing_breakdown
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());

    std::unique_ptr<ScopedCudaEventTimer> total_timer;
    if (timing_breakdown != nullptr) {
        total_timer = std::make_unique<ScopedCudaEventTimer>(stream);
        total_timer->start_sync();
    }

    auto validate = [&]() {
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
        (void)meta;
        (void)outlier_k;

        TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
        TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
        TORCH_CHECK(head_dim > 0, "head_dim must be > 0");
        TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");
        TORCH_CHECK(
            hot_score_backend == static_cast<int64_t>(kHotScoreBackendCompact)
                || hot_score_backend == static_cast<int64_t>(kHotScoreBackendNativeTile)
                || hot_score_backend == static_cast<int64_t>(kHotScoreBackendHeadTile),
            "unsupported block_rescue_w4a2 hot score backend: ",
            hot_score_backend
        );
        if (hot_score_backend == static_cast<int64_t>(kHotScoreBackendHeadTile)
            || cold_score_backend == static_cast<int64_t>(kColdScoreBackendCoeffInt2HeadTile)) {
            TORCH_CHECK(
                is_supported_score_heads_per_cta(heads_per_cta),
                "score head-tile backend supports heads_per_cta in {1,2,4,8}, got ",
                heads_per_cta
            );
        }
        validate_query_args(q, num_heads, head_dim);

        const int64_t out_dim = num_key_value_heads * head_dim;
        validate_ds_int4_projection_args(wk_q_packed, wk_scale, wk_min, hidden_dim, out_dim, wk_group_size);
        validate_qsum_descriptor(wk_qsum, wk_q_packed, wk_scale, out_dim, hidden_dim, wk_group_size);
    };

    if (timing_breakdown == nullptr) {
        validate();
    } else {
        run_profiled_cuda_phase_void(stream, &timing_breakdown->score_validate_ms, validate);
    }

    torch::Tensor hidden_coeffs;
    auto hidden_coeff_call = [&]() {
        return block_rescue_w4a2_project_query_wk_hidden_cuda(
            q,
            wk_q_packed,
            wk_scale,
            wk_min,
            hidden_dim,
            num_heads,
            num_key_value_heads,
            head_dim,
            wk_group_size
        );
    };
    if (timing_breakdown == nullptr) {
        hidden_coeffs = hidden_coeff_call();
    } else {
        hidden_coeffs = run_profiled_cuda_phase(stream, &timing_breakdown->score_hidden_coeff_ms, hidden_coeff_call);
    }

    torch::Tensor scores;
    if (cold_score_backend == kColdScoreBackendReference) {
        auto reference_score_call = [&]() {
            return block_rescue_w4a2_scores_from_hidden_coeffs_cuda(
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
                hidden_coeffs,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len
            );
        };
        if (timing_breakdown == nullptr) {
            scores = reference_score_call();
        } else {
            scores = run_profiled_cuda_phase(
                stream,
                &timing_breakdown->score_reference_from_hidden_coeff_ms,
                reference_score_call
            );
        }
    } else if (
        cold_score_backend == kColdScoreBackendDp4a
        || cold_score_backend == kColdScoreBackendCoeffInt2
        || cold_score_backend == kColdScoreBackendCoeffInt2NativeTile
        || cold_score_backend == kColdScoreBackendCoeffInt2HeadTile
    ) {
        const bool use_native_hot_score = hot_score_backend == static_cast<int64_t>(kHotScoreBackendNativeTile);
        const bool use_head_tile_hot_score = hot_score_backend == static_cast<int64_t>(kHotScoreBackendHeadTile);
        torch::Tensor hot_rescue_scores;
        auto hot_score_call = [&]() {
            if (use_head_tile_hot_score) {
                TORCH_CHECK(
                    !tensor_has_values(hot_q4) && !tensor_has_values(hot_scale) && !tensor_has_values(hot_min)
                        && !tensor_has_values(hot_dim_block_ids),
                    "head-tile hot score backend only supports descriptor-only compact metadata"
                );
                return block_rescue_w4a2_scores_hot_from_compact_head_tile_hidden_coeffs_int4_cuda(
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
                    hidden_coeffs,
                    hidden_dim,
                    chunk_tokens,
                    outlier_k,
                    encoded_len,
                    heads_per_cta
                );
            }
            if (use_native_hot_score) {
                if (tensor_has_values(hot_q4) && tensor_has_values(hot_scale) && tensor_has_values(hot_min) && tensor_has_values(hot_dim_block_ids)) {
                    return block_rescue_w4a2_scores_hot_from_native_hidden_coeffs_int4_cuda(
                        hot_q4,
                        hot_scale,
                        hot_min,
                        hot_dim_block_ids,
                        hidden_coeffs,
                        hidden_dim,
                        encoded_len,
                        num_heads,
                        hot_q4.size(1)
                    );
                }
                return block_rescue_w4a2_scores_hot_from_compact_native_tile_hidden_coeffs_int4_cuda(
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
                    hidden_coeffs,
                    hidden_dim,
                    chunk_tokens,
                    outlier_k,
                    encoded_len
                );
            }
            return block_rescue_w4a2_scores_hot_from_hidden_coeffs_cuda(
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
                hidden_coeffs,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len
            );
        };
        auto rescue_score_call = [&]() {
            return block_rescue_w4a2_scores_rescue_from_hidden_coeffs_cuda(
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
                hidden_coeffs,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len
            );
        };
        auto hot_rescue_compact_call = [&]() {
            return block_rescue_w4a2_scores_hot_rescue_from_hidden_coeffs_cuda(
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
                hidden_coeffs,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len
            );
        };
        if (timing_breakdown == nullptr) {
            if (use_native_hot_score || use_head_tile_hot_score) {
                auto hot_scores = hot_score_call();
                auto rescue_scores = rescue_score_call();
                hot_rescue_scores = hot_scores + rescue_scores;
            } else {
                hot_rescue_scores = hot_rescue_compact_call();
            }
        } else {
            auto hot_scores = run_profiled_cuda_phase(
                stream,
                &timing_breakdown->score_hot_from_hidden_coeff_ms,
                hot_score_call
            );
            if (use_native_hot_score || use_head_tile_hot_score) {
                timing_breakdown->score_hot_native_tile_ms = timing_breakdown->score_hot_from_hidden_coeff_ms;
            } else {
                timing_breakdown->score_hot_compact_ms = timing_breakdown->score_hot_from_hidden_coeff_ms;
            }
            auto rescue_scores = run_profiled_cuda_phase(
                stream,
                &timing_breakdown->score_rescue_from_hidden_coeff_ms,
                rescue_score_call
            );
            timing_breakdown->score_hot_rescue_from_hidden_coeff_ms =
                timing_breakdown->score_hot_from_hidden_coeff_ms
                + timing_breakdown->score_rescue_from_hidden_coeff_ms;
            hot_rescue_scores = hot_scores + rescue_scores;
        }

        torch::Tensor cold_scores;
        auto cold_score_call = [&]() {
            if (cold_score_backend == kColdScoreBackendDp4a) {
                return block_rescue_w4a2_scores_cold_ds_int4_wk_reordered_dp4a_cuda(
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
                    q,
                    wk_q_packed_reordered,
                    wk_scale_reordered,
                    wk_min_reordered,
                    wk_qsum_reordered,
                    hidden_dim,
                    chunk_tokens,
                    outlier_k,
                    encoded_len,
                    num_heads,
                    num_key_value_heads,
                    head_dim,
                    wk_group_size
                );
            }
            if (cold_score_backend == kColdScoreBackendCoeffInt2HeadTile) {
                TORCH_CHECK(
                    !tensor_has_values(cold_q2) && !tensor_has_values(cold_scale) && !tensor_has_values(cold_min),
                    "head-tile cold score backend only supports descriptor-only compact metadata"
                );
                return block_rescue_w4a2_scores_cold_from_compact_head_tile_hidden_coeffs_int2_cuda(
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
                    hidden_coeffs,
                    hidden_dim,
                    chunk_tokens,
                    outlier_k,
                    encoded_len,
                    heads_per_cta
                );
            }
            if (cold_score_backend == kColdScoreBackendCoeffInt2NativeTile) {
                if (tensor_has_values(cold_q2) && tensor_has_values(cold_scale) && tensor_has_values(cold_min)) {
                    return block_rescue_w4a2_scores_cold_from_native_hidden_coeffs_int2_cuda(
                        cold_q2,
                        cold_scale,
                        cold_min,
                        hidden_coeffs,
                        hidden_dim,
                        encoded_len
                    );
                }
                return block_rescue_w4a2_scores_cold_from_compact_native_tile_hidden_coeffs_int2_cuda(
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
                    hidden_coeffs,
                    hidden_dim,
                    chunk_tokens,
                    outlier_k,
                    encoded_len
                );
            }
            return block_rescue_w4a2_scores_cold_from_hidden_coeffs_int2_cuda(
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
                hidden_coeffs,
                hidden_dim,
                chunk_tokens,
                outlier_k,
                encoded_len
            );
        };
        if (timing_breakdown == nullptr) {
            cold_scores = cold_score_call();
        } else if (cold_score_backend == kColdScoreBackendDp4a) {
            cold_scores = run_profiled_cuda_phase(stream, &timing_breakdown->score_cold_dp4a_ms, cold_score_call);
        } else if (
            cold_score_backend == kColdScoreBackendCoeffInt2NativeTile
            || cold_score_backend == kColdScoreBackendCoeffInt2HeadTile
        ) {
            cold_scores = run_profiled_cuda_phase(
                stream,
                &timing_breakdown->score_cold_coeff_int2_native_tile_ms,
                cold_score_call
            );
        } else {
            cold_scores = run_profiled_cuda_phase(
                stream,
                &timing_breakdown->score_cold_coeff_int2_ms,
                cold_score_call
            );
        }

        auto add_scores = [&]() {
            return hot_rescue_scores + cold_scores;
        };
        if (timing_breakdown == nullptr) {
            scores = add_scores();
        } else {
            scores = run_profiled_cuda_phase(stream, &timing_breakdown->score_add_hot_cold_ms, add_scores);
        }
    } else {
        TORCH_CHECK(false, "unsupported block_rescue_w4a2 cold score backend: ", cold_score_backend);
    }

    if (softmax_scale != 1.0) {
        auto scale_scores = [&]() {
            return scores.mul(static_cast<float>(softmax_scale));
        };
        if (timing_breakdown == nullptr) {
            scores = scale_scores();
        } else {
            scores = run_profiled_cuda_phase(stream, &timing_breakdown->score_softmax_scale_ms, scale_scores);
        }
    }

    if (timing_breakdown != nullptr) {
        timing_breakdown->score_total_ms = total_timer->stop_sync_ms();
    }
    return scores;
}

}  // namespace

py::tuple block_rescue_w4a2_project_kv_debug(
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
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor wk_qsum,
    torch::Tensor wv_q_packed,
    torch::Tensor wv_scale,
    torch::Tensor wv_min,
    torch::Tensor wv_qsum,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wk_group_size,
    int64_t wv_group_size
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
    (void)meta;
    (void)outlier_k;

    const int64_t out_dim = num_key_value_heads * head_dim;
    validate_ds_int4_projection_args(wk_q_packed, wk_scale, wk_min, hidden_dim, out_dim, wk_group_size);
    validate_ds_int4_projection_args(wv_q_packed, wv_scale, wv_min, hidden_dim, out_dim, wv_group_size);
    validate_qsum_descriptor(wk_qsum, wk_q_packed, wk_scale, out_dim, hidden_dim, wk_group_size);
    validate_qsum_descriptor(wv_qsum, wv_q_packed, wv_scale, out_dim, hidden_dim, wv_group_size);

    auto hidden = block_rescue_w4a2_materialize_hidden_cuda(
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
        outlier_k,
        encoded_len
    );

    auto k_flat = block_rescue_w4a2_project_hidden_to_output_ds_int4_cuda(
        hidden,
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        out_dim,
        wk_group_size
    );
    auto v_flat = block_rescue_w4a2_project_hidden_to_output_ds_int4_cuda(
        hidden,
        wv_q_packed,
        wv_scale,
        wv_min,
        hidden_dim,
        out_dim,
        wv_group_size
    );

    auto k = k_flat.view({encoded_len, num_key_value_heads, head_dim}).permute({1, 0, 2}).contiguous();
    auto v = v_flat.view({encoded_len, num_key_value_heads, head_dim}).permute({1, 0, 2}).contiguous();
    return py::make_tuple(k, v);
}

torch::Tensor block_rescue_w4a2_score_wk_int4_no_rope(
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
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor wk_qsum,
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
    int64_t wk_group_size,
    int64_t cold_score_backend,
    double softmax_scale,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    int64_t hot_score_backend,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    int64_t heads_per_cta
) {
    return block_rescue_w4a2_score_wk_int4_no_rope_impl(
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
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        wk_qsum,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        cold_score_backend,
        softmax_scale,
        cold_q2,
        cold_scale,
        cold_min,
        hot_score_backend,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        heads_per_cta,
        nullptr
    );
}

torch::Tensor block_rescue_w4a2_score_wk_int4_no_rope_batch(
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
    torch::Tensor wk_qsum,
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
    int64_t wk_group_size,
    int64_t cold_score_backend,
    double softmax_scale,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    int64_t hot_score_backend,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids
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
    validate_query_batch_args(q_batch, meta.batch_size, num_heads, head_dim);
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0");
    TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");
    validate_ds_int4_projection_args(wk_q_packed, wk_scale, wk_min, hidden_dim, num_key_value_heads * head_dim, wk_group_size);
    validate_qsum_descriptor(wk_qsum, wk_q_packed, wk_scale, num_key_value_heads * head_dim, hidden_dim, wk_group_size);
    TORCH_CHECK(
        cold_score_backend == kColdScoreBackendCoeffInt2NativeTile,
        "batched OPT score path only supports cold_score_backend=coeff-int2-native-tile"
    );
    TORCH_CHECK(
        hot_score_backend == static_cast<int64_t>(kHotScoreBackendNativeTile),
        "batched OPT score path only supports hot_score_backend=native-tile"
    );
    TORCH_CHECK(
        !tensor_has_values(cold_q2) && !tensor_has_values(cold_scale) && !tensor_has_values(cold_min),
        "batched OPT score path only supports descriptor-only compact cold metadata"
    );
    TORCH_CHECK(
        !tensor_has_values(hot_q4) && !tensor_has_values(hot_scale) && !tensor_has_values(hot_min)
            && !tensor_has_values(hot_dim_block_ids),
        "batched OPT score path only supports descriptor-only compact hot metadata"
    );
    (void)wk_q_packed_reordered;
    (void)wk_scale_reordered;
    (void)wk_min_reordered;
    (void)wk_qsum_reordered;

    auto hidden_coeffs = block_rescue_w4a2_project_query_wk_hidden_batch_cuda(
        q_batch,
        wk_q_packed,
        wk_scale,
        wk_min,
        hidden_dim,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size
    );
    auto hot_scores = block_rescue_w4a2_scores_hot_from_compact_native_tile_hidden_coeffs_int4_batch_cuda(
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
        hidden_coeffs,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len
    );
    auto rescue_scores = block_rescue_w4a2_scores_rescue_from_hidden_coeffs_batch_cuda(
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
        hidden_coeffs,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len
    );
    auto cold_scores = block_rescue_w4a2_scores_cold_from_compact_native_tile_hidden_coeffs_int2_batch_cuda(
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
        hidden_coeffs,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len
    );
    auto scores = hot_scores + rescue_scores + cold_scores;
    if (softmax_scale != 1.0) {
        scores = scores.mul(static_cast<float>(softmax_scale));
    }
    return scores;
}

py::tuple block_rescue_w4a2_score_wk_int4_no_rope_profiled(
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
    torch::Tensor wk_q_packed,
    torch::Tensor wk_scale,
    torch::Tensor wk_min,
    torch::Tensor wk_qsum,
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
    int64_t wk_group_size,
    int64_t cold_score_backend,
    double softmax_scale,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    int64_t hot_score_backend,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    int64_t heads_per_cta
) {
    BlockRescueW4A2ScoreTimingBreakdown timing_breakdown;
    auto scores = block_rescue_w4a2_score_wk_int4_no_rope_impl(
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
        q,
        wk_q_packed,
        wk_scale,
        wk_min,
        wk_qsum,
        wk_q_packed_reordered,
        wk_scale_reordered,
        wk_min_reordered,
        wk_qsum_reordered,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wk_group_size,
        cold_score_backend,
        softmax_scale,
        cold_q2,
        cold_scale,
        cold_min,
        hot_score_backend,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        heads_per_cta,
        &timing_breakdown
    );
    return py::make_tuple(scores, timing_breakdown.to_dict());
}


py::tuple block_rescue_w4a2_score_wk_int4_rope_profiled(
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
    BlockRescueW4A2RopeScoreTimingBreakdown timing_breakdown;
    auto scores = block_rescue_w4a2_score_wk_int4_rope_impl_cuda(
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
        &timing_breakdown
    );
    py::dict timing;
    timing["score_total_ms"] = timing_breakdown.score_total_ms;
    timing["score_validate_ms"] = timing_breakdown.score_validate_ms;
    timing["block_w4a2_rope_score_reference_qhead_ms"] = timing_breakdown.block_w4a2_rope_score_reference_qhead_ms;
    timing["block_w4a2_rope_score_kvhead_tile_ms"] = timing_breakdown.block_w4a2_rope_score_kvhead_tile_ms;
    timing["block_w4a2_rope_score_rope_coeff_reference_ms"] = timing_breakdown.block_w4a2_rope_score_rope_coeff_reference_ms;
    timing["block_w4a2_rope_score_rope_coeff_head_tile_ms"] = timing_breakdown.block_w4a2_rope_score_rope_coeff_head_tile_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms;
    timing["q_rope_prepare_ms"] = timing_breakdown.q_rope_prepare_ms;
    timing["wk_dequant_or_tile_ms"] = timing_breakdown.wk_dequant_or_tile_ms;
    timing["hidden_tile_decode_ms"] = timing_breakdown.hidden_tile_decode_ms;
    timing["rescue_correction_ms"] = timing_breakdown.rescue_correction_ms;
    switch (timing_breakdown.block_w4a2_rope_score_backend) {
        case static_cast<int64_t>(kRopeScoreBackendKvHeadTile):
            timing["block_w4a2_rope_score_backend"] = "kvhead-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffReference):
            timing["block_w4a2_rope_score_backend"] = "rope-coeff-reference";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffHeadTile):
            timing["block_w4a2_rope_score_backend"] = "rope-coeff-head-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile-v2";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2B):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile-v2b";
            break;
        case static_cast<int64_t>(kRopeScoreBackendReferenceQHead):
        default:
            timing["block_w4a2_rope_score_backend"] = "reference-qhead";
            break;
    }
    return py::make_tuple(scores, timing);
}


py::tuple block_rescue_w4a2_score_wk_int4_rope_batch_profiled(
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
    BlockRescueW4A2RopeScoreTimingBreakdown timing_breakdown;
    auto scores = block_rescue_w4a2_score_wk_int4_rope_batch_impl_cuda(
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
        &timing_breakdown
    );
    py::dict timing;
    timing["score_total_ms"] = timing_breakdown.score_total_ms;
    timing["score_validate_ms"] = timing_breakdown.score_validate_ms;
    timing["block_w4a2_rope_score_reference_qhead_ms"] = timing_breakdown.block_w4a2_rope_score_reference_qhead_ms;
    timing["block_w4a2_rope_score_kvhead_tile_ms"] = timing_breakdown.block_w4a2_rope_score_kvhead_tile_ms;
    timing["block_w4a2_rope_score_rope_coeff_reference_ms"] = timing_breakdown.block_w4a2_rope_score_rope_coeff_reference_ms;
    timing["block_w4a2_rope_score_rope_coeff_head_tile_ms"] = timing_breakdown.block_w4a2_rope_score_rope_coeff_head_tile_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms;
    timing["q_rope_prepare_ms"] = timing_breakdown.q_rope_prepare_ms;
    timing["wk_dequant_or_tile_ms"] = timing_breakdown.wk_dequant_or_tile_ms;
    timing["hidden_tile_decode_ms"] = timing_breakdown.hidden_tile_decode_ms;
    timing["rescue_correction_ms"] = timing_breakdown.rescue_correction_ms;
    switch (timing_breakdown.block_w4a2_rope_score_backend) {
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile-v2";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2B):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile-v2b";
            break;
        case static_cast<int64_t>(kRopeScoreBackendKvHeadTile):
            timing["block_w4a2_rope_score_backend"] = "kvhead-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffReference):
            timing["block_w4a2_rope_score_backend"] = "rope-coeff-reference";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffHeadTile):
            timing["block_w4a2_rope_score_backend"] = "rope-coeff-head-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendReferenceQHead):
        default:
            timing["block_w4a2_rope_score_backend"] = "reference-qhead";
            break;
    }
    return py::make_tuple(scores, timing);
}

py::tuple block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_profiled(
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
    BlockRescueW4A2RopeScoreTimingBreakdown timing_breakdown;
    auto scores = block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_impl_cuda(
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
        &timing_breakdown
    );
    py::dict timing;
    timing["score_total_ms"] = timing_breakdown.score_total_ms;
    timing["score_validate_ms"] = timing_breakdown.score_validate_ms;
    timing["block_w4a2_rope_score_reference_qhead_ms"] = timing_breakdown.block_w4a2_rope_score_reference_qhead_ms;
    timing["block_w4a2_rope_score_kvhead_tile_ms"] = timing_breakdown.block_w4a2_rope_score_kvhead_tile_ms;
    timing["block_w4a2_rope_score_rope_coeff_reference_ms"] = timing_breakdown.block_w4a2_rope_score_rope_coeff_reference_ms;
    timing["block_w4a2_rope_score_rope_coeff_head_tile_ms"] = timing_breakdown.block_w4a2_rope_score_rope_coeff_head_tile_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_v2_ms;
    timing["block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms"] = timing_breakdown.block_w4a2_rope_score_rope_packed_coeff_head_tile_v2b_ms;
    timing["q_rope_prepare_ms"] = timing_breakdown.q_rope_prepare_ms;
    timing["wk_dequant_or_tile_ms"] = timing_breakdown.wk_dequant_or_tile_ms;
    timing["hidden_tile_decode_ms"] = timing_breakdown.hidden_tile_decode_ms;
    timing["rescue_correction_ms"] = timing_breakdown.rescue_correction_ms;
    switch (timing_breakdown.block_w4a2_rope_score_backend) {
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile-v2";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTileV2B):
            timing["block_w4a2_rope_score_backend"] = "rope-packed-coeff-head-tile-v2b";
            break;
        case static_cast<int64_t>(kRopeScoreBackendKvHeadTile):
            timing["block_w4a2_rope_score_backend"] = "kvhead-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffReference):
            timing["block_w4a2_rope_score_backend"] = "rope-coeff-reference";
            break;
        case static_cast<int64_t>(kRopeScoreBackendRopeCoeffHeadTile):
            timing["block_w4a2_rope_score_backend"] = "rope-coeff-head-tile";
            break;
        case static_cast<int64_t>(kRopeScoreBackendReferenceQHead):
        default:
            timing["block_w4a2_rope_score_backend"] = "reference-qhead";
            break;
    }
    return py::make_tuple(scores, timing);
}

torch::Tensor block_rescue_w4a2_encoded_value_wv_int4_impl(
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
    torch::Tensor wv_q_packed,
    torch::Tensor wv_scale,
    torch::Tensor wv_min,
    torch::Tensor wv_qsum,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wv_group_size,
    int64_t value_wv_backend,
    int64_t value_weighted_backend,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    bool hot_no_atomic,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    int64_t hot_backend_code,
    BlockRescueW4A2ValueTimingBreakdown* timing_breakdown
) {
    const c10::cuda::CUDAGuard device_guard(alpha.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(alpha.get_device());

    std::unique_ptr<ScopedCudaEventTimer> total_timer;
    if (timing_breakdown != nullptr) {
        total_timer = std::make_unique<ScopedCudaEventTimer>(stream);
        total_timer->start_sync();
    }

    auto validate = [&]() {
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
        (void)meta;
        (void)outlier_k;

        TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
        TORCH_CHECK(num_key_value_heads > 0, "num_key_value_heads must be > 0");
        TORCH_CHECK(head_dim > 0, "head_dim must be > 0");
        TORCH_CHECK(num_heads % num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads");
        validate_alpha_args(alpha, num_heads, encoded_len);

        const int64_t out_dim = num_key_value_heads * head_dim;
        validate_ds_int4_projection_args(wv_q_packed, wv_scale, wv_min, hidden_dim, out_dim, wv_group_size);
        validate_qsum_descriptor(wv_qsum, wv_q_packed, wv_scale, out_dim, hidden_dim, wv_group_size);
    };

    if (timing_breakdown == nullptr) {
        validate();
    } else {
        run_profiled_cuda_phase_void(stream, &timing_breakdown->value_validate_ms, validate);
    }

    torch::Tensor weighted_hidden;
    auto weighted_hidden_call = [&]() {
        return block_rescue_w4a2_weighted_hidden_sum_with_backend(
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
            alpha,
            hidden_dim,
            chunk_tokens,
            outlier_k,
            encoded_len,
            value_weighted_backend,
            cold_q2,
            cold_scale,
            cold_min,
            hot_q4,
            hot_scale,
            hot_min,
            hot_dim_block_ids,
            hot_slot_by_dim_block,
            rescue_dims,
            rescue_values,
            head_group,
            rescue_approx,
            cold_nosync,
            hot_no_atomic,
            hot_group_offsets,
            hot_group_entries,
            hot_active_dim_block_ids,
            hot_backend_code
        );
    };
    if (timing_breakdown == nullptr) {
        weighted_hidden = weighted_hidden_call();
    } else {
        weighted_hidden = run_profiled_cuda_phase(
            stream,
            &timing_breakdown->value_weighted_hidden_sum_ms,
            weighted_hidden_call
        );
    }

    torch::Tensor projected;
    auto projection_call = [&]() {
        return block_rescue_w4a2_project_hidden_to_kv_output_ds_int4_with_backend(
            weighted_hidden,
            wv_q_packed,
            wv_scale,
            wv_min,
            hidden_dim,
            num_heads,
            num_key_value_heads,
            head_dim,
            wv_group_size,
            value_wv_backend
        );
    };
    if (timing_breakdown == nullptr) {
        projected = projection_call();
    } else {
        projected = run_profiled_cuda_phase(stream, &timing_breakdown->value_wv_projection_ms, projection_call);
    }

    auto format_output = [&]() {
        return projected.contiguous();
    };
    torch::Tensor output;
    if (timing_breakdown == nullptr) {
        output = format_output();
    } else {
        output = run_profiled_cuda_phase(stream, &timing_breakdown->value_output_format_ms, format_output);
        timing_breakdown->value_total_ms = total_timer->stop_sync_ms();
        const double known_ms =
            timing_breakdown->value_validate_ms
            + timing_breakdown->value_weighted_hidden_sum_ms
            + timing_breakdown->value_wv_projection_ms
            + timing_breakdown->value_output_format_ms;
        const double other_ms = timing_breakdown->value_total_ms - known_ms;
        timing_breakdown->value_other_ms = other_ms > 0.0 ? other_ms : 0.0;
    }
    return output;
}

torch::Tensor block_rescue_w4a2_encoded_value_wv_int4(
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
    torch::Tensor wv_q_packed,
    torch::Tensor wv_scale,
    torch::Tensor wv_min,
    torch::Tensor wv_qsum,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wv_group_size,
    int64_t value_wv_backend,
    int64_t value_weighted_backend,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    bool hot_no_atomic,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    int64_t hot_backend_code
) {
    return block_rescue_w4a2_encoded_value_wv_int4_impl(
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
        alpha,
        wv_q_packed,
        wv_scale,
        wv_min,
        wv_qsum,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wv_group_size,
        value_wv_backend,
        value_weighted_backend,
        cold_q2,
        cold_scale,
        cold_min,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hot_slot_by_dim_block,
        rescue_dims,
        rescue_values,
        head_group,
        rescue_approx,
        cold_nosync,
        hot_no_atomic,
        hot_group_offsets,
        hot_group_entries,
        hot_active_dim_block_ids,
        hot_backend_code,
        nullptr
    );
}

py::tuple block_rescue_w4a2_encoded_value_wv_int4_profiled(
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
    torch::Tensor wv_q_packed,
    torch::Tensor wv_scale,
    torch::Tensor wv_min,
    torch::Tensor wv_qsum,
    int64_t hidden_dim,
    int64_t chunk_tokens,
    int64_t outlier_k,
    int64_t encoded_len,
    int64_t num_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    int64_t wv_group_size,
    int64_t value_wv_backend,
    int64_t value_weighted_backend,
    torch::Tensor cold_q2,
    torch::Tensor cold_scale,
    torch::Tensor cold_min,
    torch::Tensor hot_q4,
    torch::Tensor hot_scale,
    torch::Tensor hot_min,
    torch::Tensor hot_dim_block_ids,
    torch::Tensor hot_slot_by_dim_block,
    torch::Tensor rescue_dims,
    torch::Tensor rescue_values,
    int64_t head_group,
    bool rescue_approx,
    bool cold_nosync,
    bool hot_no_atomic,
    torch::Tensor hot_group_offsets,
    torch::Tensor hot_group_entries,
    torch::Tensor hot_active_dim_block_ids,
    int64_t hot_backend_code
) {
    BlockRescueW4A2ValueTimingBreakdown timing_breakdown;
    auto output = block_rescue_w4a2_encoded_value_wv_int4_impl(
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
        alpha,
        wv_q_packed,
        wv_scale,
        wv_min,
        wv_qsum,
        hidden_dim,
        chunk_tokens,
        outlier_k,
        encoded_len,
        num_heads,
        num_key_value_heads,
        head_dim,
        wv_group_size,
        value_wv_backend,
        value_weighted_backend,
        cold_q2,
        cold_scale,
        cold_min,
        hot_q4,
        hot_scale,
        hot_min,
        hot_dim_block_ids,
        hot_slot_by_dim_block,
        rescue_dims,
        rescue_values,
        head_group,
        rescue_approx,
        cold_nosync,
        hot_no_atomic,
        hot_group_offsets,
        hot_group_entries,
        hot_active_dim_block_ids,
        hot_backend_code,
        &timing_breakdown
    );
    return py::make_tuple(output, timing_breakdown.to_dict());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "project_kv_debug",
        &block_rescue_w4a2_project_kv_debug,
        "Project compressed block-rescue payloads to K/V using DeepSpeed INT4 descriptors (debug oracle)",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("wk_qsum"),
        py::arg("wv_q_packed"),
        py::arg("wv_scale"),
        py::arg("wv_min"),
        py::arg("wv_qsum"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("wv_group_size")
    );
    m.def(
        "project_query_wk_hidden",
        &block_rescue_w4a2_project_query_wk_hidden_cuda,
        "Project query states into hidden coefficients using block_rescue_w4a2 DeepSpeed INT4 W_K",
        py::arg("q"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("hidden_dim"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size")
    );
    m.def(
        "project_query_wk_hidden_batch",
        &block_rescue_w4a2_project_query_wk_hidden_batch_cuda,
        "Project batched query states into hidden coefficients using block_rescue_w4a2 DeepSpeed INT4 W_K",
        py::arg("q_batch"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("hidden_dim"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size")
    );
    m.def(
        "scores_hot_rescue_from_hidden_coeffs",
        &block_rescue_w4a2_scores_hot_rescue_from_hidden_coeffs_cuda,
        "Compute combined hot INT4 plus rescue score contribution from precomputed hidden coefficients",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len")
    );
    m.def(
        "scores_hot_from_hidden_coeffs",
        &block_rescue_w4a2_scores_hot_from_hidden_coeffs_cuda,
        "Compute hot INT4 score contribution from precomputed hidden coefficients",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len")
    );
    m.def(
        "hot_int4_score_tensor_ab_cuda_debug",
        &block_rescue_w4a2_hot_int4_score_tensor_ab_cuda_debug,
        "Debug-only hot INT4 score tensor B backend using q4 x q4 integer-dot correction",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("q"),
        py::arg("wk_q_packed_reordered"),
        py::arg("wk_scale_reordered"),
        py::arg("wk_min_reordered"),
        py::arg("sampled_heads"),
        py::arg("sampled_tokens"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim")
    );
    m.def(
        "hot_int4_score_intdot_tiled_v1_debug",
        &block_rescue_w4a2_hot_int4_score_intdot_tiled_v1_debug,
        "Prototype tiled HOT INT4 score B backend using q4 x q4 integer-dot correction",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("q"),
        py::arg("wk_q_packed_reordered"),
        py::arg("wk_scale_reordered"),
        py::arg("wk_min_reordered"),
        py::arg("sampled_heads"),
        py::arg("sampled_tokens"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim")
    );
    m.def(
        "hot_int4_score_intdot_compact_v1_debug",
        &block_rescue_w4a2_hot_int4_score_intdot_compact_v1_debug,
        "Prototype compact-list HOT INT4 score B backend using q4 x q4 integer-dot correction",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("hot_dim_group_list"),
        py::arg("hot_ordinal_list"),
        py::arg("hidden_qsum"),
        py::arg("q"),
        py::arg("wk_q_packed_reordered"),
        py::arg("wk_scale_reordered"),
        py::arg("wk_min_reordered"),
        py::arg("wk_qsum_reordered"),
        py::arg("sampled_heads"),
        py::arg("sampled_tokens"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim")
    );
    m.def(
        "score_hot_from_native_hidden_coeffs_int4",
        &block_rescue_w4a2_scores_hot_from_native_hidden_coeffs_int4_cuda,
        "Compute hot INT4 score contribution directly from native staging tensors and precomputed hidden coefficients",
        py::arg("hot_q4"),
        py::arg("hot_scale"),
        py::arg("hot_min"),
        py::arg("hot_dim_block_ids"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("hot_k")
    );
    m.def(
        "scores_cold_from_compact_native_tile_hidden_coeffs_int2",
        &block_rescue_w4a2_scores_cold_from_compact_native_tile_hidden_coeffs_int2_cuda,
        "Compute cold INT2 score contribution with native-tile traversal directly from the compact payload arena",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len")
    );
    m.def(
        "scores_hot_from_compact_native_tile_hidden_coeffs_int4",
        &block_rescue_w4a2_scores_hot_from_compact_native_tile_hidden_coeffs_int4_cuda,
        "Compute hot INT4 score contribution with native-tile traversal directly from the compact payload arena",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len")
    );
    m.def(
        "scores_rescue_from_hidden_coeffs",
        &block_rescue_w4a2_scores_rescue_from_hidden_coeffs_cuda,
        "Compute sparse rescue score contribution from precomputed hidden coefficients",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len")
    );
    m.def(
        "scores_cold_from_hidden_coeffs_int2",
        &block_rescue_w4a2_scores_cold_from_hidden_coeffs_int2_cuda,
        "Compute cold INT2 score contribution from precomputed hidden coefficients",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("hidden_coeffs"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len")
    );
    m.def(
        "score_wk_int4_no_rope",
        &block_rescue_w4a2_score_wk_int4_no_rope,
        "OPT/no-RoPE block_rescue_w4a2 score path: compressed hidden x DeepSpeed INT4 W_K without materializing K_past",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("wk_qsum"),
        py::arg("wk_q_packed_reordered"),
        py::arg("wk_scale_reordered"),
        py::arg("wk_min_reordered"),
        py::arg("wk_qsum_reordered"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("cold_score_backend"),
        py::arg("softmax_scale"),
        py::arg("cold_q2") = torch::Tensor(),
        py::arg("cold_scale") = torch::Tensor(),
        py::arg("cold_min") = torch::Tensor(),
        py::arg("hot_score_backend") = static_cast<int64_t>(kHotScoreBackendCompact),
        py::arg("hot_q4") = torch::Tensor(),
        py::arg("hot_scale") = torch::Tensor(),
        py::arg("hot_min") = torch::Tensor(),
        py::arg("hot_dim_block_ids") = torch::Tensor(),
        py::arg("heads_per_cta") = static_cast<int64_t>(4)
    );
    m.def(
        "score_wk_int4_no_rope_profiled",
        &block_rescue_w4a2_score_wk_int4_no_rope_profiled,
        "Profiled OPT/no-RoPE block_rescue_w4a2 score path with CUDA-event timing breakdown",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("wk_qsum"),
        py::arg("wk_q_packed_reordered"),
        py::arg("wk_scale_reordered"),
        py::arg("wk_min_reordered"),
        py::arg("wk_qsum_reordered"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("cold_score_backend"),
        py::arg("softmax_scale"),
        py::arg("cold_q2") = torch::Tensor(),
        py::arg("cold_scale") = torch::Tensor(),
        py::arg("cold_min") = torch::Tensor(),
        py::arg("hot_score_backend") = static_cast<int64_t>(kHotScoreBackendCompact),
        py::arg("hot_q4") = torch::Tensor(),
        py::arg("hot_scale") = torch::Tensor(),
        py::arg("hot_min") = torch::Tensor(),
        py::arg("hot_dim_block_ids") = torch::Tensor(),
        py::arg("heads_per_cta") = static_cast<int64_t>(4)
    );
    m.def(
        "score_wk_int4_no_rope_batch",
        &block_rescue_w4a2_score_wk_int4_no_rope_batch,
        "Batched OPT/no-RoPE block_rescue_w4a2 score path for compact native-tile hidden coefficients",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_batch"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("wk_qsum"),
        py::arg("wk_q_packed_reordered"),
        py::arg("wk_scale_reordered"),
        py::arg("wk_min_reordered"),
        py::arg("wk_qsum_reordered"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("cold_score_backend"),
        py::arg("softmax_scale"),
        py::arg("cold_q2") = torch::Tensor(),
        py::arg("cold_scale") = torch::Tensor(),
        py::arg("cold_min") = torch::Tensor(),
        py::arg("hot_score_backend") = static_cast<int64_t>(kHotScoreBackendCompact),
        py::arg("hot_q4") = torch::Tensor(),
        py::arg("hot_scale") = torch::Tensor(),
        py::arg("hot_min") = torch::Tensor(),
        py::arg("hot_dim_block_ids") = torch::Tensor()
    );
    m.def(
        "debug_rope_packed_dot_compare",
        &block_rescue_w4a2_debug_rope_packed_dot_compare_cuda,
        "Debug-only scalar-vs-DP4A packed RoPE dot helper comparison",
        py::arg("hidden_rows"),
        py::arg("wk_group_bases"),
        py::arg("out_dims"),
        py::arg("mode")
    );
    m.def(
        "score_wk_int4_rope",
        &block_rescue_w4a2_score_wk_int4_rope_cuda,
        "LLaMA/RoPE block_rescue_w4a2 score path: RoPE-aware compressed hidden x DeepSpeed INT4 W_K without materializing K_past",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_raw"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("token_positions"),
        py::arg("current_position_ids"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale"),
        py::arg("wk_q_packed_reordered") = torch::Tensor(),
        py::arg("wk_scale_reordered") = torch::Tensor(),
        py::arg("wk_min_reordered") = torch::Tensor(),
        py::arg("wk_qsum_reordered") = torch::Tensor(),
        py::arg("rope_score_backend") = static_cast<int64_t>(kRopeScoreBackendReferenceQHead)
    );
    m.def(
        "score_wk_int4_rope_profiled",
        &block_rescue_w4a2_score_wk_int4_rope_profiled,
        "Profiled LLaMA/RoPE block_rescue_w4a2 score path with CUDA-event total timing",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_raw"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("token_positions"),
        py::arg("current_position_ids"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale"),
        py::arg("wk_q_packed_reordered") = torch::Tensor(),
        py::arg("wk_scale_reordered") = torch::Tensor(),
        py::arg("wk_min_reordered") = torch::Tensor(),
        py::arg("wk_qsum_reordered") = torch::Tensor(),
        py::arg("rope_score_backend") = static_cast<int64_t>(kRopeScoreBackendReferenceQHead)
    );

    m.def(
        "score_wk_int4_rope_batch",
        &block_rescue_w4a2_score_wk_int4_rope_batch_cuda,
        "Batched LLaMA/RoPE block_rescue_w4a2 packed score path without per-batch Python launches",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_batch"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("token_positions"),
        py::arg("current_position_ids"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale"),
        py::arg("wk_q_packed_reordered") = torch::Tensor(),
        py::arg("wk_scale_reordered") = torch::Tensor(),
        py::arg("wk_min_reordered") = torch::Tensor(),
        py::arg("wk_qsum_reordered") = torch::Tensor(),
        py::arg("rope_score_backend") = static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
    );
    m.def(
        "score_wk_int4_rope_batch_profiled",
        &block_rescue_w4a2_score_wk_int4_rope_batch_profiled,
        "Profiled batched LLaMA/RoPE block_rescue_w4a2 packed score path with CUDA-event timing",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_batch"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("token_positions"),
        py::arg("current_position_ids"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale"),
        py::arg("wk_q_packed_reordered") = torch::Tensor(),
        py::arg("wk_scale_reordered") = torch::Tensor(),
        py::arg("wk_min_reordered") = torch::Tensor(),
        py::arg("wk_qsum_reordered") = torch::Tensor(),
        py::arg("rope_score_backend") = static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
    );
    m.def(
        "score_wk_int4_rope_batch_multi_arena",
        &block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_cuda,
        "Multi-arena batched LLaMA/RoPE block_rescue_w4a2 packed score path without per-batch Python launches",
        py::arg("payload_arena_ptrs"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_batch"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("token_positions"),
        py::arg("current_position_ids"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale"),
        py::arg("wk_q_packed_reordered") = torch::Tensor(),
        py::arg("wk_scale_reordered") = torch::Tensor(),
        py::arg("wk_min_reordered") = torch::Tensor(),
        py::arg("wk_qsum_reordered") = torch::Tensor(),
        py::arg("rope_score_backend") = static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
    );
    m.def(
        "score_wk_int4_rope_batch_multi_arena_profiled",
        &block_rescue_w4a2_score_wk_int4_rope_batch_multi_arena_profiled,
        "Profiled multi-arena batched LLaMA/RoPE block_rescue_w4a2 packed score path with CUDA-event timing",
        py::arg("payload_arena_ptrs"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("q_batch"),
        py::arg("wk_q_packed"),
        py::arg("wk_scale"),
        py::arg("wk_min"),
        py::arg("token_positions"),
        py::arg("current_position_ids"),
        py::arg("cos"),
        py::arg("sin"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("rescue_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wk_group_size"),
        py::arg("softmax_scale"),
        py::arg("wk_q_packed_reordered") = torch::Tensor(),
        py::arg("wk_scale_reordered") = torch::Tensor(),
        py::arg("wk_min_reordered") = torch::Tensor(),
        py::arg("wk_qsum_reordered") = torch::Tensor(),
        py::arg("rope_score_backend") = static_cast<int64_t>(kRopeScoreBackendRopePackedCoeffHeadTile)
    );
    m.def(
        "project_hidden_to_kv_output_ds_int4",
        &block_rescue_w4a2_project_hidden_to_kv_output_ds_int4,
        "Project weighted hidden states to V output using block_rescue_w4a2 DeepSpeed INT4 W_V with selectable backend",
        py::arg("hidden"),
        py::arg("q_packed"),
        py::arg("q_scale"),
        py::arg("q_min"),
        py::arg("hidden_dim"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("group_size"),
        py::arg("value_wv_backend") = static_cast<int64_t>(kValueWvBackendReference)
    );
    m.def(
        "build_weighted_hidden_native_staging",
        &block_rescue_w4a2_build_weighted_hidden_native_staging,
        "Build block-optimized weighted-hidden native staging tensors from compact block_rescue_w4a2 metadata",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("seq_block_chunk_indices"),
        py::arg("seq_block_local_block_indices"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("encoded_len"),
        py::arg("rescue_k"),
        py::arg("hot_k")
    );
    m.def("get_debug_counters", &block_rescue_w4a2_get_debug_counters, "Get BlockW4A2 extension debug counters");
    m.def("reset_debug_counters", &block_rescue_w4a2_reset_debug_counters, "Reset BlockW4A2 extension debug counters");
    m.def(
        "weighted_hidden_sum",
        &block_rescue_w4a2_weighted_hidden_sum,
        "Compute block_rescue_w4a2 weighted hidden states with selectable backend",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("alpha"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len"),
        py::arg("value_weighted_backend") = static_cast<int64_t>(kValueWeightedBackendReference),
        py::arg("cold_q2") = torch::Tensor(),
        py::arg("cold_scale") = torch::Tensor(),
        py::arg("cold_min") = torch::Tensor(),
        py::arg("hot_q4") = torch::Tensor(),
        py::arg("hot_scale") = torch::Tensor(),
        py::arg("hot_min") = torch::Tensor(),
        py::arg("hot_dim_block_ids") = torch::Tensor(),
        py::arg("hot_slot_by_dim_block") = torch::Tensor(),
        py::arg("rescue_dims") = torch::Tensor(),
        py::arg("rescue_values") = torch::Tensor(),
        py::arg("head_group") = static_cast<int64_t>(4),
        py::arg("rescue_approx") = true,
        py::arg("cold_nosync") = true,
        py::arg("hot_no_atomic") = false,
        py::arg("hot_group_offsets") = torch::Tensor(),
        py::arg("hot_group_entries") = torch::Tensor(),
        py::arg("hot_active_dim_block_ids") = torch::Tensor(),
        py::arg("hot_backend_code") = static_cast<int64_t>(kHotBackendUnset)
    );
    m.def(
        "encoded_value_wv_int4",
        &block_rescue_w4a2_encoded_value_wv_int4,
        "Compressed-domain encoded value path: softmax weights x compressed hidden x DeepSpeed INT4 W_V without materializing V_past",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("alpha"),
        py::arg("wv_q_packed"),
        py::arg("wv_scale"),
        py::arg("wv_min"),
        py::arg("wv_qsum"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wv_group_size"),
        py::arg("value_wv_backend") = static_cast<int64_t>(kValueWvBackendReference),
        py::arg("value_weighted_backend") = static_cast<int64_t>(kValueWeightedBackendReference),
        py::arg("cold_q2") = torch::Tensor(),
        py::arg("cold_scale") = torch::Tensor(),
        py::arg("cold_min") = torch::Tensor(),
        py::arg("hot_q4") = torch::Tensor(),
        py::arg("hot_scale") = torch::Tensor(),
        py::arg("hot_min") = torch::Tensor(),
        py::arg("hot_dim_block_ids") = torch::Tensor(),
        py::arg("hot_slot_by_dim_block") = torch::Tensor(),
        py::arg("rescue_dims") = torch::Tensor(),
        py::arg("rescue_values") = torch::Tensor(),
        py::arg("head_group") = static_cast<int64_t>(4),
        py::arg("rescue_approx") = true,
        py::arg("cold_nosync") = true,
        py::arg("hot_no_atomic") = false,
        py::arg("hot_group_offsets") = torch::Tensor(),
        py::arg("hot_group_entries") = torch::Tensor(),
        py::arg("hot_active_dim_block_ids") = torch::Tensor(),
        py::arg("hot_backend_code") = static_cast<int64_t>(kHotBackendUnset)
    );
    m.def(
        "encoded_value_wv_int4_profiled",
        &block_rescue_w4a2_encoded_value_wv_int4_profiled,
        "Profiled compressed-domain encoded value path with CUDA-event timing breakdown",
        py::arg("payload_arena"),
        py::arg("payload_offsets"),
        py::arg("payload_lengths"),
        py::arg("token_chunk_indices"),
        py::arg("token_local_indices"),
        py::arg("rescue_indices_offsets"),
        py::arg("rescue_values_offsets"),
        py::arg("int4_scale_offsets"),
        py::arg("int4_min_offsets"),
        py::arg("int4_payload_offsets"),
        py::arg("int2_scale_offsets"),
        py::arg("int2_min_offsets"),
        py::arg("int2_payload_offsets"),
        py::arg("int4_block_ordinals"),
        py::arg("int2_block_ordinals"),
        py::arg("alpha"),
        py::arg("wv_q_packed"),
        py::arg("wv_scale"),
        py::arg("wv_min"),
        py::arg("wv_qsum"),
        py::arg("hidden_dim"),
        py::arg("chunk_tokens"),
        py::arg("outlier_k"),
        py::arg("encoded_len"),
        py::arg("num_heads"),
        py::arg("num_key_value_heads"),
        py::arg("head_dim"),
        py::arg("wv_group_size"),
        py::arg("value_wv_backend") = static_cast<int64_t>(kValueWvBackendReference),
        py::arg("value_weighted_backend") = static_cast<int64_t>(kValueWeightedBackendReference),
        py::arg("cold_q2") = torch::Tensor(),
        py::arg("cold_scale") = torch::Tensor(),
        py::arg("cold_min") = torch::Tensor(),
        py::arg("hot_q4") = torch::Tensor(),
        py::arg("hot_scale") = torch::Tensor(),
        py::arg("hot_min") = torch::Tensor(),
        py::arg("hot_dim_block_ids") = torch::Tensor(),
        py::arg("hot_slot_by_dim_block") = torch::Tensor(),
        py::arg("rescue_dims") = torch::Tensor(),
        py::arg("rescue_values") = torch::Tensor(),
        py::arg("head_group") = static_cast<int64_t>(4),
        py::arg("rescue_approx") = true,
        py::arg("cold_nosync") = true,
        py::arg("hot_no_atomic") = false,
        py::arg("hot_group_offsets") = torch::Tensor(),
        py::arg("hot_group_entries") = torch::Tensor(),
        py::arg("hot_active_dim_block_ids") = torch::Tensor(),
        py::arg("hot_backend_code") = static_cast<int64_t>(kHotBackendUnset)
    );
}

}  // namespace block_rescue_w4a2
