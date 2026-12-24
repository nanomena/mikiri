#include "mikiri/core/runtime.hpp"
#include "mikiri/core/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace mikiri {
namespace {

inline void relu_squared(float* values, size_t count) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        const __m512 x = _mm512_loadu_ps(values + i);
        const __m512 v = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ), x);
        _mm512_storeu_ps(values + i, _mm512_mul_ps(v, v));
    }
#endif
    for (; i < count; ++i) {
        const float v = values[i] > 0.0f ? values[i] : 0.0f;
        values[i] = v * v;
    }
}

inline void temporal_scores(const float* query, const float* keys, int count, int dim, float scale, float* scores) {
    int j = 0;
    // Independent keys share each query load. Each dot still sums in dimension order.
    constexpr int block = 4;
    for (; j + block <= count; j += block) {
        float dots[block] = {};
        for (int d = 0; d < dim; ++d) {
            for (int i = 0; i < block; ++i) dots[i] += query[d] * keys[static_cast<size_t>(j + i) * dim + d];
        }
        for (int i = 0; i < block; ++i) scores[j + i] = dots[i] * scale;
    }
    for (; j < count; ++j) {
        const float* key = keys + static_cast<size_t>(j) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += query[d] * key[d];
        scores[j] = dot * scale;
    }
}

inline void rms_norm_rows(const float* in, float* out, int32_t num_rows, int32_t dim, float eps) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (int32_t r = 0; r < num_rows; ++r) {
        const float* x = in + static_cast<size_t>(r) * dim;
        float* y = out + static_cast<size_t>(r) * dim;
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < dim; ++d) sum_sq += x[d] * x[d];
        const float scale = 1.0f / std::sqrt(sum_sq * inv_dim + eps);
        for (int32_t d = 0; d < dim; ++d) y[d] = x[d] * scale;
    }
}

inline void rms_norm_inplace_with_gain(float* x, const float* gain, int32_t dim, float eps) {
    float sum_sq = 0.0f;
    for (int32_t d = 0; d < dim; ++d) sum_sq += x[d] * x[d];
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    for (int32_t d = 0; d < dim; ++d) x[d] = (x[d] * scale) * gain[d];
}

inline void rotate_half_split_inplace(float* x, const float* cos_buf, const float* sin_buf, int32_t dim) {
    const int32_t half = dim / 2;
    for (int32_t i = 0; i < half; ++i) {
        const float a = x[i];
        const float b = x[i + half];
        const float c = cos_buf[i];
        const float s = sin_buf[i];
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

inline void softmax_inplace(float* x, int32_t len) {
    float mx = x[0];
    for (int32_t i = 1; i < len; ++i) {
        if (x[i] > mx) mx = x[i];
    }
    float sum = 0.0f;
    for (int32_t i = 0; i < len; ++i) {
        float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    const float inv = 1.0f / sum;
    for (int32_t i = 0; i < len; ++i) x[i] *= inv;
}

// Read adjacent keys together without changing the dimension order of any dot product.
void transpose_keys(const float* keys, size_t stride, size_t count, int dim, float* dst) {
    for (size_t i = 0; i < count; ++i) {
        for (int d = 0; d < dim; ++d) dst[d * count + i] = keys[i * stride + d];
    }
}

constexpr int score_block = 16;

void transposed_scores(const float* query, const float* keys, size_t stride, int count, int dim,
                       float scale, float* scores) {
    // Both spatial profiles have at least one full block. Shorter temporal windows use temporal_scores.
    // Overlap the last block to stay inside the visible window.
    for (int j = 0;; j = std::min(j + score_block, count - score_block)) {
        float dots[score_block] = {};
#if defined(__GNUC__) && __GNUC__ >= 14 && !defined(__FP_FAST_FMAF)
        // Vectorize across keys. On FMA targets this can change rounding.
#pragma GCC novector
#endif
        for (int d = 0; d < dim; ++d) {
            const float* row = keys + d * stride + j;
#if defined(__GNUC__) && __GNUC__ >= 14 && !defined(__FP_FAST_FMAF)
            // Full unrolling can leave GCC with 16 scalar accumulators.
#pragma GCC unroll 4
#endif
            for (int i = 0; i < score_block; ++i) dots[i] += query[d] * row[i];
        }
        for (int i = 0; i < score_block; ++i) scores[j + i] = dots[i] * scale;
        if (j + score_block == count) break;
    }
}

template<int Width>
void attention_value_block(const float* scores, const float* values, int stride, int count, float* out) {
    float sums[Width] = {};
#if defined(__GNUC__) && __GNUC__ >= 14
    // Vectorize across values to preserve the multiply-add order for each sum.
#pragma GCC novector
#endif
    for (int i = 0; i < count; ++i) {
        const float* v = values + static_cast<size_t>(i) * stride;
        for (int j = 0; j < Width; ++j) sums[j] += scores[i] * v[j];
    }
    std::memcpy(out, sums, sizeof(sums));
}

void attention_values(const float* scores, const float* values, int stride, int count, int dim, float* out) {
    int d = 0;
    for (; d <= dim - 32; d += 32) attention_value_block<32>(scores, values + d, stride, count, out + d);
    for (; d <= dim - 4; d += 4) attention_value_block<4>(scores, values + d, stride, count, out + d);
    for (; d < dim; ++d) attention_value_block<1>(scores, values + d, stride, count, out + d);
}

void spatial_attention(int frames, int keys, int heads, int dim, float scale, const float* q,
                       const float* k, const float* v, int stride, float* out, Workspace& ws) {
    ws.head_buf.resize(static_cast<size_t>(keys) * dim);
    for (int bt = 0; bt < frames; ++bt) {
        for (int h = 0; h < heads; ++h) {
            const size_t offset = static_cast<size_t>(bt) * keys * stride + static_cast<size_t>(h) * dim;
            transpose_keys(k + offset, stride, keys, dim, ws.head_buf.data());
            for (int i = 0; i < keys; ++i) {
                const float* query = q + offset + static_cast<size_t>(i) * stride;
                transposed_scores(query, ws.head_buf.data(), keys, keys, dim, scale, ws.scores.data());
                softmax_inplace(ws.scores.data(), keys);
                float* dst = out + ((static_cast<size_t>(bt) * keys + i) * heads + h) * dim;
                attention_values(ws.scores.data(), v + offset, stride, keys, dim, dst);
            }
        }
    }
}

inline void embed_tokens(
    const TensorView& cell_table,
    const TensorView& key_table,
    const std::vector<float>& entry_inv_freq,
    const int16_t* cells,
    int32_t B,
    int32_t T,
    int32_t K,
    int32_t slots,
    int32_t cell_vocab,
    int32_t D,
    float* out_rows
) {
    const float* ctab = cell_table.f32();
    const float* ktab = key_table.f32();
    const int32_t half = D / 2;
    std::vector<float> cos_buf(static_cast<size_t>(half));
    std::vector<float> sin_buf(static_cast<size_t>(half));

    for (int32_t b = 0; b < B; ++b) {
        const float log_alpha = std::log(kAlpha);
        for (int32_t j = 0; j < half; ++j) {
            const float angle = log_alpha * entry_inv_freq[static_cast<size_t>(j)];
            cos_buf[static_cast<size_t>(j)] = std::cos(angle);
            sin_buf[static_cast<size_t>(j)] = std::sin(angle);
        }
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t k = 0; k < K; ++k) {
                const size_t row_idx = (static_cast<size_t>(b) * T + t) * K + k;
                float* dst = out_rows + row_idx * D;
                std::memcpy(dst, ktab + static_cast<size_t>(k) * D, static_cast<size_t>(D) * sizeof(float));
                const int16_t* ids = cells + row_idx * slots;
                for (int32_t s = 0; s < slots; ++s) {
                    const int32_t id = ids[s];
                    if (id == -1) continue;
                    if (id < 0 || id >= cell_vocab) {
                        throw std::runtime_error("mikiri: cell token id out of vocabulary range");
                    }
                    const float* emb = ctab + static_cast<size_t>(id) * D;
                    for (int32_t d = 0; d < D; ++d) dst[d] += emb[d];
                }
                rotate_half_split_inplace(dst, cos_buf.data(), sin_buf.data(), D);
            }
        }
    }
}

}  // namespace

RingHistory::RingHistory(const MikiriModel& model)
    : spec_(model.actor()), dtype_(model.matrix_dtype()), identity_(model.identity()) {}

RingHistory::RingHistory(const MikiriModel& model, uint8_t* storage, size_t size, int64_t position,
                         const uint8_t model_sha256[32])
    : RingHistory(model) {
    if (!model_sha256 || std::memcmp(model_sha256, identity_.data(), identity_.size()) != 0) {
        throw std::runtime_error("mikiri: external ring belongs to a different model");
    }
    if (size != storage_bytes() || (size && !storage)) {
        throw std::runtime_error("mikiri: external ring storage byte size mismatch");
    }
    if (position < 0) throw std::runtime_error("mikiri: negative ring position");
    data_ = storage;
    position_ = position;
}

RingHistory::RingHistory(const RingHistory& other)
    : spec_(other.spec_), dtype_(other.dtype_), position_(other.position_), identity_(other.identity_) {
    if (valid_length()) {
        allocate_storage();
        std::memcpy(data_, other.data_, storage_bytes());
    }
}

void RingHistory::allocate_storage() {
    owned_.resize(storage_bytes());
    data_ = owned_.data();
}

void RingHistory::reset() {
    position_ = 0;
}

int32_t RingHistory::valid_length() const {
    return static_cast<int32_t>(std::min<int64_t>(position_, spec_.ring_capacity()));
}

size_t RingHistory::slot_bytes() const {
    return spec_.temporal_head_dim * (dtype_ == DType::BF16 ? sizeof(uint16_t) : sizeof(float));
}

size_t RingHistory::storage_bytes() const {
    return packed_bytes(spec_.ring_capacity());
}

// Before wraparound each stream has a contiguous live prefix. The rest may
// still contain bytes from an earlier hand and never leaves the process.
size_t RingHistory::packed_bytes(int64_t position) const {
    return slot_bytes() * spec_.layers * 2 * spec_.kv_streams() *
           std::min<int64_t>(position, spec_.ring_capacity());
}

namespace {
void copy_live_slots(uint8_t* dst, const uint8_t* src, size_t bytes, size_t dst_stride, size_t src_stride) {
    const size_t live = std::min(dst_stride, src_stride);
    if (!bytes) return;
    if (dst_stride == src_stride) {
        std::memcpy(dst, src, bytes);
        return;
    }
    for (size_t i = 0; i < bytes / live; ++i) {
        std::memcpy(dst + i * dst_stride, src + i * src_stride, live);
    }
}
}  // namespace

void RingHistory::pack(uint8_t* dst) const {
    copy_live_slots(dst, data_, packed_bytes(position_), slot_bytes() * valid_length(),
                    slot_bytes() * spec_.ring_capacity());
}

void RingHistory::unpack(const uint8_t* src, int64_t position) {
    if (!data_ && packed_bytes(position)) allocate_storage();
    position_ = position;
    copy_live_slots(data_, src, packed_bytes(position_), slot_bytes() * spec_.ring_capacity(),
                    slot_bytes() * valid_length());
}

size_t RingHistory::byte_offset(int32_t layer, int32_t is_val, int32_t stream, int32_t slot) const {
    const size_t streams = static_cast<size_t>(spec_.kv_streams());
    const size_t cap = static_cast<size_t>(spec_.ring_capacity());
    return ((((static_cast<size_t>(layer) * 2u + static_cast<size_t>(is_val)) * streams +
              static_cast<size_t>(stream)) * cap + static_cast<size_t>(slot)) * slot_bytes());
}

void RingHistory::write_kv(int32_t layer, int32_t stream, int32_t slot, const float* k_vec, const float* v_vec) {
    const int32_t hd = spec_.temporal_head_dim;
    const size_t k_off = byte_offset(layer, 0, stream, slot);
    const size_t v_off = byte_offset(layer, 1, stream, slot);
    if (dtype_ == DType::BF16) {
        for (int32_t d = 0; d < hd; ++d) {
            const uint16_t k = f32_to_bf16_rne(k_vec[d]), v = f32_to_bf16_rne(v_vec[d]);
            std::memcpy(data_ + k_off + d * sizeof(k), &k, sizeof(k));
            std::memcpy(data_ + v_off + d * sizeof(v), &v, sizeof(v));
        }
    } else {
        std::memcpy(data_ + k_off, k_vec, static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(data_ + v_off, v_vec, static_cast<size_t>(hd) * sizeof(float));
    }
}

void RingHistory::read_kv(int32_t layer, int32_t stream, int32_t slot, float* k_out, float* v_out) const {
    const int32_t hd = spec_.temporal_head_dim;
    const size_t k_off = byte_offset(layer, 0, stream, slot);
    const size_t v_off = byte_offset(layer, 1, stream, slot);
    if (dtype_ == DType::BF16) {
        for (int32_t d = 0; d < hd; ++d) {
            uint16_t k, v;
            std::memcpy(&k, data_ + k_off + d * sizeof(k), sizeof(k));
            std::memcpy(&v, data_ + v_off + d * sizeof(v), sizeof(v));
            k_out[d] = bf16_to_f32(k);
            v_out[d] = bf16_to_f32(v);
        }
    } else {
        std::memcpy(k_out, data_ + k_off, static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(v_out, data_ + v_off, static_cast<size_t>(hd) * sizeof(float));
    }
}

void RingHistory::advance_counters(int32_t steps) {
    position_ += steps;
}

MikiriRunner::MikiriRunner(std::shared_ptr<const MikiriModel> model) : model_(std::move(model)) {
    if (!model_) throw std::runtime_error("mikiri: MikiriRunner requires a non-null model");
}

void MikiriRunner::advance(
    RingHistory& ring,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    const RingHistory* read_ptr = &ring;
    RingHistory* write_ptr = &ring;
    run_batch_impl(1, &read_ptr, &write_ptr, cells, legal_masks, frames, with_outcome, ws, out);
}

void MikiriRunner::probe(
    const RingHistory& parent,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    const RingHistory* read_ptr = &parent;
    RingHistory* write_ptr = nullptr;
    run_batch_impl(1, &read_ptr, &write_ptr, cells, legal_masks, frames, with_outcome, ws, out);
}

void MikiriRunner::advance_batch(
    const std::vector<RingHistory*>& rings,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    if (rings.empty()) throw std::runtime_error("mikiri: advance_batch requires at least one ring");
    std::vector<const RingHistory*> read_ptrs(rings.size());
    for (size_t i = 0; i < rings.size(); ++i) {
        if (!rings[i]) throw std::runtime_error("mikiri: null ring in advance_batch");
        read_ptrs[i] = rings[i];
    }
    run_batch_impl(
        static_cast<int32_t>(rings.size()), read_ptrs.data(), rings.data(),
        cells, legal_masks, frames, with_outcome, ws, out
    );
}

void MikiriRunner::temporal_attention(
    int32_t B, int32_t T, const RingHistory* const* rings, int32_t layer,
    const float* queries, int32_t query_stride, const float* keys, const float* values, int32_t kv_stride,
    float* output, Workspace& ws
) const {
    const ActorSpec& as = model_->actor();
    const int32_t dim = as.temporal_head_dim;
    const int32_t group = as.temporal_heads / as.temporal_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int32_t b = 0; b < B; ++b) {
        const RingHistory& ring = *rings[b];
        const int32_t previous = ring.valid_length();
        const size_t span = static_cast<size_t>(previous) + T;
        // Amortize the transpose across queries in a chunk.
        const bool transpose = T >= 8 && span >= score_block && as.window >= score_block;
        if (transpose) ws.head_buf.resize(span * dim);
        for (int32_t k = 0; k < as.keys; ++k) {
            for (int32_t m = 0; m < as.temporal_kv_heads; ++m) {
                // Expand each stream once in chronological order. Query t sees only
                // the last window ending at previous + t, even when T exceeds it.
                const int32_t stream = k * as.temporal_kv_heads + m;
                for (int32_t i = 0; i < previous; ++i) {
                    const int32_t slot = static_cast<int32_t>((ring.position() - previous + i) % as.ring_capacity());
                    const size_t offset = static_cast<size_t>(i) * dim;
                    ring.read_kv(layer, stream, slot, ws.temp_k.data() + offset, ws.temp_v.data() + offset);
                }
                for (int32_t t = 0; t < T; ++t) {
                    const size_t row = (static_cast<size_t>(b) * T + t) * as.keys + k;
                    const size_t src = row * kv_stride + static_cast<size_t>(m) * dim;
                    const size_t dst = (static_cast<size_t>(previous) + t) * dim;
                    std::memcpy(ws.temp_k.data() + dst, keys + src, dim * sizeof(float));
                    std::memcpy(ws.temp_v.data() + dst, values + src, dim * sizeof(float));
                }
                if (transpose) transpose_keys(ws.temp_k.data(), dim, span, dim, ws.head_buf.data());
                for (int32_t t = 0; t < T; ++t) {
                    const size_t row = (static_cast<size_t>(b) * T + t) * as.keys + k;
                    const size_t end = static_cast<size_t>(previous) + t + 1;
                    const int32_t length = static_cast<int32_t>(std::min<size_t>(end, as.window));
                    const size_t begin = (end - length) * dim;
                    for (int32_t h = m * group; h < (m + 1) * group; ++h) {
                        const float* q = queries + row * query_stride + static_cast<size_t>(h) * dim;
                        if (transpose && length >= score_block) {
                            transposed_scores(q, ws.head_buf.data() + (end - length), span, length,
                                              dim, scale, ws.scores.data());
                        } else {
                            temporal_scores(q, ws.temp_k.data() + begin, length, dim, scale, ws.scores.data());
                        }
                        softmax_inplace(ws.scores.data(), length);
                        float* out = output + row * as.temporal_q_dim() + static_cast<size_t>(h) * dim;
                        attention_values(ws.scores.data(), ws.temp_v.data() + begin, dim, length, dim, out);
                    }
                }
            }
        }
    }
}

void MikiriRunner::run_batch_impl(
    int32_t B,
    const RingHistory* const* read_rings,
    RingHistory* const* write_rings,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t T,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    if (B <= 0 || T <= 0) throw std::runtime_error("mikiri: batch and frames must be positive");
    if (with_outcome && !model_->has_outcome()) {
        throw std::runtime_error("mikiri: with_outcome=true requested on an actor-only model");
    }

    const ActorSpec& as = model_->actor();
    const int32_t K = as.keys;
    const int32_t D = as.width;
    const int32_t L = as.layers;
    const int32_t W = as.window;
    const int32_t ring_cap = as.ring_capacity();
    const int32_t t_heads = as.temporal_heads;
    const int32_t t_kv = as.temporal_kv_heads;
    const int32_t t_hd = as.temporal_head_dim;
    const int32_t t_q_dim = as.temporal_q_dim();
    const int32_t t_kv_dim = as.temporal_kv_dim();
    const int32_t t_qkv_dim = t_q_dim + 2 * t_kv_dim;
    const int32_t s_heads = as.spatial_heads;
    const int32_t s_hd = as.spatial_head_dim;
    const int32_t s_dim = as.spatial_dim();
    const int32_t s_qkv_dim = 3 * s_dim;
    const int32_t ffn_dim = as.ffn_width;
    const float eps = as.rms_eps;
    const int32_t frames_total = B * T;
    const int32_t total_rows = frames_total * K;

    for (int32_t b = 0; b < B; ++b) {
        if (!read_rings[b]) throw std::runtime_error("mikiri: null read ring");
        if (read_rings[b]->identity() != model_->identity()) {
            throw std::runtime_error("mikiri: ring belongs to a different model");
        }
    }

    // Allocate/resize reusable workspace.
    ws.rows.resize(static_cast<size_t>(total_rows) * D);
    ws.norm_buf.resize(static_cast<size_t>(total_rows) * D);
    const int32_t max_qkv = std::max(t_qkv_dim, s_qkv_dim);
    ws.qkv_buf.resize(static_cast<size_t>(total_rows) * max_qkv);
    ws.attn_out.resize(static_cast<size_t>(total_rows) * std::max(t_q_dim, s_dim));
    ws.ffn_buf.resize(static_cast<size_t>(total_rows) * ffn_dim);
    const size_t stream_elements = (static_cast<size_t>(ring_cap) + T) * t_hd;
    ws.temp_k.resize(stream_elements);
    ws.temp_v.resize(stream_elements);
    ws.scores.resize(static_cast<size_t>(std::max(W, K)));

    bool any_write = false;
    if (write_rings != nullptr) {
        for (int32_t b = 0; b < B; ++b) {
            if (!write_rings[b]) continue;
            any_write = true;
            if (ring_cap && !write_rings[b]->data_) write_rings[b]->allocate_storage();
        }
    }
    const bool need_temporal_tap = with_outcome || (any_write && ring_cap > 0);
    if (need_temporal_tap) {
        const size_t t_tap = static_cast<size_t>(L) * B * T * K * t_kv * t_hd;
        ws.tap_temporal_k.resize(t_tap);
        ws.tap_temporal_v.resize(t_tap);
    }
    if (with_outcome) {
        const size_t s_tap = static_cast<size_t>(L) * B * T * K * s_heads * s_hd;
        ws.tap_spatial_k.resize(s_tap);
        ws.tap_spatial_v.resize(s_tap);
    }

    // 1. Embed cells + key identities + alpha rotation.
    embed_tokens(
        model_->actor_embed_cell, model_->actor_embed_key, model_->actor_entry_inv_freq,
        cells, B, T, K, as.slots, as.cell_vocab, D, ws.rows.data()
    );

    // Precompute temporal RoPE cos/sin per (b, t).
    const int32_t t_half = t_hd / 2;
    std::vector<float> rope_cos(static_cast<size_t>(B) * T * t_half);
    std::vector<float> rope_sin(static_cast<size_t>(B) * T * t_half);
    for (int32_t b = 0; b < B; ++b) {
        const int64_t base_pos = read_rings[b]->position();
        for (int32_t t = 0; t < T; ++t) {
            const float pos = static_cast<float>(base_pos + t);
            float* c_dst = rope_cos.data() + (static_cast<size_t>(b) * T + t) * t_half;
            float* s_dst = rope_sin.data() + (static_cast<size_t>(b) * T + t) * t_half;
            for (int32_t j = 0; j < t_half; ++j) {
                const float angle = pos * model_->temporal_rope_inv_freq[static_cast<size_t>(j)];
                c_dst[j] = std::cos(angle);
                s_dst[j] = std::sin(angle);
            }
        }
    }

    const float s_scale = 1.0f / std::sqrt(static_cast<float>(s_hd));

    auto run_spatial_sublayer = [&](
        int32_t layer,
        const TensorView& qkv_w,
        const TensorView& q_norm_w,
        const TensorView& k_norm_w,
        const TensorView& out_w,
        bool tap_for_outcome
    ) {
        rms_norm_rows(ws.rows.data(), ws.norm_buf.data(), total_rows, D, eps);
        linear_f32(total_rows, s_qkv_dim, D, ws.norm_buf.data(), qkv_w, nullptr, ws.qkv_buf.data(), false);

        const float* s_qn = q_norm_w.f32();
        const float* s_kn = k_norm_w.f32();
        for (int32_t r = 0; r < total_rows; ++r) {
            float* sqkv = ws.qkv_buf.data() + static_cast<size_t>(r) * s_qkv_dim;
            for (int32_t h = 0; h < s_heads; ++h) {
                rms_norm_inplace_with_gain(sqkv + static_cast<size_t>(h) * s_hd, s_qn, s_hd, eps);
                rms_norm_inplace_with_gain(sqkv + s_dim + static_cast<size_t>(h) * s_hd, s_kn, s_hd, eps);
            }
        }

        if (tap_for_outcome) {
            const size_t layer_base = static_cast<size_t>(layer) * B * T * K * s_dim;
            for (int32_t r = 0; r < total_rows; ++r) {
                const float* sqkv = ws.qkv_buf.data() + static_cast<size_t>(r) * s_qkv_dim;
                const size_t dst = layer_base + static_cast<size_t>(r) * s_dim;
                std::memcpy(ws.tap_spatial_k.data() + dst, sqkv + s_dim, static_cast<size_t>(s_dim) * sizeof(float));
                std::memcpy(ws.tap_spatial_v.data() + dst, sqkv + 2 * s_dim, static_cast<size_t>(s_dim) * sizeof(float));
            }
        }

        const float* q = ws.qkv_buf.data();
        spatial_attention(frames_total, K, s_heads, s_hd, s_scale, q, q + s_dim, q + 2 * s_dim,
                          s_qkv_dim, ws.attn_out.data(), ws);

        linear_f32(total_rows, D, s_dim, ws.attn_out.data(), out_w, nullptr, ws.rows.data(), true);
    };

    auto run_relu2_ffn = [&](const TensorView& up_w, const TensorView& down_w) {
        rms_norm_rows(ws.rows.data(), ws.norm_buf.data(), total_rows, D, eps);
        linear_f32(total_rows, ffn_dim, D, ws.norm_buf.data(), up_w, nullptr, ws.ffn_buf.data(), false);
        relu_squared(ws.ffn_buf.data(), static_cast<size_t>(total_rows) * ffn_dim);
        linear_f32(total_rows, D, ffn_dim, ws.ffn_buf.data(), down_w, nullptr, ws.rows.data(), true);
    };

    // 2. Symmetric 6-sublayer transformer blocks.
    for (int32_t layer = 0; layer < L; ++layer) {
        const ActorBlockWeights& blk = model_->actor_blocks[static_cast<size_t>(layer)];

        // --- Pre-Spatial MHA + Pre-FFN ---
        run_spatial_sublayer(layer, blk.pre_spatial_qkv, blk.pre_spatial_q_norm, blk.pre_spatial_k_norm, blk.pre_spatial_output, false);
        run_relu2_ffn(blk.pre_ffn_up, blk.pre_ffn_down);

        // --- Temporal GQA ---
        rms_norm_rows(ws.rows.data(), ws.norm_buf.data(), total_rows, D, eps);
        linear_f32(total_rows, t_qkv_dim, D, ws.norm_buf.data(), blk.temporal_qkv, nullptr, ws.qkv_buf.data(), false);

        // Apply per-head FP32 QK-Norm + temporal RoPE in-place on ws.qkv_buf.
        const float* t_qn = blk.temporal_q_norm.f32();
        const float* t_kn = blk.temporal_k_norm.f32();
        for (int32_t b = 0; b < B; ++b) {
            for (int32_t t = 0; t < T; ++t) {
                const float* c_buf = rope_cos.data() + (static_cast<size_t>(b) * T + t) * t_half;
                const float* s_buf = rope_sin.data() + (static_cast<size_t>(b) * T + t) * t_half;
                for (int32_t k = 0; k < K; ++k) {
                    const size_t row_idx = (static_cast<size_t>(b) * T + t) * K + k;
                    float* qkv = ws.qkv_buf.data() + row_idx * t_qkv_dim;
                    float* q_base = qkv;
                    float* k_base = qkv + t_q_dim;
                    for (int32_t h = 0; h < t_heads; ++h) {
                        float* qh = q_base + static_cast<size_t>(h) * t_hd;
                        rms_norm_inplace_with_gain(qh, t_qn, t_hd, eps);
                        rotate_half_split_inplace(qh, c_buf, s_buf, t_hd);
                    }
                    for (int32_t m = 0; m < t_kv; ++m) {
                        float* km = k_base + static_cast<size_t>(m) * t_hd;
                        rms_norm_inplace_with_gain(km, t_kn, t_hd, eps);
                        rotate_half_split_inplace(km, c_buf, s_buf, t_hd);
                    }
                    // Attention and decoder taps must see the same K/V as a later
                    // call reading this row from the ring. Q remains FP32.
                    if (read_rings[b]->dtype() == DType::BF16) {
                        for (int32_t d = 0; d < 2 * t_kv_dim; ++d) {
                            k_base[d] = bf16_to_f32(f32_to_bf16_rne(k_base[d]));
                        }
                    }
                }
            }
        }

        // Capture temporal KV taps for outcome decoder and/or atomic post-forward ring commit.
        if (need_temporal_tap) {
            const size_t layer_base = static_cast<size_t>(layer) * B * T * K * t_kv * t_hd;
            for (int32_t r = 0; r < total_rows; ++r) {
                const float* qkv = ws.qkv_buf.data() + static_cast<size_t>(r) * t_qkv_dim;
                const size_t dst = layer_base + static_cast<size_t>(r) * t_kv_dim;
                std::memcpy(ws.tap_temporal_k.data() + dst, qkv + t_q_dim, static_cast<size_t>(t_kv_dim) * sizeof(float));
                std::memcpy(ws.tap_temporal_v.data() + dst, qkv + t_q_dim + t_kv_dim, static_cast<size_t>(t_kv_dim) * sizeof(float));
            }
        }

        const float* keys = ws.qkv_buf.data() + t_q_dim;
        temporal_attention(B, T, read_rings, layer, ws.qkv_buf.data(), t_qkv_dim,
                           keys, keys + t_kv_dim, t_qkv_dim, ws.attn_out.data(), ws);

        // Residual add: rows += temporal_output(attn_out).
        linear_f32(total_rows, D, t_q_dim, ws.attn_out.data(), blk.temporal_output, nullptr, ws.rows.data(), true);

        // --- Mid-FFN + Post-Spatial MHA (exposed to outcome decoder) + Post-FFN ---
        run_relu2_ffn(blk.mid_ffn_up, blk.mid_ffn_down);
        run_spatial_sublayer(layer, blk.post_spatial_qkv, blk.post_spatial_q_norm, blk.post_spatial_k_norm, blk.post_spatial_output, with_outcome);
        run_relu2_ffn(blk.post_ffn_up, blk.post_ffn_down);
    }

    // 3. Output norm + folded tile readout + direct global readout.
    rms_norm_rows(ws.rows.data(), ws.norm_buf.data(), total_rows, D, eps);
    const float* out_gain = model_->actor_output_norm.f32();
    for (int32_t r = 0; r < total_rows; ++r) {
        float* y = ws.norm_buf.data() + static_cast<size_t>(r) * D;
        for (int32_t d = 0; d < D; ++d) y[d] *= out_gain[d];
    }

    const int32_t tile_keys = as.tile_keys;
    const int32_t tile_fams = as.tile_families;
    const int32_t global_acts = as.global_actions;
    const int32_t A = as.actions;
    out.batch = B;
    out.frames = T;
    out.actions = A;
    out.logits.resize(static_cast<size_t>(B) * T * A);
    out.probabilities.resize(static_cast<size_t>(B) * T * A);
    out.has_outcome = false;

    const int32_t tile_acts = tile_keys * tile_fams;
    const float* tile_b = model_->actor_readout_tile_b.f32();
    const float* glob_b = model_->actor_readout_global_b.f32();
    for (int32_t bt = 0; bt < frames_total; ++bt) {
        const float* frame_rows = ws.norm_buf.data() + static_cast<size_t>(bt) * K * D;
        float* frame_logits = out.logits.data() + static_cast<size_t>(bt) * A;
        linear_f32(tile_keys, tile_fams, D, frame_rows, model_->actor_readout_tile_w, tile_b, frame_logits, false);
        linear_f32(
            1, global_acts, D, frame_rows + static_cast<size_t>(K - 1) * D,
            model_->actor_readout_global_w, glob_b, frame_logits + tile_acts, false
        );

        const uint8_t* mask = legal_masks + static_cast<size_t>(bt) * A;
        float* frame_probs = out.probabilities.data() + static_cast<size_t>(bt) * A;
        float mx = -1.0e30f;
        bool any_legal = false;
        for (int32_t a = 0; a < A; ++a) {
            if (mask[a]) {
                any_legal = true;
                if (frame_logits[a] > mx) mx = frame_logits[a];
            } else {
                frame_logits[a] = MASKED_LOGIT;
            }
        }
        if (!any_legal) throw std::runtime_error("mikiri: legal mask has no legal action");
        float sum = 0.0f;
        for (int32_t a = 0; a < A; ++a) {
            if (mask[a]) {
                float e = std::exp(frame_logits[a] - mx);
                frame_probs[a] = e;
                sum += e;
            } else {
                frame_probs[a] = 0.0f;
            }
        }
        const float inv = 1.0f / sum;
        for (int32_t a = 0; a < A; ++a) frame_probs[a] *= inv;
    }

    if (with_outcome) {
        run_outcome_decoder(B, T, read_rings, cells, legal_masks, ws, out);
    }

    // 4. Atomically commit fresh temporal KV to write_rings after actor (and optional decoder) succeeded.
    if (any_write) {
        for (int32_t b = 0; b < B; ++b) {
            RingHistory* w_ring = write_rings[b];
            if (!w_ring) continue;
            const int64_t base_pos = w_ring->position();
            if (ring_cap > 0) {
                // Only the last min(T, ring_cap) frames remain live in the ring after advancing T steps.
                const int32_t t_start = std::max(0, T - ring_cap);
                for (int32_t layer = 0; layer < L; ++layer) {
                    const size_t layer_base = static_cast<size_t>(layer) * B * T * K * t_kv_dim;
                    for (int32_t t = t_start; t < T; ++t) {
                        const int32_t slot = static_cast<int32_t>((base_pos + t) % ring_cap);
                        for (int32_t k = 0; k < K; ++k) {
                            const size_t f_row = (static_cast<size_t>(b) * T + t) * K + k;
                            for (int32_t m = 0; m < t_kv; ++m) {
                                const size_t off = layer_base + f_row * t_kv_dim + static_cast<size_t>(m) * t_hd;
                                w_ring->write_kv(
                                    layer, k * t_kv + m, slot,
                                    ws.tap_temporal_k.data() + off,
                                    ws.tap_temporal_v.data() + off
                                );
                            }
                        }
                    }
                }
            }
            w_ring->advance_counters(T);
        }
    }
}

void MikiriRunner::run_outcome_decoder(
    int32_t B,
    int32_t T,
    const RingHistory* const* read_rings,
    const int16_t* cells,
    const uint8_t* legal_masks,
    Workspace& ws,
    ForwardResult& out
) const {
    const ActorSpec& as = model_->actor();
    const OutcomeSpec& os = model_->outcome();
    const RiichiSpec& rs = model_->riichi();
    const int32_t K = as.keys;
    const int32_t L = as.layers;
    const int32_t D_o = os.width;
    const int32_t F_o = os.ffn_width;
    const int32_t t_heads = as.temporal_heads;
    const int32_t t_hd = as.temporal_head_dim;
    const int32_t t_q_dim = as.temporal_q_dim();
    const int32_t t_kv_dim = as.temporal_kv_dim();
    const int32_t s_heads = as.spatial_heads;
    const int32_t s_hd = as.spatial_head_dim;
    const int32_t s_dim = as.spatial_dim();
    const float eps = as.rms_eps;
    const int32_t frames_total = B * T;
    const int32_t total_rows = frames_total * K;

    ws.out_rows.resize(static_cast<size_t>(total_rows) * D_o);
    ws.out_norm.resize(static_cast<size_t>(total_rows) * D_o);
    ws.out_q.resize(static_cast<size_t>(total_rows) * std::max(t_q_dim, s_dim));
    ws.out_attn.resize(static_cast<size_t>(total_rows) * std::max(t_q_dim, s_dim));
    ws.out_ffn.resize(static_cast<size_t>(total_rows) * (os.ffn_kind == "swiglu" ? 2 * F_o : F_o));

    embed_tokens(
        model_->outcome_embed_cell, model_->outcome_embed_key, model_->outcome_entry_inv_freq,
        cells, B, T, K, as.slots, as.cell_vocab, D_o, ws.out_rows.data()
    );

    const int32_t t_half = t_hd / 2;
    std::vector<float> rope_cos(static_cast<size_t>(B) * T * t_half);
    std::vector<float> rope_sin(static_cast<size_t>(B) * T * t_half);
    for (int32_t b = 0; b < B; ++b) {
        const int64_t base_pos = read_rings[b]->position();
        for (int32_t t = 0; t < T; ++t) {
            const float pos = static_cast<float>(base_pos + t);
            float* c_dst = rope_cos.data() + (static_cast<size_t>(b) * T + t) * t_half;
            float* s_dst = rope_sin.data() + (static_cast<size_t>(b) * T + t) * t_half;
            for (int32_t j = 0; j < t_half; ++j) {
                const float angle = pos * model_->temporal_rope_inv_freq[static_cast<size_t>(j)];
                c_dst[j] = std::cos(angle);
                s_dst[j] = std::sin(angle);
            }
        }
    }

    const float s_scale = 1.0f / std::sqrt(static_cast<float>(s_hd));

    for (int32_t layer = 0; layer < L; ++layer) {
        const OutcomeBlockWeights& blk = model_->outcome_blocks[static_cast<size_t>(layer)];
        const size_t t_layer_base = static_cast<size_t>(layer) * B * T * K * t_kv_dim;
        const size_t s_layer_base = static_cast<size_t>(layer) * B * T * K * s_dim;

        // --- Temporal cross-attention querying actor temporal KV ---
        rms_norm_rows(ws.out_rows.data(), ws.out_norm.data(), total_rows, D_o, eps);
        linear_f32(total_rows, t_q_dim, D_o, ws.out_norm.data(), blk.temporal_query, nullptr, ws.out_q.data(), false);
        for (int32_t b = 0; b < B; ++b) {
            for (int32_t t = 0; t < T; ++t) {
                const float* c_buf = rope_cos.data() + (static_cast<size_t>(b) * T + t) * t_half;
                const float* s_buf = rope_sin.data() + (static_cast<size_t>(b) * T + t) * t_half;
                for (int32_t k = 0; k < K; ++k) {
                    const size_t row_idx = (static_cast<size_t>(b) * T + t) * K + k;
                    float* q_base = ws.out_q.data() + row_idx * t_q_dim;
                    for (int32_t h = 0; h < t_heads; ++h) {
                        float* qh = q_base + static_cast<size_t>(h) * t_hd;
                        if (os.qk_norm) rms_norm_inplace_with_gain(qh, blk.temporal_q_norm.f32(), t_hd, eps);
                        rotate_half_split_inplace(qh, c_buf, s_buf, t_hd);
                    }
                }
            }
        }

        temporal_attention(B, T, read_rings, layer, ws.out_q.data(), t_q_dim,
                           ws.tap_temporal_k.data() + t_layer_base, ws.tap_temporal_v.data() + t_layer_base,
                           t_kv_dim, ws.out_attn.data(), ws);
        linear_f32(total_rows, D_o, t_q_dim, ws.out_attn.data(), blk.temporal_output, nullptr, ws.out_rows.data(), true);

        // --- Spatial cross-attention querying actor spatial KV ---
        rms_norm_rows(ws.out_rows.data(), ws.out_norm.data(), total_rows, D_o, eps);
        linear_f32(total_rows, s_dim, D_o, ws.out_norm.data(), blk.spatial_query, nullptr, ws.out_q.data(), false);
        if (os.qk_norm) {
            const float* sqn = blk.spatial_q_norm.f32();
            for (int32_t r = 0; r < total_rows; ++r) {
                float* q_base = ws.out_q.data() + static_cast<size_t>(r) * s_dim;
                for (int32_t h = 0; h < s_heads; ++h) {
                    rms_norm_inplace_with_gain(q_base + static_cast<size_t>(h) * s_hd, sqn, s_hd, eps);
                }
            }
        }
        spatial_attention(frames_total, K, s_heads, s_hd, s_scale, ws.out_q.data(),
                          ws.tap_spatial_k.data() + s_layer_base, ws.tap_spatial_v.data() + s_layer_base,
                          s_dim, ws.out_attn.data(), ws);
        linear_f32(total_rows, D_o, s_dim, ws.out_attn.data(), blk.spatial_output, nullptr, ws.out_rows.data(), true);

        // --- Decoder FFN (SwiGLU or ReLU^2) ---
        rms_norm_rows(ws.out_rows.data(), ws.out_norm.data(), total_rows, D_o, eps);
        if (os.ffn_kind == "swiglu") {
            const float* gvb = blk.ffn_gate_value_bias.data ? blk.ffn_gate_value_bias.f32() : nullptr;
            const float* ob = blk.ffn_output_bias.data ? blk.ffn_output_bias.f32() : nullptr;
            linear_f32(total_rows, 2 * F_o, D_o, ws.out_norm.data(), blk.ffn_gate_value, gvb, ws.out_ffn.data(), false);
            for (int32_t r = 0; r < total_rows; ++r) {
                float* row = ws.out_ffn.data() + static_cast<size_t>(r) * (2 * F_o);
                float* dst = ws.out_ffn.data() + static_cast<size_t>(r) * F_o;
                for (int32_t j = 0; j < F_o; ++j) {
                    const float g = row[j];
                    const float v = row[j + F_o];
                    dst[j] = (g / (1.0f + std::exp(-g))) * v;
                }
            }
            linear_f32(total_rows, D_o, F_o, ws.out_ffn.data(), blk.ffn_output, ob, ws.out_rows.data(), true);
        } else {
            linear_f32(total_rows, F_o, D_o, ws.out_norm.data(), blk.ffn_up, nullptr, ws.out_ffn.data(), false);
            relu_squared(ws.out_ffn.data(), static_cast<size_t>(total_rows) * F_o);
            linear_f32(total_rows, D_o, F_o, ws.out_ffn.data(), blk.ffn_down, nullptr, ws.out_rows.data(), true);
        }
    }

    // Output norm + action ending probabilities + physical tile danger probabilities.
    rms_norm_rows(ws.out_rows.data(), ws.out_norm.data(), total_rows, D_o, eps);
    const float* gain = model_->outcome_output_norm.f32();
    for (int32_t r = 0; r < total_rows; ++r) {
        float* y = ws.out_norm.data() + static_cast<size_t>(r) * D_o;
        for (int32_t d = 0; d < D_o; ++d) y[d] *= gain[d];
    }

    const int32_t C_e = os.ending_classes;
    const int32_t A = as.actions;
    const int32_t tile_keys = as.tile_keys;
    const int32_t tile_fams = as.tile_families;
    const int32_t global_acts = as.global_actions;
    const int32_t tile_acts = tile_keys * tile_fams;
    const int32_t opp = os.opponents;
    const int32_t d_cls = os.tile_danger_classes;
    const int32_t ot = opp * d_cls;
    const int32_t phys = rs.physical_tiles;

    out.has_outcome = true;
    out.ending_classes = C_e;
    out.physical_tiles = phys;
    out.opponents = opp;
    out.tile_danger_classes = d_cls;
    out.outcome_action_probs.resize(static_cast<size_t>(frames_total) * A * C_e);
    out.outcome_value_probs.resize(static_cast<size_t>(frames_total) * os.value_bins);
    out.outcome_temperature.resize(frames_total);
    out.outcome_tile_danger.resize(static_cast<size_t>(frames_total) * phys * ot);
    ws.out_head.resize(static_cast<size_t>(tile_keys) * 2 * ot);

    const float* tb = model_->outcome_readout_tile_b.f32();
    const float* gb = model_->outcome_readout_global_b.f32();
    const float* db = model_->outcome_tile_danger_b.f32();

    for (int32_t bt = 0; bt < frames_total; ++bt) {
        const float* frame_rows = ws.out_norm.data() + static_cast<size_t>(bt) * K * D_o;
        const float* state = frame_rows + static_cast<size_t>(K - 1) * D_o;
        float* value = out.outcome_value_probs.data() + static_cast<size_t>(bt) * os.value_bins;
        linear_f32(1, os.value_bins, D_o, state, model_->outcome_value_w, model_->outcome_value_b.f32(), value, false);
        softmax_inplace(value, os.value_bins);
        float raw;
        linear_f32(1, 1, D_o, state, model_->outcome_temperature_w, model_->outcome_temperature_b.f32(), &raw, false);
        out.outcome_temperature[bt] = os.temperature_unit * std::exp(raw);
        float* act_dst = out.outcome_action_probs.data() + static_cast<size_t>(bt) * A * C_e;
        linear_f32(tile_keys, tile_fams * C_e, D_o, frame_rows, model_->outcome_readout_tile_w, tb, act_dst, false);
        linear_f32(
            1, global_acts * C_e, D_o, state,
            model_->outcome_readout_global_w, gb, act_dst + static_cast<size_t>(tile_acts) * C_e, false
        );
        const uint8_t* mask = legal_masks + static_cast<size_t>(bt) * A;
        for (int32_t a = 0; a < A; ++a) {
            float* probs = act_dst + static_cast<size_t>(a) * C_e;
            if (mask[a]) {
                softmax_inplace(probs, C_e);
            } else {
                std::memset(probs, 0, static_cast<size_t>(C_e) * sizeof(float));
            }
        }

        // Physical tile danger: ordinary tiles [0..tile_keys) use slot 0; red_tile_rows use slot 1.
        linear_f32(tile_keys, 2 * ot, D_o, frame_rows, model_->outcome_tile_danger_w, db, ws.out_head.data(), false);
        float* danger_dst = out.outcome_tile_danger.data() + static_cast<size_t>(bt) * phys * ot;
        for (int32_t tk = 0; tk < tile_keys; ++tk) {
            const float* src = ws.out_head.data() + static_cast<size_t>(tk) * (2 * ot);
            float* dst = danger_dst + static_cast<size_t>(tk) * ot;
            std::memcpy(dst, src, static_cast<size_t>(ot) * sizeof(float));
            for (int32_t o = 0; o < opp; ++o) softmax_inplace(dst + static_cast<size_t>(o) * d_cls, d_cls);
        }
        for (size_t ri = 0; ri < rs.red_tile_rows.size(); ++ri) {
            const int32_t row = rs.red_tile_rows[ri];
            const float* src = ws.out_head.data() + static_cast<size_t>(row) * (2 * ot) + ot;
            float* dst = danger_dst + static_cast<size_t>(tile_keys + static_cast<int32_t>(ri)) * ot;
            std::memcpy(dst, src, static_cast<size_t>(ot) * sizeof(float));
            for (int32_t o = 0; o < opp; ++o) softmax_inplace(dst + static_cast<size_t>(o) * d_cls, d_cls);
        }
    }
}

}  // namespace mikiri
