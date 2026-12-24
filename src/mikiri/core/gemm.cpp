#include "mikiri/core/gemm.hpp"

#include <algorithm>
#include <stdexcept>

#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__) && !defined(MIKIRI_ACCELERATE)
#define MIKIRI_ACCELERATE 1
#endif

#if MIKIRI_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <vector>
#endif

namespace mikiri {
namespace {

#if defined(__AVX512F__)
inline float hsum_f32x16(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps();
            __m512 s3 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                __m512 bv = _mm512_loadu_ps(b + k);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), bv, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), bv, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), bv, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x16(s0);
            float r1 = hsum_f32x16(s1);
            float r2 = hsum_f32x16(s2);
            float r3 = hsum_f32x16(s3);
            for (; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m512 s0 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), _mm512_loadu_ps(b + k), s0);
            }
            float r0 = hsum_f32x16(s0);
            for (; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

// Each register holds the same 16 partial sums as a single dot product.
// Reuse each activation across Columns and each widened weight across Rows.
template<int Rows, int Columns>
inline void bf16_tile(
    int32_t N, int32_t K, const float* A, const uint16_t* B,
    const float* bias, float* C, bool add_to_c
) {
    __m512 sums[Rows][Columns] = {};
    int32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512 x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = _mm512_loadu_ps(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < Columns; ++j) {
            const __m256i bits = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(B + static_cast<size_t>(j) * K + k));
            const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
            for (int i = 0; i < Rows; ++i) sums[i][j] = _mm512_fmadd_ps(x[i], w, sums[i][j]);
        }
    }
    // Unroll both reductions to keep the accumulators in registers on GCC.
    float dots[Rows][Columns];
#pragma GCC unroll 4
    for (int i = 0; i < Rows; ++i) {
#pragma GCC unroll 4
        for (int j = 0; j < Columns; ++j) dots[i][j] = hsum_f32x16(sums[i][j]);
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Columns; ++j) {
            const float w = bf16_to_f32(B[static_cast<size_t>(j) * K + k]);
            for (int i = 0; i < Rows; ++i) dots[i][j] += A[static_cast<size_t>(i) * K + k] * w;
        }
    }
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) {
            const float dot = dots[i][j];
            const float offset = bias ? bias[j] : 0.0f;
            float& out = C[static_cast<size_t>(i) * N + j];
            // Preserve the order of residual and bias in the original four-row and tail kernels.
            if (!add_to_c) out = dot + offset;
            else if constexpr (Rows == 4) out += dot + offset;
            else out = out + dot + offset;
        }
    }
}

template<int Rows>
void bf16_rows(
    int32_t N, int32_t K, const float* A, const uint16_t* B,
    const float* bias, float* C, bool add_to_c
) {
    constexpr int columns = 4;
    int32_t n = 0;
    for (; n + columns <= N; n += columns) {
        bf16_tile<Rows, columns>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
    for (; n < N; ++n) {
        bf16_tile<Rows, 1>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
}

inline __m512 bf16_dots_4x4(int32_t K, const float* A, const float* weights) {
    __m512 sums[4][4] = {};
    for (int32_t k = 0; k < K; k += 16) {
        __m512 x[4];
        for (int i = 0; i < 4; ++i) x[i] = _mm512_loadu_ps(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < 4; ++j) {
            const __m512 w = _mm512_load_ps(weights + j * K + k);
            for (int i = 0; i < 4; ++i) sums[i][j] = _mm512_fmadd_ps(x[i], w, sums[i][j]);
        }
    }

    // Reduce all 16 dots in the same order as hsum_f32x16.
    // Combine the 256-bit and 128-bit halves, leaving one row per 128-bit lane.
    __m512 partial[4];
    for (int j = 0; j < 4; ++j) {
        __m512 pairs[2];
        for (int i = 0; i < 2; ++i) {
            const __m512 a = sums[2 * i][j];
            const __m512 b = sums[2 * i + 1][j];
            pairs[i] = _mm512_add_ps(_mm512_shuffle_f32x4(a, b, 0x44), _mm512_shuffle_f32x4(a, b, 0xee));
        }
        partial[j] = _mm512_add_ps(_mm512_shuffle_f32x4(pairs[0], pairs[1], 0x88),
                                   _mm512_shuffle_f32x4(pairs[0], pairs[1], 0xdd));
    }
    // Finish each lane with the four columns in output order.
    const __m512 lo = _mm512_add_ps(_mm512_shuffle_ps(partial[0], partial[1], 0x44),
                                    _mm512_shuffle_ps(partial[0], partial[1], 0xee));
    const __m512 hi = _mm512_add_ps(_mm512_shuffle_ps(partial[2], partial[3], 0x44),
                                    _mm512_shuffle_ps(partial[2], partial[3], 0xee));
    return _mm512_add_ps(_mm512_shuffle_ps(lo, hi, 0x88), _mm512_shuffle_ps(lo, hi, 0xdd));
}

// Limit the four widened weight rows to 16 KiB.
constexpr int max_panel_k = 1024;

void bf16_blocks(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    alignas(64) float weights[4 * max_panel_k];
    for (int32_t mb = 0; mb < M;) {
        const int32_t end = mb + std::min(128, M - mb);
        for (int32_t n = 0; n < N; n += 4) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            for (int32_t k = 0; k < 4 * K; k += 16) {
                const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
                _mm512_store_ps(weights + k, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16)));
            }
            const __m128 offset = bias ? _mm_loadu_ps(bias + n) : _mm_setzero_ps();
            for (int32_t m = mb; m < end; m += 4) {
                const __m512 dots = bf16_dots_4x4(K, A + static_cast<size_t>(m) * K, weights);
                const __m128 rows[] = {
                    _mm512_castps512_ps128(dots), _mm512_extractf32x4_ps(dots, 1),
                    _mm512_extractf32x4_ps(dots, 2), _mm512_extractf32x4_ps(dots, 3)
                };
                for (int i = 0; i < 4; ++i) {
                    float* out = C + static_cast<size_t>(m + i) * N + n;
                    const __m128 v = _mm_add_ps(rows[i], offset);
                    _mm_storeu_ps(out, add_to_c ? _mm_add_ps(_mm_loadu_ps(out), v) : v);
                }
            }
        }
        mb = end;
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    if (M >= 12 && N >= 4 && N % 4 == 0 && K > 0 && K <= max_panel_k && K % 16 == 0) {
        const int32_t m = M - M % 4;
        bf16_blocks(m, N, K, A, B, bias, C, add_to_c);
        A += static_cast<size_t>(m) * K;
        C += static_cast<size_t>(m) * N;
        M -= m;
    }
    for (; M >= 4; M -= 4) {
        bf16_rows<4>(N, K, A, B, bias, C, add_to_c);
        A += 4 * static_cast<size_t>(K);
        C += 4 * static_cast<size_t>(N);
    }
    switch (M) {
        case 3: bf16_rows<3>(N, K, A, B, bias, C, add_to_c); break;
        case 2: bf16_rows<2>(N, K, A, B, bias, C, add_to_c); break;
        case 1: bf16_rows<1>(N, K, A, B, bias, C, add_to_c); break;
    }
}

#elif defined(__AVX2__) && defined(__FMA__)
inline float hsum_f32x8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    return _mm_cvtss_f32(_mm_add_ss(s, shuf));
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 bv = _mm256_loadu_ps(b + k);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x8(s0);
            float r1 = hsum_f32x8(s1);
            float r2 = hsum_f32x8(s2);
            float r3 = hsum_f32x8(s3);
            for (; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), _mm256_loadu_ps(b + k), s0);
            }
            float r0 = hsum_f32x8(s0);
            for (; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

// Reuse each activation across four columns and each weight across three rows.
inline void bf16_tile_3x4(
    int32_t N, int32_t K, const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    __m256 sums[3][4] = {};
    for (int32_t k = 0; k < K; k += 8) {
        __m256 x[3];
        for (int i = 0; i < 3; ++i) x[i] = _mm256_loadu_ps(A + i * K + k);
        for (int j = 0; j < 4; ++j) {
            const __m256 w = _mm256_load_ps(B + j * K + k);
            for (int i = 0; i < 3; ++i) sums[i][j] = _mm256_fmadd_ps(x[i], w, sums[i][j]);
        }
    }
    // Reduce four dots together in the same order as hsum_f32x8.
    const __m128 offset = bias ? _mm_loadu_ps(bias) : _mm_setzero_ps();
    for (int i = 0; i < 3; ++i) {
        __m128 parts[4];
        for (int j = 0; j < 4; ++j) {
            const __m256 x = sums[i][j];
            parts[j] = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
        }
        const __m128 lo = _mm_hadd_ps(parts[0], parts[1]);
        const __m128 hi = _mm_hadd_ps(parts[2], parts[3]);
        const __m128 dots = _mm_add_ps(_mm_hadd_ps(lo, hi), offset);
        float* out = C + static_cast<size_t>(i) * N;
        _mm_storeu_ps(out, add_to_c ? _mm_add_ps(_mm_loadu_ps(out), dots) : dots);
    }
}

// Limit the scratch buffer to 32 KiB and widen each panel once per block of rows.
constexpr int panel_size = 8192;

void bf16_blocks(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    alignas(32) float weights[panel_size];
    const int columns = std::min(16, panel_size / K / 4 * 4);
    for (int32_t mb = 0; mb < M;) {
        const int end = mb + std::min(120, M - mb);
        for (int32_t nb = 0; nb < N;) {
            const int count = std::min(columns, N - nb);
            const uint16_t* b = B + static_cast<size_t>(nb) * K;
            for (int i = 0; i < count * K; i += 8) {
                const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
                _mm256_store_ps(weights + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16)));
            }
            for (int32_t m = mb; m < end; m += 3) {
                for (int j = 0; j < count; j += 4) {
                    bf16_tile_3x4(N, K, A + static_cast<size_t>(m) * K, weights + j * K,
                                  bias ? bias + nb + j : nullptr, C + static_cast<size_t>(m) * N + nb + j, add_to_c);
                }
            }
            nb += count;
        }
        mb = end;
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    // Use a multiple of both tile heights to preserve the tail's residual and bias order.
    if (M >= 12 && N >= 4 && N % 4 == 0 && K > 0 && K <= panel_size / 4 && K % 8 == 0) {
        m = M - M % 12;
        bf16_blocks(m, N, K, A, B, bias, C, add_to_c);
    }
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x8(s0);
            float r1 = hsum_f32x8(s1);
            float r2 = hsum_f32x8(s2);
            float r3 = hsum_f32x8(s3);
            for (; k < K; ++k) {
                float bv = bf16_to_f32(b[k]);
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
            }
            float r0 = hsum_f32x8(s0);
            for (; k < K; ++k) r0 += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

#elif defined(__wasm_simd128__)
inline float hsum_f32x4(v128_t v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
           wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            v128_t s = wasm_f32x4_splat(0.0f);
            int32_t k = 0;
            for (; k + 4 <= K; k += 4) {
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k), wasm_v128_load(b + k)));
            }
            float r = hsum_f32x4(s);
            for (; k < K; ++k) r += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r + bv_bias) : (r + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            v128_t s = wasm_f32x4_splat(0.0f);
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                v128_t u16 = wasm_v128_load(b + k);
                v128_t lo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(u16), 16);
                v128_t hi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(u16), 16);
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k), lo));
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k + 4), hi));
            }
            float r = hsum_f32x4(s);
            for (; k < K; ++k) r += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r + bv_bias) : (r + bv_bias);
        }
    }
}

#elif defined(__aarch64__) && defined(__ARM_NEON)
// AArch64 (Apple Silicon and others). The same Rows x Columns register tile as the AVX-512 kernels: each
// accumulator holds four partial sums of one dot product, each activation vector is reused across Columns
// and each widened weight vector across Rows. A 4 x 4 tile keeps 16 independent FMA chains in flight.
inline float32x4_t widen_bf16x4(uint16x4_t bits) {
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

struct F32Weights {
    using Element = float;
    static float32x4_t load(const float* p) { return vld1q_f32(p); }
    static float scalar(float v) { return v; }
};

struct BF16Weights {
    using Element = uint16_t;
    static float32x4_t load(const uint16_t* p) { return widen_bf16x4(vld1_u16(p)); }
    static float scalar(uint16_t v) { return bf16_to_f32(v); }
};

template<class W, int Rows, int Columns>
inline void neon_tile(
    int32_t N, int32_t K, const float* A, const typename W::Element* B,
    const float* bias, float* C, bool add_to_c
) {
    float32x4_t sums[Rows][Columns];
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) sums[i][j] = vdupq_n_f32(0.0f);
    }
    int32_t k = 0;
    for (; k + 4 <= K; k += 4) {
        float32x4_t x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = vld1q_f32(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < Columns; ++j) {
            const float32x4_t w = W::load(B + static_cast<size_t>(j) * K + k);
            for (int i = 0; i < Rows; ++i) sums[i][j] = vfmaq_f32(sums[i][j], x[i], w);
        }
    }
    float dots[Rows][Columns];
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) dots[i][j] = vaddvq_f32(sums[i][j]);
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Columns; ++j) {
            const float w = W::scalar(B[static_cast<size_t>(j) * K + k]);
            for (int i = 0; i < Rows; ++i) dots[i][j] += A[static_cast<size_t>(i) * K + k] * w;
        }
    }
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) {
            const float offset = bias ? bias[j] : 0.0f;
            float& out = C[static_cast<size_t>(i) * N + j];
            out = add_to_c ? out + (dots[i][j] + offset) : dots[i][j] + offset;
        }
    }
}

template<class W, int Rows>
void neon_rows(
    int32_t N, int32_t K, const float* A, const typename W::Element* B,
    const float* bias, float* C, bool add_to_c
) {
    constexpr int columns = 4;
    int32_t n = 0;
    for (; n + columns <= N; n += columns) {
        neon_tile<W, Rows, columns>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
    for (; n < N; ++n) {
        neon_tile<W, Rows, 1>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
}

template<class W>
void neon_gemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const typename W::Element* B, const float* bias, float* C, bool add_to_c
) {
    for (; M >= 4; M -= 4) {
        neon_rows<W, 4>(N, K, A, B, bias, C, add_to_c);
        A += 4 * static_cast<size_t>(K);
        C += 4 * static_cast<size_t>(N);
    }
    switch (M) {
        case 3: neon_rows<W, 3>(N, K, A, B, bias, C, add_to_c); break;
        case 2: neon_rows<W, 2>(N, K, A, B, bias, C, add_to_c); break;
        case 1: neon_rows<W, 1>(N, K, A, B, bias, C, add_to_c); break;
    }
}

#if MIKIRI_ACCELERATE
const float* widened_weights(const uint16_t* B, size_t count) {
    // SGEMM needs FP32. Reuse the buffer across calls, but always read the current weights.
    thread_local std::vector<float> scratch;
    if (scratch.size() < count) scratch.resize(count);
    for (size_t i = 0; i < count; ++i) scratch[i] = bf16_to_f32(B[i]);
    return scratch.data();
}

void accelerate_gemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                float& out = C[static_cast<size_t>(m) * N + n];
                const float offset = bias ? bias[n] : 0.0f;
                out = add_to_c ? out + offset : offset;
            }
        }
        return;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, add_to_c ? 1.0f : 0.0f, C, N);
    if (bias) {
        for (int32_t m = 0; m < M; ++m) vDSP_vadd(C + static_cast<size_t>(m) * N, 1, bias, 1, C + static_cast<size_t>(m) * N, 1, N);
    }
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    accelerate_gemm(M, N, K, A, B, bias, C, add_to_c);
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    const size_t count = M > 0 && N > 0 && K > 0 ? static_cast<size_t>(N) * K : 0;
    accelerate_gemm(M, N, K, A, count ? widened_weights(B, count) : nullptr, bias, C, add_to_c);
}
#else
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    neon_gemm<F32Weights>(M, N, K, A, B, bias, C, add_to_c);
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    neon_gemm<BF16Weights>(M, N, K, A, B, bias, C, add_to_c);
}
#endif

#else
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f;
            for (int32_t k = 0; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                float bv = bf16_to_f32(b[k]);
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f;
            for (int32_t k = 0; k < K; ++k) r0 += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}
#endif

}  // namespace

#ifndef MIKIRI_GEMM
#define MIKIRI_GEMM linear_f32
#endif

void MIKIRI_GEMM(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c
) {
    if (B.shape.size() != 2 || B.shape[0] != N || B.shape[1] != K) {
        throw std::runtime_error("mikiri: linear_f32 weight shape mismatch");
    }
    if (B.dtype == DType::BF16) {
        gemm_nt_f32_bf16_impl(M, N, K, A, B.bf16(), bias, C, add_to_c);
    } else if (B.dtype == DType::F32) {
        gemm_nt_f32_f32_impl(M, N, K, A, B.f32(), bias, C, add_to_c);
    } else {
        throw std::runtime_error("mikiri: unsupported weight dtype in linear_f32");
    }
}

}  // namespace mikiri
