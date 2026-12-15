#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JXVGPU_HAS_X86_AVX2_TU 1
#else
#define JXVGPU_HAS_X86_AVX2_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_AVX2_TU

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline float f16_to_f32_f16c(uint16_t half) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(half))));
}

#endif

#pragma pack(push, 1)
struct RawBlockQ8_0 {
    uint16_t d_f16;
    int8_t qs[32];
};

struct RawBlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};
#pragma pack(pop)

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx2(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(7);
        for (; i < vec_end; i += 8) {
            const __m256 va = _mm256_loadu_ps(a + i);
            const __m256 vb = _mm256_loadu_ps(b + i);
            _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
        }
        for (; i < len; ++i) {
            out[i] = a[i] + b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx2(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(7);
        for (; i < vec_end; i += 8) {
            const __m256 va = _mm256_loadu_ps(a + i);
            const __m256 vb = _mm256_loadu_ps(b + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(va, vb));
        }
        for (; i < len; ++i) {
            out[i] = a[i] * b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_f32_avx2(
    const float* a,
    const float* b,
    size_t len,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (len == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        size_t i = 0;
        const size_t unroll_end = len & ~static_cast<size_t>(15);
        for (; i < unroll_end; i += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);

        double total = static_cast<double>(hsum256_ps(acc0));
        for (; i < len; ++i) {
            total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)len; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_relu_f32_avx2(
    const float* input,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        const __m256 zero = _mm256_setzero_ps();
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(7);
        for (; i < vec_end; i += 8) {
            const __m256 v = _mm256_loadu_ps(input + i);
            _mm256_storeu_ps(out + i, _mm256_max_ps(v, zero));
        }
        for (; i < len; ++i) {
            const float v = input[i];
            out[i] = v > 0.0f ? v : 0.0f;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Register-blocked 6x16 AVX2+FMA GEMM with L1-resident B-panel packing and prefetching (JXV-H04). */
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx2_rows(
    const float* a,
    const float* b,
    float* c_rows,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end);
    if (chk != JXVGPU_STATUS_OK || m == 0 || k == 0 || n == 0 || row_start == row_end) {
        return chk;
    }

    try {
        constexpr size_t KC = 128;
        constexpr size_t NR = 16;
        constexpr size_t MR = 6;
        alignas(64) float packed_b[KC * NR];

        const size_t local_rows = row_end - row_start;
        std::memset(c_rows, 0, local_rows * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += KC) {
            const size_t k_len = std::min(KC, k - kk);
            for (size_t jj = 0; jj < n; jj += NR) {
                const size_t j_len = std::min(NR, n - jj);
                const bool full_nr = (j_len == NR);

                // Pack B[kk..kk+k_len, jj..jj+j_len] into unit-stride L1 panel [k_len, 16]
                for (size_t p = 0; p < k_len; ++p) {
                    const float* b_src = &b[(kk + p) * n + jj];
                    float* b_dst = &packed_b[p * NR];
                    if (full_nr) {
                        _mm256_store_ps(b_dst, _mm256_loadu_ps(b_src));
                        _mm256_store_ps(b_dst + 8, _mm256_loadu_ps(b_src + 8));
                    } else {
                        std::memcpy(b_dst, b_src, j_len * sizeof(float));
                        std::memset(b_dst + j_len, 0, (NR - j_len) * sizeof(float));
                    }
                }

                size_t i = row_start;
                for (; i + MR <= row_end; i += MR) {
                    const float* a0 = &a[(i + 0) * k + kk];
                    const float* a1 = &a[(i + 1) * k + kk];
                    const float* a2 = &a[(i + 2) * k + kk];
                    const float* a3 = &a[(i + 3) * k + kk];
                    const float* a4 = &a[(i + 4) * k + kk];
                    const float* a5 = &a[(i + 5) * k + kk];

                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const __m256 b0 = _mm256_load_ps(pb);
                        const __m256 b1 = _mm256_load_ps(pb + 8);

                        __m256 va = _mm256_set1_ps(a0[p]);
                        c00 = _mm256_fmadd_ps(va, b0, c00);
                        c01 = _mm256_fmadd_ps(va, b1, c01);

                        va = _mm256_set1_ps(a1[p]);
                        c10 = _mm256_fmadd_ps(va, b0, c10);
                        c11 = _mm256_fmadd_ps(va, b1, c11);

                        va = _mm256_set1_ps(a2[p]);
                        c20 = _mm256_fmadd_ps(va, b0, c20);
                        c21 = _mm256_fmadd_ps(va, b1, c21);

                        va = _mm256_set1_ps(a3[p]);
                        c30 = _mm256_fmadd_ps(va, b0, c30);
                        c31 = _mm256_fmadd_ps(va, b1, c31);

                        va = _mm256_set1_ps(a4[p]);
                        c40 = _mm256_fmadd_ps(va, b0, c40);
                        c41 = _mm256_fmadd_ps(va, b1, c41);

                        va = _mm256_set1_ps(a5[p]);
                        c50 = _mm256_fmadd_ps(va, b0, c50);
                        c51 = _mm256_fmadd_ps(va, b1, c51);
                    }

                    auto store_row = [&](size_t r, __m256 lo, __m256 hi) {
                        float* cdst = &c_rows[(i - row_start + r) * n + jj];
                        if (full_nr) {
                            _mm256_storeu_ps(cdst, _mm256_add_ps(_mm256_loadu_ps(cdst), lo));
                            _mm256_storeu_ps(cdst + 8, _mm256_add_ps(_mm256_loadu_ps(cdst + 8), hi));
                        } else {
                            alignas(32) float tmp[NR];
                            _mm256_store_ps(tmp, lo);
                            _mm256_store_ps(tmp + 8, hi);
                            for (size_t j = 0; j < j_len; ++j) {
                                cdst[j] += tmp[j];
                            }
                        }
                    };
                    store_row(0, c00, c01);
                    store_row(1, c10, c11);
                    store_row(2, c20, c21);
                    store_row(3, c30, c31);
                    store_row(4, c40, c41);
                    store_row(5, c50, c51);
                }

                // Remaining rows (< MR)
                for (; i < row_end; ++i) {
                    const float* a_row = &a[i * k + kk];
                    __m256 c0 = _mm256_setzero_ps();
                    __m256 c1 = _mm256_setzero_ps();
                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const __m256 va = _mm256_set1_ps(a_row[p]);
                        c0 = _mm256_fmadd_ps(va, _mm256_load_ps(pb), c0);
                        c1 = _mm256_fmadd_ps(va, _mm256_load_ps(pb + 8), c1);
                    }
                    float* cdst = &c_rows[(i - row_start) * n + jj];
                    if (full_nr) {
                        _mm256_storeu_ps(cdst, _mm256_add_ps(_mm256_loadu_ps(cdst), c0));
                        _mm256_storeu_ps(cdst + 8, _mm256_add_ps(_mm256_loadu_ps(cdst + 8), c1));
                    } else {
                        alignas(32) float tmp[NR];
                        _mm256_store_ps(tmp, c0);
                        _mm256_store_ps(tmp + 8, c1);
                        for (size_t j = 0; j < j_len; ++j) {
                            cdst[j] += tmp[j];
                        }
                    }
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)c_rows; (void)m; (void)k; (void)n; (void)row_start; (void)row_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx2(
    const float* input,
    size_t len,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (len == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t i = 0;
        const size_t end16 = len & ~static_cast<size_t>(15);
        for (; i < end16; i += 16) {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(input + i));
            acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(input + i + 8));
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        double total = static_cast<double>(hsum256_ps(acc0));
        for (; i < len; ++i) {
            total += static_cast<double>(input[i]);
        }
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)len; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx2(
    const float* input,
    const float* weight,
    float* out,
    size_t len,
    float eps
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk = jxvgpu_abi::validate_rms_norm(input, weight, out, len, eps);
    if (chk != JXVGPU_STATUS_OK || len == 0) {
        return chk;
    }
    try {
        __m256 sq0 = _mm256_setzero_ps();
        __m256 sq1 = _mm256_setzero_ps();
        size_t i = 0;
        const size_t end16 = len & ~static_cast<size_t>(15);
        for (; i < end16; i += 16) {
            const __m256 v0 = _mm256_loadu_ps(input + i);
            const __m256 v1 = _mm256_loadu_ps(input + i + 8);
            sq0 = _mm256_fmadd_ps(v0, v0, sq0);
            sq1 = _mm256_fmadd_ps(v1, v1, sq1);
        }
        sq0 = _mm256_add_ps(sq0, sq1);
        double sum_sq = static_cast<double>(hsum256_ps(sq0));
        for (; i < len; ++i) {
            const double v = static_cast<double>(input[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            const __m256 vx = _mm256_loadu_ps(input + i);
            const __m256 vw = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; i < len; ++i) {
            out[i] = input[i] * inv_rms * weight[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)weight; (void)out; (void)len; (void)eps;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx2(
    const void* q8_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (num_blocks == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (q8_blocks == nullptr || x == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    return jxvgpu_kernel_matvec_q8_0_f32_avx2(q8_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q8_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx2(
    const void* q4_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (num_blocks == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (q4_blocks == nullptr || x == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    return jxvgpu_kernel_matvec_q4_0_f32_avx2(q4_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q4_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx2(
    const float* w,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w, x, out, out_rows, in_cols, sizeof(float), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const size_t vec_end = in_cols & ~static_cast<size_t>(7);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const float* w0 = w + (r + 0) * in_cols;
            const float* w1 = w + (r + 1) * in_cols;
            const float* w2 = w + (r + 2) * in_cols;
            const float* w3 = w + (r + 3) * in_cols;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 8) {
                const __m256 vx = _mm256_loadu_ps(x + c);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; c < in_cols; ++c) {
                const float xv = x[c];
                s0 += w0[c] * xv;
                s1 += w1[c] * xv;
                s2 += w2[c] * xv;
                s3 += w3[c] * xv;
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            __m256 a0 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 8) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), a0);
            }
            float s0 = hsum256_ps(a0);
            for (; c < in_cols; ++c) {
                s0 += wr[c] * x[c];
            }
            out[r] = s0;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w; (void)x; (void)out; (void)out_rows; (void)in_cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 4-row unrolled AVX2 + F16C FP16 weight GEMV (accelerates F16 lm_head / linear layers). */
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx2(
    const uint16_t* w_f16,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_f16, x, out, out_rows, in_cols, sizeof(uint16_t), 2);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const size_t vec_end = in_cols & ~static_cast<size_t>(7);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const uint16_t* w0 = w_f16 + (r + 0) * in_cols;
            const uint16_t* w1 = w_f16 + (r + 1) * in_cols;
            const uint16_t* w2 = w_f16 + (r + 2) * in_cols;
            const uint16_t* w3 = w_f16 + (r + 3) * in_cols;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 8) {
                const __m256 vx = _mm256_loadu_ps(x + c);
                a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + c))), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + c))), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + c))), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + c))), vx, a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; c < in_cols; ++c) {
                const float xv = x[c];
                s0 += f16_to_f32_f16c(w0[c]) * xv;
                s1 += f16_to_f32_f16c(w1[c]) * xv;
                s2 += f16_to_f32_f16c(w2[c]) * xv;
                s3 += f16_to_f32_f16c(w3[c]) * xv;
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            __m256 a0 = _mm256_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 8) {
                a0 = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c))),
                    _mm256_loadu_ps(x + c),
                    a0);
            }
            float s0 = hsum256_ps(a0);
            for (; c < in_cols; ++c) {
                s0 += f16_to_f32_f16c(wr[c]) * x[c];
            }
            out[r] = s0;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_f16; (void)x; (void)out; (void)out_rows; (void)in_cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 2-row unrolled AVX2 + FMA + F16C Q8_0 GEMV. */
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx2(
    const void* w_q8,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q8, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ8_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ8_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ8_0* r1 = base + (r + 1) * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m256 x0 = _mm256_loadu_ps(xb);
                const __m256 x1 = _mm256_loadu_ps(xb + 8);
                const __m256 x2 = _mm256_loadu_ps(xb + 16);
                const __m256 x3 = _mm256_loadu_ps(xb + 24);

                const __m128i q0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i q0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
                __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)), x0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a, 8))), x1, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)), x2, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b, 8))), x3, t0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(f16_to_f32_f16c(r0[b].d_f16)), acc0);

                const __m128i q1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                const __m128i q1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 16));
                __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)), x0);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a, 8))), x1, t1);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)), x2, t1);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b, 8))), x3, t1);
                acc1 = _mm256_fmadd_ps(t1, _mm256_set1_ps(f16_to_f32_f16c(r1[b].d_f16)), acc1);
            }
            out[r + 0] = hsum256_ps(acc0);
            out[r + 1] = hsum256_ps(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ8_0* r0 = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m128i q0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i q0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
                __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)), _mm256_loadu_ps(xb));
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a, 8))), _mm256_loadu_ps(xb + 8), t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)), _mm256_loadu_ps(xb + 16), t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b, 8))), _mm256_loadu_ps(xb + 24), t0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(f16_to_f32_f16c(r0[b].d_f16)), acc0);
            }
            out[r] = hsum256_ps(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 2-row unrolled AVX2 + FMA + F16C Q4_0 GEMV. */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx2(
    const void* w_q4,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const __m128i mask_lo = _mm_set1_epi8(0x0f);
        const __m128i eight = _mm_set1_epi8(8);

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ4_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_0* r1 = base + (r + 1) * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m256 x0 = _mm256_loadu_ps(xb);
                const __m256 x1 = _mm256_loadu_ps(xb + 8);
                const __m256 x2 = _mm256_loadu_ps(xb + 16);
                const __m256 x3 = _mm256_loadu_ps(xb + 24);

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i lo0 = _mm_sub_epi8(_mm_and_si128(p0, mask_lo), eight);
                const __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), eight);
                __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), x0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), x1, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), x2, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), x3, t0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(f16_to_f32_f16c(r0[b].d_f16)), acc0);

                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                const __m128i lo1 = _mm_sub_epi8(_mm_and_si128(p1, mask_lo), eight);
                const __m128i hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo), eight);
                __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), x0);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), x1, t1);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), x2, t1);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), x3, t1);
                acc1 = _mm256_fmadd_ps(t1, _mm256_set1_ps(f16_to_f32_f16c(r1[b].d_f16)), acc1);
            }
            out[r + 0] = hsum256_ps(acc0);
            out[r + 1] = hsum256_ps(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_0* r0 = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i lo0 = _mm_sub_epi8(_mm_and_si128(p0, mask_lo), eight);
                const __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), eight);
                __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), _mm256_loadu_ps(xb));
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), _mm256_loadu_ps(xb + 8), t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), _mm256_loadu_ps(xb + 16), t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), _mm256_loadu_ps(xb + 24), t0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(f16_to_f32_f16c(r0[b].d_f16)), acc0);
            }
            out[r] = hsum256_ps(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

#if JXVGPU_HAS_X86_AVX2_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d_f16;
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ6_K) == 210, "RawBlockQ6_K must be 210 bytes");

inline __m256 dot16_q6_avx2(__m128i q16, const float* xp) {
    const __m256 q_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
    const __m256 q_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8)));
    return _mm256_fmadd_ps(q_hi, _mm256_loadu_ps(xp + 8), _mm256_mul_ps(q_lo, _mm256_loadu_ps(xp)));
}
} // namespace
#endif

/* 2-row unrolled AVX2 + FMA + F16C Q6_K GEMV (ABI 0.6.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_avx2(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q6k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ6_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m128i mask_03 = _mm_set1_epi8(0x03);
        const __m128i mask_0c = _mm_set1_epi8(0x0C);
        const __m128i mask_30 = _mm_set1_epi8(0x30);
        const __m128i bias32 = _mm_set1_epi8(32);

        auto accum_block = [&](const RawBlockQ6_K& blk, const float* xb, __m256& acc) {
            const float d = f16_to_f32_f16c(blk.d_f16);
            __m256 b_acc = _mm256_setzero_ps();
            for (size_t n_half = 0; n_half < 2; ++n_half) {
                const float* yh = xb + n_half * 128;
                const uint8_t* ql = blk.ql + n_half * 64;
                const uint8_t* qh = blk.qh + n_half * 32;
                const int8_t* sc = blk.scales + n_half * 8;
                for (size_t is = 0; is < 2; ++is) {
                    const size_t l = is * 16;
                    const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                    const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                    const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));

                    const __m128i q1 = _mm_sub_epi8(
                        _mm_or_si128(_mm_and_si128(ql0, mask_lo), _mm_slli_epi16(_mm_and_si128(qh0, mask_03), 4)),
                        bias32);
                    const __m128i q2 = _mm_sub_epi8(
                        _mm_or_si128(_mm_and_si128(ql1, mask_lo), _mm_slli_epi16(_mm_and_si128(qh0, mask_0c), 2)),
                        bias32);
                    const __m128i q3 = _mm_sub_epi8(
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_lo), _mm_and_si128(qh0, mask_30)),
                        bias32);
                    const __m128i q4 = _mm_sub_epi8(
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_lo), _mm_and_si128(_mm_srli_epi16(qh0, 2), mask_30)),
                        bias32);

                    b_acc = _mm256_fmadd_ps(dot16_q6_avx2(q1, yh + l), _mm256_set1_ps(static_cast<float>(sc[is + 0])), b_acc);
                    b_acc = _mm256_fmadd_ps(dot16_q6_avx2(q2, yh + l + 32), _mm256_set1_ps(static_cast<float>(sc[is + 2])), b_acc);
                    b_acc = _mm256_fmadd_ps(dot16_q6_avx2(q3, yh + l + 64), _mm256_set1_ps(static_cast<float>(sc[is + 4])), b_acc);
                    b_acc = _mm256_fmadd_ps(dot16_q6_avx2(q4, yh + l + 96), _mm256_set1_ps(static_cast<float>(sc[is + 6])), b_acc);
                }
            }
            acc = _mm256_fmadd_ps(b_acc, _mm256_set1_ps(d), acc);
        };

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ6_K* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ6_K* r1 = base + (r + 1) * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 1 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 1), _MM_HINT_T0);
                }
                const float* xb = x + b * 256;
                accum_block(r0[b], xb, acc0);
                accum_block(r1[b], xb, acc1);
            }
            out[r + 0] = hsum256_ps(acc0);
            out[r + 1] = hsum256_ps(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ6_K* r0 = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                accum_block(r0[b], x + b * 256, acc0);
            }
            out[r] = hsum256_ps(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q4_0 GEMM: unpacks each Q4_0 block ONCE and reuses across up to 4 sequence rows. */
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_avx2(
    const void* w_q4,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q4 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const size_t in_cols = blocks_per_row * 32;
        const __m128i mask_lo = _mm_set1_epi8(0x0f);
        const __m128i eight = _mm_set1_epi8(8);

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* x0 = x + (s + 0) * in_cols;
            const float* x1 = (bs > 1) ? x + (s + 1) * in_cols : x0;
            const float* x2 = (bs > 2) ? x + (s + 2) * in_cols : x0;
            const float* x3 = (bs > 3) ? x + (s + 3) * in_cols : x0;

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ4_0* row = base + r * blocks_per_row;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                    }
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(row[b].d_f16));
                    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                    const __m128i lo = _mm_sub_epi8(_mm_and_si128(p, mask_lo), eight);
                    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo), eight);
                    const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
                    const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
                    const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
                    const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
                    const size_t off = b * 32;

                    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off), a0);
                    a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), a0);
                    a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + off + 16), a0);
                    a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + off + 24), a0);
                    if (bs > 1) {
                        a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off), a1);
                        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), a1);
                        a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + off + 16), a1);
                        a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + off + 24), a1);
                    }
                    if (bs > 2) {
                        a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off), a2);
                        a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), a2);
                        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + off + 16), a2);
                        a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x2 + off + 24), a2);
                    }
                    if (bs > 3) {
                        a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off), a3);
                        a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), a3);
                        a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x3 + off + 16), a3);
                        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x3 + off + 24), a3);
                    }
                }
                out[(s + 0) * out_stride + r] = hsum256_ps(a0);
                if (bs > 1) out[(s + 1) * out_stride + r] = hsum256_ps(a1);
                if (bs > 2) out[(s + 2) * out_stride + r] = hsum256_ps(a2);
                if (bs > 3) out[(s + 3) * out_stride + r] = hsum256_ps(a3);
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

#if JXVGPU_HAS_X86_AVX2_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ4_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ4_1) == 20, "RawBlockQ4_1 must be 20 bytes");
} // namespace
#endif

/* 2-row unrolled AVX2 + FMA + F16C Q4_1 GEMV (ABI 0.7.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_avx2(
    const void* w_q4_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4_1);
        const __m128i mask_lo = _mm_set1_epi8(0x0f);

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ4_1* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_1* r1 = base + (r + 1) * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m256 x0 = _mm256_loadu_ps(xb);
                const __m256 x1 = _mm256_loadu_ps(xb + 8);
                const __m256 x2 = _mm256_loadu_ps(xb + 16);
                const __m256 x3 = _mm256_loadu_ps(xb + 24);
                const __m256 x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i lo0 = _mm_and_si128(p0, mask_lo);
                const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo);
                __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), x0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), x1, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), x2, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), x3, t0);
                acc0 = _mm256_fmadd_ps(x_sum, _mm256_set1_ps(f16_to_f32_f16c(r0[b].m_f16)), acc0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(f16_to_f32_f16c(r0[b].d_f16)), acc0);

                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                const __m128i lo1 = _mm_and_si128(p1, mask_lo);
                const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo);
                __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), x0);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), x1, t1);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), x2, t1);
                t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), x3, t1);
                acc1 = _mm256_fmadd_ps(x_sum, _mm256_set1_ps(f16_to_f32_f16c(r1[b].m_f16)), acc1);
                acc1 = _mm256_fmadd_ps(t1, _mm256_set1_ps(f16_to_f32_f16c(r1[b].d_f16)), acc1);
            }
            out[r + 0] = hsum256_ps(acc0);
            out[r + 1] = hsum256_ps(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_1* r0 = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m256 x0 = _mm256_loadu_ps(xb);
                const __m256 x1 = _mm256_loadu_ps(xb + 8);
                const __m256 x2 = _mm256_loadu_ps(xb + 16);
                const __m256 x3 = _mm256_loadu_ps(xb + 24);
                const __m256 x_sum = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i lo0 = _mm_and_si128(p0, mask_lo);
                const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo);
                __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), x0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), x1, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), x2, t0);
                t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), x3, t0);
                acc0 = _mm256_fmadd_ps(x_sum, _mm256_set1_ps(f16_to_f32_f16c(r0[b].m_f16)), acc0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(f16_to_f32_f16c(r0[b].d_f16)), acc0);
            }
            out[r] = hsum256_ps(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4_1; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q8_0 GEMM: unpacks each Q8_0 block ONCE across up to 4 sequences (ABI 0.7.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_avx2(
    const void* w_q8,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q8 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        const size_t in_cols = blocks_per_row * 32;

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* x0 = x + (s + 0) * in_cols;
            const float* x1 = (bs > 1) ? x + (s + 1) * in_cols : x0;
            const float* x2 = (bs > 2) ? x + (s + 2) * in_cols : x0;
            const float* x3 = (bs > 3) ? x + (s + 3) * in_cols : x0;

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ8_0* row = base + r * blocks_per_row;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                    }
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(row[b].d_f16));
                    const __m128i qa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                    const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs + 16));
                    const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qa)), vd);
                    const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qa, 8))), vd);
                    const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qb)), vd);
                    const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qb, 8))), vd);
                    const size_t off = b * 32;

                    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off), a0);
                    a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), a0);
                    a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + off + 16), a0);
                    a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + off + 24), a0);
                    if (bs > 1) {
                        a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off), a1);
                        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), a1);
                        a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + off + 16), a1);
                        a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + off + 24), a1);
                    }
                    if (bs > 2) {
                        a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + off), a2);
                        a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + off + 8), a2);
                        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + off + 16), a2);
                        a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x2 + off + 24), a2);
                    }
                    if (bs > 3) {
                        a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + off), a3);
                        a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + off + 8), a3);
                        a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x3 + off + 16), a3);
                        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x3 + off + 24), a3);
                    }
                }
                out[(s + 0) * out_stride + r] = hsum256_ps(a0);
                if (bs > 1) out[(s + 1) * out_stride + r] = hsum256_ps(a1);
                if (bs > 2) out[(s + 2) * out_stride + r] = hsum256_ps(a2);
                if (bs > 3) out[(s + 3) * out_stride + r] = hsum256_ps(a3);
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q6_K GEMM: unpacks each 256-weight superblock ONCE across up to 4 sequences (ABI 0.7.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_avx2(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q6k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const size_t in_cols = blocks_per_row * 256;
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m128i mask_03 = _mm_set1_epi8(0x03);
        const __m128i mask_0c = _mm_set1_epi8(0x0C);
        const __m128i mask_30 = _mm_set1_epi8(0x30);
        const __m128i bias32 = _mm_set1_epi8(32);

        auto fma_chunk16 = [](__m128i q16, float scale, const float* const* xs, size_t off, size_t bs, __m256* acc) {
            const __m256 vs = _mm256_set1_ps(scale);
            const __m256 w_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16)), vs);
            const __m256 w_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8))), vs);
            for (size_t j = 0; j < bs; ++j) {
                acc[j] = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(xs[j] + off), acc[j]);
                acc[j] = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(xs[j] + off + 8), acc[j]);
            }
        };

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* xs[4];
            for (size_t j = 0; j < 4; ++j) {
                xs[j] = (j < bs) ? (x + (s + j) * in_cols) : (x + s * in_cols);
            }

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ6_K* row = base + r * blocks_per_row;
                __m256 acc[4];
                for (size_t j = 0; j < bs; ++j) acc[j] = _mm256_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 1 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 1), _MM_HINT_T0);
                    }
                    const RawBlockQ6_K& blk = row[b];
                    const float d = f16_to_f32_f16c(blk.d_f16);
                    const size_t base_off = b * 256;
                    for (size_t n_half = 0; n_half < 2; ++n_half) {
                        const size_t h_off = base_off + n_half * 128;
                        const uint8_t* ql = blk.ql + n_half * 64;
                        const uint8_t* qh = blk.qh + n_half * 32;
                        const int8_t* sc = blk.scales + n_half * 8;
                        for (size_t is = 0; is < 2; ++is) {
                            const size_t l = is * 16;
                            const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                            const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                            const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));

                            const __m128i q1 = _mm_sub_epi8(
                                _mm_or_si128(_mm_and_si128(ql0, mask_lo), _mm_slli_epi16(_mm_and_si128(qh0, mask_03), 4)),
                                bias32);
                            const __m128i q2 = _mm_sub_epi8(
                                _mm_or_si128(_mm_and_si128(ql1, mask_lo), _mm_slli_epi16(_mm_and_si128(qh0, mask_0c), 2)),
                                bias32);
                            const __m128i q3 = _mm_sub_epi8(
                                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_lo), _mm_and_si128(qh0, mask_30)),
                                bias32);
                            const __m128i q4 = _mm_sub_epi8(
                                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_lo), _mm_and_si128(_mm_srli_epi16(qh0, 2), mask_30)),
                                bias32);

                            fma_chunk16(q1, d * static_cast<float>(sc[is + 0]), xs, h_off + l, bs, acc);
                            fma_chunk16(q2, d * static_cast<float>(sc[is + 2]), xs, h_off + l + 32, bs, acc);
                            fma_chunk16(q3, d * static_cast<float>(sc[is + 4]), xs, h_off + l + 64, bs, acc);
                            fma_chunk16(q4, d * static_cast<float>(sc[is + 6]), xs, h_off + l + 96, bs, acc);
                        }
                    }
                }
                for (size_t j = 0; j < bs; ++j) {
                    out[(s + j) * out_stride + r] = hsum256_ps(acc[j]);
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
