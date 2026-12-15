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

#if JXVGPU_HAS_X86_AVX2_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ4_K {
    uint16_t d_f16;
    uint16_t dmin_f16;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct RawBlockQ5_0 {
    uint16_t d_f16;
    uint8_t qh[4];
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ4_K) == 144, "RawBlockQ4_K must be 144 bytes");
static_assert(sizeof(RawBlockQ5_0) == 22, "RawBlockQ5_0 must be 22 bytes");

inline void get_scale_min_k4_avx2(size_t j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline __m256 unpack_q5_8_avx2(__m128i lo8_u8, uint32_t qh_byte, __m256 vd) noexcept {
    const __m256i bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i hi_flag = _mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(qh_byte & 0xFFu)), bit_masks),
        bit_masks);
    const __m256i q = _mm256_sub_epi32(
        _mm256_or_si256(_mm256_cvtepu8_epi32(lo8_u8), _mm256_and_si256(hi_flag, _mm256_set1_epi32(16))),
        _mm256_set1_epi32(16));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(q), vd);
}
} // namespace
#endif

/* 2-row unrolled AVX2+FMA+F16C Q4_K GEMV (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_avx2(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        auto accum_block = [&](const RawBlockQ4_K& blk, const float* xb, __m256& acc) {
            const float d = f16_to_f32_f16c(blk.d_f16);
            const float dmin = f16_to_f32_f16c(blk.dmin_f16);
            for (size_t c = 0; c < 4; ++c) {
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                get_scale_min_k4_avx2(2 * c + 0, blk.scales, sc1, m1);
                get_scale_min_k4_avx2(2 * c + 1, blk.scales, sc2, m2);
                const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
                const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m1));
                const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc2));
                const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m2));
                const uint8_t* qp = blk.qs + c * 32;
                const float* xc = xb + c * 64;

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));
                const __m128i lo0 = _mm_and_si128(p0, mask_lo);
                const __m128i lo1 = _mm_and_si128(p1, mask_lo);
                const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo);
                const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo);

                const __m256 x0 = _mm256_loadu_ps(xc);
                const __m256 x1 = _mm256_loadu_ps(xc + 8);
                const __m256 x2 = _mm256_loadu_ps(xc + 16);
                const __m256 x3 = _mm256_loadu_ps(xc + 24);
                const __m256 xs_lo = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                __m256 t_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), x0);
                t_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), x1, t_lo);
                t_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), x2, t_lo);
                t_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), x3, t_lo);
                acc = _mm256_fmadd_ps(t_lo, vd1, _mm256_fnmadd_ps(xs_lo, vm1, acc));

                const __m256 x4 = _mm256_loadu_ps(xc + 32);
                const __m256 x5 = _mm256_loadu_ps(xc + 40);
                const __m256 x6 = _mm256_loadu_ps(xc + 48);
                const __m256 x7 = _mm256_loadu_ps(xc + 56);
                const __m256 xs_hi = _mm256_add_ps(_mm256_add_ps(x4, x5), _mm256_add_ps(x6, x7));
                __m256 t_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), x4);
                t_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), x5, t_hi);
                t_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), x6, t_hi);
                t_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), x7, t_hi);
                acc = _mm256_fmadd_ps(t_hi, vd2, _mm256_fnmadd_ps(xs_hi, vm2, acc));
            }
        };

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ4_K* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_K* r1 = base + (r + 1) * blocks_per_row;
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
            const RawBlockQ4_K* r0 = base + r * blocks_per_row;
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
    (void)w_q4k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q4_K GEMM (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_avx2(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const size_t in_cols = blocks_per_row * 256;
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* xs[4];
            for (size_t j = 0; j < 4; ++j) xs[j] = (j < bs) ? (x + (s + j) * in_cols) : (x + s * in_cols);

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ4_K* row = base + r * blocks_per_row;
                __m256 acc[4];
                for (size_t j = 0; j < bs; ++j) acc[j] = _mm256_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 1 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 1), _MM_HINT_T0);
                    }
                    const RawBlockQ4_K& blk = row[b];
                    const float d = f16_to_f32_f16c(blk.d_f16);
                    const float dmin = f16_to_f32_f16c(blk.dmin_f16);
                    for (size_t c = 0; c < 4; ++c) {
                        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                        get_scale_min_k4_avx2(2 * c + 0, blk.scales, sc1, m1);
                        get_scale_min_k4_avx2(2 * c + 1, blk.scales, sc2, m2);
                        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
                        const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m1));
                        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc2));
                        const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m2));
                        const uint8_t* qp = blk.qs + c * 32;
                        const size_t off = b * 256 + c * 64;

                        const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
                        const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));
                        const __m128i lo0 = _mm_and_si128(p0, mask_lo);
                        const __m128i lo1 = _mm_and_si128(p1, mask_lo);
                        const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo);
                        const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo);

                        const __m256 w0 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), vd1, vm1);
                        const __m256 w1 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), vd1, vm1);
                        const __m256 w2 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), vd1, vm1);
                        const __m256 w3 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), vd1, vm1);
                        const __m256 w4 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), vd2, vm2);
                        const __m256 w5 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), vd2, vm2);
                        const __m256 w6 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), vd2, vm2);
                        const __m256 w7 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), vd2, vm2);

                        for (size_t j = 0; j < bs; ++j) {
                            const float* xp = xs[j] + off;
                            acc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xp + 32), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xp + 40), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xp + 48), acc[j]);
                            acc[j] = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xp + 56), acc[j]);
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
    (void)w_q4k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 2-row unrolled AVX2+FMA+F16C Q5_0 GEMV (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_avx2(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_0, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5_0);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                }
                const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(row[b].d_f16));
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                const __m128i lo = _mm_and_si128(p, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask_lo);
                const float* xb = x + b * 32;
                acc = _mm256_fmadd_ps(unpack_q5_8_avx2(lo, qh, vd), _mm256_loadu_ps(xb), acc);
                acc = _mm256_fmadd_ps(unpack_q5_8_avx2(_mm_srli_si128(lo, 8), qh >> 8, vd), _mm256_loadu_ps(xb + 8), acc);
                acc = _mm256_fmadd_ps(unpack_q5_8_avx2(hi, qh >> 16, vd), _mm256_loadu_ps(xb + 16), acc);
                acc = _mm256_fmadd_ps(unpack_q5_8_avx2(_mm_srli_si128(hi, 8), qh >> 24, vd), _mm256_loadu_ps(xb + 24), acc);
            }
            out[r] = hsum256_ps(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_0; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q5_0 GEMM (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_avx2(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_0 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5_0);
        const size_t in_cols = blocks_per_row * 32;
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* xs[4];
            for (size_t j = 0; j < 4; ++j) xs[j] = (j < bs) ? (x + (s + j) * in_cols) : (x + s * in_cols);

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_0* row = base + r * blocks_per_row;
                __m256 acc[4];
                for (size_t j = 0; j < bs; ++j) acc[j] = _mm256_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                    }
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(row[b].d_f16));
                    uint32_t qh = 0;
                    std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                    const __m128i lo = _mm_and_si128(p, mask_lo);
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask_lo);
                    const __m256 w0 = unpack_q5_8_avx2(lo, qh, vd);
                    const __m256 w1 = unpack_q5_8_avx2(_mm_srli_si128(lo, 8), qh >> 8, vd);
                    const __m256 w2 = unpack_q5_8_avx2(hi, qh >> 16, vd);
                    const __m256 w3 = unpack_q5_8_avx2(_mm_srli_si128(hi, 8), qh >> 24, vd);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < bs; ++j) {
                        const float* xp = xs[j] + off;
                        acc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc[j]);
                        acc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc[j]);
                        acc[j] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc[j]);
                        acc[j] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc[j]);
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
    (void)w_q5_0; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* --- ABI 0.9.0 AVX2 Integer maddubs_epi16 Quantized-Activation GEMV (Full-Turbo 256-bit) --- */
jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_avx2(
    const float* x,
    jxvgpu_act_q8_0_block_t* out_blocks,
    size_t num_blocks
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (num_blocks == 0) return JXVGPU_STATUS_OK;
    if (x == nullptr || out_blocks == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 v_min = _mm256_set1_ps(-127.0f);
        const __m256 v_max = _mm256_set1_ps(127.0f);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t b = 0; b < num_blocks; ++b) {
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 vmax = _mm256_max_ps(
                _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1)),
                _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3)));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float amax = _mm_cvtss_f32(m128);
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const __m256 vid = _mm256_set1_ps(id);

            const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, vid), v_min), v_max));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, vid), v_min), v_max));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x2, vid), v_min), v_max));
            const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x3, vid), v_min), v_max));

            const __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            const __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            const __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            const __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            const __m128i q_lo = _mm_packs_epi16(p01, p23);
            const __m128i q_hi = _mm_packs_epi16(p45, p67);
            const __m256i q_all = _mm256_inserti128_si256(_mm256_castsi128_si256(q_lo), q_hi, 1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_blocks[b].qs), q_all);

            // Compute exact sum_q_lo = sum(qs[0..15]) and sum_q_hi = sum(qs[16..31])
            const __m256i s32_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q_lo), ones16);
            const __m256i s32_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q_hi), ones16);
            const __m256i h01 = _mm256_hadd_epi32(s32_lo, s32_hi);
            __m128i v128 = _mm_add_epi32(_mm256_castsi256_si128(h01), _mm256_extracti128_si256(h01, 1));
            v128 = _mm_hadd_epi32(v128, v128);
            out_blocks[b].d = d;
            out_blocks[b].sum_q_lo = static_cast<int16_t>(_mm_cvtsi128_si32(v128));
            out_blocks[b].sum_q_hi = static_cast<int16_t>(_mm_extract_epi32(v128, 1));
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)x; (void)out_blocks; (void)num_blocks;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Strictly-linear 1-row, 4-block-unrolled AVX2 integer maddubs_epi16 Q4_0 x ActQ8_0 GEMV (ABI 0.9.0).
 * Reads weights as a single contiguous DRAM stream (maximizing hardware L2 streamer prefetcher
 * efficiency at 16+ GB/s on 4 cores) while qx stays hot in L1d. */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_avx2(
    const void* w_q4,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            __m128 vacc = _mm_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                  | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                  | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                  | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const __m128 sc4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4))),
                    _mm_setr_ps(qx[b + 0].d, qx[b + 1].d, qx[b + 2].d, qx[b + 3].d));

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 0].qs));
                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs));
                const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 2].qs));
                const __m128i p3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 3].qs));

                const __m256i q0 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p0), _mm_srli_epi16(p0, 4), 1), mask_0f);
                const __m256i q1 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p1), _mm_srli_epi16(p1, 4), 1), mask_0f);
                const __m256i q2 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p2), _mm_srli_epi16(p2, 4), 1), mask_0f);
                const __m256i q3 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p3), _mm_srli_epi16(p3, 4), 1), mask_0f);

                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 0].qs))), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 1].qs))), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 2].qs))), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 3].qs))), ones16);

                const __m256i s01 = _mm256_hadd_epi32(s0, s1);
                const __m256i s23 = _mm256_hadd_epi32(s2, s3);
                const __m256i s0123 = _mm256_hadd_epi32(s01, s23);
                const __m128i bias4 = _mm_slli_epi32(_mm_setr_epi32(
                    static_cast<int32_t>(qx[b + 0].sum_q_lo) + qx[b + 0].sum_q_hi,
                    static_cast<int32_t>(qx[b + 1].sum_q_lo) + qx[b + 1].sum_q_hi,
                    static_cast<int32_t>(qx[b + 2].sum_q_lo) + qx[b + 2].sum_q_hi,
                    static_cast<int32_t>(qx[b + 3].sum_q_lo) + qx[b + 3].sum_q_hi), 3);
                const __m128i sum4 = _mm_sub_epi32(
                    _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1)),
                    bias4);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), sc4, vacc);
            }
            vacc = _mm_add_ps(vacc, _mm_movehl_ps(vacc, vacc));
            vacc = _mm_add_ss(vacc, _mm_shuffle_ps(vacc, vacc, 1));
            float sum = _mm_cvtss_f32(vacc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                const __m256i q = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q, yx), ones16);
                __m128i v128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                v128 = _mm_hadd_epi32(v128, v128);
                v128 = _mm_hadd_epi32(v128, v128);
                const int32_t sq = (static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi)) << 3;
                sum += f16_to_f32_f16c(row[b].d_f16) * qx[b].d * static_cast<float>(_mm_cvtsi128_si32(v128) - sq);
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Strictly-linear 1-row, 4-block-unrolled AVX2 integer maddubs_epi16 Q8_0 x ActQ8_0 GEMV (ABI 0.9.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_avx2(
    const void* w_q8,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        const __m256i ones16 = _mm256_set1_epi16(1);

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ8_0* row = base + r * blocks_per_row;
            __m128 vacc = _mm_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                  | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                  | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                  | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const __m128 sc4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4))),
                    _mm_setr_ps(qx[b + 0].d, qx[b + 1].d, qx[b + 2].d, qx[b + 3].d));

                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 0].qs));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 1].qs));
                const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 2].qs));
                const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 3].qs));

                const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 0].qs));
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 1].qs));
                const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 2].qs));
                const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 3].qs));

                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(y0, w0)), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(y1, w1)), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w2, w2), _mm256_sign_epi8(y2, w2)), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w3, w3), _mm256_sign_epi8(y3, w3)), ones16);

                const __m256i s01 = _mm256_hadd_epi32(s0, s1);
                const __m256i s23 = _mm256_hadd_epi32(s2, s3);
                const __m256i s0123 = _mm256_hadd_epi32(s01, s23);
                const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), sc4, vacc);
            }
            vacc = _mm_add_ps(vacc, _mm_movehl_ps(vacc, vacc));
            vacc = _mm_add_ss(vacc, _mm_shuffle_ps(vacc, vacc, 1));
            float sum = _mm_cvtss_f32(vacc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qs));
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(yx, qw)), ones16);
                __m128i v128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                v128 = _mm_hadd_epi32(v128, v128);
                v128 = _mm_hadd_epi32(v128, v128);
                sum += f16_to_f32_f16c(row[b].d_f16) * qx[b].d * static_cast<float>(_mm_cvtsi128_si32(v128));
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Strictly-linear 1-row, 4-block-unrolled AVX2 integer maddubs_epi16 Q5_0 x ActQ8_0 GEMV (ABI 0.9.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_avx2(
    const void* w_q5,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i sixteen_i8 = _mm256_set1_epi8(16);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));

        auto unpack_q5 = [&](const RawBlockQ5_0& blk) -> __m256i {
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m256i q4 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __m256i qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_mask);
            const __m256i hi_flag = _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask);
            return _mm256_or_si256(q4, _mm256_and_si256(hi_flag, sixteen_i8));
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            __m128 vacc = _mm_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                  | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                  | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                  | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const __m128 sc4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4))),
                    _mm_setr_ps(qx[b + 0].d, qx[b + 1].d, qx[b + 2].d, qx[b + 3].d));

                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 0]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 0].qs))), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 1]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 1].qs))), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 2]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 2].qs))), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 3]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 3].qs))), ones16);

                const __m256i s01 = _mm256_hadd_epi32(s0, s1);
                const __m256i s23 = _mm256_hadd_epi32(s2, s3);
                const __m256i s0123 = _mm256_hadd_epi32(s01, s23);
                const __m128i bias4 = _mm_slli_epi32(_mm_setr_epi32(
                    static_cast<int32_t>(qx[b + 0].sum_q_lo) + qx[b + 0].sum_q_hi,
                    static_cast<int32_t>(qx[b + 1].sum_q_lo) + qx[b + 1].sum_q_hi,
                    static_cast<int32_t>(qx[b + 2].sum_q_lo) + qx[b + 2].sum_q_hi,
                    static_cast<int32_t>(qx[b + 3].sum_q_lo) + qx[b + 3].sum_q_hi), 4);
                const __m128i sum4 = _mm_sub_epi32(
                    _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1)),
                    bias4);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), sc4, vacc);
            }
            vacc = _mm_add_ps(vacc, _mm_movehl_ps(vacc, vacc));
            vacc = _mm_add_ss(vacc, _mm_shuffle_ps(vacc, vacc, 1));
            float sum = _mm_cvtss_f32(vacc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b]), yx), ones16);
                __m128i v128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
                v128 = _mm_hadd_epi32(v128, v128);
                v128 = _mm_hadd_epi32(v128, v128);
                const int32_t sq = (static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi)) << 4;
                sum += f16_to_f32_f16c(row[b].d_f16) * qx[b].d * static_cast<float>(_mm_cvtsi128_si32(v128) - sq);
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 2-row unrolled AVX2 integer maddubs_epi16 Q4_K x ActQ8_0 GEMV (ABI 0.9.0).
 * Uses 8 ActQ8_0Block entries per 256-weight superblock (zero extra quantization format). */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_avx2(
    const void* w_q4k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);

        auto dot_q4k_blk = [&](const RawBlockQ4_K& blk, const __m256i yx[8],
                               const __m128 dx_lo, const __m128 dx_hi,
                               const __m128i sq_lo, const __m128i sq_hi,
                               __m128& acc) {
            const float d = f16_to_f32_f16c(blk.d_f16);
            const float dmin = f16_to_f32_f16c(blk.dmin_f16);
            uint8_t sc[8], mn[8];
            for (size_t j = 0; j < 8; ++j) {
                get_scale_min_k4_avx2(j, blk.scales, sc[j], mn[j]);
            }
            const __m128i sc_lo = _mm_setr_epi32(sc[0], sc[1], sc[2], sc[3]);
            const __m128i sc_hi = _mm_setr_epi32(sc[4], sc[5], sc[6], sc[7]);
            const __m128i mn_lo = _mm_setr_epi32(mn[0], mn[1], mn[2], mn[3]);
            const __m128i mn_hi = _mm_setr_epi32(mn[4], mn[5], mn[6], mn[7]);

            // First 128 weights (4 sub-blocks: c = 0, 1)
            const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 0));
            const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 32));
            const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p0, mask_0f), yx[0]), ones16);
            const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_0f), yx[1]), ones16);
            const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p1, mask_0f), yx[2]), ones16);
            const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_0f), yx[3]), ones16);
            const __m256i h01 = _mm256_hadd_epi32(s0, s1);
            const __m256i h23 = _mm256_hadd_epi32(s2, s3);
            const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            const __m128i dot_lo = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));

            // Second 128 weights (4 sub-blocks: c = 2, 3)
            const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 64));
            const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 96));
            const __m256i s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p2, mask_0f), yx[4]), ones16);
            const __m256i s5 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_0f), yx[5]), ones16);
            const __m256i s6 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p3, mask_0f), yx[6]), ones16);
            const __m256i s7 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_0f), yx[7]), ones16);
            const __m256i h45 = _mm256_hadd_epi32(s4, s5);
            const __m256i h67 = _mm256_hadd_epi32(s6, s7);
            const __m256i h4567 = _mm256_hadd_epi32(h45, h67);
            const __m128i dot_hi = _mm_add_epi32(_mm256_castsi256_si128(h4567), _mm256_extracti128_si256(h4567, 1));

            const __m128 vd = _mm_set1_ps(d);
            const __m128 vm = _mm_set1_ps(-dmin);
            const __m128 d_lo = _mm_mul_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(dot_lo, sc_lo)), dx_lo);
            const __m128 d_hi = _mm_mul_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(dot_hi, sc_hi)), dx_hi);
            const __m128 m_lo = _mm_mul_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(sq_lo, mn_lo)), dx_lo);
            const __m128 m_hi = _mm_mul_ps(_mm_cvtepi32_ps(_mm_mullo_epi32(sq_hi, mn_hi)), dx_hi);
            acc = _mm_fmadd_ps(_mm_add_ps(d_lo, d_hi), vd, acc);
            acc = _mm_fmadd_ps(_mm_add_ps(m_lo, m_hi), vm, acc);
        };

        auto hsum128 = [](__m128 v) noexcept -> float {
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            return _mm_cvtss_f32(v);
        };

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ4_K* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_K* r1 = base + (r + 1) * blocks_per_row;
            __m128 acc0 = _mm_setzero_ps();
            __m128 acc1 = _mm_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 2), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 2), _MM_HINT_T0);
                }
                const jxvgpu_act_q8_0_block_t* qb = qx + b * 8;
                __m256i yx[8];
                for (size_t j = 0; j < 8; ++j) {
                    yx[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[j].qs));
                }
                const __m128 dx_lo = _mm_setr_ps(qb[0].d, qb[1].d, qb[2].d, qb[3].d);
                const __m128 dx_hi = _mm_setr_ps(qb[4].d, qb[5].d, qb[6].d, qb[7].d);
                const __m128i sq_lo = _mm_setr_epi32(
                    static_cast<int32_t>(qb[0].sum_q_lo) + qb[0].sum_q_hi,
                    static_cast<int32_t>(qb[1].sum_q_lo) + qb[1].sum_q_hi,
                    static_cast<int32_t>(qb[2].sum_q_lo) + qb[2].sum_q_hi,
                    static_cast<int32_t>(qb[3].sum_q_lo) + qb[3].sum_q_hi);
                const __m128i sq_hi = _mm_setr_epi32(
                    static_cast<int32_t>(qb[4].sum_q_lo) + qb[4].sum_q_hi,
                    static_cast<int32_t>(qb[5].sum_q_lo) + qb[5].sum_q_hi,
                    static_cast<int32_t>(qb[6].sum_q_lo) + qb[6].sum_q_hi,
                    static_cast<int32_t>(qb[7].sum_q_lo) + qb[7].sum_q_hi);
                dot_q4k_blk(r0[b], yx, dx_lo, dx_hi, sq_lo, sq_hi, acc0);
                dot_q4k_blk(r1[b], yx, dx_lo, dx_hi, sq_lo, sq_hi, acc1);
            }
            out[r + 0] = hsum128(acc0);
            out[r + 1] = hsum128(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_K* r0 = base + r * blocks_per_row;
            __m128 acc0 = _mm_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const jxvgpu_act_q8_0_block_t* qb = qx + b * 8;
                __m256i yx[8];
                for (size_t j = 0; j < 8; ++j) {
                    yx[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[j].qs));
                }
                const __m128 dx_lo = _mm_setr_ps(qb[0].d, qb[1].d, qb[2].d, qb[3].d);
                const __m128 dx_hi = _mm_setr_ps(qb[4].d, qb[5].d, qb[6].d, qb[7].d);
                const __m128i sq_lo = _mm_setr_epi32(
                    static_cast<int32_t>(qb[0].sum_q_lo) + qb[0].sum_q_hi,
                    static_cast<int32_t>(qb[1].sum_q_lo) + qb[1].sum_q_hi,
                    static_cast<int32_t>(qb[2].sum_q_lo) + qb[2].sum_q_hi,
                    static_cast<int32_t>(qb[3].sum_q_lo) + qb[3].sum_q_hi);
                const __m128i sq_hi = _mm_setr_epi32(
                    static_cast<int32_t>(qb[4].sum_q_lo) + qb[4].sum_q_hi,
                    static_cast<int32_t>(qb[5].sum_q_lo) + qb[5].sum_q_hi,
                    static_cast<int32_t>(qb[6].sum_q_lo) + qb[6].sum_q_hi,
                    static_cast<int32_t>(qb[7].sum_q_lo) + qb[7].sum_q_hi);
                dot_q4k_blk(r0[b], yx, dx_lo, dx_hi, sq_lo, sq_hi, acc0);
            }
            out[r] = hsum128(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 2-row unrolled AVX2 integer maddubs_epi16 Q6_K x ActQ8_0 GEMV (ABI 0.9.0).
 * Uses exact sum_q_lo/sum_q_hi for O(1) -32 bias folding with zero sign_epi8 overhead. */
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_avx2(
    const void* w_q6k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i mask_0c = _mm256_set1_epi8(0x0C);
        const __m256i mask_30 = _mm256_set1_epi8(0x30);
        const __m256i ones16 = _mm256_set1_epi16(1);

        auto dot_q6k_half = [&](const uint8_t* ql, const uint8_t* qh, const int8_t* sc,
                                const __m256i yx[4], const __m256i bias32, const __m128 dx4) -> __m128 {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_03), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_0c), 2));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f), _mm256_and_si256(qhv, mask_30));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30));

            const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, yx[0]), ones16);
            const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, yx[1]), ones16);
            const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, yx[2]), ones16);
            const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, yx[3]), ones16);

            // Lane 0 holds [dot0_lo, dot1_lo, dot2_lo, dot3_lo]; Lane 1 holds [dot0_hi, dot1_hi, dot2_hi, dot3_hi]
            const __m256i h01 = _mm256_hadd_epi32(s0, s1);
            const __m256i h23 = _mm256_hadd_epi32(s2, s3);
            const __m256i dots_lohi = _mm256_sub_epi32(_mm256_hadd_epi32(h01, h23), bias32);

            const __m256i vsc = _mm256_setr_epi32(
                sc[0], sc[2], sc[4], sc[6],
                sc[1], sc[3], sc[5], sc[7]);
            const __m256i prod = _mm256_mullo_epi32(dots_lohi, vsc);
            const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
            return _mm_mul_ps(_mm_cvtepi32_ps(sum4), dx4);
        };

        auto hsum128 = [](__m128 v) noexcept -> float {
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            return _mm_cvtss_f32(v);
        };

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ6_K* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ6_K* r1 = base + (r + 1) * blocks_per_row;
            __m128 acc0 = _mm_setzero_ps();
            __m128 acc1 = _mm_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 1 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 1), _MM_HINT_T0);
                }
                const float d0 = f16_to_f32_f16c(r0[b].d_f16);
                const float d1 = f16_to_f32_f16c(r1[b].d_f16);
                __m128 b0 = _mm_setzero_ps();
                __m128 b1 = _mm_setzero_ps();
                for (size_t nh = 0; nh < 2; ++nh) {
                    const jxvgpu_act_q8_0_block_t* qb = qx + b * 8 + nh * 4;
                    const __m256i yx[4] = {
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs)),
                    };
                    const __m256i bias32 = _mm256_slli_epi32(_mm256_setr_epi32(
                        qb[0].sum_q_lo, qb[1].sum_q_lo, qb[2].sum_q_lo, qb[3].sum_q_lo,
                        qb[0].sum_q_hi, qb[1].sum_q_hi, qb[2].sum_q_hi, qb[3].sum_q_hi), 5);
                    const __m128 dx4 = _mm_setr_ps(qb[0].d, qb[1].d, qb[2].d, qb[3].d);
                    b0 = _mm_add_ps(b0, dot_q6k_half(r0[b].ql + nh * 64, r0[b].qh + nh * 32, r0[b].scales + nh * 8, yx, bias32, dx4));
                    b1 = _mm_add_ps(b1, dot_q6k_half(r1[b].ql + nh * 64, r1[b].qh + nh * 32, r1[b].scales + nh * 8, yx, bias32, dx4));
                }
                acc0 = _mm_fmadd_ps(b0, _mm_set1_ps(d0), acc0);
                acc1 = _mm_fmadd_ps(b1, _mm_set1_ps(d1), acc1);
            }
            out[r + 0] = hsum128(acc0);
            out[r + 1] = hsum128(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ6_K* r0 = base + r * blocks_per_row;
            __m128 acc0 = _mm_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float d0 = f16_to_f32_f16c(r0[b].d_f16);
                __m128 b0 = _mm_setzero_ps();
                for (size_t nh = 0; nh < 2; ++nh) {
                    const jxvgpu_act_q8_0_block_t* qb = qx + b * 8 + nh * 4;
                    const __m256i yx[4] = {
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs)),
                    };
                    const __m256i bias32 = _mm256_slli_epi32(_mm256_setr_epi32(
                        qb[0].sum_q_lo, qb[1].sum_q_lo, qb[2].sum_q_lo, qb[3].sum_q_lo,
                        qb[0].sum_q_hi, qb[1].sum_q_hi, qb[2].sum_q_hi, qb[3].sum_q_hi), 5);
                    const __m128 dx4 = _mm_setr_ps(qb[0].d, qb[1].d, qb[2].d, qb[3].d);
                    b0 = _mm_add_ps(b0, dot_q6k_half(r0[b].ql + nh * 64, r0[b].qh + nh * 32, r0[b].scales + nh * 8, yx, bias32, dx4));
                }
                acc0 = _mm_fmadd_ps(b0, _mm_set1_ps(d0), acc0);
            }
            out[r] = hsum128(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
