#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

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

/* Strictly-linear 1-row, 4-block-unrolled, zero-hadd AVX2 integer maddubs_epi16 Q4_0 x ActQ8_0 GEMV.
 * Hoists per-block activation scales and -8*d_x*sum_q bias once per call and accumulates directly
 * into 256-bit FP32 vectors, eliminating Port-5 vphaddd bottlenecks (20+ GB/s on 4 cores). */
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

        constexpr size_t kStackBlocks = 1024;
        float dx_stack[kStackBlocks];
        float bias_stack[kStackBlocks];
        std::vector<float> dx_heap;
        std::vector<float> bias_heap;
        float* dx_arr = dx_stack;
        float* neg8_bias = bias_stack;
        if (blocks_per_row > kStackBlocks) {
            dx_heap.resize(blocks_per_row);
            bias_heap.resize(blocks_per_row);
            dx_arr = dx_heap.data();
            neg8_bias = bias_heap.data();
        }
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float dx = qx[b].d;
            dx_arr[b] = dx;
            neg8_bias[b] = -8.0f * dx * static_cast<float>(
                static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi));
        }

        auto hsum128 = [](__m128 v) noexcept -> float {
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            return _mm_cvtss_f32(v);
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m128 bacc = _mm_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                if (b + 16 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 16), _MM_HINT_T0);
                }
                const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                  | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                  | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                  | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4)));
                bacc = _mm_fmadd_ps(dw4, _mm_loadu_ps(neg8_bias + b), bacc);
                const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_arr + b));
                const __m256 sc_b = _mm256_broadcast_ps(&sc4);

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

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc1);
            }
            float sum = hsum256_ps(_mm256_add_ps(acc0, acc1)) + hsum128(bacc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                const __m256i q = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q, yx), ones16);
                const float dw = f16_to_f32_f16c(row[b].d_f16);
                sum += dw * (dx_arr[b] * hsum256_ps(_mm256_cvtepi32_ps(s32)) + neg8_bias[b]);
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

/* Strictly-linear 1-row, 4-block-unrolled, zero-hadd AVX2 integer maddubs_epi16 Q8_0 x ActQ8_0 GEMV. */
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

        constexpr size_t kStackBlocks = 1024;
        float dx_stack[kStackBlocks];
        std::vector<float> dx_heap;
        float* dx_arr = dx_stack;
        if (blocks_per_row > kStackBlocks) {
            dx_heap.resize(blocks_per_row);
            dx_arr = dx_heap.data();
        }
        for (size_t b = 0; b < blocks_per_row; ++b) {
            dx_arr[b] = qx[b].d;
        }

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ8_0* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                if (b + 8 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 8), _MM_HINT_T0);
                }
                const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                  | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                  | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                  | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const __m128 sc4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4))),
                    _mm_loadu_ps(dx_arr + b));
                const __m256 sc_b = _mm256_broadcast_ps(&sc4);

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

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc1);
            }
            float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qs));
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(yx, qw)), ones16);
                sum += f16_to_f32_f16c(row[b].d_f16) * dx_arr[b] * hsum256_ps(_mm256_cvtepi32_ps(s32));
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

/* Strictly-linear 1-row, 4-block-unrolled, zero-hadd AVX2 integer maddubs_epi16 Q5_0 x ActQ8_0 GEMV. */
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

        constexpr size_t kStackBlocks = 1024;
        float dx_stack[kStackBlocks];
        float bias_stack[kStackBlocks];
        std::vector<float> dx_heap;
        std::vector<float> bias_heap;
        float* dx_arr = dx_stack;
        float* neg16_bias = bias_stack;
        if (blocks_per_row > kStackBlocks) {
            dx_heap.resize(blocks_per_row);
            bias_heap.resize(blocks_per_row);
            dx_arr = dx_heap.data();
            neg16_bias = bias_heap.data();
        }
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float dx = qx[b].d;
            dx_arr[b] = dx;
            neg16_bias[b] = -16.0f * dx * static_cast<float>(
                static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi));
        }

        auto unpack_q5 = [&](const RawBlockQ5_0& blk) -> __m256i {
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m256i q4 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __m256i qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_mask);
            const __m256i hi_flag = _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask);
            return _mm256_or_si256(q4, _mm256_and_si256(hi_flag, sixteen_i8));
        };

        auto hsum128 = [](__m128 v) noexcept -> float {
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            return _mm_cvtss_f32(v);
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m128 bacc = _mm_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                if (b + 12 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 12), _MM_HINT_T0);
                }
                const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                  | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                  | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                  | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4)));
                bacc = _mm_fmadd_ps(dw4, _mm_loadu_ps(neg16_bias + b), bacc);
                const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_arr + b));
                const __m256 sc_b = _mm256_broadcast_ps(&sc4);

                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 0]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 0].qs))), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 1]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 1].qs))), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 2]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 2].qs))), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 3]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 3].qs))), ones16);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc1);
            }
            float sum = hsum256_ps(_mm256_add_ps(acc0, acc1)) + hsum128(bacc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b]), yx), ones16);
                const float dw = f16_to_f32_f16c(row[b].d_f16);
                sum += dw * (dx_arr[b] * hsum256_ps(_mm256_cvtepi32_ps(s32)) + neg16_bias[b]);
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

/* Strictly-linear 1-row, zero-hadd AVX2 integer maddubs_epi16 Q4_K x ActQ8_0 GEMV.
 * Uses 8 ActQ8_0Block entries per 256-weight superblock with hoisted sub-block dx & min-bias arrays. */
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

        const size_t n_sub = blocks_per_row * 8;
        constexpr size_t kStackSub = 1024;
        float dx_stack[kStackSub];
        float neg_sum_stack[kStackSub];
        std::vector<float> dx_heap;
        std::vector<float> neg_sum_heap;
        float* dx_arr = dx_stack;
        float* neg_dx_sumq = neg_sum_stack;
        if (n_sub > kStackSub) {
            dx_heap.resize(n_sub);
            neg_sum_heap.resize(n_sub);
            dx_arr = dx_heap.data();
            neg_dx_sumq = neg_sum_heap.data();
        }
        for (size_t j = 0; j < n_sub; ++j) {
            const float dx = qx[j].d;
            dx_arr[j] = dx;
            neg_dx_sumq[j] = -dx * static_cast<float>(
                static_cast<int32_t>(qx[j].sum_q_lo) + static_cast<int32_t>(qx[j].sum_q_hi));
        }

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                }
                const RawBlockQ4_K& blk = row[b];
                const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                const __m256 vdmin = _mm256_set1_ps(f16_to_f32_f16c(blk.dmin_f16));
                uint8_t sc[8], mn[8];
                for (size_t j = 0; j < 8; ++j) {
                    get_scale_min_k4_avx2(j, blk.scales, sc[j], mn[j]);
                }
                const __m256 vsc = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                    sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]));
                const __m256 vmn = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                    mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]));

                // Fold all 8 sub-block min-bias terms in ONE 256-bit FMA!
                acc0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(vmn, _mm256_loadu_ps(neg_dx_sumq + b * 8)), vdmin, acc0);

                // Pre-scale all 8 sub-block weights: sc[j] * dx[j] * d
                const __m256 sc_dx = _mm256_mul_ps(_mm256_mul_ps(vsc, _mm256_loadu_ps(dx_arr + b * 8)), vd);
                const __m128 sd_lo = _mm256_castps256_ps128(sc_dx);
                const __m128 sd_hi = _mm256_extractf128_ps(sc_dx, 1);
                const __m256 b_lo = _mm256_broadcast_ps(&sd_lo);
                const __m256 b_hi = _mm256_broadcast_ps(&sd_hi);

                const jxvgpu_act_q8_0_block_t* qb = qx + b * 8;

                // First 128 weights (sub-blocks 0..3)
                const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 0));
                const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 32));
                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p0, mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p1, mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(b_lo, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(b_lo, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(b_lo, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(b_lo, 0xFF), acc1);

                // Second 128 weights (sub-blocks 4..7)
                const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 64));
                const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 96));
                const __m256i s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p2, mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[4].qs))), ones16);
                const __m256i s5 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[5].qs))), ones16);
                const __m256i s6 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p3, mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[6].qs))), ones16);
                const __m256i s7 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[7].qs))), ones16);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s4), _mm256_permute_ps(b_hi, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s5), _mm256_permute_ps(b_hi, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s6), _mm256_permute_ps(b_hi, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s7), _mm256_permute_ps(b_hi, 0xFF), acc1);
            }
            out[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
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

/* Strictly-linear 1-row, zero-hadd AVX2 integer maddubs_epi16 Q6_K x ActQ8_0 GEMV.
 * Hoists all 16 sub-block -32*d_x*sum_q biases and d_x once per call, folding all 16 biases in
 * two 256-bit FMAs and streaming Q6_K weights contiguously (23+ GB/s on 4 cores). */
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

        const size_t n_dx = blocks_per_row * 8;
        const size_t n_bias = blocks_per_row * 16;
        constexpr size_t kStackSuper = 256;
        float dx_stack[kStackSuper * 8];
        float bias_stack[kStackSuper * 16];
        std::vector<float> dx_heap;
        std::vector<float> bias_heap;
        float* dx_arr = dx_stack;
        float* neg32_bias = bias_stack;
        if (blocks_per_row > kStackSuper) {
            dx_heap.resize(n_dx);
            bias_heap.resize(n_bias);
            dx_arr = dx_heap.data();
            neg32_bias = bias_heap.data();
        }
        for (size_t j = 0; j < n_dx; ++j) {
            const float dx = qx[j].d;
            dx_arr[j] = dx;
            neg32_bias[j * 2 + 0] = -32.0f * dx * static_cast<float>(qx[j].sum_q_lo);
            neg32_bias[j * 2 + 1] = -32.0f * dx * static_cast<float>(qx[j].sum_q_hi);
        }

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                }
                const RawBlockQ6_K& blk = row[b];
                const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                const __m128i sc_i8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.scales));
                const __m256 sc_f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc_i8));
                const __m256 sc_f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc_i8, 8)));

                // Fold all 16 sub-block -32 biases in two 256-bit FMAs
                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(sc_f_lo, _mm256_loadu_ps(neg32_bias + b * 16 + 0)), vd, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(sc_f_hi, _mm256_loadu_ps(neg32_bias + b * 16 + 8)), vd, acc1);

                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8_t* ql = blk.ql + nh * 64;
                    const uint8_t* qh = blk.qh + nh * 32;
                    const jxvgpu_act_q8_0_block_t* qb = qx + b * 8 + nh * 4;
                    const float* dxp = dx_arr + b * 8 + nh * 4;

                    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_03), 4));
                    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_0c), 2));
                    const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f), _mm256_and_si256(qhv, mask_30));
                    const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30));

                    const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16);
                    const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16);
                    const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16);
                    const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16);

                    const __m256 sc_v = (nh == 0) ? sc_f_lo : sc_f_hi;
                    const __m128 sc_lo128 = _mm256_castps256_ps128(sc_v);
                    const __m128 sc_hi128 = _mm256_extractf128_ps(sc_v, 1);
                    const __m128 dx_d = _mm_mul_ps(_mm_loadu_ps(dxp), _mm256_castps256_ps128(vd));
                    const __m128 m01 = _mm_mul_ps(sc_lo128, _mm_unpacklo_ps(dx_d, dx_d));
                    const __m128 m23 = _mm_mul_ps(sc_hi128, _mm_unpackhi_ps(dx_d, dx_d));

                    const __m256 w0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01, 0x00)), _mm_permute_ps(m01, 0x55), 1);
                    const __m256 w1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01, 0xAA)), _mm_permute_ps(m01, 0xFF), 1);
                    const __m256 w2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23, 0x00)), _mm_permute_ps(m23, 0x55), 1);
                    const __m256 w3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23, 0xAA)), _mm_permute_ps(m23, 0xFF), 1);

                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), w0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), w1, acc1);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), w2, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), w3, acc1);
                }
            }
            out[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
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

#if JXVGPU_HAS_X86_AVX2_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ5_K {
    uint16_t d_f16;
    uint16_t dmin_f16;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct RawBlockQ5_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qh[4];
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ5_K) == 176, "RawBlockQ5_K must be 176 bytes");
static_assert(sizeof(RawBlockQ5_1) == 24, "RawBlockQ5_1 must be 24 bytes");
} // namespace
#endif

/* AVX2+FMA+F16C Q5_K FP32 GEMV (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_avx2(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);

        auto unpack_q5k_pair = [&](const __m256i p, const __m256i qhv, size_t c,
                                   __m256i& q_lo, __m256i& q_hi) {
            const __m256i lo4 = _mm256_and_si256(p, mask_0f);
            const __m256i hi4 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_0f);
            __m256i h_lo, h_hi;
            switch (c) {
                case 0:
                    h_lo = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x01)), 4);
                    h_hi = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x02)), 3);
                    break;
                case 1:
                    h_lo = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x04)), 2);
                    h_hi = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x08)), 1);
                    break;
                case 2:
                    h_lo = _mm256_and_si256(qhv, _mm256_set1_epi8(0x10));
                    h_hi = _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x20)), 1);
                    break;
                default:
                    h_lo = _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x40)), 2);
                    h_hi = _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(static_cast<char>(0x80))), 3);
                    break;
            }
            q_lo = _mm256_or_si256(lo4, h_lo);
            q_hi = _mm256_or_si256(hi4, h_hi);
        };

        auto dot32_u8_f32 = [](const __m256i q32, const float* xp, __m256& xsum_out) -> __m256 {
            const __m128i lo16 = _mm256_castsi256_si128(q32);
            const __m128i hi16 = _mm256_extracti128_si256(q32, 1);
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            xsum_out = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            __m256 t = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16)), x0);
            t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8))), x1, t);
            t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16)), x2, t);
            return _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8))), x3, t);
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                }
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_to_f32_f16c(blk.d_f16);
                const float dmin = f16_to_f32_f16c(blk.dmin_f16);
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                const float* xb = x + b * 256;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_avx2(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_avx2(2 * c + 1, blk.scales, sc2, m2);
                    const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + c * 32));
                    __m256i q_lo, q_hi;
                    unpack_q5k_pair(p, qhv, c, q_lo, q_hi);
                    __m256 xs_lo, xs_hi;
                    const __m256 t_lo = dot32_u8_f32(q_lo, xb + c * 64, xs_lo);
                    const __m256 t_hi = dot32_u8_f32(q_hi, xb + c * 64 + 32, xs_hi);
                    acc = _mm256_fmadd_ps(t_lo, _mm256_set1_ps(d * static_cast<float>(sc1)),
                        _mm256_fnmadd_ps(xs_lo, _mm256_set1_ps(dmin * static_cast<float>(m1)), acc));
                    acc = _mm256_fmadd_ps(t_hi, _mm256_set1_ps(d * static_cast<float>(sc2)),
                        _mm256_fnmadd_ps(xs_hi, _mm256_set1_ps(dmin * static_cast<float>(m2)), acc));
                }
            }
            out[r] = hsum256_ps(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q5_K GEMM (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_avx2(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const size_t in_cols = blocks_per_row * 256;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* xs[4];
            for (size_t j = 0; j < 4; ++j) xs[j] = (j < bs) ? (x + (s + j) * in_cols) : (x + s * in_cols);

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_K* row = base + r * blocks_per_row;
                __m256 acc[4];
                for (size_t j = 0; j < bs; ++j) acc[j] = _mm256_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 1 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 1), _MM_HINT_T0);
                    }
                    const RawBlockQ5_K& blk = row[b];
                    const float d = f16_to_f32_f16c(blk.d_f16);
                    const float dmin = f16_to_f32_f16c(blk.dmin_f16);
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                    for (size_t c = 0; c < 4; ++c) {
                        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                        get_scale_min_k4_avx2(2 * c + 0, blk.scales, sc1, m1);
                        get_scale_min_k4_avx2(2 * c + 1, blk.scales, sc2, m2);
                        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
                        const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(m1));
                        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc2));
                        const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(m2));
                        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + c * 32));
                        __m256i h_lo, h_hi;
                        switch (c) {
                            case 0:
                                h_lo = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x01)), 4);
                                h_hi = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x02)), 3);
                                break;
                            case 1:
                                h_lo = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x04)), 2);
                                h_hi = _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x08)), 1);
                                break;
                            case 2:
                                h_lo = _mm256_and_si256(qhv, _mm256_set1_epi8(0x10));
                                h_hi = _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x20)), 1);
                                break;
                            default:
                                h_lo = _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x40)), 2);
                                h_hi = _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(static_cast<char>(0x80))), 3);
                                break;
                        }
                        const __m256i q_lo = _mm256_or_si256(_mm256_and_si256(p, mask_0f), h_lo);
                        const __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p, 4), mask_0f), h_hi);
                        const __m128i lo0 = _mm256_castsi256_si128(q_lo);
                        const __m128i lo1 = _mm256_extracti128_si256(q_lo, 1);
                        const __m128i hi0 = _mm256_castsi256_si128(q_hi);
                        const __m128i hi1 = _mm256_extracti128_si256(q_hi, 1);

                        const __m256 w0 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), vd1, vm1);
                        const __m256 w1 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), vd1, vm1);
                        const __m256 w2 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), vd1, vm1);
                        const __m256 w3 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), vd1, vm1);
                        const __m256 w4 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), vd2, vm2);
                        const __m256 w5 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), vd2, vm2);
                        const __m256 w6 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), vd2, vm2);
                        const __m256 w7 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), vd2, vm2);

                        const size_t off = b * 256 + c * 64;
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
    (void)w_q5k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Strictly-linear 1-row, zero-hadd AVX2 integer maddubs_epi16 Q5_K x ActQ8_0 GEMV (ABI 0.10.0).
 * Extracts all 8 high-bit planes from qh[32] with zero cross-byte shift bleed and folds all 8
 * sub-block min-bias terms in a single 256-bit FMA. */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_avx2(
    const void* w_q5k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i m01 = _mm256_set1_epi8(0x01);
        const __m256i m02 = _mm256_set1_epi8(0x02);
        const __m256i m04 = _mm256_set1_epi8(0x04);
        const __m256i m08 = _mm256_set1_epi8(0x08);
        const __m256i m10 = _mm256_set1_epi8(0x10);
        const __m256i m20 = _mm256_set1_epi8(0x20);
        const __m256i m40 = _mm256_set1_epi8(0x40);
        const __m256i m80 = _mm256_set1_epi8(static_cast<char>(0x80));

        const size_t n_sub = blocks_per_row * 8;
        constexpr size_t kStackSub = 1024;
        float dx_stack[kStackSub];
        float neg_sum_stack[kStackSub];
        std::vector<float> dx_heap;
        std::vector<float> neg_sum_heap;
        float* dx_arr = dx_stack;
        float* neg_dx_sumq = neg_sum_stack;
        if (n_sub > kStackSub) {
            dx_heap.resize(n_sub);
            neg_sum_heap.resize(n_sub);
            dx_arr = dx_heap.data();
            neg_dx_sumq = neg_sum_heap.data();
        }
        for (size_t j = 0; j < n_sub; ++j) {
            const float dx = qx[j].d;
            dx_arr[j] = dx;
            neg_dx_sumq[j] = -dx * static_cast<float>(
                static_cast<int32_t>(qx[j].sum_q_lo) + static_cast<int32_t>(qx[j].sum_q_hi));
        }

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                }
                const RawBlockQ5_K& blk = row[b];
                const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                const __m256 vdmin = _mm256_set1_ps(f16_to_f32_f16c(blk.dmin_f16));
                uint8_t sc[8], mn[8];
                for (size_t j = 0; j < 8; ++j) {
                    get_scale_min_k4_avx2(j, blk.scales, sc[j], mn[j]);
                }
                const __m256 vsc = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                    sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]));
                const __m256 vmn = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                    mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7]));

                acc0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(vmn, _mm256_loadu_ps(neg_dx_sumq + b * 8)), vdmin, acc0);

                const __m256 sc_dx = _mm256_mul_ps(_mm256_mul_ps(vsc, _mm256_loadu_ps(dx_arr + b * 8)), vd);
                const __m128 sd_lo = _mm256_castps256_ps128(sc_dx);
                const __m128 sd_hi = _mm256_extractf128_ps(sc_dx, 1);
                const __m256 b_lo = _mm256_broadcast_ps(&sd_lo);
                const __m256 b_hi = _mm256_broadcast_ps(&sd_hi);

                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                const jxvgpu_act_q8_0_block_t* qb = qx + b * 8;

                // Sub-blocks 0..3
                const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 0));
                const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 32));
                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(p0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m01), 4));
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m02), 3));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(p1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m04), 2));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m08), 1));

                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(b_lo, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(b_lo, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(b_lo, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(b_lo, 0xFF), acc1);

                // Sub-blocks 4..7
                const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 64));
                const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 96));
                const __m256i q4 = _mm256_or_si256(_mm256_and_si256(p2, mask_0f), _mm256_and_si256(qhv, m10));
                const __m256i q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_0f), _mm256_srli_epi16(_mm256_and_si256(qhv, m20), 1));
                const __m256i q6 = _mm256_or_si256(_mm256_and_si256(p3, mask_0f), _mm256_srli_epi16(_mm256_and_si256(qhv, m40), 2));
                const __m256i q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_0f), _mm256_srli_epi16(_mm256_and_si256(qhv, m80), 3));

                const __m256i s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[4].qs))), ones16);
                const __m256i s5 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[5].qs))), ones16);
                const __m256i s6 = _mm256_madd_epi16(_mm256_maddubs_epi16(q6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[6].qs))), ones16);
                const __m256i s7 = _mm256_madd_epi16(_mm256_maddubs_epi16(q7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[7].qs))), ones16);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s4), _mm256_permute_ps(b_hi, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s5), _mm256_permute_ps(b_hi, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s6), _mm256_permute_ps(b_hi, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s7), _mm256_permute_ps(b_hi, 0xFF), acc1);
            }
            out[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* AVX2+FMA+F16C Q5_1 FP32 GEMV (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_avx2(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i sixteen_i8 = _mm256_set1_epi8(16);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                }
                const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(row[b].d_f16));
                const __m256 vm = _mm256_set1_ps(f16_to_f32_f16c(row[b].m_f16));
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                const __m256i q4 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                const __m256i qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_mask);
                const __m256i hi_flag = _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask);
                const __m256i q5 = _mm256_or_si256(q4, _mm256_and_si256(hi_flag, sixteen_i8));
                const __m128i lo16 = _mm256_castsi256_si128(q5);
                const __m128i hi16 = _mm256_extracti128_si256(q5, 1);

                const float* xb = x + b * 32;
                const __m256 x0 = _mm256_loadu_ps(xb + 0);
                const __m256 x1 = _mm256_loadu_ps(xb + 8);
                const __m256 x2 = _mm256_loadu_ps(xb + 16);
                const __m256 x3 = _mm256_loadu_ps(xb + 24);
                const __m256 xs = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                __m256 t = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16)), x0);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8))), x1, t);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16)), x2, t);
                t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8))), x3, t);
                acc = _mm256_fmadd_ps(t, vd, _mm256_fmadd_ps(xs, vm, acc));
            }
            out[r] = hsum256_ps(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_1; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Genuine batched AVX2+FMA+F16C Q5_1 GEMM (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_avx2(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_1)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_1 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        const size_t in_cols = blocks_per_row * 32;
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i sixteen_i8 = _mm256_set1_epi8(16);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));

        for (size_t s = 0; s < seq_len; s += 4) {
            const size_t bs = std::min<size_t>(4, seq_len - s);
            const float* xs[4];
            for (size_t j = 0; j < 4; ++j) xs[j] = (j < bs) ? (x + (s + j) * in_cols) : (x + s * in_cols);
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_1* row = base + r * blocks_per_row;
                __m256 acc[4];
                for (size_t j = 0; j < bs; ++j) acc[j] = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(row[b].d_f16));
                    const __m256 vm = _mm256_set1_ps(f16_to_f32_f16c(row[b].m_f16));
                    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                    const __m256i q4 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
                    uint32_t qh = 0;
                    std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                    const __m256i qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_mask);
                    const __m256i hi_flag = _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask);
                    const __m256i q5 = _mm256_or_si256(q4, _mm256_and_si256(hi_flag, sixteen_i8));
                    const __m128i lo16 = _mm256_castsi256_si128(q5);
                    const __m128i hi16 = _mm256_extracti128_si256(q5, 1);

                    const __m256 w0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16)), vd, vm);
                    const __m256 w1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8))), vd, vm);
                    const __m256 w2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16)), vd, vm);
                    const __m256 w3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8))), vd, vm);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < bs; ++j) {
                        const float* xp = xs[j] + off;
                        acc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc[j]);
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
    (void)w_q5_1; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Strictly-linear 1-row, 4-block-unrolled, zero-hadd AVX2 integer maddubs_epi16 Q5_1 x ActQ8_0 GEMV (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_avx2(
    const void* w_q5_1,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_1))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_1 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i sixteen_i8 = _mm256_set1_epi8(16);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));

        constexpr size_t kStackBlocks = 1024;
        float dx_stack[kStackBlocks];
        float sum_stack[kStackBlocks];
        std::vector<float> dx_heap;
        std::vector<float> sum_heap;
        float* dx_arr = dx_stack;
        float* dx_sumq = sum_stack;
        if (blocks_per_row > kStackBlocks) {
            dx_heap.resize(blocks_per_row);
            sum_heap.resize(blocks_per_row);
            dx_arr = dx_heap.data();
            dx_sumq = sum_heap.data();
        }
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float dx = qx[b].d;
            dx_arr[b] = dx;
            dx_sumq[b] = dx * static_cast<float>(
                static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi));
        }

        auto unpack_q5 = [&](const RawBlockQ5_1& blk) -> __m256i {
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m256i q4 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __m256i qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_mask);
            const __m256i hi_flag = _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask);
            return _mm256_or_si256(q4, _mm256_and_si256(hi_flag, sixteen_i8));
        };

        auto hsum128 = [](__m128 v) noexcept -> float {
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            return _mm_cvtss_f32(v);
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m128 macc = _mm_setzero_ps();
            size_t b = 0;
            for (; b + 4 <= blocks_per_row; b += 4) {
                if (b + 12 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 12), _MM_HINT_T0);
                }
                const uint64_t hd4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                   | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                   | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                   | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                const uint64_t hm4 = static_cast<uint64_t>(row[b + 0].m_f16)
                                   | (static_cast<uint64_t>(row[b + 1].m_f16) << 16)
                                   | (static_cast<uint64_t>(row[b + 2].m_f16) << 32)
                                   | (static_cast<uint64_t>(row[b + 3].m_f16) << 48);
                const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(hd4)));
                const __m128 mw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(hm4)));
                macc = _mm_fmadd_ps(mw4, _mm_loadu_ps(dx_sumq + b), macc);
                const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_arr + b));
                const __m256 sc_b = _mm256_broadcast_ps(&sc4);

                const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 0]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 0].qs))), ones16);
                const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 1]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 1].qs))), ones16);
                const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 2]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 2].qs))), ones16);
                const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b + 3]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 3].qs))), ones16);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc1);
            }
            float sum = hsum256_ps(_mm256_add_ps(acc0, acc1)) + hsum128(macc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q5(row[b]), yx), ones16);
                const float dw = f16_to_f32_f16c(row[b].d_f16);
                const float mw = f16_to_f32_f16c(row[b].m_f16);
                sum += dw * dx_arr[b] * hsum256_ps(_mm256_cvtepi32_ps(s32)) + mw * dx_sumq[b];
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_1; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"

/* --- ABI 0.11.0 Zero-hadd, Zero-Spill Batched AVX2 ActQ8_0 GEMM (BS = 1..4) ---
 * Unpacks each quantized weight block ONCE while streaming 1 row contiguously from DRAM,
 * multiplying against BS=1..4 quantized activation vectors with zero vphaddd and zero
 * AVX-512 downclocking, guaranteeing exact parity with single-vector ActQ8_0 decode. */

#if JXVGPU_HAS_X86_AVX2_TU
namespace {
template <size_t StackCap>
struct SmallFloatBuf {
    alignas(32) float stack_mem[StackCap];
    std::vector<float> heap_mem;
    float* ptr = stack_mem;

    explicit SmallFloatBuf(size_t count) {
        if (count > StackCap) {
            heap_mem.resize(count);
            ptr = heap_mem.data();
        }
    }
    float* data() noexcept { return ptr; }
    const float* data() const noexcept { return ptr; }
};

inline float hsum128_ps_avx2(__m128 v) noexcept {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

template <typename Fn>
inline void dispatch_bs4(size_t seq_len, Fn&& fn) {
    for (size_t s = 0; s < seq_len; s += 4) {
        const size_t bs = std::min<size_t>(4, seq_len - s);
        switch (bs) {
            case 1: fn.template operator()<1>(s); break;
            case 2: fn.template operator()<2>(s); break;
            case 3: fn.template operator()<3>(s); break;
            default: fn.template operator()<4>(s); break;
        }
    }
}
} // namespace
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_avx2(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q4_0_q8_0_avx2(w_q4, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        SmallFloatBuf<2048> dx_buf(4 * blocks_per_row);
        SmallFloatBuf<2048> neg8_buf(4 * blocks_per_row);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * blocks_per_row;
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const float dx = qxs[j][b].d;
                    dx_buf.data()[j * blocks_per_row + b] = dx;
                    neg8_buf.data()[j * blocks_per_row + b] = -8.0f * dx * static_cast<float>(
                        static_cast<int32_t>(qxs[j][b].sum_q_lo) + static_cast<int32_t>(qxs[j][b].sum_q_hi));
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ4_0* row = base + r * blocks_per_row;
                __m256 acc[BS];
                __m128 bacc[BS];
                for (size_t j = 0; j < BS; ++j) { acc[j] = _mm256_setzero_ps(); bacc[j] = _mm_setzero_ps(); }
                size_t b = 0;
                for (; b + 4 <= blocks_per_row; b += 4) {
                    if (b + 12 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 12), _MM_HINT_T0);
                    const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                      | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                      | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                      | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                    const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4)));
                    const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 0].qs));
                    const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs));
                    const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 2].qs));
                    const __m128i p3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 3].qs));
                    const __m256i q0 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p0), _mm_srli_epi16(p0, 4), 1), mask_0f);
                    const __m256i q1 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p1), _mm_srli_epi16(p1, 4), 1), mask_0f);
                    const __m256i q2 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p2), _mm_srli_epi16(p2, 4), 1), mask_0f);
                    const __m256i q3 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p3), _mm_srli_epi16(p3, 4), 1), mask_0f);
                    for (size_t j = 0; j < BS; ++j) {
                        const size_t off = j * blocks_per_row + b;
                        bacc[j] = _mm_fmadd_ps(dw4, _mm_loadu_ps(neg8_buf.data() + off), bacc[j]);
                        const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_buf.data() + off));
                        const __m256 sc_b = _mm256_broadcast_ps(&sc4);
                        const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b;
                        const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc[j]);
                        const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc[j]);
                        const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc[j]);
                        const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc[j]);
                    }
                }
                float sums[BS];
                for (size_t j = 0; j < BS; ++j) sums[j] = hsum256_ps(acc[j]) + hsum128_ps_avx2(bacc[j]);
                for (; b < blocks_per_row; ++b) {
                    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                    const __m256i q = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
                    const float dw = f16_to_f32_f16c(row[b].d_f16);
                    for (size_t j = 0; j < BS; ++j) {
                        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qxs[j][b].qs))), ones16);
                        sums[j] += dw * (dx_buf.data()[j * blocks_per_row + b] * hsum256_ps(_mm256_cvtepi32_ps(s)) + neg8_buf.data()[j * blocks_per_row + b]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = sums[j];
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_avx2(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q8_0_q8_0_avx2(w_q8, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        const __m256i ones16 = _mm256_set1_epi16(1);
        SmallFloatBuf<2048> dx_buf(4 * blocks_per_row);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * blocks_per_row;
                for (size_t b = 0; b < blocks_per_row; ++b) dx_buf.data()[j * blocks_per_row + b] = qxs[j][b].d;
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ8_0* row = base + r * blocks_per_row;
                __m256 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm256_setzero_ps();
                size_t b = 0;
                for (; b + 4 <= blocks_per_row; b += 4) {
                    if (b + 8 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 8), _MM_HINT_T0);
                    const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                      | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                      | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                      | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                    const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4)));
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 0].qs));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 1].qs));
                    const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 2].qs));
                    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 3].qs));
                    const __m256i aw0 = _mm256_sign_epi8(w0, w0);
                    const __m256i aw1 = _mm256_sign_epi8(w1, w1);
                    const __m256i aw2 = _mm256_sign_epi8(w2, w2);
                    const __m256i aw3 = _mm256_sign_epi8(w3, w3);
                    for (size_t j = 0; j < BS; ++j) {
                        const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_buf.data() + j * blocks_per_row + b));
                        const __m256 sc_b = _mm256_broadcast_ps(&sc4);
                        const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b;
                        const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs)), w0)), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc[j]);
                        const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs)), w1)), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc[j]);
                        const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs)), w2)), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc[j]);
                        const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs)), w3)), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc[j]);
                    }
                }
                float sums[BS];
                for (size_t j = 0; j < BS; ++j) sums[j] = hsum256_ps(acc[j]);
                for (; b < blocks_per_row; ++b) {
                    const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qs));
                    const __m256i aw = _mm256_sign_epi8(qw, qw);
                    const float dw = f16_to_f32_f16c(row[b].d_f16);
                    for (size_t j = 0; j < BS; ++j) {
                        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qxs[j][b].qs)), qw)), ones16);
                        sums[j] += dw * dx_buf.data()[j * blocks_per_row + b] * hsum256_ps(_mm256_cvtepi32_ps(s));
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = sums[j];
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_avx2(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q5_0_q8_0_avx2(w_q5, qx, out, out_rows, blocks_per_row);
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
        SmallFloatBuf<2048> dx_buf(4 * blocks_per_row);
        SmallFloatBuf<2048> neg16_buf(4 * blocks_per_row);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * blocks_per_row;
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const float dx = qxs[j][b].d;
                    dx_buf.data()[j * blocks_per_row + b] = dx;
                    neg16_buf.data()[j * blocks_per_row + b] = -16.0f * dx * static_cast<float>(
                        static_cast<int32_t>(qxs[j][b].sum_q_lo) + static_cast<int32_t>(qxs[j][b].sum_q_hi));
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_0* row = base + r * blocks_per_row;
                __m256 acc[BS];
                __m128 bacc[BS];
                for (size_t j = 0; j < BS; ++j) { acc[j] = _mm256_setzero_ps(); bacc[j] = _mm_setzero_ps(); }
                size_t b = 0;
                for (; b + 4 <= blocks_per_row; b += 4) {
                    if (b + 12 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 12), _MM_HINT_T0);
                    const uint64_t h4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                      | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                      | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                      | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                    const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(h4)));
                    const __m256i q0 = unpack_q5(row[b + 0]);
                    const __m256i q1 = unpack_q5(row[b + 1]);
                    const __m256i q2 = unpack_q5(row[b + 2]);
                    const __m256i q3 = unpack_q5(row[b + 3]);
                    for (size_t j = 0; j < BS; ++j) {
                        const size_t off = j * blocks_per_row + b;
                        bacc[j] = _mm_fmadd_ps(dw4, _mm_loadu_ps(neg16_buf.data() + off), bacc[j]);
                        const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_buf.data() + off));
                        const __m256 sc_b = _mm256_broadcast_ps(&sc4);
                        const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b;
                        const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc[j]);
                        const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc[j]);
                        const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc[j]);
                        const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc[j]);
                    }
                }
                float sums[BS];
                for (size_t j = 0; j < BS; ++j) sums[j] = hsum256_ps(acc[j]) + hsum128_ps_avx2(bacc[j]);
                for (; b < blocks_per_row; ++b) {
                    const __m256i q = unpack_q5(row[b]);
                    const float dw = f16_to_f32_f16c(row[b].d_f16);
                    for (size_t j = 0; j < BS; ++j) {
                        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qxs[j][b].qs))), ones16);
                        sums[j] += dw * (dx_buf.data()[j * blocks_per_row + b] * hsum256_ps(_mm256_cvtepi32_ps(s)) + neg16_buf.data()[j * blocks_per_row + b]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = sums[j];
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_avx2(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_1)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_1 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q5_1_q8_0_avx2(w_q5_1, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i sixteen_i8 = _mm256_set1_epi8(16);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        auto unpack_q5 = [&](const RawBlockQ5_1& blk) -> __m256i {
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m256i q4 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __m256i qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_mask);
            const __m256i hi_flag = _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask);
            return _mm256_or_si256(q4, _mm256_and_si256(hi_flag, sixteen_i8));
        };
        SmallFloatBuf<2048> dx_buf(4 * blocks_per_row);
        SmallFloatBuf<2048> sum_buf(4 * blocks_per_row);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * blocks_per_row;
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const float dx = qxs[j][b].d;
                    dx_buf.data()[j * blocks_per_row + b] = dx;
                    sum_buf.data()[j * blocks_per_row + b] = dx * static_cast<float>(
                        static_cast<int32_t>(qxs[j][b].sum_q_lo) + static_cast<int32_t>(qxs[j][b].sum_q_hi));
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_1* row = base + r * blocks_per_row;
                __m256 acc[BS];
                __m128 macc[BS];
                for (size_t j = 0; j < BS; ++j) { acc[j] = _mm256_setzero_ps(); macc[j] = _mm_setzero_ps(); }
                size_t b = 0;
                for (; b + 4 <= blocks_per_row; b += 4) {
                    if (b + 12 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 12), _MM_HINT_T0);
                    const uint64_t hd4 = static_cast<uint64_t>(row[b + 0].d_f16)
                                       | (static_cast<uint64_t>(row[b + 1].d_f16) << 16)
                                       | (static_cast<uint64_t>(row[b + 2].d_f16) << 32)
                                       | (static_cast<uint64_t>(row[b + 3].d_f16) << 48);
                    const uint64_t hm4 = static_cast<uint64_t>(row[b + 0].m_f16)
                                       | (static_cast<uint64_t>(row[b + 1].m_f16) << 16)
                                       | (static_cast<uint64_t>(row[b + 2].m_f16) << 32)
                                       | (static_cast<uint64_t>(row[b + 3].m_f16) << 48);
                    const __m128 dw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(hd4)));
                    const __m128 mw4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(hm4)));
                    const __m256i q0 = unpack_q5(row[b + 0]);
                    const __m256i q1 = unpack_q5(row[b + 1]);
                    const __m256i q2 = unpack_q5(row[b + 2]);
                    const __m256i q3 = unpack_q5(row[b + 3]);
                    for (size_t j = 0; j < BS; ++j) {
                        const size_t off = j * blocks_per_row + b;
                        macc[j] = _mm_fmadd_ps(mw4, _mm_loadu_ps(sum_buf.data() + off), macc[j]);
                        const __m128 sc4 = _mm_mul_ps(dw4, _mm_loadu_ps(dx_buf.data() + off));
                        const __m256 sc_b = _mm256_broadcast_ps(&sc4);
                        const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b;
                        const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc[j]);
                        const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc[j]);
                        const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc[j]);
                        const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc[j]);
                    }
                }
                float sums[BS];
                for (size_t j = 0; j < BS; ++j) sums[j] = hsum256_ps(acc[j]) + hsum128_ps_avx2(macc[j]);
                for (; b < blocks_per_row; ++b) {
                    const __m256i q = unpack_q5(row[b]);
                    const float dw = f16_to_f32_f16c(row[b].d_f16);
                    const float mw = f16_to_f32_f16c(row[b].m_f16);
                    for (size_t j = 0; j < BS; ++j) {
                        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qxs[j][b].qs))), ones16);
                        sums[j] += dw * dx_buf.data()[j * blocks_per_row + b] * hsum256_ps(_mm256_cvtepi32_ps(s)) + mw * sum_buf.data()[j * blocks_per_row + b];
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = sums[j];
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_1; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_avx2(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    const size_t n_sub = blocks_per_row * 8;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, n_sub, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q4_k_q8_0_avx2(w_q4k, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        SmallFloatBuf<2048> dx_buf(4 * n_sub);
        SmallFloatBuf<2048> neg_buf(4 * n_sub);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * n_sub;
                for (size_t k = 0; k < n_sub; ++k) {
                    const float dx = qxs[j][k].d;
                    dx_buf.data()[j * n_sub + k] = dx;
                    neg_buf.data()[j * n_sub + k] = -dx * static_cast<float>(
                        static_cast<int32_t>(qxs[j][k].sum_q_lo) + static_cast<int32_t>(qxs[j][k].sum_q_hi));
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ4_K* row = base + r * blocks_per_row;
                __m256 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                    const RawBlockQ4_K& blk = row[b];
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                    const __m256 vdmin = _mm256_set1_ps(f16_to_f32_f16c(blk.dmin_f16));
                    uint8_t sc[8], mn[8];
                    for (size_t k = 0; k < 8; ++k) get_scale_min_k4_avx2(k, blk.scales, sc[k], mn[k]);
                    const __m256 vsc_d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_setr_epi32(
                        sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7])), vd);
                    const __m256 vmn_d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_setr_epi32(
                        mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7])), vdmin);

                    const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 0));
                    const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 32));
                    const __m256i q0 = _mm256_and_si256(p0, mask_0f);
                    const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_0f);
                    const __m256i q2 = _mm256_and_si256(p1, mask_0f);
                    const __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_0f);

                    const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 64));
                    const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 96));
                    const __m256i q4 = _mm256_and_si256(p2, mask_0f);
                    const __m256i q5 = _mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_0f);
                    const __m256i q6 = _mm256_and_si256(p3, mask_0f);
                    const __m256i q7 = _mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_0f);

                    for (size_t j = 0; j < BS; ++j) {
                        const size_t off = j * n_sub + b * 8;
                        acc[j] = _mm256_fmadd_ps(vmn_d, _mm256_loadu_ps(neg_buf.data() + off), acc[j]);
                        const __m256 sc_dx = _mm256_mul_ps(vsc_d, _mm256_loadu_ps(dx_buf.data() + off));
                        const __m128 sd_lo = _mm256_castps256_ps128(sc_dx);
                        const __m128 sd_hi = _mm256_extractf128_ps(sc_dx, 1);
                        const __m256 b_lo = _mm256_broadcast_ps(&sd_lo);
                        const __m256 b_hi = _mm256_broadcast_ps(&sd_hi);
                        const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b * 8;
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16)), _mm256_permute_ps(b_lo, 0x00), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16)), _mm256_permute_ps(b_lo, 0x55), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16)), _mm256_permute_ps(b_lo, 0xAA), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16)), _mm256_permute_ps(b_lo, 0xFF), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[4].qs))), ones16)), _mm256_permute_ps(b_hi, 0x00), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[5].qs))), ones16)), _mm256_permute_ps(b_hi, 0x55), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[6].qs))), ones16)), _mm256_permute_ps(b_hi, 0xAA), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[7].qs))), ones16)), _mm256_permute_ps(b_hi, 0xFF), acc[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = hsum256_ps(acc[j]);
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_avx2(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    const size_t n_sub = blocks_per_row * 8;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, n_sub, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q5_k_q8_0_avx2(w_q5k, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i m01 = _mm256_set1_epi8(0x01), m02 = _mm256_set1_epi8(0x02);
        const __m256i m04 = _mm256_set1_epi8(0x04), m08 = _mm256_set1_epi8(0x08);
        const __m256i m10 = _mm256_set1_epi8(0x10), m20 = _mm256_set1_epi8(0x20);
        const __m256i m40 = _mm256_set1_epi8(0x40), m80 = _mm256_set1_epi8(static_cast<char>(0x80));
        SmallFloatBuf<2048> dx_buf(4 * n_sub);
        SmallFloatBuf<2048> neg_buf(4 * n_sub);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * n_sub;
                for (size_t k = 0; k < n_sub; ++k) {
                    const float dx = qxs[j][k].d;
                    dx_buf.data()[j * n_sub + k] = dx;
                    neg_buf.data()[j * n_sub + k] = -dx * static_cast<float>(
                        static_cast<int32_t>(qxs[j][k].sum_q_lo) + static_cast<int32_t>(qxs[j][k].sum_q_hi));
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_K* row = base + r * blocks_per_row;
                __m256 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                    const RawBlockQ5_K& blk = row[b];
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                    const __m256 vdmin = _mm256_set1_ps(f16_to_f32_f16c(blk.dmin_f16));
                    uint8_t sc[8], mn[8];
                    for (size_t k = 0; k < 8; ++k) get_scale_min_k4_avx2(k, blk.scales, sc[k], mn[k]);
                    const __m256 vsc_d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_setr_epi32(
                        sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7])), vd);
                    const __m256 vmn_d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_setr_epi32(
                        mn[0], mn[1], mn[2], mn[3], mn[4], mn[5], mn[6], mn[7])), vdmin);

                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                    const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 0));
                    const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 32));
                    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(p0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m01), 4));
                    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m02), 3));
                    const __m256i q2 = _mm256_or_si256(_mm256_and_si256(p1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m04), 2));
                    const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m08), 1));

                    const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 64));
                    const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 96));
                    const __m256i q4 = _mm256_or_si256(_mm256_and_si256(p2, mask_0f), _mm256_and_si256(qhv, m10));
                    const __m256i q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_0f), _mm256_srli_epi16(_mm256_and_si256(qhv, m20), 1));
                    const __m256i q6 = _mm256_or_si256(_mm256_and_si256(p3, mask_0f), _mm256_srli_epi16(_mm256_and_si256(qhv, m40), 2));
                    const __m256i q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_0f), _mm256_srli_epi16(_mm256_and_si256(qhv, m80), 3));

                    for (size_t j = 0; j < BS; ++j) {
                        const size_t off = j * n_sub + b * 8;
                        acc[j] = _mm256_fmadd_ps(vmn_d, _mm256_loadu_ps(neg_buf.data() + off), acc[j]);
                        const __m256 sc_dx = _mm256_mul_ps(vsc_d, _mm256_loadu_ps(dx_buf.data() + off));
                        const __m128 sd_lo = _mm256_castps256_ps128(sc_dx);
                        const __m128 sd_hi = _mm256_extractf128_ps(sc_dx, 1);
                        const __m256 b_lo = _mm256_broadcast_ps(&sd_lo);
                        const __m256 b_hi = _mm256_broadcast_ps(&sd_hi);
                        const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b * 8;
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16)), _mm256_permute_ps(b_lo, 0x00), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16)), _mm256_permute_ps(b_lo, 0x55), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16)), _mm256_permute_ps(b_lo, 0xAA), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16)), _mm256_permute_ps(b_lo, 0xFF), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[4].qs))), ones16)), _mm256_permute_ps(b_hi, 0x00), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[5].qs))), ones16)), _mm256_permute_ps(b_hi, 0x55), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[6].qs))), ones16)), _mm256_permute_ps(b_hi, 0xAA), acc[j]);
                        acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[7].qs))), ones16)), _mm256_permute_ps(b_hi, 0xFF), acc[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = hsum256_ps(acc[j]);
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_avx2(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    const size_t n_dx = blocks_per_row * 8;
    const size_t n_bias = blocks_per_row * 16;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, n_dx, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q6_k_q8_0_avx2(w_q6k, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i mask_0c = _mm256_set1_epi8(0x0C);
        const __m256i mask_30 = _mm256_set1_epi8(0x30);
        const __m256i ones16 = _mm256_set1_epi16(1);
        SmallFloatBuf<2048> dx_buf(4 * n_dx);
        SmallFloatBuf<4096> bias_buf(4 * n_bias);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * n_dx;
                for (size_t k = 0; k < n_dx; ++k) {
                    const float dx = qxs[j][k].d;
                    dx_buf.data()[j * n_dx + k] = dx;
                    bias_buf.data()[j * n_bias + k * 2 + 0] = -32.0f * dx * static_cast<float>(qxs[j][k].sum_q_lo);
                    bias_buf.data()[j * n_bias + k * 2 + 1] = -32.0f * dx * static_cast<float>(qxs[j][k].sum_q_hi);
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ6_K* row = base + r * blocks_per_row;
                __m256 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                    const RawBlockQ6_K& blk = row[b];
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                    const __m128i sc_i8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.scales));
                    const __m256 sc_f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc_i8));
                    const __m256 sc_f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc_i8, 8)));
                    const __m256 sc_d_lo = _mm256_mul_ps(sc_f_lo, vd);
                    const __m256 sc_d_hi = _mm256_mul_ps(sc_f_hi, vd);

                    for (size_t j = 0; j < BS; ++j) {
                        const float* bp = bias_buf.data() + j * n_bias + b * 16;
                        acc[j] = _mm256_fmadd_ps(sc_d_lo, _mm256_loadu_ps(bp + 0), acc[j]);
                        acc[j] = _mm256_fmadd_ps(sc_d_hi, _mm256_loadu_ps(bp + 8), acc[j]);
                    }
                    for (size_t nh = 0; nh < 2; ++nh) {
                        const uint8_t* ql = blk.ql + nh * 64;
                        const uint8_t* qh = blk.qh + nh * 32;
                        const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
                        const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                        const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_03), 4));
                        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_0c), 2));
                        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f), _mm256_and_si256(qhv, mask_30));
                        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30));
                        const __m256 sc_v = (nh == 0) ? sc_d_lo : sc_d_hi;
                        const __m128 sc_lo128 = _mm256_castps256_ps128(sc_v);
                        const __m128 sc_hi128 = _mm256_extractf128_ps(sc_v, 1);

                        for (size_t j = 0; j < BS; ++j) {
                            const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b * 8 + nh * 4;
                            const __m128 dx4 = _mm_loadu_ps(dx_buf.data() + j * n_dx + b * 8 + nh * 4);
                            const __m128 m01 = _mm_mul_ps(sc_lo128, _mm_unpacklo_ps(dx4, dx4));
                            const __m128 m23 = _mm_mul_ps(sc_hi128, _mm_unpackhi_ps(dx4, dx4));
                            const __m256 w0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01, 0x00)), _mm_permute_ps(m01, 0x55), 1);
                            const __m256 w1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01, 0xAA)), _mm_permute_ps(m01, 0xFF), 1);
                            const __m256 w2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23, 0x00)), _mm_permute_ps(m23, 0x55), 1);
                            const __m256 w3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23, 0xAA)), _mm_permute_ps(m23, 0xFF), 1);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16)), w0, acc[j]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16)), w1, acc[j]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16)), w2, acc[j]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16)), w3, acc[j]);
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = hsum256_ps(acc[j]);
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"

#if JXVGPU_HAS_X86_AVX2_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d_f16;
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ3_K) == 110, "RawBlockQ3_K must be 110 bytes");

inline __m128i unpack_q3_k_scales_i8_avx2(const uint8_t scales[12]) noexcept {
    uint32_t aux[4];
    std::memcpy(aux, scales, 12);
    const uint32_t tmp = aux[2];
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    return _mm_sub_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(aux)), _mm_set1_epi8(32));
}

inline void unpack_q3_k_scales_avx2(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sc), unpack_q3_k_scales_i8_avx2(scales));
}
} // namespace
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_avx2(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i four_i8 = _mm256_set1_epi8(4);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_to_f32_f16c(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_avx2(blk.scales, sc);
                const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
                const float* xb = x + b * 256;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + nh * 32));
                    for (size_t j = 0; j < 4; ++j) {
                        const size_t k = nh * 4 + j;
                        const __m256i lo2 = (j == 0) ? _mm256_and_si256(qv, mask_03)
                                          : (j == 1) ? _mm256_and_si256(_mm256_srli_epi16(qv, 2), mask_03)
                                          : (j == 2) ? _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_03)
                                                     : _mm256_and_si256(_mm256_srli_epi16(qv, 6), mask_03);
                        const __m256i mv = _mm256_set1_epi8(static_cast<char>(1u << k));
                        const __m256i hi4 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mv), mv), four_i8);
                        const __m256i qs8 = _mm256_sub_epi8(_mm256_or_si256(lo2, hi4), four_i8);
                        const __m128i qs_lo = _mm256_castsi256_si128(qs8);
                        const __m128i qs_hi = _mm256_extracti128_si256(qs8, 1);
                        const __m256 dl0 = _mm256_set1_ps(d * static_cast<float>(sc[2 * k + 0]));
                        const __m256 dl1 = _mm256_set1_ps(d * static_cast<float>(sc[2 * k + 1]));
                        const float* xk = xb + k * 32;
                        __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qs_lo)), _mm256_loadu_ps(xk + 0));
                        t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qs_lo, 8))), _mm256_loadu_ps(xk + 8), t0);
                        acc = _mm256_fmadd_ps(t0, dl0, acc);
                        __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qs_hi)), _mm256_loadu_ps(xk + 16));
                        t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qs_hi, 8))), _mm256_loadu_ps(xk + 24), t1);
                        acc = _mm256_fmadd_ps(t1, dl1, acc);
                    }
                }
            }
            out[r] = hsum256_ps(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_avx2(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q3_k_f32_avx2(w_q3k, x, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const size_t in_cols = blocks_per_row * 256;
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i four_i8 = _mm256_set1_epi8(4);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) xs[j] = x + (s_base + j) * in_cols;
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ3_K* row = base + r * blocks_per_row;
                __m256 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                    const RawBlockQ3_K& blk = row[b];
                    const float d = f16_to_f32_f16c(blk.d_f16);
                    int8_t sc[16];
                    unpack_q3_k_scales_avx2(blk.scales, sc);
                    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
                    for (size_t nh = 0; nh < 2; ++nh) {
                        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + nh * 32));
                        for (size_t grp = 0; grp < 4; ++grp) {
                            const size_t k = nh * 4 + grp;
                            const __m256i lo2 = (grp == 0) ? _mm256_and_si256(qv, mask_03)
                                              : (grp == 1) ? _mm256_and_si256(_mm256_srli_epi16(qv, 2), mask_03)
                                              : (grp == 2) ? _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_03)
                                                           : _mm256_and_si256(_mm256_srli_epi16(qv, 6), mask_03);
                            const __m256i mv = _mm256_set1_epi8(static_cast<char>(1u << k));
                            const __m256i hi4 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mv), mv), four_i8);
                            const __m256i qs8 = _mm256_sub_epi8(_mm256_or_si256(lo2, hi4), four_i8);
                            const __m128i qs_lo = _mm256_castsi256_si128(qs8);
                            const __m128i qs_hi = _mm256_extracti128_si256(qs8, 1);
                            const __m256 dl0 = _mm256_set1_ps(d * static_cast<float>(sc[2 * k + 0]));
                            const __m256 dl1 = _mm256_set1_ps(d * static_cast<float>(sc[2 * k + 1]));
                            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qs_lo)), dl0);
                            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qs_lo, 8))), dl0);
                            const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qs_hi)), dl1);
                            const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qs_hi, 8))), dl1);
                            const size_t off = b * 256 + k * 32;
                            for (size_t j = 0; j < BS; ++j) {
                                const float* xp = xs[j] + off;
                                acc[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc[j]);
                                acc[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc[j]);
                                acc[j] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc[j]);
                                acc[j] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc[j]);
                            }
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = hsum256_ps(acc[j]);
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_avx2(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i four_i8 = _mm256_set1_epi8(4);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i m01 = _mm256_set1_epi8(0x01), m02 = _mm256_set1_epi8(0x02);
        const __m256i m04 = _mm256_set1_epi8(0x04), m08 = _mm256_set1_epi8(0x08);
        const __m256i m10 = _mm256_set1_epi8(0x10), m20 = _mm256_set1_epi8(0x20);
        const __m256i m40 = _mm256_set1_epi8(0x40), m80 = _mm256_set1_epi8(static_cast<char>(0x80));
        const size_t n_dx = blocks_per_row * 8;
        const size_t n_bias = blocks_per_row * 16;
        SmallFloatBuf<512> dx_buf(n_dx);
        SmallFloatBuf<1024> bias_buf(n_bias);
        for (size_t k = 0; k < n_dx; ++k) {
            const float dx = qx[k].d;
            dx_buf.data()[k] = dx;
            bias_buf.data()[k * 2 + 0] = -4.0f * dx * static_cast<float>(qx[k].sum_q_lo);
            bias_buf.data()[k * 2 + 1] = -4.0f * dx * static_cast<float>(qx[k].sum_q_hi);
        }
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                const RawBlockQ3_K& blk = row[b];
                const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                const __m128i sc_i8 = unpack_q3_k_scales_i8_avx2(blk.scales);
                const __m256 sc_d_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc_i8)), vd);
                const __m256 sc_d_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc_i8, 8))), vd);
                acc = _mm256_fmadd_ps(sc_d_lo, _mm256_loadu_ps(bias_buf.data() + b * 16 + 0), acc);
                acc = _mm256_fmadd_ps(sc_d_hi, _mm256_loadu_ps(bias_buf.data() + b * 16 + 8), acc);

                const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
                const jxvgpu_act_q8_0_block_t* qb = qx + b * 8;
                // Half 0 (k = 0..3)
                {
                    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 0));
                    const __m128 dx4 = _mm_loadu_ps(dx_buf.data() + b * 8 + 0);
                    const __m128 m01p = _mm_mul_ps(_mm256_castps256_ps128(sc_d_lo), _mm_unpacklo_ps(dx4, dx4));
                    const __m128 m23p = _mm_mul_ps(_mm256_extractf128_ps(sc_d_lo, 1), _mm_unpackhi_ps(dx4, dx4));
                    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(qv, mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m01), m01), four_i8));
                    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 2), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m02), m02), four_i8));
                    const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m04), m04), four_i8));
                    const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 6), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m08), m08), four_i8));
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01p, 0x00)), _mm_permute_ps(m01p, 0x55), 1), acc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01p, 0xAA)), _mm_permute_ps(m01p, 0xFF), 1), acc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23p, 0x00)), _mm_permute_ps(m23p, 0x55), 1), acc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23p, 0xAA)), _mm_permute_ps(m23p, 0xFF), 1), acc);
                }
                // Half 1 (k = 4..7)
                {
                    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + 32));
                    const __m128 dx4 = _mm_loadu_ps(dx_buf.data() + b * 8 + 4);
                    const __m128 m01p = _mm_mul_ps(_mm256_castps256_ps128(sc_d_hi), _mm_unpacklo_ps(dx4, dx4));
                    const __m128 m23p = _mm_mul_ps(_mm256_extractf128_ps(sc_d_hi, 1), _mm_unpackhi_ps(dx4, dx4));
                    const __m256i q4 = _mm256_or_si256(_mm256_and_si256(qv, mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m10), m10), four_i8));
                    const __m256i q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 2), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m20), m20), four_i8));
                    const __m256i q6 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m40), m40), four_i8));
                    const __m256i q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 6), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m80), m80), four_i8));
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[4].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01p, 0x00)), _mm_permute_ps(m01p, 0x55), 1), acc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[5].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m01p, 0xAA)), _mm_permute_ps(m01p, 0xFF), 1), acc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[6].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23p, 0x00)), _mm_permute_ps(m23p, 0x55), 1), acc);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[7].qs))), ones16)), _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(m23p, 0xAA)), _mm_permute_ps(m23p, 0xFF), 1), acc);
                }
            }
            out[r] = hsum256_ps(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_avx2(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    const size_t n_dx = blocks_per_row * 8;
    const size_t n_bias = blocks_per_row * 16;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, n_dx, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (seq_len == 1) {
        return jxvgpu_kernel_matvec_q3_k_q8_0_avx2(w_q3k, qx, out, out_rows, blocks_per_row);
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i four_i8 = _mm256_set1_epi8(4);
        const __m256i ones16 = _mm256_set1_epi16(1);
        SmallFloatBuf<2048> dx_buf(4 * n_dx);
        SmallFloatBuf<4096> bias_buf(4 * n_bias);

        dispatch_bs4(seq_len, [&]<size_t BS>(size_t s_base) {
            const jxvgpu_act_q8_0_block_t* qxs[BS];
            for (size_t j = 0; j < BS; ++j) {
                qxs[j] = qx + (s_base + j) * n_dx;
                for (size_t k = 0; k < n_dx; ++k) {
                    const float dx = qxs[j][k].d;
                    dx_buf.data()[j * n_dx + k] = dx;
                    bias_buf.data()[j * n_bias + k * 2 + 0] = -4.0f * dx * static_cast<float>(qxs[j][k].sum_q_lo);
                    bias_buf.data()[j * n_bias + k * 2 + 1] = -4.0f * dx * static_cast<float>(qxs[j][k].sum_q_hi);
                }
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ3_K* row = base + r * blocks_per_row;
                __m256 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm256_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                    const RawBlockQ3_K& blk = row[b];
                    const __m256 vd = _mm256_set1_ps(f16_to_f32_f16c(blk.d_f16));
                    const __m128i sc_i8 = unpack_q3_k_scales_i8_avx2(blk.scales);
                    const __m256 sc_d_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc_i8)), vd);
                    const __m256 sc_d_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc_i8, 8))), vd);
                    for (size_t j = 0; j < BS; ++j) {
                        const float* bp = bias_buf.data() + j * n_bias + b * 16;
                        acc[j] = _mm256_fmadd_ps(sc_d_lo, _mm256_loadu_ps(bp + 0), acc[j]);
                        acc[j] = _mm256_fmadd_ps(sc_d_hi, _mm256_loadu_ps(bp + 8), acc[j]);
                    }
                    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
                    for (size_t nh = 0; nh < 2; ++nh) {
                        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + nh * 32));
                        const __m256i m0 = _mm256_set1_epi8(static_cast<char>(1u << (nh * 4 + 0)));
                        const __m256i m1 = _mm256_set1_epi8(static_cast<char>(1u << (nh * 4 + 1)));
                        const __m256i m2 = _mm256_set1_epi8(static_cast<char>(1u << (nh * 4 + 2)));
                        const __m256i m3 = _mm256_set1_epi8(static_cast<char>(1u << (nh * 4 + 3)));
                        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(qv, mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m0), m0), four_i8));
                        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 2), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m1), m1), four_i8));
                        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m2), m2), four_i8));
                        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 6), mask_03), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, m3), m3), four_i8));
                        const __m256 sc_v = (nh == 0) ? sc_d_lo : sc_d_hi;
                        const __m128 sc_lo128 = _mm256_castps256_ps128(sc_v);
                        const __m128 sc_hi128 = _mm256_extractf128_ps(sc_v, 1);
                        for (size_t j = 0; j < BS; ++j) {
                            const jxvgpu_act_q8_0_block_t* qb = qxs[j] + b * 8 + nh * 4;
                            const __m128 dx4 = _mm_loadu_ps(dx_buf.data() + j * n_dx + b * 8 + nh * 4);
                            const __m128 mp01 = _mm_mul_ps(sc_lo128, _mm_unpacklo_ps(dx4, dx4));
                            const __m128 mp23 = _mm_mul_ps(sc_hi128, _mm_unpackhi_ps(dx4, dx4));
                            const __m256 w0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(mp01, 0x00)), _mm_permute_ps(mp01, 0x55), 1);
                            const __m256 w1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(mp01, 0xAA)), _mm_permute_ps(mp01, 0xFF), 1);
                            const __m256 w2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(mp23, 0x00)), _mm_permute_ps(mp23, 0x55), 1);
                            const __m256 w3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_permute_ps(mp23, 0xAA)), _mm_permute_ps(mp23, 0xFF), 1);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16)), w0, acc[j]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16)), w1, acc[j]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16)), w2, acc[j]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16)), w3, acc[j]);
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = hsum256_ps(acc[j]);
            }
        });
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Dequantises `num_blocks` consecutive Q8_0 blocks (34 B each: f16 scale + 32 int8) into
 * `num_blocks * 32` consecutive f32 values, and optionally writes the result TRANSPOSED into a
 * `dst_cols`-strided destination.
 *
 * The transposed form exists so the prefill path can dequantise a weight matrix directly into the
 * `[in_features x out_features]` layout that `jxvgpu_kernel_matmul_f32_avx512_rows` expects as its
 * `B` operand, without a separate pass over the dequantised buffer. Callers dequantise in
 * `rows_per_tile`-high tiles so the strided stores stay within a cache-friendly window. */
jxvgpu_status_t jxvgpu_kernel_dequantize_q8_0_f32_avx2(
    const void* w_q8,
    float* out,
    size_t num_blocks
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (num_blocks == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t b = 0; b < num_blocks; ++b) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base[b].qs));
            const __m256 scale = _mm256_set1_ps(f16_to_f32_f16c(base[b].d_f16));
            const __m128i lo = _mm256_castsi256_si128(q);
            const __m128i hi = _mm256_extracti128_si256(q, 1);
            float* dst = out + b * 32;
            _mm256_storeu_ps(dst + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale));
            _mm256_storeu_ps(dst + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), scale));
            _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale));
            _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), scale));
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)out; (void)num_blocks;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Transposes an `rows x cols` f32 matrix into `cols x rows` using 8x8 register-blocked tiles, so
 * both the loads and the stores are contiguous 32-byte accesses. Edge tiles fall back to a scalar
 * path. Used to place the small operands (activations, output) into the layout the f32 row GEMM
 * expects without touching the large weight matrix. */
jxvgpu_status_t jxvgpu_kernel_transpose_f32_avx2(
    const float* src,
    float* dst,
    size_t rows,
    size_t cols
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (rows == 0 || cols == 0) return JXVGPU_STATUS_OK;
    if (src == nullptr || dst == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(rows, cols, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    try {
        size_t r0 = 0;
        for (; r0 + 8 <= rows; r0 += 8) {
            size_t c0 = 0;
            for (; c0 + 8 <= cols; c0 += 8) {
                const float* s = src + r0 * cols + c0;
                __m256 a0 = _mm256_loadu_ps(s + 0 * cols);
                __m256 a1 = _mm256_loadu_ps(s + 1 * cols);
                __m256 a2 = _mm256_loadu_ps(s + 2 * cols);
                __m256 a3 = _mm256_loadu_ps(s + 3 * cols);
                __m256 a4 = _mm256_loadu_ps(s + 4 * cols);
                __m256 a5 = _mm256_loadu_ps(s + 5 * cols);
                __m256 a6 = _mm256_loadu_ps(s + 6 * cols);
                __m256 a7 = _mm256_loadu_ps(s + 7 * cols);

                const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
                const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
                const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
                const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
                const __m256 t4 = _mm256_unpacklo_ps(a4, a5);
                const __m256 t5 = _mm256_unpackhi_ps(a4, a5);
                const __m256 t6 = _mm256_unpacklo_ps(a6, a7);
                const __m256 t7 = _mm256_unpackhi_ps(a6, a7);

                const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
                const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
                const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
                const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
                const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

                float* d = dst + c0 * rows + r0;
                _mm256_storeu_ps(d + 0 * rows, _mm256_permute2f128_ps(s0, s4, 0x20));
                _mm256_storeu_ps(d + 1 * rows, _mm256_permute2f128_ps(s1, s5, 0x20));
                _mm256_storeu_ps(d + 2 * rows, _mm256_permute2f128_ps(s2, s6, 0x20));
                _mm256_storeu_ps(d + 3 * rows, _mm256_permute2f128_ps(s3, s7, 0x20));
                _mm256_storeu_ps(d + 4 * rows, _mm256_permute2f128_ps(s0, s4, 0x31));
                _mm256_storeu_ps(d + 5 * rows, _mm256_permute2f128_ps(s1, s5, 0x31));
                _mm256_storeu_ps(d + 6 * rows, _mm256_permute2f128_ps(s2, s6, 0x31));
                _mm256_storeu_ps(d + 7 * rows, _mm256_permute2f128_ps(s3, s7, 0x31));
            }
            for (; c0 < cols; ++c0) {
                for (size_t rr = 0; rr < 8; ++rr) {
                    dst[c0 * rows + r0 + rr] = src[(r0 + rr) * cols + c0];
                }
            }
        }
        for (; r0 < rows; ++r0) {
            for (size_t c = 0; c < cols; ++c) {
                dst[c * rows + r0] = src[r0 * cols + c];
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)src; (void)dst; (void)rows; (void)cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Dequantises a `rows x blocks_per_row` Q8_0 weight matrix into TRANSPOSED f32 layout
 * `[blocks_per_row * 32 x rows]`, i.e. `dst[col * rows + row] == scale(row, col) * q(row, col)`.
 * This is the `B` operand layout (`B[k][n]`, contraction dim first) required by
 * `jxvgpu_kernel_matmul_f32_avx512_rows`.
 *
 * Writes are grouped 32 columns at a time so each store burst covers consecutive `row` values. */
jxvgpu_status_t jxvgpu_kernel_dequantize_q8_0_f32_transposed_avx2(
    const void* w_q8,
    float* dst,
    size_t rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX2_TU
    if (rows == 0 || blocks_per_row == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || dst == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        const size_t in_cols = blocks_per_row * 32;
        if (jxvgpu_abi::mul3_overflows(rows, in_cols, sizeof(float))) {
            return JXVGPU_STATUS_OVERFLOW;
        }
        // Process rows in 32-high tiles so every output column gets a contiguous 32-float write
        // instead of a per-row 4-byte scatter (which measured 3.6 GB/s unscattered).
        constexpr size_t RT = 32;
        alignas(32) float tile[RT][32];
        for (size_t b = 0; b < blocks_per_row; ++b) {
            for (size_t r0 = 0; r0 < rows; r0 += RT) {
                const size_t rn = std::min(RT, rows - r0);
                for (size_t rr = 0; rr < rn; ++rr) {
                    const RawBlockQ8_0* blk = base + (r0 + rr) * blocks_per_row + b;
                    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk->qs));
                    const __m256 scale = _mm256_set1_ps(f16_to_f32_f16c(blk->d_f16));
                    const __m128i lo = _mm256_castsi256_si128(q);
                    const __m128i hi = _mm256_extracti128_si256(q, 1);
                    _mm256_store_ps(tile[rr] + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale));
                    _mm256_store_ps(tile[rr] + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), scale));
                    _mm256_store_ps(tile[rr] + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale));
                    _mm256_store_ps(tile[rr] + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), scale));
                }
                for (size_t i = 0; i < 32; ++i) {
                    float* d = dst + (b * 32 + i) * rows + r0;
                    for (size_t rr = 0; rr < rn; ++rr) {
                        d[rr] = tile[rr][i];
                    }
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)dst; (void)rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
