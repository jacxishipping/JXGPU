#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JXVGPU_HAS_X86_AVX512_TU 1
#else
#define JXVGPU_HAS_X86_AVX512_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_AVX512_TU

inline float f16_to_f32_f16c_512(uint16_t half) noexcept {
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

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx512(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(15);
        for (; i < vec_end; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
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

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx512(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(15);
        for (; i < vec_end; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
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

jxvgpu_status_t jxvgpu_kernel_dot_f32_avx512(
    const float* a,
    const float* b,
    size_t len,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t unroll_end = len & ~static_cast<size_t>(31);
        for (; i < unroll_end; i += 32) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        double total = static_cast<double>(_mm512_reduce_add_ps(acc0));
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

jxvgpu_status_t jxvgpu_kernel_relu_f32_avx512(
    const float* input,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const __m512 zero = _mm512_setzero_ps();
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(15);
        for (; i < vec_end; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_max_ps(_mm512_loadu_ps(input + i), zero));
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

/* Register-blocked 8x32 AVX-512F GEMM with L1-resident B-panel packing (JXV-H04). */
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx512_rows(
    const float* a,
    const float* b,
    float* c_rows,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end);
    if (chk != JXVGPU_STATUS_OK || m == 0 || k == 0 || n == 0 || row_start == row_end) {
        return chk;
    }

    try {
        constexpr size_t KC = 64;
        constexpr size_t NR = 32;
        constexpr size_t MR = 6;
        alignas(64) float packed_b[KC * NR];

        const size_t local_rows = row_end - row_start;
        std::memset(c_rows, 0, local_rows * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += KC) {
            const size_t k_len = std::min(KC, k - kk);
            for (size_t jj = 0; jj < n; jj += NR) {
                const size_t j_len = std::min(NR, n - jj);
                const bool full_nr = (j_len == NR);

                // Pack B[kk..kk+k_len, jj..jj+j_len] into L1-resident unit-stride panel [k_len, 32] (8 KiB)
                for (size_t p = 0; p < k_len; ++p) {
                    const float* b_src = &b[(kk + p) * n + jj];
                    float* b_dst = &packed_b[p * NR];
                    if (full_nr) {
                        _mm512_store_ps(b_dst, _mm512_loadu_ps(b_src));
                        _mm512_store_ps(b_dst + 16, _mm512_loadu_ps(b_src + 16));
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

                    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
                    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
                    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
                    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
                    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
                    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();

                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const __m512 b0 = _mm512_load_ps(pb);
                        const __m512 b1 = _mm512_load_ps(pb + 16);

                        __m512 va = _mm512_set1_ps(a0[p]);
                        c00 = _mm512_fmadd_ps(va, b0, c00);
                        c01 = _mm512_fmadd_ps(va, b1, c01);

                        va = _mm512_set1_ps(a1[p]);
                        c10 = _mm512_fmadd_ps(va, b0, c10);
                        c11 = _mm512_fmadd_ps(va, b1, c11);

                        va = _mm512_set1_ps(a2[p]);
                        c20 = _mm512_fmadd_ps(va, b0, c20);
                        c21 = _mm512_fmadd_ps(va, b1, c21);

                        va = _mm512_set1_ps(a3[p]);
                        c30 = _mm512_fmadd_ps(va, b0, c30);
                        c31 = _mm512_fmadd_ps(va, b1, c31);

                        va = _mm512_set1_ps(a4[p]);
                        c40 = _mm512_fmadd_ps(va, b0, c40);
                        c41 = _mm512_fmadd_ps(va, b1, c41);

                        va = _mm512_set1_ps(a5[p]);
                        c50 = _mm512_fmadd_ps(va, b0, c50);
                        c51 = _mm512_fmadd_ps(va, b1, c51);
                    }

                    auto store_row = [&](size_t r, __m512 lo, __m512 hi) {
                        float* cdst = &c_rows[(i - row_start + r) * n + jj];
                        if (full_nr) {
                            _mm512_storeu_ps(cdst, _mm512_add_ps(_mm512_loadu_ps(cdst), lo));
                            _mm512_storeu_ps(cdst + 16, _mm512_add_ps(_mm512_loadu_ps(cdst + 16), hi));
                        } else {
                            alignas(64) float tmp[NR];
                            _mm512_store_ps(tmp, lo);
                            _mm512_store_ps(tmp + 16, hi);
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
                    __m512 c0 = _mm512_setzero_ps();
                    __m512 c1 = _mm512_setzero_ps();
                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const __m512 va = _mm512_set1_ps(a_row[p]);
                        c0 = _mm512_fmadd_ps(va, _mm512_load_ps(pb), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_load_ps(pb + 16), c1);
                    }
                    float* cdst = &c_rows[(i - row_start) * n + jj];
                    if (full_nr) {
                        _mm512_storeu_ps(cdst, _mm512_add_ps(_mm512_loadu_ps(cdst), c0));
                        _mm512_storeu_ps(cdst + 16, _mm512_add_ps(_mm512_loadu_ps(cdst + 16), c1));
                    } else {
                        alignas(64) float tmp[NR];
                        _mm512_store_ps(tmp, c0);
                        _mm512_store_ps(tmp + 16, c1);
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

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx512(
    const float* input,
    size_t len,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t end32 = len & ~static_cast<size_t>(31);
        for (; i < end32; i += 32) {
            acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(input + i));
            acc1 = _mm512_add_ps(acc1, _mm512_loadu_ps(input + i + 16));
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        double total = static_cast<double>(_mm512_reduce_add_ps(acc0));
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

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx512(
    const float* input,
    const float* weight,
    float* out,
    size_t len,
    float eps
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk = jxvgpu_abi::validate_rms_norm(input, weight, out, len, eps);
    if (chk != JXVGPU_STATUS_OK || len == 0) {
        return chk;
    }
    try {
        __m512 sq0 = _mm512_setzero_ps();
        __m512 sq1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t end32 = len & ~static_cast<size_t>(31);
        for (; i < end32; i += 32) {
            const __m512 v0 = _mm512_loadu_ps(input + i);
            const __m512 v1 = _mm512_loadu_ps(input + i + 16);
            sq0 = _mm512_fmadd_ps(v0, v0, sq0);
            sq1 = _mm512_fmadd_ps(v1, v1, sq1);
        }
        sq0 = _mm512_add_ps(sq0, sq1);
        double sum_sq = static_cast<double>(_mm512_reduce_add_ps(sq0));
        for (; i < len; ++i) {
            const double v = static_cast<double>(input[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        const __m512 vinv = _mm512_set1_ps(inv_rms);
        i = 0;
        const size_t end16 = len & ~static_cast<size_t>(15);
        for (; i < end16; i += 16) {
            const __m512 vx = _mm512_loadu_ps(input + i);
            const __m512 vw = _mm512_loadu_ps(weight + i);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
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

jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx512(
    const void* q8_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
    return jxvgpu_kernel_matvec_q8_0_f32_avx512(q8_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q8_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx512(
    const void* q4_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
    return jxvgpu_kernel_matvec_q4_0_f32_avx512(q4_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q4_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx512(
    const float* w,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w, x, out, out_rows, in_cols, sizeof(float), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const size_t vec_end = in_cols & ~static_cast<size_t>(15);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const float* w0 = w + (r + 0) * in_cols;
            const float* w1 = w + (r + 1) * in_cols;
            const float* w2 = w + (r + 2) * in_cols;
            const float* w3 = w + (r + 3) * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                const __m512 vx = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + c), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), vx, a3);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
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
            __m512 a0 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + c), _mm512_loadu_ps(x + c), a0);
            }
            float s0 = _mm512_reduce_add_ps(a0);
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

/* 4-row unrolled AVX-512F + F16C FP16 weight GEMV (16 FP16->FP32 per cycle). */
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx512(
    const uint16_t* w_f16,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_f16, x, out, out_rows, in_cols, sizeof(uint16_t), 2);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const size_t vec_end = in_cols & ~static_cast<size_t>(15);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const uint16_t* w0 = w_f16 + (r + 0) * in_cols;
            const uint16_t* w1 = w_f16 + (r + 1) * in_cols;
            const uint16_t* w2 = w_f16 + (r + 2) * in_cols;
            const uint16_t* w3 = w_f16 + (r + 3) * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                const __m512 vx = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + c))), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + c))), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + c))), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + c))), vx, a3);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
            for (; c < in_cols; ++c) {
                const float xv = x[c];
                s0 += f16_to_f32_f16c_512(w0[c]) * xv;
                s1 += f16_to_f32_f16c_512(w1[c]) * xv;
                s2 += f16_to_f32_f16c_512(w2[c]) * xv;
                s3 += f16_to_f32_f16c_512(w3[c]) * xv;
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                a0 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c))),
                    _mm512_loadu_ps(x + c),
                    a0);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            for (; c < in_cols; ++c) {
                s0 += f16_to_f32_f16c_512(wr[c]) * x[c];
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

/* 4-row unrolled AVX-512F + F16C Q8_0 GEMV. */
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx512(
    const void* w_q8,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q8, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ8_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const RawBlockQ8_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ8_0* r1 = base + (r + 1) * blocks_per_row;
            const RawBlockQ8_0* r2 = base + (r + 2) * blocks_per_row;
            const RawBlockQ8_0* r3 = base + (r + 3) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);

                const __m128i q0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i q0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
                __m512 t0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0_lo)), x_lo);
                t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0_hi)), x_hi, t0);
                acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);

                const __m128i q1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                const __m128i q1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 16));
                __m512 t1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1_lo)), x_lo);
                t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1_hi)), x_hi, t1);
                acc1 = _mm512_fmadd_ps(t1, _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].d_f16)), acc1);

                const __m128i q2_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2[b].qs));
                const __m128i q2_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2[b].qs + 16));
                __m512 t2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2_lo)), x_lo);
                t2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2_hi)), x_hi, t2);
                acc2 = _mm512_fmadd_ps(t2, _mm512_set1_ps(f16_to_f32_f16c_512(r2[b].d_f16)), acc2);

                const __m128i q3_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3[b].qs));
                const __m128i q3_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3[b].qs + 16));
                __m512 t3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3_lo)), x_lo);
                t3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3_hi)), x_hi, t3);
                acc3 = _mm512_fmadd_ps(t3, _mm512_set1_ps(f16_to_f32_f16c_512(r3[b].d_f16)), acc3);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
            out[r + 2] = _mm512_reduce_add_ps(acc2);
            out[r + 3] = _mm512_reduce_add_ps(acc3);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ8_0* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
                __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo)), _mm512_loadu_ps(xb));
                t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi)), _mm512_loadu_ps(xb + 16), t);
                acc0 = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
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

/* 4-row unrolled AVX-512F + F16C Q4_0 GEMV. */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx512(
    const void* w_q4,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
        for (; r + 4 <= out_rows; r += 4) {
            const RawBlockQ4_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_0* r1 = base + (r + 1) * blocks_per_row;
            const RawBlockQ4_0* r2 = base + (r + 2) * blocks_per_row;
            const RawBlockQ4_0* r3 = base + (r + 3) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                __m512 t0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p0, mask_lo), eight))), x_lo);
                t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), eight))), x_hi, t0);
                acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);

                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                __m512 t1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p1, mask_lo), eight))), x_lo);
                t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo), eight))), x_hi, t1);
                acc1 = _mm512_fmadd_ps(t1, _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].d_f16)), acc1);

                const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2[b].qs));
                __m512 t2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p2, mask_lo), eight))), x_lo);
                t2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p2, 4), mask_lo), eight))), x_hi, t2);
                acc2 = _mm512_fmadd_ps(t2, _mm512_set1_ps(f16_to_f32_f16c_512(r2[b].d_f16)), acc2);

                const __m128i p3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3[b].qs));
                __m512 t3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p3, mask_lo), eight))), x_lo);
                t3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p3, 4), mask_lo), eight))), x_hi, t3);
                acc3 = _mm512_fmadd_ps(t3, _mm512_set1_ps(f16_to_f32_f16c_512(r3[b].d_f16)), acc3);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
            out[r + 2] = _mm512_reduce_add_ps(acc2);
            out[r + 3] = _mm512_reduce_add_ps(acc3);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_0* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
                const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);
                __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), _mm512_loadu_ps(xb));
                t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), _mm512_loadu_ps(xb + 16), t);
                acc0 = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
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

#if JXVGPU_HAS_X86_AVX512_TU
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
} // namespace
#endif

/* 2-row unrolled AVX-512F + F16C Q6_K GEMV (16-wide exact sub-block vectorization, ABI 0.6.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_avx512(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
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

        auto accum_subblock = [&](
            const uint8_t* ql, const uint8_t* qh, const int8_t* sc, size_t is,
            __m512 x0, __m512 x1, __m512 x2, __m512 x3, __m512& b_acc
        ) {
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

            const __m512 p1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), x0);
            const __m512 p2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2)), x1);
            const __m512 p3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3)), x2);
            const __m512 p4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q4)), x3);

            b_acc = _mm512_fmadd_ps(p1, _mm512_set1_ps(static_cast<float>(sc[is + 0])), b_acc);
            b_acc = _mm512_fmadd_ps(p2, _mm512_set1_ps(static_cast<float>(sc[is + 2])), b_acc);
            b_acc = _mm512_fmadd_ps(p3, _mm512_set1_ps(static_cast<float>(sc[is + 4])), b_acc);
            b_acc = _mm512_fmadd_ps(p4, _mm512_set1_ps(static_cast<float>(sc[is + 6])), b_acc);
        };

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ6_K* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ6_K* r1 = base + (r + 1) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 1 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 1), _MM_HINT_T0);
                }
                const float* xb = x + b * 256;
                __m512 b0 = _mm512_setzero_ps();
                __m512 b1 = _mm512_setzero_ps();
                for (size_t n_half = 0; n_half < 2; ++n_half) {
                    const float* yh = xb + n_half * 128;
                    for (size_t is = 0; is < 2; ++is) {
                        const size_t l = is * 16;
                        const __m512 x0 = _mm512_loadu_ps(yh + l);
                        const __m512 x1 = _mm512_loadu_ps(yh + l + 32);
                        const __m512 x2 = _mm512_loadu_ps(yh + l + 64);
                        const __m512 x3 = _mm512_loadu_ps(yh + l + 96);
                        accum_subblock(
                            r0[b].ql + n_half * 64, r0[b].qh + n_half * 32, r0[b].scales + n_half * 8,
                            is, x0, x1, x2, x3, b0);
                        accum_subblock(
                            r1[b].ql + n_half * 64, r1[b].qh + n_half * 32, r1[b].scales + n_half * 8,
                            is, x0, x1, x2, x3, b1);
                    }
                }
                acc0 = _mm512_fmadd_ps(b0, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
                acc1 = _mm512_fmadd_ps(b1, _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].d_f16)), acc1);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ6_K* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 256;
                __m512 b0 = _mm512_setzero_ps();
                for (size_t n_half = 0; n_half < 2; ++n_half) {
                    const float* yh = xb + n_half * 128;
                    for (size_t is = 0; is < 2; ++is) {
                        const size_t l = is * 16;
                        accum_subblock(
                            r0[b].ql + n_half * 64, r0[b].qh + n_half * 32, r0[b].scales + n_half * 8,
                            is,
                            _mm512_loadu_ps(yh + l),
                            _mm512_loadu_ps(yh + l + 32),
                            _mm512_loadu_ps(yh + l + 64),
                            _mm512_loadu_ps(yh + l + 96),
                            b0);
                    }
                }
                acc0 = _mm512_fmadd_ps(b0, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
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

/* Genuine batched AVX-512F+F16C Q4_0 GEMM: unpacks each Q4_0 block ONCE and reuses across up to 8 sequence rows (zero spills). */
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_avx512(
    const void* w_q4,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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

        // Zero-spill compile-time-BS inner kernel for Q4_0 AVX-512 batched GEMM
        auto run_q4_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) {
                xs[j] = x + (s_base + j) * in_cols;
            }
            size_t r = 0;
            // 2 weight rows x BS sequences = 2*BS <= 16 ZMM accumulators (fits cleanly in 32 ZMM regs, zero spills)
            for (; r + 2 <= out_rows; r += 2) {
                const RawBlockQ4_0* r0 = base + (r + 0) * blocks_per_row;
                const RawBlockQ4_0* r1 = base + (r + 1) * blocks_per_row;
                __m512 a0[BS], a1[BS];
                for (size_t j = 0; j < BS; ++j) {
                    a0[j] = _mm512_setzero_ps();
                    a1[j] = _mm512_setzero_ps();
                }
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    }
                    const __m512 d0 = _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16));
                    const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                    const __m512 w0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p0, mask_lo), eight))), d0);
                    const __m512 w0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), eight))), d0);

                    const __m512 d1 = _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].d_f16));
                    const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                    const __m512 w1_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p1, mask_lo), eight))), d1);
                    const __m512 w1_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo), eight))), d1);

                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        const __m512 xl = _mm512_loadu_ps(xs[j] + off);
                        const __m512 xh = _mm512_loadu_ps(xs[j] + off + 16);
                        a0[j] = _mm512_fmadd_ps(w0_lo, xl, a0[j]);
                        a0[j] = _mm512_fmadd_ps(w0_hi, xh, a0[j]);
                        a1[j] = _mm512_fmadd_ps(w1_lo, xl, a1[j]);
                        a1[j] = _mm512_fmadd_ps(w1_hi, xh, a1[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r + 0] = _mm512_reduce_add_ps(a0[j]);
                    out[(s_base + j) * out_stride + r + 1] = _mm512_reduce_add_ps(a1[j]);
                }
            }
            for (; r < out_rows; ++r) {
                const RawBlockQ4_0* r0 = base + r * blocks_per_row;
                __m512 a0[BS];
                for (size_t j = 0; j < BS; ++j) a0[j] = _mm512_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const __m512 d0 = _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16));
                    const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                    const __m512 w0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(p0, mask_lo), eight))), d0);
                    const __m512 w0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo), eight))), d0);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        a0[j] = _mm512_fmadd_ps(w0_lo, _mm512_loadu_ps(xs[j] + off), a0[j]);
                        a0[j] = _mm512_fmadd_ps(w0_hi, _mm512_loadu_ps(xs[j] + off + 16), a0[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(a0[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q4_bs.template operator()<1>(s); break;
                case 2: run_q4_bs.template operator()<2>(s); break;
                case 3: run_q4_bs.template operator()<3>(s); break;
                case 4: run_q4_bs.template operator()<4>(s); break;
                case 5: run_q4_bs.template operator()<5>(s); break;
                case 6: run_q4_bs.template operator()<6>(s); break;
                case 7: run_q4_bs.template operator()<7>(s); break;
                default: run_q4_bs.template operator()<8>(s); break;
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

#if JXVGPU_HAS_X86_AVX512_TU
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

/* 4-row unrolled AVX-512F + F16C Q4_1 GEMV (ABI 0.7.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_avx512(
    const void* w_q4_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4_1);
        const __m128i mask_lo = _mm_set1_epi8(0x0f);

        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const RawBlockQ4_1* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_1* r1 = base + (r + 1) * blocks_per_row;
            const RawBlockQ4_1* r2 = base + (r + 2) * blocks_per_row;
            const RawBlockQ4_1* r3 = base + (r + 3) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);
                const __m512 x_sum = _mm512_add_ps(x_lo, x_hi);

                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                __m512 t0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p0, mask_lo))), x_lo);
                t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo))), x_hi, t0);
                acc0 = _mm512_fmadd_ps(x_sum, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].m_f16)), acc0);
                acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);

                const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs));
                __m512 t1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p1, mask_lo))), x_lo);
                t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo))), x_hi, t1);
                acc1 = _mm512_fmadd_ps(x_sum, _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].m_f16)), acc1);
                acc1 = _mm512_fmadd_ps(t1, _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].d_f16)), acc1);

                const __m128i p2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2[b].qs));
                __m512 t2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p2, mask_lo))), x_lo);
                t2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p2, 4), mask_lo))), x_hi, t2);
                acc2 = _mm512_fmadd_ps(x_sum, _mm512_set1_ps(f16_to_f32_f16c_512(r2[b].m_f16)), acc2);
                acc2 = _mm512_fmadd_ps(t2, _mm512_set1_ps(f16_to_f32_f16c_512(r2[b].d_f16)), acc2);

                const __m128i p3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3[b].qs));
                __m512 t3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p3, mask_lo))), x_lo);
                t3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p3, 4), mask_lo))), x_hi, t3);
                acc3 = _mm512_fmadd_ps(x_sum, _mm512_set1_ps(f16_to_f32_f16c_512(r3[b].m_f16)), acc3);
                acc3 = _mm512_fmadd_ps(t3, _mm512_set1_ps(f16_to_f32_f16c_512(r3[b].d_f16)), acc3);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
            out[r + 2] = _mm512_reduce_add_ps(acc2);
            out[r + 3] = _mm512_reduce_add_ps(acc3);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_1* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);
                const __m512 x_sum = _mm512_add_ps(x_lo, x_hi);
                const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                __m512 t0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p0, mask_lo))), x_lo);
                t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo))), x_hi, t0);
                acc0 = _mm512_fmadd_ps(x_sum, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].m_f16)), acc0);
                acc0 = _mm512_fmadd_ps(t0, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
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

/* Genuine batched AVX-512F+F16C Q8_0 GEMM: unpacks each Q8_0 block ONCE across up to 8 sequences (ABI 0.7.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_avx512(
    const void* w_q8,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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

        auto run_q8_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) {
                xs[j] = x + (s_base + j) * in_cols;
            }
            size_t r = 0;
            for (; r + 2 <= out_rows; r += 2) {
                const RawBlockQ8_0* r0 = base + (r + 0) * blocks_per_row;
                const RawBlockQ8_0* r1 = base + (r + 1) * blocks_per_row;
                __m512 a0[BS], a1[BS];
                for (size_t j = 0; j < BS; ++j) {
                    a0[j] = _mm512_setzero_ps();
                    a1[j] = _mm512_setzero_ps();
                }
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    }
                    const __m512 d0 = _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16));
                    const __m512 w0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs)))), d0);
                    const __m512 w0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16)))), d0);

                    const __m512 d1 = _mm512_set1_ps(f16_to_f32_f16c_512(r1[b].d_f16));
                    const __m512 w1_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs)))), d1);
                    const __m512 w1_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 16)))), d1);

                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        const __m512 xl = _mm512_loadu_ps(xs[j] + off);
                        const __m512 xh = _mm512_loadu_ps(xs[j] + off + 16);
                        a0[j] = _mm512_fmadd_ps(w0_lo, xl, a0[j]);
                        a0[j] = _mm512_fmadd_ps(w0_hi, xh, a0[j]);
                        a1[j] = _mm512_fmadd_ps(w1_lo, xl, a1[j]);
                        a1[j] = _mm512_fmadd_ps(w1_hi, xh, a1[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r + 0] = _mm512_reduce_add_ps(a0[j]);
                    out[(s_base + j) * out_stride + r + 1] = _mm512_reduce_add_ps(a1[j]);
                }
            }
            for (; r < out_rows; ++r) {
                const RawBlockQ8_0* r0 = base + r * blocks_per_row;
                __m512 a0[BS];
                for (size_t j = 0; j < BS; ++j) a0[j] = _mm512_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    const __m512 d0 = _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16));
                    const __m512 w0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs)))), d0);
                    const __m512 w0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16)))), d0);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        a0[j] = _mm512_fmadd_ps(w0_lo, _mm512_loadu_ps(xs[j] + off), a0[j]);
                        a0[j] = _mm512_fmadd_ps(w0_hi, _mm512_loadu_ps(xs[j] + off + 16), a0[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(a0[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q8_bs.template operator()<1>(s); break;
                case 2: run_q8_bs.template operator()<2>(s); break;
                case 3: run_q8_bs.template operator()<3>(s); break;
                case 4: run_q8_bs.template operator()<4>(s); break;
                case 5: run_q8_bs.template operator()<5>(s); break;
                case 6: run_q8_bs.template operator()<6>(s); break;
                case 7: run_q8_bs.template operator()<7>(s); break;
                default: run_q8_bs.template operator()<8>(s); break;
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

/* Genuine batched AVX-512F+F16C Q6_K GEMM: unpacks each 256-weight superblock ONCE across up to 8 sequences (zero spills, ABI 0.7.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_avx512(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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

        auto run_q6_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) {
                xs[j] = x + (s_base + j) * in_cols;
            }
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ6_K* row = base + r * blocks_per_row;
                __m512 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 1 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 1), _MM_HINT_T0);
                    }
                    const RawBlockQ6_K& blk = row[b];
                    const float d = f16_to_f32_f16c_512(blk.d_f16);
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

                            const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), _mm512_set1_ps(d * static_cast<float>(sc[is + 0])));
                            const __m512 w2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2)), _mm512_set1_ps(d * static_cast<float>(sc[is + 2])));
                            const __m512 w3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3)), _mm512_set1_ps(d * static_cast<float>(sc[is + 4])));
                            const __m512 w4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q4)), _mm512_set1_ps(d * static_cast<float>(sc[is + 6])));

                            const size_t off0 = h_off + l;
                            for (size_t j = 0; j < BS; ++j) {
                                const float* xp = xs[j] + off0;
                                acc[j] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp), acc[j]);
                                acc[j] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp + 32), acc[j]);
                                acc[j] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 64), acc[j]);
                                acc[j] = _mm512_fmadd_ps(w4, _mm512_loadu_ps(xp + 96), acc[j]);
                            }
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(acc[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q6_bs.template operator()<1>(s); break;
                case 2: run_q6_bs.template operator()<2>(s); break;
                case 3: run_q6_bs.template operator()<3>(s); break;
                case 4: run_q6_bs.template operator()<4>(s); break;
                case 5: run_q6_bs.template operator()<5>(s); break;
                case 6: run_q6_bs.template operator()<6>(s); break;
                case 7: run_q6_bs.template operator()<7>(s); break;
                default: run_q6_bs.template operator()<8>(s); break;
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

#if JXVGPU_HAS_X86_AVX512_TU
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

inline void get_scale_min_k4_512(size_t j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
} // namespace
#endif

/* 2-row unrolled AVX-512F + F16C Q4_K GEMV (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_avx512(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        auto accum_chunk = [&](
            const RawBlockQ4_K& blk, size_t c, float d, float dmin,
            __m512 x0, __m512 x1, __m512 x2, __m512 x3, __m512 xs_lo, __m512 xs_hi, __m512& acc
        ) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            get_scale_min_k4_512(2 * c + 0, blk.scales, sc1, m1);
            get_scale_min_k4_512(2 * c + 1, blk.scales, sc2, m2);
            const uint8_t* qp = blk.qs + c * 32;
            const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));

            __m512 t_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p0, mask_lo))), x0);
            t_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p1, mask_lo))), x1, t_lo);
            acc = _mm512_fnmadd_ps(xs_lo, _mm512_set1_ps(dmin * static_cast<float>(m1)), acc);
            acc = _mm512_fmadd_ps(t_lo, _mm512_set1_ps(d * static_cast<float>(sc1)), acc);

            __m512 t_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo))), x2);
            t_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo))), x3, t_hi);
            acc = _mm512_fnmadd_ps(xs_hi, _mm512_set1_ps(dmin * static_cast<float>(m2)), acc);
            acc = _mm512_fmadd_ps(t_hi, _mm512_set1_ps(d * static_cast<float>(sc2)), acc);
        };

        size_t r = 0;
        for (; r + 2 <= out_rows; r += 2) {
            const RawBlockQ4_K* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_K* r1 = base + (r + 1) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 1 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 1), _MM_HINT_T0);
                }
                const float d0 = f16_to_f32_f16c_512(r0[b].d_f16);
                const float dm0 = f16_to_f32_f16c_512(r0[b].dmin_f16);
                const float d1 = f16_to_f32_f16c_512(r1[b].d_f16);
                const float dm1 = f16_to_f32_f16c_512(r1[b].dmin_f16);
                const float* xb = x + b * 256;
                for (size_t c = 0; c < 4; ++c) {
                    const float* xc = xb + c * 64;
                    const __m512 x0 = _mm512_loadu_ps(xc);
                    const __m512 x1 = _mm512_loadu_ps(xc + 16);
                    const __m512 x2 = _mm512_loadu_ps(xc + 32);
                    const __m512 x3 = _mm512_loadu_ps(xc + 48);
                    const __m512 xs_lo = _mm512_add_ps(x0, x1);
                    const __m512 xs_hi = _mm512_add_ps(x2, x3);
                    accum_chunk(r0[b], c, d0, dm0, x0, x1, x2, x3, xs_lo, xs_hi, acc0);
                    accum_chunk(r1[b], c, d1, dm1, x0, x1, x2, x3, xs_lo, xs_hi, acc1);
                }
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_K* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float d0 = f16_to_f32_f16c_512(r0[b].d_f16);
                const float dm0 = f16_to_f32_f16c_512(r0[b].dmin_f16);
                const float* xb = x + b * 256;
                for (size_t c = 0; c < 4; ++c) {
                    const float* xc = xb + c * 64;
                    const __m512 x0 = _mm512_loadu_ps(xc);
                    const __m512 x1 = _mm512_loadu_ps(xc + 16);
                    const __m512 x2 = _mm512_loadu_ps(xc + 32);
                    const __m512 x3 = _mm512_loadu_ps(xc + 48);
                    accum_chunk(r0[b], c, d0, dm0, x0, x1, x2, x3, _mm512_add_ps(x0, x1), _mm512_add_ps(x2, x3), acc0);
                }
            }
            out[r] = _mm512_reduce_add_ps(acc0);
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

/* Zero-spill compile-time-BS batched AVX-512F+F16C Q4_K GEMM (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_avx512(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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

        auto run_q4k_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) xs[j] = x + (s_base + j) * in_cols;

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ4_K* row = base + r * blocks_per_row;
                __m512 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 1 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 1), _MM_HINT_T0);
                    }
                    const RawBlockQ4_K& blk = row[b];
                    const float d = f16_to_f32_f16c_512(blk.d_f16);
                    const float dmin = f16_to_f32_f16c_512(blk.dmin_f16);
                    for (size_t c = 0; c < 4; ++c) {
                        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                        get_scale_min_k4_512(2 * c + 0, blk.scales, sc1, m1);
                        get_scale_min_k4_512(2 * c + 1, blk.scales, sc2, m2);
                        const __m512 vd1 = _mm512_set1_ps(d * static_cast<float>(sc1));
                        const __m512 vm1 = _mm512_set1_ps(dmin * static_cast<float>(m1));
                        const __m512 vd2 = _mm512_set1_ps(d * static_cast<float>(sc2));
                        const __m512 vm2 = _mm512_set1_ps(dmin * static_cast<float>(m2));
                        const uint8_t* qp = blk.qs + c * 32;
                        const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
                        const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));

                        const __m512 w0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p0, mask_lo))), vd1, vm1);
                        const __m512 w1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(p1, mask_lo))), vd1, vm1);
                        const __m512 w2 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo))), vd2, vm2);
                        const __m512 w3 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo))), vd2, vm2);

                        const size_t off = b * 256 + c * 64;
                        for (size_t j = 0; j < BS; ++j) {
                            const float* xp = xs[j] + off;
                            acc[j] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc[j]);
                            acc[j] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc[j]);
                            acc[j] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp + 32), acc[j]);
                            acc[j] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), acc[j]);
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(acc[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q4k_bs.template operator()<1>(s); break;
                case 2: run_q4k_bs.template operator()<2>(s); break;
                case 3: run_q4k_bs.template operator()<3>(s); break;
                case 4: run_q4k_bs.template operator()<4>(s); break;
                case 5: run_q4k_bs.template operator()<5>(s); break;
                case 6: run_q4k_bs.template operator()<6>(s); break;
                case 7: run_q4k_bs.template operator()<7>(s); break;
                default: run_q4k_bs.template operator()<8>(s); break;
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

/* 4-row unrolled AVX-512F + F16C Q5_0 GEMV using single-instruction masked 5th-bit unpack (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_avx512(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_0, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5_0);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m512i sixteen32 = _mm512_set1_epi32(16);

        auto accum_row_blk = [&](const RawBlockQ5_0& blk, __m512 x_lo, __m512 x_hi, __m512& acc) {
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __mmask16 m_lo = static_cast<__mmask16>(qh & 0xFFFFu);
            const __mmask16 m_hi = static_cast<__mmask16>(qh >> 16);
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m512i lo32 = _mm512_cvtepu8_epi32(_mm_and_si128(p, mask_lo));
            const __m512i hi32 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo));
            const __m512 q_lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_mask_or_epi32(lo32, m_lo, lo32, sixteen32), sixteen32));
            const __m512 q_hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_mask_or_epi32(hi32, m_hi, hi32, sixteen32), sixteen32));
            const __m512 t = _mm512_fmadd_ps(q_hi, x_hi, _mm512_mul_ps(q_lo, x_lo));
            acc = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(blk.d_f16)), acc);
        };

        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const RawBlockQ5_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ5_0* r1 = base + (r + 1) * blocks_per_row;
            const RawBlockQ5_0* r2 = base + (r + 2) * blocks_per_row;
            const RawBlockQ5_0* r3 = base + (r + 3) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);
                accum_row_blk(r0[b], x_lo, x_hi, acc0);
                accum_row_blk(r1[b], x_lo, x_hi, acc1);
                accum_row_blk(r2[b], x_lo, x_hi, acc2);
                accum_row_blk(r3[b], x_lo, x_hi, acc3);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
            out[r + 2] = _mm512_reduce_add_ps(acc2);
            out[r + 3] = _mm512_reduce_add_ps(acc3);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ5_0* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                }
                const float* xb = x + b * 32;
                accum_row_blk(r0[b], _mm512_loadu_ps(xb), _mm512_loadu_ps(xb + 16), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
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

/* Zero-spill compile-time-BS batched AVX-512F+F16C Q5_0 GEMM (ABI 0.8.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_avx512(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
        const __m512i sixteen32 = _mm512_set1_epi32(16);

        auto unpack_q5 = [&](const RawBlockQ5_0& blk, __m512& w_lo, __m512& w_hi) {
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __mmask16 m_lo = static_cast<__mmask16>(qh & 0xFFFFu);
            const __mmask16 m_hi = static_cast<__mmask16>(qh >> 16);
            const __m512 vd = _mm512_set1_ps(f16_to_f32_f16c_512(blk.d_f16));
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m512i lo32 = _mm512_cvtepu8_epi32(_mm_and_si128(p, mask_lo));
            const __m512i hi32 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo));
            w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_mask_or_epi32(lo32, m_lo, lo32, sixteen32), sixteen32)), vd);
            w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_mask_or_epi32(hi32, m_hi, hi32, sixteen32), sixteen32)), vd);
        };

        auto run_q5_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) xs[j] = x + (s_base + j) * in_cols;

            size_t r = 0;
            for (; r + 2 <= out_rows; r += 2) {
                const RawBlockQ5_0* r0 = base + (r + 0) * blocks_per_row;
                const RawBlockQ5_0* r1 = base + (r + 1) * blocks_per_row;
                __m512 a0[BS], a1[BS];
                for (size_t j = 0; j < BS; ++j) {
                    a0[j] = _mm512_setzero_ps();
                    a1[j] = _mm512_setzero_ps();
                }
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                    }
                    __m512 w0_lo, w0_hi, w1_lo, w1_hi;
                    unpack_q5(r0[b], w0_lo, w0_hi);
                    unpack_q5(r1[b], w1_lo, w1_hi);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        const __m512 xl = _mm512_loadu_ps(xs[j] + off);
                        const __m512 xh = _mm512_loadu_ps(xs[j] + off + 16);
                        a0[j] = _mm512_fmadd_ps(w0_lo, xl, a0[j]);
                        a0[j] = _mm512_fmadd_ps(w0_hi, xh, a0[j]);
                        a1[j] = _mm512_fmadd_ps(w1_lo, xl, a1[j]);
                        a1[j] = _mm512_fmadd_ps(w1_hi, xh, a1[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r + 0] = _mm512_reduce_add_ps(a0[j]);
                    out[(s_base + j) * out_stride + r + 1] = _mm512_reduce_add_ps(a1[j]);
                }
            }
            for (; r < out_rows; ++r) {
                const RawBlockQ5_0* r0 = base + r * blocks_per_row;
                __m512 a0[BS];
                for (size_t j = 0; j < BS; ++j) a0[j] = _mm512_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    __m512 w0_lo, w0_hi;
                    unpack_q5(r0[b], w0_lo, w0_hi);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        a0[j] = _mm512_fmadd_ps(w0_lo, _mm512_loadu_ps(xs[j] + off), a0[j]);
                        a0[j] = _mm512_fmadd_ps(w0_hi, _mm512_loadu_ps(xs[j] + off + 16), a0[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(a0[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q5_bs.template operator()<1>(s); break;
                case 2: run_q5_bs.template operator()<2>(s); break;
                case 3: run_q5_bs.template operator()<3>(s); break;
                case 4: run_q5_bs.template operator()<4>(s); break;
                case 5: run_q5_bs.template operator()<5>(s); break;
                case 6: run_q5_bs.template operator()<6>(s); break;
                case 7: run_q5_bs.template operator()<7>(s); break;
                default: run_q5_bs.template operator()<8>(s); break;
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

#if JXVGPU_HAS_X86_AVX512_TU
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

inline void unpack_q5k_chunk_avx512(
    const RawBlockQ5_K& blk,
    size_t c,
    const __m128i mask_lo,
    __m512i& q_lo0, __m512i& q_lo1,
    __m512i& q_hi0, __m512i& q_hi1
) noexcept {
    const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + c * 32));
    const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + c * 32 + 16));
    const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qh));
    const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qh + 16));

    const __m512i l0 = _mm512_cvtepu8_epi32(_mm_and_si128(p0, mask_lo));
    const __m512i l1 = _mm512_cvtepu8_epi32(_mm_and_si128(p1, mask_lo));
    const __m512i h0 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo));
    const __m512i h1 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo));

    const __m512i qhv0 = _mm512_cvtepu8_epi32(qh0);
    const __m512i qhv1 = _mm512_cvtepu8_epi32(qh1);
    const int sh_lo = static_cast<int>(2 * c);
    const int sh_hi = static_cast<int>(2 * c + 1);
    const __m512i one32 = _mm512_set1_epi32(1);

    q_lo0 = _mm512_or_si512(l0, _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv0, sh_lo), one32), 4));
    q_lo1 = _mm512_or_si512(l1, _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv1, sh_lo), one32), 4));
    q_hi0 = _mm512_or_si512(h0, _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv0, sh_hi), one32), 4));
    q_hi1 = _mm512_or_si512(h1, _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv1, sh_hi), one32), 4));
}
} // namespace
#endif

/* AVX-512F + F16C Q5_K FP32 GEMV (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_avx512(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            __m512 acc = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                }
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_to_f32_f16c_512(blk.d_f16);
                const float dmin = f16_to_f32_f16c_512(blk.dmin_f16);
                const float* xb = x + b * 256;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_512(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_512(2 * c + 1, blk.scales, sc2, m2);
                    __m512i q_lo0, q_lo1, q_hi0, q_hi1;
                    unpack_q5k_chunk_avx512(blk, c, mask_lo, q_lo0, q_lo1, q_hi0, q_hi1);
                    const float* xc = xb + c * 64;
                    const __m512 x0 = _mm512_loadu_ps(xc + 0);
                    const __m512 x1 = _mm512_loadu_ps(xc + 16);
                    const __m512 x2 = _mm512_loadu_ps(xc + 32);
                    const __m512 x3 = _mm512_loadu_ps(xc + 48);
                    const __m512 t_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_lo1), x1,
                        _mm512_mul_ps(_mm512_cvtepi32_ps(q_lo0), x0));
                    const __m512 t_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_hi1), x3,
                        _mm512_mul_ps(_mm512_cvtepi32_ps(q_hi0), x2));
                    acc = _mm512_fmadd_ps(t_lo, _mm512_set1_ps(d * static_cast<float>(sc1)),
                        _mm512_fnmadd_ps(_mm512_add_ps(x0, x1), _mm512_set1_ps(dmin * static_cast<float>(m1)), acc));
                    acc = _mm512_fmadd_ps(t_hi, _mm512_set1_ps(d * static_cast<float>(sc2)),
                        _mm512_fnmadd_ps(_mm512_add_ps(x2, x3), _mm512_set1_ps(dmin * static_cast<float>(m2)), acc));
                }
            }
            out[r] = _mm512_reduce_add_ps(acc);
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

/* Zero-spill compile-time-BS batched AVX-512F+F16C Q5_K GEMM (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_avx512(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        auto run_q5k_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) xs[j] = x + (s_base + j) * in_cols;

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_K* row = base + r * blocks_per_row;
                __m512 a[BS];
                for (size_t j = 0; j < BS; ++j) a[j] = _mm512_setzero_ps();

                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 1 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 1), _MM_HINT_T0);
                    }
                    const RawBlockQ5_K& blk = row[b];
                    const float d = f16_to_f32_f16c_512(blk.d_f16);
                    const float dmin = f16_to_f32_f16c_512(blk.dmin_f16);
                    for (size_t c = 0; c < 4; ++c) {
                        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                        get_scale_min_k4_512(2 * c + 0, blk.scales, sc1, m1);
                        get_scale_min_k4_512(2 * c + 1, blk.scales, sc2, m2);
                        const __m512 vd1 = _mm512_set1_ps(d * static_cast<float>(sc1));
                        const __m512 vm1 = _mm512_set1_ps(dmin * static_cast<float>(m1));
                        const __m512 vd2 = _mm512_set1_ps(d * static_cast<float>(sc2));
                        const __m512 vm2 = _mm512_set1_ps(dmin * static_cast<float>(m2));
                        __m512i q_lo0, q_lo1, q_hi0, q_hi1;
                        unpack_q5k_chunk_avx512(blk, c, mask_lo, q_lo0, q_lo1, q_hi0, q_hi1);
                        const __m512 w0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q_lo0), vd1, vm1);
                        const __m512 w1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q_lo1), vd1, vm1);
                        const __m512 w2 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q_hi0), vd2, vm2);
                        const __m512 w3 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q_hi1), vd2, vm2);
                        const size_t off = b * 256 + c * 64;
                        for (size_t j = 0; j < BS; ++j) {
                            const float* xp = xs[j] + off;
                            a[j] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp + 0), a[j]);
                            a[j] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), a[j]);
                            a[j] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp + 32), a[j]);
                            a[j] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), a[j]);
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(a[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q5k_bs.template operator()<1>(s); break;
                case 2: run_q5k_bs.template operator()<2>(s); break;
                case 3: run_q5k_bs.template operator()<3>(s); break;
                case 4: run_q5k_bs.template operator()<4>(s); break;
                case 5: run_q5k_bs.template operator()<5>(s); break;
                case 6: run_q5k_bs.template operator()<6>(s); break;
                case 7: run_q5k_bs.template operator()<7>(s); break;
                default: run_q5k_bs.template operator()<8>(s); break;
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

/* AVX-512F + F16C Q5_1 FP32 GEMV (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_avx512(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m512i sixteen32 = _mm512_set1_epi32(16);

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            __m512 acc = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 4 < blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                }
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                const __mmask16 m_lo = static_cast<__mmask16>(qh & 0xFFFFu);
                const __mmask16 m_hi = static_cast<__mmask16>(qh >> 16);
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                const __m512i lo32 = _mm512_cvtepu8_epi32(_mm_and_si128(p, mask_lo));
                const __m512i hi32 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo));
                const __m512 q_lo = _mm512_cvtepi32_ps(_mm512_mask_or_epi32(lo32, m_lo, lo32, sixteen32));
                const __m512 q_hi = _mm512_cvtepi32_ps(_mm512_mask_or_epi32(hi32, m_hi, hi32, sixteen32));
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);
                const __m512 t = _mm512_fmadd_ps(q_hi, x_hi, _mm512_mul_ps(q_lo, x_lo));
                const __m512 xs = _mm512_add_ps(x_lo, x_hi);
                acc = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(row[b].d_f16)),
                    _mm512_fmadd_ps(xs, _mm512_set1_ps(f16_to_f32_f16c_512(row[b].m_f16)), acc));
            }
            out[r] = _mm512_reduce_add_ps(acc);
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

/* Zero-spill compile-time-BS batched AVX-512F+F16C Q5_1 GEMM (ABI 0.10.0). */
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_avx512(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m512i sixteen32 = _mm512_set1_epi32(16);

        auto unpack_q51 = [&](const RawBlockQ5_1& blk, __m512& w_lo, __m512& w_hi) {
            uint32_t qh = 0;
            std::memcpy(&qh, blk.qh, sizeof(uint32_t));
            const __mmask16 m_lo = static_cast<__mmask16>(qh & 0xFFFFu);
            const __mmask16 m_hi = static_cast<__mmask16>(qh >> 16);
            const __m512 vd = _mm512_set1_ps(f16_to_f32_f16c_512(blk.d_f16));
            const __m512 vm = _mm512_set1_ps(f16_to_f32_f16c_512(blk.m_f16));
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m512i lo32 = _mm512_cvtepu8_epi32(_mm_and_si128(p, mask_lo));
            const __m512i hi32 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(p, 4), mask_lo));
            w_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_or_epi32(lo32, m_lo, lo32, sixteen32)), vd, vm);
            w_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mask_or_epi32(hi32, m_hi, hi32, sixteen32)), vd, vm);
        };

        auto run_q51_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) xs[j] = x + (s_base + j) * in_cols;
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ5_1* row = base + r * blocks_per_row;
                __m512 a[BS];
                for (size_t j = 0; j < BS; ++j) a[j] = _mm512_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 4 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                    }
                    __m512 w_lo, w_hi;
                    unpack_q51(row[b], w_lo, w_hi);
                    const size_t off = b * 32;
                    for (size_t j = 0; j < BS; ++j) {
                        a[j] = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[j] + off), a[j]);
                        a[j] = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[j] + off + 16), a[j]);
                    }
                }
                for (size_t j = 0; j < BS; ++j) {
                    out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(a[j]);
                }
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q51_bs.template operator()<1>(s); break;
                case 2: run_q51_bs.template operator()<2>(s); break;
                case 3: run_q51_bs.template operator()<3>(s); break;
                case 4: run_q51_bs.template operator()<4>(s); break;
                case 5: run_q51_bs.template operator()<5>(s); break;
                case 6: run_q51_bs.template operator()<6>(s); break;
                case 7: run_q51_bs.template operator()<7>(s); break;
                default: run_q51_bs.template operator()<8>(s); break;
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

} // extern "C"

#if JXVGPU_HAS_X86_AVX512_TU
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

inline void unpack_q3_k_scales_512(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    uint32_t aux[4];
    std::memcpy(aux, scales, 12);
    const uint32_t tmp = aux[2];
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    uint8_t raw[16];
    std::memcpy(raw, aux, 16);
    for (int i = 0; i < 16; ++i) {
        out_sc[i] = static_cast<int8_t>(static_cast<int32_t>(raw[i]) - 32);
    }
}
} // namespace
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_avx512(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const __m512i mask3 = _mm512_set1_epi32(3);
        const __m512i four32 = _mm512_set1_epi32(4);
        const __m512i zero32 = _mm512_setzero_si512();
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            __m512 acc = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_to_f32_f16c_512(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_512(blk.scales, sc);
                const __m512i hm0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.hmask + 0)));
                const __m512i hm1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.hmask + 16)));
                const float* xb = x + b * 256;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const __m512i qv0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + nh * 32 + 0)));
                    const __m512i qv1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + nh * 32 + 16)));
                    for (size_t grp = 0; grp < 4; ++grp) {
                        const size_t k = nh * 4 + grp;
                        const unsigned int sh = static_cast<unsigned int>(grp * 2);
                        const __m512i mv = _mm512_set1_epi32(static_cast<int>(1u << k));
                        const __mmask16 z0 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hm0, mv), zero32);
                        const __mmask16 z1 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hm1, mv), zero32);
                        const __m512i lo0 = _mm512_and_si512(_mm512_srli_epi32(qv0, sh), mask3);
                        const __m512i lo1 = _mm512_and_si512(_mm512_srli_epi32(qv1, sh), mask3);
                        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(lo0, z0, lo0, four32));
                        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(lo1, z1, lo1, four32));
                        const __m512 dl0 = _mm512_set1_ps(d * static_cast<float>(sc[2 * k + 0]));
                        const __m512 dl1 = _mm512_set1_ps(d * static_cast<float>(sc[2 * k + 1]));
                        acc = _mm512_fmadd_ps(_mm512_mul_ps(q0, dl0), _mm512_loadu_ps(xb + k * 32 + 0), acc);
                        acc = _mm512_fmadd_ps(_mm512_mul_ps(q1, dl1), _mm512_loadu_ps(xb + k * 32 + 16), acc);
                    }
                }
            }
            out[r] = _mm512_reduce_add_ps(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_avx512(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512_TU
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
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const size_t in_cols = blocks_per_row * 256;
        const __m512i mask3 = _mm512_set1_epi32(3);
        const __m512i four32 = _mm512_set1_epi32(4);
        const __m512i zero32 = _mm512_setzero_si512();

        auto run_q3k_bs = [&]<size_t BS>(size_t s_base) {
            const float* xs[BS];
            for (size_t j = 0; j < BS; ++j) xs[j] = x + (s_base + j) * in_cols;
            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ3_K* row = base + r * blocks_per_row;
                __m512 acc[BS];
                for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
                for (size_t b = 0; b < blocks_per_row; ++b) {
                    if (b + 2 < blocks_per_row) _mm_prefetch(reinterpret_cast<const char*>(row + b + 2), _MM_HINT_T0);
                    const RawBlockQ3_K& blk = row[b];
                    const float d = f16_to_f32_f16c_512(blk.d_f16);
                    int8_t sc[16];
                    unpack_q3_k_scales_512(blk.scales, sc);
                    const __m512i hm0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.hmask + 0)));
                    const __m512i hm1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.hmask + 16)));
                    for (size_t nh = 0; nh < 2; ++nh) {
                        const __m512i qv0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + nh * 32 + 0)));
                        const __m512i qv1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + nh * 32 + 16)));
                        for (size_t grp = 0; grp < 4; ++grp) {
                            const size_t k = nh * 4 + grp;
                            const unsigned int sh = static_cast<unsigned int>(grp * 2);
                            const __m512i mv = _mm512_set1_epi32(static_cast<int>(1u << k));
                            const __mmask16 z0 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hm0, mv), zero32);
                            const __mmask16 z1 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hm1, mv), zero32);
                            const __m512i lo0 = _mm512_and_si512(_mm512_srli_epi32(qv0, sh), mask3);
                            const __m512i lo1 = _mm512_and_si512(_mm512_srli_epi32(qv1, sh), mask3);
                            const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_mask_sub_epi32(lo0, z0, lo0, four32)), _mm512_set1_ps(d * static_cast<float>(sc[2 * k + 0])));
                            const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_mask_sub_epi32(lo1, z1, lo1, four32)), _mm512_set1_ps(d * static_cast<float>(sc[2 * k + 1])));
                            const size_t off = b * 256 + k * 32;
                            for (size_t j = 0; j < BS; ++j) {
                                acc[j] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[j] + off + 0), acc[j]);
                                acc[j] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xs[j] + off + 16), acc[j]);
                            }
                        }
                    }
                }
                for (size_t j = 0; j < BS; ++j) out[(s_base + j) * out_stride + r] = _mm512_reduce_add_ps(acc[j]);
            }
        };

        for (size_t s = 0; s < seq_len; s += 8) {
            const size_t bs = std::min<size_t>(8, seq_len - s);
            switch (bs) {
                case 1: run_q3k_bs.template operator()<1>(s); break;
                case 2: run_q3k_bs.template operator()<2>(s); break;
                case 3: run_q3k_bs.template operator()<3>(s); break;
                case 4: run_q3k_bs.template operator()<4>(s); break;
                case 5: run_q3k_bs.template operator()<5>(s); break;
                case 6: run_q3k_bs.template operator()<6>(s); break;
                case 7: run_q3k_bs.template operator()<7>(s); break;
                default: run_q3k_bs.template operator()<8>(s); break;
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
