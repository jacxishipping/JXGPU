#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JXVGPU_HAS_X86_AVX512_TU 1
#else
#define JXVGPU_HAS_X86_AVX512_TU 0
#endif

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
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_loadu_ps(b + i);
            _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
        }
        for (; i < len; ++i) {
            out[i] = a[i] + b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a;
    (void)b;
    (void)out;
    (void)len;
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
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_loadu_ps(b + i);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(va, vb));
        }
        for (; i < len; ++i) {
            out[i] = a[i] * b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a;
    (void)b;
    (void)out;
    (void)len;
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

        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, acc0);
        double total = 0.0;
        for (int k = 0; k < 16; ++k) {
            total += static_cast<double>(lanes[k]);
        }
        for (; i < len; ++i) {
            total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a;
    (void)b;
    (void)len;
    (void)out_sum;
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
            const __m512 v = _mm512_loadu_ps(input + i);
            _mm512_storeu_ps(out + i, _mm512_max_ps(v, zero));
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
    (void)input;
    (void)out;
    (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx512_rows(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (m == 0 || k == 0 || n == 0 || row_start >= row_end) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || c == nullptr || row_end > m) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        constexpr size_t TILE_K = 64;
        constexpr size_t TILE_N = 128;

        for (size_t i = row_start; i < row_end; ++i) {
            std::memset(&c[i * n], 0, n * sizeof(float));
        }

        for (size_t kk = 0; kk < k; kk += TILE_K) {
            const size_t k_lim = std::min(kk + TILE_K, k);
            for (size_t jj = 0; jj < n; jj += TILE_N) {
                const size_t j_lim = std::min(jj + TILE_N, n);
                const size_t j_vec_lim = jj + ((j_lim - jj) & ~static_cast<size_t>(15));

                for (size_t i = row_start; i < row_end; ++i) {
                    float* c_row = &c[i * n];
                    const float* a_row = &a[i * k];

                    for (size_t p = kk; p < k_lim; ++p) {
                        const float a_ip = a_row[p];
                        const __m512 va = _mm512_set1_ps(a_ip);
                        const float* b_row = &b[p * n];

                        size_t j = jj;
                        for (; j < j_vec_lim; j += 16) {
                            __m512 vc = _mm512_loadu_ps(c_row + j);
                            const __m512 vb = _mm512_loadu_ps(b_row + j);
                            vc = _mm512_fmadd_ps(va, vb, vc);
                            _mm512_storeu_ps(c_row + j, vc);
                        }
                        for (; j < j_lim; ++j) {
                            c_row[j] += a_ip * b_row[j];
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
    (void)a;
    (void)b;
    (void)c;
    (void)m;
    (void)k;
    (void)n;
    (void)row_start;
    (void)row_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
