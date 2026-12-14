#include "jxvgpu_kernels_abi.h"

#include <algorithm>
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

inline float f16_bits_to_f32_avx2(uint16_t half) noexcept {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((half >> 10) & 0x1fu);
    const uint32_t mant = static_cast<uint32_t>(half & 0x03ffu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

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
    (void)a;
    (void)b;
    (void)out;
    (void)len;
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
    (void)a;
    (void)b;
    (void)out;
    (void)len;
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

        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, acc0);
        double total = 0.0;
        for (int k = 0; k < 8; ++k) {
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
    (void)input;
    (void)out;
    (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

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
    if (m == 0 || k == 0 || n == 0 || row_start >= row_end) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || c_rows == nullptr || row_end > m) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        constexpr size_t TILE_K = 64;
        constexpr size_t TILE_N = 128;
        const size_t local_rows = row_end - row_start;

        std::memset(c_rows, 0, local_rows * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += TILE_K) {
            const size_t k_lim = std::min(kk + TILE_K, k);
            for (size_t jj = 0; jj < n; jj += TILE_N) {
                const size_t j_lim = std::min(jj + TILE_N, n);
                const size_t j_vec_lim = jj + ((j_lim - jj) & ~static_cast<size_t>(7));

                for (size_t i = row_start; i < row_end; ++i) {
                    float* c_row = &c_rows[(i - row_start) * n];
                    const float* a_row = &a[i * k];

                    for (size_t p = kk; p < k_lim; ++p) {
                        const float a_ip = a_row[p];
                        const __m256 va = _mm256_set1_ps(a_ip);
                        const float* b_row = &b[p * n];

                        size_t j = jj;
                        for (; j < j_vec_lim; j += 8) {
                            __m256 vc = _mm256_loadu_ps(c_row + j);
                            const __m256 vb = _mm256_loadu_ps(b_row + j);
                            vc = _mm256_fmadd_ps(va, vb, vc);
                            _mm256_storeu_ps(c_row + j, vc);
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
    (void)c_rows;
    (void)m;
    (void)k;
    (void)n;
    (void)row_start;
    (void)row_end;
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

    try {
        const auto* blocks = static_cast<const RawBlockQ8_0*>(q8_blocks);
        __m256 total_acc = _mm256_setzero_ps();

        for (size_t b = 0; b < num_blocks; ++b) {
            const __m256 vd = _mm256_set1_ps(f16_bits_to_f32_avx2(blocks[b].d_f16));
            const int8_t* qs = blocks[b].qs;
            const float* xb = x + b * 32;

            __m256 b_acc0 = _mm256_setzero_ps();
            __m256 b_acc1 = _mm256_setzero_ps();

            // 4 x 8-wide int8 -> int32 -> float32 FMA
            const __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            const __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));

            const __m256 fq0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
            const __m256 fq1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
            const __m256 fq2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
            const __m256 fq3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));

            b_acc0 = _mm256_fmadd_ps(fq0, _mm256_loadu_ps(xb), b_acc0);
            b_acc1 = _mm256_fmadd_ps(fq1, _mm256_loadu_ps(xb + 8), b_acc1);
            b_acc0 = _mm256_fmadd_ps(fq2, _mm256_loadu_ps(xb + 16), b_acc0);
            b_acc1 = _mm256_fmadd_ps(fq3, _mm256_loadu_ps(xb + 24), b_acc1);

            total_acc = _mm256_fmadd_ps(_mm256_add_ps(b_acc0, b_acc1), vd, total_acc);
        }

        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, total_acc);
        double sum = 0.0;
        for (int i = 0; i < 8; ++i) {
            sum += static_cast<double>(lanes[i]);
        }
        *out_sum = static_cast<float>(sum);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)q8_blocks;
    (void)x;
    (void)num_blocks;
    (void)out_sum;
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

    try {
        const auto* blocks = static_cast<const RawBlockQ4_0*>(q4_blocks);
        const __m128i mask_lo = _mm_set1_epi8(0x0f);
        const __m128i eight = _mm_set1_epi8(8);
        __m256 total_acc = _mm256_setzero_ps();

        for (size_t b = 0; b < num_blocks; ++b) {
            const __m256 vd = _mm256_set1_ps(f16_bits_to_f32_avx2(blocks[b].d_f16));
            const float* xb = x + b * 32;

            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
            const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
            const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);

            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
            const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
            const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

            __m256 b_acc0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
            __m256 b_acc1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xb + 8));
            b_acc0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), b_acc0);
            b_acc1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), b_acc1);

            total_acc = _mm256_fmadd_ps(_mm256_add_ps(b_acc0, b_acc1), vd, total_acc);
        }

        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, total_acc);
        double sum = 0.0;
        for (int i = 0; i < 8; ++i) {
            sum += static_cast<double>(lanes[i]);
        }
        *out_sum = static_cast<float>(sum);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)q4_blocks;
    (void)x;
    (void)num_blocks;
    (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
