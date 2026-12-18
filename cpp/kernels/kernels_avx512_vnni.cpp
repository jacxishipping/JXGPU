#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

/* Dedicated AVX-512 VNNI translation unit (ABI 0.12.0).
 *
 * Kept separate from kernels_avx512.cpp so that `-mavx512vnni` can never let the compiler emit
 * VNNI encodings inside kernels that legitimately run on AVX-512 hosts *without* VNNI
 * (e.g. Skylake-X, which has AVX-512F/BW/DQ/VL but no VNNI). Every entry point in this file is
 * reachable only after `jxvgpu_kernel_avx512_vnni_available()` reports 1 *and* the runtime
 * detected `avx512vnni`.
 *
 * VNNI is emitted on 256-bit vectors (`_mm256_dpbusd_epi32`) to preserve the project's
 * "no 512-bit downclocking on the decode path" policy while still collapsing the classic
 * `maddubs_epi16` + `madd_epi16(..., ones)` pair into one accumulating instruction.
 */
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define JXVGPU_HAS_X86_VNNI_TU 1
#else
#define JXVGPU_HAS_X86_VNNI_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_VNNI_TU

inline float f16_to_f32_f16c_vnni(uint16_t half) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(half))));
}

inline float hsum256_ps_vnni(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline float hsum128_ps_vnni(__m128 v) noexcept {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

/* Signed x signed int8 lane dot product accumulated into int32 lanes.
 * VNNI multiplies the first operand as *unsigned*, so the weight magnitude is produced with
 * `sign_epi8(w, w)` and the activation is sign-corrected with `sign_epi8(y, w)`. This yields
 * exactly the same int32 lanes as `madd_epi16(maddubs_epi16(...), ones)` because no pair product
 * can saturate the int16 intermediate for 8-bit inputs. */
inline __m256i dot_i8x4_vnni(__m256i w_bytes, __m256i y_bytes) noexcept {
    return _mm256_dpbusd_epi32(
        _mm256_setzero_si256(),
        _mm256_sign_epi8(w_bytes, w_bytes),
        _mm256_sign_epi8(y_bytes, w_bytes));
}

/* Unsigned-nibble x signed int8 lane dot product accumulated into int32 lanes (Q4_0 path: the
 * unpacked nibbles are genuinely 0..15, so no sign fix-up is required). */
inline __m256i dot_u8x4_vnni(__m256i q_bytes, __m256i y_bytes) noexcept {
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_bytes, y_bytes);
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

int32_t jxvgpu_kernel_avx512_vnni_available(void) {
#if JXVGPU_HAS_X86_VNNI_TU
    return 1;
#else
    return 0;
#endif
}

/* Strictly-linear 1-row, 4-block-unrolled, 256-bit AVX-512 VNNI Q8_0 x ActQ8_0 GEMV.
 * Bit-identical to `jxvgpu_kernel_matvec_q8_0_q8_0_avx2`: same per-block integer dot products,
 * same FP32 scale-and-accumulate order. */
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_avx512_vnni(
    const void* w_q8,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_VNNI_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);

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

                const __m256i s0 = dot_i8x4_vnni(w0, y0);
                const __m256i s1 = dot_i8x4_vnni(w1, y1);
                const __m256i s2 = dot_i8x4_vnni(w2, y2);
                const __m256i s3 = dot_i8x4_vnni(w3, y3);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc1);
            }
            float sum = hsum256_ps_vnni(_mm256_add_ps(acc0, acc1));
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qs));
                const __m256i s32 = dot_i8x4_vnni(qw, yx);
                sum += f16_to_f32_f16c_vnni(row[b].d_f16) * dx_arr[b]
                     * hsum256_ps_vnni(_mm256_cvtepi32_ps(s32));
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

/* Strictly-linear 1-row, 4-block-unrolled, 256-bit AVX-512 VNNI Q4_0 x ActQ8_0 GEMV.
 * Bit-identical to `jxvgpu_kernel_matvec_q4_0_q8_0_avx2`. */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_avx512_vnni(
    const void* w_q4,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_VNNI_TU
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

                const __m256i s0 = dot_u8x4_vnni(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 0].qs)));
                const __m256i s1 = dot_u8x4_vnni(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 1].qs)));
                const __m256i s2 = dot_u8x4_vnni(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 2].qs)));
                const __m256i s3 = dot_u8x4_vnni(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b + 3].qs)));

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_permute_ps(sc_b, 0x00), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_permute_ps(sc_b, 0x55), acc1);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_permute_ps(sc_b, 0xAA), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_permute_ps(sc_b, 0xFF), acc1);
            }
            float sum = hsum256_ps_vnni(_mm256_add_ps(acc0, acc1)) + hsum128_ps_vnni(bacc);
            for (; b < blocks_per_row; ++b) {
                const __m256i yx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[b].qs));
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
                const __m256i q = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1), mask_0f);
                const float dw = f16_to_f32_f16c_vnni(row[b].d_f16);
                sum += dw * (dx_arr[b] * hsum256_ps_vnni(_mm256_cvtepi32_ps(dot_u8x4_vnni(q, yx)))
                             + neg8_bias[b]);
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

} // extern "C"
