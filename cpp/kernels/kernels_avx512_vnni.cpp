#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

/* Dedicated AVX-512 VNNI translation unit (experimental, not dispatched by the runtime).
 *
 * Isolated from kernels_avx512.cpp so `-mavx512vnni` can never let the compiler emit VNNI
 * encodings inside kernels that must also run on AVX-512 hosts *without* VNNI (Skylake-X has
 * AVX-512F/BW/DQ/VL but no VNNI). Entry points are reachable only after
 * `jxvgpu_kernel_avx512_vnni_available()` reports 1 and the runtime detected `avx512vnni`.
 *
 * Why 512-bit `vpdpbusd` here when the 256-bit VNNI decode GEMV measured no gain: the decode GEMV
 * is DRAM-bandwidth-bound (~22-24 GB/s), so instruction count is irrelevant. The batched GEMM is
 * *compute*-bound (64 GFLOPS against a 107 GFLOPS f32 single-thread peak), so collapsing
 * `maddubs_epi16` + `madd_epi16(..., ones)` into one accumulating instruction and doubling the
 * vector width is the lever that matters. Zen 4 does not downclock for AVX-512.
 */
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define JXVGPU_HAS_X86_VNNI_TU 1
#else
#define JXVGPU_HAS_X86_VNNI_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_VNNI_TU

inline float f16_to_f32_vnni(uint16_t half) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(half))));
}

/* Builds a 16-lane scale vector: lanes 0-7 carry `lo`, lanes 8-15 carry `hi`, matching the
 * `vpdpbusd` lane mapping where a 64-byte weight operand covers two 32-weight GGML blocks
 * (block b -> lanes 0-7, block b+1 -> lanes 8-15). */
inline __m512 scale_pair_ps(float lo, float hi) noexcept {
    return _mm512_insertf32x8(
        _mm512_castps256_ps512(_mm256_set1_ps(lo)),
        _mm256_set1_ps(hi),
        1);
}

/* dpbusd takes its first operand as unsigned, so the weight magnitude is produced with
 * `abs_epi8` and the activation is sign-corrected to `-y` exactly where the weight was negative.
 * The product is then bit-identical to the signed scalar `w*y` because no 4-way group sum can
 * saturate int32 for 8-bit inputs. */
inline __m512i dot_u8_i8_vnni(__m512i w_bytes, __m512i y_bytes) noexcept {
    const __m512i magnitudes = _mm512_abs_epi8(w_bytes);
    const __mmask64 negative = _mm512_movepi8_mask(w_bytes);
    const __m512i adjusted = _mm512_mask_sub_epi8(y_bytes, negative, _mm512_setzero_si512(), y_bytes);
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), magnitudes, adjusted);
}

inline float hsum256_ps_vnni(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

#endif

#pragma pack(push, 1)
struct RawBlockQ8_0 {
    uint16_t d_f16;
    int8_t qs[32];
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

/* Batched AVX-512 VNNI `Q8_0 x ActQ8_0` GEMM, 8-wide sequence blocking.
 *
 * The AVX2GEMM this replaces processes 4 sequences per weight pass (`dispatch_bs4`), so a prompt
 * re-reads the full weight matrix seq_len/4 times. Blocking 8 sequences halves that, and one
 * `vpdpbusd` now retires 64 int8 MACs against the two instructions the AVX2 path needs.
 * Integer lane products are exact; results match `jxvgpu_kernel_matmul_q8_0_q8_0_avx2` to within
 * FP32 reassociation error (16-wide lanes reduced once, versus the AVX2 per-block 4-wide sums). */
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni(
    const void* w_q8,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_VNNI_TU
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
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);

        constexpr size_t kMaxBS = 8;
        for (size_t s_base = 0; s_base < seq_len; s_base += kMaxBS) {
            const size_t bs = std::min<size_t>(kMaxBS, seq_len - s_base);
            const jxvgpu_act_q8_0_block_t* qxs[kMaxBS];
            for (size_t j = 0; j < bs; ++j) {
                qxs[j] = qx + (s_base + j) * blocks_per_row;
            }

            for (size_t r = 0; r < out_rows; ++r) {
                const RawBlockQ8_0* row = base + r * blocks_per_row;
                __m512 acc[kMaxBS];
                __m256 acc_tail[kMaxBS];
                for (size_t j = 0; j < bs; ++j) {
                    acc[j] = _mm512_setzero_ps();
                    acc_tail[j] = _mm256_setzero_ps();
                }

                size_t b = 0;
                for (; b + 2 <= blocks_per_row; b += 2) {
                    if (b + 8 < blocks_per_row) {
                        _mm_prefetch(reinterpret_cast<const char*>(row + b + 8), _MM_HINT_T0);
                    }
                    // One 64-byte load covers two consecutive 32-weight blocks.
                    // GGML blocks are 34 bytes (f16 scale + 32 quant bytes), so consecutive `qs`
                    // arrays are NOT contiguous at 64-byte granularity: each half must be loaded
                    // separately and combined.
                    const __m512i wv = _mm512_inserti64x4(
                        _mm512_castsi256_si512(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qs))),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b + 1].qs)),
                        1);
                    const __m512i magnitudes = _mm512_abs_epi8(wv);
                    const __mmask64 negative = _mm512_movepi8_mask(wv);
                    const float dw_lo = f16_to_f32_vnni(row[b].d_f16);
                    const float dw_hi = f16_to_f32_vnni(row[b + 1].d_f16);

                    for (size_t j = 0; j < bs; ++j) {
                        // ActQ8_0 blocks are 40 bytes (f32 scale + 2x i16 + 32 quant bytes).
                        const __m512i yv = _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qxs[j][b].qs))),
                            _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(qxs[j][b + 1].qs)),
                            1);
                        const __m512i adjusted =
                            _mm512_mask_sub_epi8(yv, negative, _mm512_setzero_si512(), yv);
                        const __m512i sums = _mm512_dpbusd_epi32(
                            _mm512_setzero_si512(), magnitudes, adjusted);
                        const __m512 scale = scale_pair_ps(
                            dw_lo * qxs[j][b].d,
                            dw_hi * qxs[j][b + 1].d);
                        acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sums), scale, acc[j]);
                    }
                }
                if (b < blocks_per_row) {
                    // Odd trailing block: 32 weight bytes in the low half of a 512-bit register.
                    const __m256i wv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(row[b].qs));
                    const __m256i magnitudes = _mm256_abs_epi8(wv);
                    const __mmask32 negative = _mm256_movepi8_mask(wv);
                    const float dw = f16_to_f32_vnni(row[b].d_f16);
                    for (size_t j = 0; j < bs; ++j) {
                        const __m256i yv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(qxs[j][b].qs));
                        const __m256i adjusted = _mm256_mask_sub_epi8(
                            yv, negative, _mm256_setzero_si256(), yv);
                        const __m256i sums = _mm256_dpbusd_epi32(
                            _mm256_setzero_si256(), magnitudes, adjusted);
                        acc_tail[j] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(sums),
                            _mm256_set1_ps(dw * qxs[j][b].d),
                            acc_tail[j]);
                    }
                }

                for (size_t j = 0; j < bs; ++j) {
                    out[(s_base + j) * out_stride + r] =
                        _mm512_reduce_add_ps(acc[j]) + hsum256_ps_vnni(acc_tail[j]);
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
