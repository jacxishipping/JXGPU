// AVX-512 VNNI (vpdpbusd) packed-Q4_0 kernels with 16 output rows held in the zmm lanes.
//
// Isolated into its own translation unit because AVX-512VNNI is not implied by AVX-512F: a
// Skylake-X class host has AVX-512F/BW/DQ/VL but no VNNI, so these symbols may only be called
// after `SimdCapabilities::avx512_vnni` is detected at runtime.
//
// Packed layout (`QuantizedWeightMatrix::into_vnni_packed`), for a matrix of `R = rows/16`
// row-groups and `B` 32-weight blocks per row, total size `rows * B * 18` bytes (unchanged):
//   group (rg, b) occupies 288 bytes:
//     bytes   0..255 : eight 32-byte chunks; chunk c holds, for each of the 16 rows, four
//                      consecutive weights (one nibble per weight, two weights per byte)
//     bytes 256..287 : the 16 f16 block scales stored in lane order
// One `vpdpbusd` then produces partial dots for 16 rows at once against a single broadcast
// 4-byte activation chunk, and the per-row scales apply to whole zmm lanes.
#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JXVGPU_HAS_X86_AVX512VNNI_TU 1
#else
#define JXVGPU_HAS_X86_AVX512VNNI_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_AVX512VNNI_TU

constexpr size_t kRowGroup = 16;
constexpr size_t kBlockGroupBytes = 288;

// dword lane -> row index inside the 16-row group, produced by unpacklo/unpackhi + inserti64x4
constexpr int kLaneRow[16] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15};

// Unpacks 16 rows x 4 nibble-packed weights (32 bytes) into 16 dword lanes, one row per lane.
inline __m512i unpack_chunk(const uint8_t* chunk) noexcept {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(chunk));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_and_si256(a, m0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(a, 4), m0f);
    const __m256i u0 = _mm256_unpacklo_epi8(lo, hi);
    const __m256i u1 = _mm256_unpackhi_epi8(lo, hi);
    return _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
}

inline __m512i act_chunk(const jxvgpu_act_q8_0_block_t* block, int c) noexcept {
    return _mm512_set1_epi32(*reinterpret_cast<const int32_t*>(block->qs + c * 4));
}

// Single-token decode GEMV: 16 output rows per lane group, two blocks per iteration with four
// independent dpbusd chains to hide vpdpbusd latency on a single-stream pass.
inline void gemv_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        __m512 acc = _mm512_setzero_ps();
        size_t b = 0;
        for (; b + 2 <= blocks_per_row; b += 2) {
            const uint8_t* blk0 = base + (rg * blocks_per_row + b) * kBlockGroupBytes;
            const uint8_t* blk1 = blk0 + kBlockGroupBytes;
            __m512i d0a = _mm512_setzero_si512();
            __m512i d0b = _mm512_setzero_si512();
            __m512i d1a = _mm512_setzero_si512();
            __m512i d1b = _mm512_setzero_si512();
            for (int c = 0; c < 4; ++c) {
                const __m512i w0 = unpack_chunk(blk0 + c * 32);
                const __m512i w1 = unpack_chunk(blk1 + c * 32);
                d0a = _mm512_dpbusd_epi32(d0a, w0, act_chunk(&qx[b], c));
                d1a = _mm512_dpbusd_epi32(d1a, w1, act_chunk(&qx[b + 1], c));
            }
            for (int c = 4; c < 8; ++c) {
                const __m512i w0 = unpack_chunk(blk0 + c * 32);
                const __m512i w1 = unpack_chunk(blk1 + c * 32);
                d0b = _mm512_dpbusd_epi32(d0b, w0, act_chunk(&qx[b], c));
                d1b = _mm512_dpbusd_epi32(d1b, w1, act_chunk(&qx[b + 1], c));
            }
            const int sx0 = static_cast<int>(qx[b].sum_q_lo) + static_cast<int>(qx[b].sum_q_hi);
            const int sx1 =
                static_cast<int>(qx[b + 1].sum_q_lo) + static_cast<int>(qx[b + 1].sum_q_hi);
            const __m512i idot0 = _mm512_sub_epi32(
                _mm512_add_epi32(d0a, d0b), _mm512_set1_epi32(8 * sx0));
            const __m512i idot1 = _mm512_sub_epi32(
                _mm512_add_epi32(d1a, d1b), _mm512_set1_epi32(8 * sx1));
            const __m512 dw0 =
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk0 + 256)));
            const __m512 dw1 =
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk1 + 256)));
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot0), _mm512_mul_ps(dw0, _mm512_set1_ps(qx[b].d)), acc);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot1), _mm512_mul_ps(dw1, _mm512_set1_ps(qx[b + 1].d)), acc);
        }
        for (; b < blocks_per_row; ++b) {
            const uint8_t* blk = base + (rg * blocks_per_row + b) * kBlockGroupBytes;
            __m512i idot = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                idot = _mm512_dpbusd_epi32(idot, unpack_chunk(blk + c * 32), act_chunk(&qx[b], c));
            }
            const int sx = static_cast<int>(qx[b].sum_q_lo) + static_cast<int>(qx[b].sum_q_hi);
            idot = _mm512_sub_epi32(idot, _mm512_set1_epi32(8 * sx));
            const __m512 dw =
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 256)));
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot), _mm512_mul_ps(dw, _mm512_set1_ps(qx[b].d)), acc);
        }
        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, acc);
        for (int lane = 0; lane < 16; ++lane) {
            out[rg * kRowGroup + kLaneRow[lane]] = lanes[lane];
        }
    }
}

// Batched prefill GEMM: one unpacked 16-row weight block serves `BS` tokens before moving on, so
// weight bandwidth per token falls by `BS` and the unpack cost is amortised across tokens.
template <size_t BS>
inline void gemm_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = base + (rg * blocks_per_row + b) * kBlockGroupBytes;
            __m512i idot[BS];
            for (size_t j = 0; j < BS; ++j) idot[j] = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                const __m512i w = unpack_chunk(blk + c * 32);
                for (size_t j = 0; j < BS; ++j) {
                    idot[j] = _mm512_dpbusd_epi32(idot[j], w, act_chunk(&qx[j * blocks_per_row + b], c));
                }
            }
            const __m512 dw =
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 256)));
            for (size_t j = 0; j < BS; ++j) {
                const jxvgpu_act_q8_0_block_t* a = &qx[j * blocks_per_row + b];
                const int sx = static_cast<int>(a->sum_q_lo) + static_cast<int>(a->sum_q_hi);
                const __m512i d = _mm512_sub_epi32(idot[j], _mm512_set1_epi32(8 * sx));
                acc[j] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(d), _mm512_mul_ps(dw, _mm512_set1_ps(a->d)), acc[j]);
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int lane = 0; lane < 16; ++lane) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[lane]] = lanes[lane];
            }
        }
    }
}

#endif // JXVGPU_HAS_X86_AVX512VNNI_TU

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 18)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        gemv_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, blocks_per_row);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 18) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const uint8_t*>(w_packed);
        if (seq_len == 1) {
            gemv_impl(base, qx, out, out_rows, blocks_per_row);
            return JXVGPU_STATUS_OK;
        }
        size_t s = 0;
        for (; s + 8 <= seq_len; s += 8) {
            gemm_impl<8>(base, qx + s * blocks_per_row, out + s * out_stride,
                         out_rows, blocks_per_row, out_stride);
        }
        for (; s + 4 <= seq_len; s += 4) {
            gemm_impl<4>(base, qx + s * blocks_per_row, out + s * out_stride,
                         out_rows, blocks_per_row, out_stride);
        }
        for (; s < seq_len; ++s) {
            gemv_impl(base, qx + s * blocks_per_row, out + s * out_stride,
                      out_rows, blocks_per_row);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
