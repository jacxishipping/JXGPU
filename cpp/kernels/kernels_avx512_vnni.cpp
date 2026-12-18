// AVX-512 VNNI (vpdpbusd) packed-quantized kernels with 16 output rows held in the zmm lanes.
//
// Isolated into its own translation unit because AVX-512VNNI is not implied by AVX-512F: a
// Skylake-X class host has AVX-512F/BW/DQ/VL but no VNNI, so these symbols may only be called
// after `SimdCapabilities::avx512_vnni` is detected at runtime.
//
// Every packed layout groups 16 output rows into one lane group (`kLaneRow` maps zmm dword lane
// -> row index; the shuffle in `unpack_q4_chunk` produces this order). Per-row scales are stored
// in the same lane order so one `vcvtph2ps` yields the full 16-lane scale vector.
//
//   Q4_0  (288 B per (row-group, 32-weight block)): 8x32 B nibble chunks + 16 f16 scales
//   Q5_0  (352 B per (row-group, 32-weight block)): 8x32 B nibble chunks + 8x8 B high-bit masks
//                                                    + 16 f16 scales
//   Q8_0  (544 B per (row-group, 32-weight block)): 8x64 B signed-byte chunks (sign-flipped)
//                                                    + 16 f16 scales
//   Q4_K  (2368 B per (row-group, 256-weight super-block)): 8 sub-blocks x 8x32 B nibble chunks
//         + 16 f16 d + 16 f16 dmin + 8x16 u8 scales + 8x16 u8 mins
#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JXVGPU_HAS_X86_AVX512VNNI_TU 1
#else
#define JXVGPU_HAS_X86_AVX512VNNI_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_AVX512VNNI_TU

constexpr size_t kRowGroup = 16;
// zmm dword lane -> output row inside the 16-row group.
constexpr int kLaneRow[16] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15};

constexpr size_t kQ4_0BlockBytes = 288;
constexpr size_t kQ5_0BlockBytes = 352;
constexpr size_t kQ5_1BlockBytes = 384;
constexpr size_t kQ8_0BlockBytes = 544;
constexpr size_t kQ4KSuperBytes = 2368;
constexpr size_t kQ4KChunkBytes = 2048;
constexpr size_t kQ4KMetaOffset = 2048;
constexpr size_t kQ6KSuperBytes = 3360;
constexpr size_t kQ6KGroupBytes = 416;
constexpr size_t kQ6KDOffset = 3328;
constexpr size_t kQ5KSuperBytes = 2880;
constexpr size_t kQ5KQhOffset = 2048;
constexpr size_t kQ5KDOffset = 2560;
constexpr size_t kQ5KDminOffset = 2592;
constexpr size_t kQ5KScaleOffset = 2624;
constexpr size_t kQ5KMinOffset = 2752;
constexpr size_t kQ3KSuperBytes = 1824;
constexpr size_t kQ3KQhOffset = 1024;
constexpr size_t kQ3KScaleOffset = 1536;
constexpr size_t kQ3KDOffset = 1792;

// Reverses the Q4_0-style nibble shuffle: 32 bytes (16 rows x 2 packed-nibble bytes, 4 weights
// per row) -> 64 bytes (16 dwords, one row per dword, weights 0..15 in order).
inline __m512i unpack_q4_chunk(const uint8_t* chunk) noexcept {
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

// 16 f16 values -> 16 f32 lanes (vcvtph2ps zmm, AVX-512F).
inline __m512 f16x16_to_f32(const uint8_t* p) noexcept {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}

inline int block_sum(const jxvgpu_act_q8_0_block_t* a) noexcept {
    return static_cast<int>(a->sum_q_lo) + static_cast<int>(a->sum_q_hi);
}

inline void store_lane_row(float* out, size_t rg, __m512 acc) noexcept {
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, acc);
    for (int l = 0; l < 16; ++l) {
        out[rg * kRowGroup + kLaneRow[l]] = lanes[l];
    }
}

// Q8_0 chunks are stored in natural row order, so zmm lane l is output row l.
inline void store_row_order(float* out, size_t rg, __m512 acc) noexcept {
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, acc);
    for (int l = 0; l < 16; ++l) {
        out[rg * kRowGroup + l] = lanes[l];
    }
}

// ---------------------------------------------------------------------------------------------
// Q4_0
// ---------------------------------------------------------------------------------------------

inline void gemv_q4_0_impl(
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
            const uint8_t* blk0 = base + (rg * blocks_per_row + b) * kQ4_0BlockBytes;
            const uint8_t* blk1 = blk0 + kQ4_0BlockBytes;
            __m512i d0a = _mm512_setzero_si512();
            __m512i d0b = _mm512_setzero_si512();
            __m512i d1a = _mm512_setzero_si512();
            __m512i d1b = _mm512_setzero_si512();
            for (int c = 0; c < 4; ++c) {
                d0a = _mm512_dpbusd_epi32(d0a, unpack_q4_chunk(blk0 + c * 32), act_chunk(&qx[b], c));
                d1a = _mm512_dpbusd_epi32(d1a, unpack_q4_chunk(blk1 + c * 32), act_chunk(&qx[b + 1], c));
            }
            for (int c = 4; c < 8; ++c) {
                d0b = _mm512_dpbusd_epi32(d0b, unpack_q4_chunk(blk0 + c * 32), act_chunk(&qx[b], c));
                d1b = _mm512_dpbusd_epi32(d1b, unpack_q4_chunk(blk1 + c * 32), act_chunk(&qx[b + 1], c));
            }
            const int sx0 = block_sum(&qx[b]);
            const int sx1 = block_sum(&qx[b + 1]);
            const __m512i idot0 = _mm512_sub_epi32(
                _mm512_add_epi32(d0a, d0b), _mm512_set1_epi32(8 * sx0));
            const __m512i idot1 = _mm512_sub_epi32(
                _mm512_add_epi32(d1a, d1b), _mm512_set1_epi32(8 * sx1));
            const __m512 dw0 = f16x16_to_f32(blk0 + 256);
            const __m512 dw1 = f16x16_to_f32(blk1 + 256);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot0), _mm512_mul_ps(dw0, _mm512_set1_ps(qx[b].d)), acc);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot1), _mm512_mul_ps(dw1, _mm512_set1_ps(qx[b + 1].d)), acc);
        }
        for (; b < blocks_per_row; ++b) {
            const uint8_t* blk = base + (rg * blocks_per_row + b) * kQ4_0BlockBytes;
            __m512i idot = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                idot = _mm512_dpbusd_epi32(idot, unpack_q4_chunk(blk + c * 32), act_chunk(&qx[b], c));
            }
            idot = _mm512_sub_epi32(idot, _mm512_set1_epi32(8 * block_sum(&qx[b])));
            const __m512 dw = f16x16_to_f32(blk + 256);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot), _mm512_mul_ps(dw, _mm512_set1_ps(qx[b].d)), acc);
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q4_0_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * blocks_per_row * kQ4_0BlockBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = grp + b * kQ4_0BlockBytes;
            const __m512 dw = f16x16_to_f32(blk + 256);
            __m512i idot[BS];
            for (size_t j = 0; j < BS; ++j) idot[j] = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                const __m512i w = unpack_q4_chunk(blk + c * 32);
                for (size_t j = 0; j < BS; ++j) {
                    idot[j] = _mm512_dpbusd_epi32(
                        idot[j], w, act_chunk(&qx[j * blocks_per_row + b], c));
                }
            }
            for (size_t j = 0; j < BS; ++j) {
                const jxvgpu_act_q8_0_block_t* a = &qx[j * blocks_per_row + b];
                const __m512i d =
                    _mm512_sub_epi32(idot[j], _mm512_set1_epi32(8 * block_sum(a)));
                acc[j] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(d), _mm512_mul_ps(dw, _mm512_set1_ps(a->d)), acc[j]);
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q5_0: nibble chunks with the high bit supplied as a per-chunk 64-bit mask (byte-granular).
// ---------------------------------------------------------------------------------------------

inline __m512i unpack_q5_chunk(const uint8_t* blk, int c) noexcept {
    __m512i w = unpack_q4_chunk(blk + c * 32);
    const __mmask64 mask = *reinterpret_cast<const uint64_t*>(blk + 256 + c * 8);
    // weight = nibble + 16*hib => add 16 only where the high bit is set.
    return _mm512_mask_add_epi8(w, mask, w, _mm512_set1_epi8(16));
}

inline void gemv_q5_0_impl(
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
            const uint8_t* blk0 = base + (rg * blocks_per_row + b) * kQ5_0BlockBytes;
            const uint8_t* blk1 = blk0 + kQ5_0BlockBytes;
            __m512i d0a = _mm512_setzero_si512();
            __m512i d0b = _mm512_setzero_si512();
            __m512i d1a = _mm512_setzero_si512();
            __m512i d1b = _mm512_setzero_si512();
            for (int c = 0; c < 4; ++c) {
                d0a = _mm512_dpbusd_epi32(d0a, unpack_q5_chunk(blk0, c), act_chunk(&qx[b], c));
                d1a = _mm512_dpbusd_epi32(d1a, unpack_q5_chunk(blk1, c), act_chunk(&qx[b + 1], c));
            }
            for (int c = 4; c < 8; ++c) {
                d0b = _mm512_dpbusd_epi32(d0b, unpack_q5_chunk(blk0, c), act_chunk(&qx[b], c));
                d1b = _mm512_dpbusd_epi32(d1b, unpack_q5_chunk(blk1, c), act_chunk(&qx[b + 1], c));
            }
            const __m512i idot0 = _mm512_sub_epi32(
                _mm512_add_epi32(d0a, d0b), _mm512_set1_epi32(16 * block_sum(&qx[b])));
            const __m512i idot1 = _mm512_sub_epi32(
                _mm512_add_epi32(d1a, d1b), _mm512_set1_epi32(16 * block_sum(&qx[b + 1])));
            const __m512 dw0 = f16x16_to_f32(blk0 + 320);
            const __m512 dw1 = f16x16_to_f32(blk1 + 320);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot0), _mm512_mul_ps(dw0, _mm512_set1_ps(qx[b].d)), acc);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot1), _mm512_mul_ps(dw1, _mm512_set1_ps(qx[b + 1].d)), acc);
        }
        for (; b < blocks_per_row; ++b) {
            const uint8_t* blk = base + (rg * blocks_per_row + b) * kQ5_0BlockBytes;
            __m512i idot = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                idot = _mm512_dpbusd_epi32(idot, unpack_q5_chunk(blk, c), act_chunk(&qx[b], c));
            }
            idot = _mm512_sub_epi32(idot, _mm512_set1_epi32(16 * block_sum(&qx[b])));
            const __m512 dw = f16x16_to_f32(blk + 320);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot), _mm512_mul_ps(dw, _mm512_set1_ps(qx[b].d)), acc);
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q5_0_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * blocks_per_row * kQ5_0BlockBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = grp + b * kQ5_0BlockBytes;
            const __m512 dw = f16x16_to_f32(blk + 320);
            __m512i idot[BS];
            for (size_t j = 0; j < BS; ++j) idot[j] = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                const __m512i w = unpack_q5_chunk(blk, c);
                for (size_t j = 0; j < BS; ++j) {
                    idot[j] = _mm512_dpbusd_epi32(
                        idot[j], w, act_chunk(&qx[j * blocks_per_row + b], c));
                }
            }
            for (size_t j = 0; j < BS; ++j) {
                const jxvgpu_act_q8_0_block_t* a = &qx[j * blocks_per_row + b];
                const __m512i d =
                    _mm512_sub_epi32(idot[j], _mm512_set1_epi32(16 * block_sum(a)));
                acc[j] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(d), _mm512_mul_ps(dw, _mm512_set1_ps(a->d)), acc[j]);
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q5_1: like Q5_0 but with a per-row min (m) and unsigned weights 0..31: q*d + m.
// Packed block (384 B, same total as 16 raw 24 B blocks): 256 B nibble chunks (8x32 B),
// 64 B high-bit masks (8x8 B), 16 f16 d, 16 f16 m.
// ---------------------------------------------------------------------------------------------

inline void gemv_q5_1_impl(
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
            const uint8_t* blk0 = base + (rg * blocks_per_row + b) * kQ5_1BlockBytes;
            const uint8_t* blk1 = blk0 + kQ5_1BlockBytes;
            __m512i d0a = _mm512_setzero_si512();
            __m512i d0b = _mm512_setzero_si512();
            __m512i d1a = _mm512_setzero_si512();
            __m512i d1b = _mm512_setzero_si512();
            for (int c = 0; c < 4; ++c) {
                d0a = _mm512_dpbusd_epi32(d0a, unpack_q5_chunk(blk0, c), act_chunk(&qx[b], c));
                d1a = _mm512_dpbusd_epi32(d1a, unpack_q5_chunk(blk1, c), act_chunk(&qx[b + 1], c));
            }
            for (int c = 4; c < 8; ++c) {
                d0b = _mm512_dpbusd_epi32(d0b, unpack_q5_chunk(blk0, c), act_chunk(&qx[b], c));
                d1b = _mm512_dpbusd_epi32(d1b, unpack_q5_chunk(blk1, c), act_chunk(&qx[b + 1], c));
            }
            const __m512 dw0 = f16x16_to_f32(blk0 + 320);
            const __m512 dw1 = f16x16_to_f32(blk1 + 320);
            const __m512 mw0 = f16x16_to_f32(blk0 + 352);
            const __m512 mw1 = f16x16_to_f32(blk1 + 352);
            const float dx0 = qx[b].d;
            const float dx1 = qx[b + 1].d;
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_add_epi32(d0a, d0b)),
                _mm512_mul_ps(dw0, _mm512_set1_ps(dx0)), acc);
            acc = _mm512_fmadd_ps(
                mw0, _mm512_set1_ps(dx0 * static_cast<float>(block_sum(&qx[b]))), acc);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(_mm512_add_epi32(d1a, d1b)),
                _mm512_mul_ps(dw1, _mm512_set1_ps(dx1)), acc);
            acc = _mm512_fmadd_ps(
                mw1, _mm512_set1_ps(dx1 * static_cast<float>(block_sum(&qx[b + 1]))), acc);
        }
        for (; b < blocks_per_row; ++b) {
            const uint8_t* blk = base + (rg * blocks_per_row + b) * kQ5_1BlockBytes;
            __m512i idot = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                idot = _mm512_dpbusd_epi32(idot, unpack_q5_chunk(blk, c), act_chunk(&qx[b], c));
            }
            const __m512 dw = f16x16_to_f32(blk + 320);
            const __m512 mw = f16x16_to_f32(blk + 352);
            const float dx = qx[b].d;
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot), _mm512_mul_ps(dw, _mm512_set1_ps(dx)), acc);
            acc = _mm512_fmadd_ps(
                mw, _mm512_set1_ps(dx * static_cast<float>(block_sum(&qx[b]))), acc);
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q5_1_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * blocks_per_row * kQ5_1BlockBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = grp + b * kQ5_1BlockBytes;
            const __m512 dw = f16x16_to_f32(blk + 320);
            const __m512 mw = f16x16_to_f32(blk + 352);
            __m512i idot[BS];
            for (size_t j = 0; j < BS; ++j) idot[j] = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                const __m512i w = unpack_q5_chunk(blk, c);
                for (size_t j = 0; j < BS; ++j) {
                    idot[j] = _mm512_dpbusd_epi32(
                        idot[j], w, act_chunk(&qx[j * blocks_per_row + b], c));
                }
            }
            for (size_t j = 0; j < BS; ++j) {
                const jxvgpu_act_q8_0_block_t* a = &qx[j * blocks_per_row + b];
                const float dx = a->d;
                acc[j] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(idot[j]), _mm512_mul_ps(dw, _mm512_set1_ps(dx)), acc[j]);
                acc[j] = _mm512_fmadd_ps(
                    mw, _mm512_set1_ps(dx * static_cast<float>(block_sum(a))), acc[j]);
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q8_0: signed bytes stored sign-flipped (unsigned = value + 128) in 64-byte lane-ordered chunks.
// ---------------------------------------------------------------------------------------------

inline void gemv_q8_0_impl(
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
            const uint8_t* blk0 = base + (rg * blocks_per_row + b) * kQ8_0BlockBytes;
            const uint8_t* blk1 = blk0 + kQ8_0BlockBytes;
            __m512i d0a = _mm512_setzero_si512();
            __m512i d0b = _mm512_setzero_si512();
            __m512i d1a = _mm512_setzero_si512();
            __m512i d1b = _mm512_setzero_si512();
            for (int c = 0; c < 4; ++c) {
                const __m512i w0 =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(blk0 + c * 64));
                const __m512i w1 =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(blk1 + c * 64));
                d0a = _mm512_dpbusd_epi32(d0a, w0, act_chunk(&qx[b], c));
                d1a = _mm512_dpbusd_epi32(d1a, w1, act_chunk(&qx[b + 1], c));
            }
            for (int c = 4; c < 8; ++c) {
                const __m512i w0 =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(blk0 + c * 64));
                const __m512i w1 =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(blk1 + c * 64));
                d0b = _mm512_dpbusd_epi32(d0b, w0, act_chunk(&qx[b], c));
                d1b = _mm512_dpbusd_epi32(d1b, w1, act_chunk(&qx[b + 1], c));
            }
            const __m512i idot0 = _mm512_sub_epi32(
                _mm512_add_epi32(d0a, d0b), _mm512_set1_epi32(128 * block_sum(&qx[b])));
            const __m512i idot1 = _mm512_sub_epi32(
                _mm512_add_epi32(d1a, d1b), _mm512_set1_epi32(128 * block_sum(&qx[b + 1])));
            const __m512 dw0 = f16x16_to_f32(blk0 + 512);
            const __m512 dw1 = f16x16_to_f32(blk1 + 512);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot0), _mm512_mul_ps(dw0, _mm512_set1_ps(qx[b].d)), acc);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot1), _mm512_mul_ps(dw1, _mm512_set1_ps(qx[b + 1].d)), acc);
        }
        for (; b < blocks_per_row; ++b) {
            const uint8_t* blk = base + (rg * blocks_per_row + b) * kQ8_0BlockBytes;
            __m512i idot = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                const __m512i w =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(blk + c * 64));
                idot = _mm512_dpbusd_epi32(idot, w, act_chunk(&qx[b], c));
            }
            idot = _mm512_sub_epi32(idot, _mm512_set1_epi32(128 * block_sum(&qx[b])));
            const __m512 dw = f16x16_to_f32(blk + 512);
            acc = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(idot), _mm512_mul_ps(dw, _mm512_set1_ps(qx[b].d)), acc);
        }
        store_row_order(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q8_0_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * blocks_per_row * kQ8_0BlockBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = grp + b * kQ8_0BlockBytes;
            const __m512 dw = f16x16_to_f32(blk + 512);
            __m512i idot[BS];
            for (size_t j = 0; j < BS; ++j) idot[j] = _mm512_setzero_si512();
            for (int c = 0; c < 8; ++c) {
                const __m512i w =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(blk + c * 64));
                for (size_t j = 0; j < BS; ++j) {
                    idot[j] = _mm512_dpbusd_epi32(
                        idot[j], w, act_chunk(&qx[j * blocks_per_row + b], c));
                }
            }
            for (size_t j = 0; j < BS; ++j) {
                const jxvgpu_act_q8_0_block_t* a = &qx[j * blocks_per_row + b];
                const __m512i d =
                    _mm512_sub_epi32(idot[j], _mm512_set1_epi32(128 * block_sum(a)));
                acc[j] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(d), _mm512_mul_ps(dw, _mm512_set1_ps(a->d)), acc[j]);
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + l] = lanes[l];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q4_K: 256-weight super-blocks with 8 sub-blocks of 32 weights (scale + min per sub-block).
// ---------------------------------------------------------------------------------------------

inline void q4k_sub_dots(
    const uint8_t* chunks,
    const jxvgpu_act_q8_0_block_t* a,
    __m512i& d0,
    __m512i& d1
) noexcept {
    for (int c = 0; c < 4; ++c) {
        d0 = _mm512_dpbusd_epi32(d0, unpack_q4_chunk(chunks + c * 32), act_chunk(a, c));
    }
    for (int c = 4; c < 8; ++c) {
        d1 = _mm512_dpbusd_epi32(d1, unpack_q4_chunk(chunks + c * 32), act_chunk(a, c));
    }
}

inline void gemv_q4_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        __m512 acc = _mm512_setzero_ps();
        const uint8_t* grp = base + rg * superblocks_per_row * kQ4KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ4KSuperBytes;
            const __m512 dvec = f16x16_to_f32(blk + kQ4KMetaOffset);
            const __m512 dminvec = f16x16_to_f32(blk + kQ4KMetaOffset + 32);
            size_t s = 0;
            for (; s + 2 <= 8; s += 2) {
                const jxvgpu_act_q8_0_block_t* a0 = &qx[sb * 8 + s];
                const jxvgpu_act_q8_0_block_t* a1 = &qx[sb * 8 + s + 1];
                __m512i d00 = _mm512_setzero_si512();
                __m512i d01 = _mm512_setzero_si512();
                __m512i d10 = _mm512_setzero_si512();
                __m512i d11 = _mm512_setzero_si512();
                // Interleave the two sub-blocks' chunk loops for four independent dpbusd chains.
                for (int c = 0; c < 4; ++c) {
                    d00 = _mm512_dpbusd_epi32(
                        d00, unpack_q4_chunk(blk + (s * 8 + c) * 32), act_chunk(a0, c));
                    d10 = _mm512_dpbusd_epi32(
                        d10, unpack_q4_chunk(blk + ((s + 1) * 8 + c) * 32), act_chunk(a1, c));
                }
                for (int c = 4; c < 8; ++c) {
                    d01 = _mm512_dpbusd_epi32(
                        d01, unpack_q4_chunk(blk + (s * 8 + c) * 32), act_chunk(a0, c));
                    d11 = _mm512_dpbusd_epi32(
                        d11, unpack_q4_chunk(blk + ((s + 1) * 8 + c) * 32), act_chunk(a1, c));
                }
                const __m512 sc0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2112 + s * 16))));
                const __m512 mn0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2240 + s * 16))));
                const __m512 sc1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2112 + (s + 1) * 16))));
                const __m512 mn1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2240 + (s + 1) * 16))));
                const float dx0 = a0->d;
                const float dx1 = a1->d;
                const float sx0 = dx0 * static_cast<float>(block_sum(a0));
                const float sx1 = dx1 * static_cast<float>(block_sum(a1));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_add_epi32(d00, d01)),
                    _mm512_mul_ps(_mm512_mul_ps(dvec, sc0), _mm512_set1_ps(dx0)),
                    acc);
                acc = _mm512_sub_ps(
                    acc, _mm512_mul_ps(_mm512_mul_ps(dminvec, mn0), _mm512_set1_ps(sx0)));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_add_epi32(d10, d11)),
                    _mm512_mul_ps(_mm512_mul_ps(dvec, sc1), _mm512_set1_ps(dx1)),
                    acc);
                acc = _mm512_sub_ps(
                    acc, _mm512_mul_ps(_mm512_mul_ps(dminvec, mn1), _mm512_set1_ps(sx1)));
            }
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q4_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const size_t act_per_row = superblocks_per_row * 8;
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * superblocks_per_row * kQ4KSuperBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ4KSuperBytes;
            const __m512 dvec = f16x16_to_f32(blk + kQ4KMetaOffset);
            const __m512 dminvec = f16x16_to_f32(blk + kQ4KMetaOffset + 32);
            for (size_t s = 0; s < 8; ++s) {
                const uint8_t* chunks = blk + s * 8 * 32;
                __m512i idot[BS];
                for (size_t j = 0; j < BS; ++j) idot[j] = _mm512_setzero_si512();
                for (int c = 0; c < 8; ++c) {
                    const __m512i w = unpack_q4_chunk(chunks + c * 32);
                    for (size_t j = 0; j < BS; ++j) {
                        idot[j] = _mm512_dpbusd_epi32(
                            idot[j], w, act_chunk(&qx[j * act_per_row + sb * 8 + s], c));
                    }
                }
                const __m512 scf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2112 + s * 16))));
                const __m512 mnf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2240 + s * 16))));
                const __m512 dsc = _mm512_mul_ps(dvec, scf);
                const __m512 dmn = _mm512_mul_ps(dminvec, mnf);
                for (size_t j = 0; j < BS; ++j) {
                    const jxvgpu_act_q8_0_block_t* a = &qx[j * act_per_row + sb * 8 + s];
                    const float dx = a->d;
                    acc[j] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(idot[j]), _mm512_mul_ps(dsc, _mm512_set1_ps(dx)),
                        acc[j]);
                    acc[j] = _mm512_sub_ps(
                        acc[j], _mm512_mul_ps(dmn, _mm512_set1_ps(dx * static_cast<float>(block_sum(a)))));
                }
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}


// ---------------------------------------------------------------------------------------------
// Repack helpers (row-major GGML blocks -> rows-in-lanes packed layout), used at model load.
// ---------------------------------------------------------------------------------------------

// Packs 16 rows of one block into the 8x32-byte nibble chunk layout at `dst`.
// `rows[r]` points at the row's quantized bytes for this block.
// kind 0: Q4_0/Q5_0 qs (16 bytes, low nibble = weight 0..15, high = 16..31);
// kind 1: Q4_K even sub-block (32 bytes, low nibbles); kind 2: Q4_K odd sub-block (high nibbles).
inline __m512i pack_pairs_512(__m512i x, __m512i mask_even, __m512i mask_odd) noexcept {
    const __m512i ev = _mm512_shuffle_epi8(x, mask_even);
    const __m512i od = _mm512_shuffle_epi8(x, mask_odd);
    return _mm512_or_si512(ev, _mm512_slli_epi16(od, 4));
}

inline __m512i load4_lanes(__m128i a0, __m128i a1, __m128i a2, __m128i a3) noexcept {
    __m512i z = _mm512_castsi128_si512(a0);
    z = _mm512_inserti32x4(z, a1, 1);
    z = _mm512_inserti32x4(z, a2, 2);
    z = _mm512_inserti32x4(z, a3, 3);
    return z;
}

inline void pack_nibble_block_16(const uint8_t* const rows[16], uint8_t* dst, int kind) noexcept {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i mask_even = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1));
    const __m512i mask_odd = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1));
    alignas(64) static const int16_t kBaseIdx[32] = {
        0, 8, 16, 24, 32, 40, 48, 56,
        0, 8, 16, 24, 32, 40, 48, 56,
        0, 8, 16, 24, 32, 40, 48, 56,
        0, 8, 16, 24, 32, 40, 48, 56};
    const __m512i base_idx = _mm512_load_si512(reinterpret_cast<const void*>(kBaseIdx));
    __m512i z[4];
    for (int g = 0; g < 4; ++g) {
        if (kind == 0) {
            const __m512i v = load4_lanes(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 0])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 1])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 2])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 3])));
            const __m512i lo = _mm512_and_si512(v, m0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f);
            const __m512i lo_pk = pack_pairs_512(lo, mask_even, mask_odd);
            const __m512i hi_pk = pack_pairs_512(hi, mask_even, mask_odd);
            z[g] = _mm512_or_si512(lo_pk, _mm512_bslli_epi128(hi_pk, 8));
        } else {
            const __m512i va = load4_lanes(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 0])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 1])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 2])),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 3])));
            const __m512i vb = load4_lanes(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 0] + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 1] + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 2] + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[4 * g + 3] + 16)));
            __m512i na;
            __m512i nb;
            if (kind == 1) {
                na = _mm512_and_si512(va, m0f);
                nb = _mm512_and_si512(vb, m0f);
            } else {
                na = _mm512_and_si512(_mm512_srli_epi16(va, 4), m0f);
                nb = _mm512_and_si512(_mm512_srli_epi16(vb, 4), m0f);
            }
            const __m512i pk_a = pack_pairs_512(na, mask_even, mask_odd);
            const __m512i pk_b = pack_pairs_512(nb, mask_even, mask_odd);
            z[g] = _mm512_or_si512(pk_a, _mm512_bslli_epi128(pk_b, 8));
        }
    }
    for (int c = 0; c < 8; ++c) {
        const __m512i idx = _mm512_add_epi16(base_idx, _mm512_set1_epi16(static_cast<short>(c)));
        const __m512i r01 = _mm512_permutex2var_epi16(z[0], idx, z[1]);
        const __m512i r23 = _mm512_permutex2var_epi16(z[2], idx, z[3]);
        const __m256i ch = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm512_castsi512_si128(r01)),
            _mm512_castsi512_si128(r23), 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c * 32), ch);
    }
}

inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}


// ---------------------------------------------------------------------------------------------
// Q6_K: 256-weight super-blocks, 8 groups of 32 weights (two 16-weight sub-blocks each).
// Packed group (416 B): 8x32 B nibble chunks + 8x16 B high-2-bit masks (lane order, byte =
// h0 | h1<<2 | h2<<4 | h3<<6 for the chunk's four weights per row) + 2x16 B i8 scales.
// The 256-weight super-block ends with 16 f16 d values in lane order (offset 3328).
// ---------------------------------------------------------------------------------------------

inline __m512i expand_high2_16(const uint8_t* mask16) noexcept {
    const __m128i m = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask16));
    const __m128i a = _mm_unpacklo_epi8(m, m);
    const __m128i b = _mm_unpackhi_epi8(m, m);
    const __m512i base = load4_lanes(
        _mm_unpacklo_epi16(a, a), _mm_unpackhi_epi16(a, a),
        _mm_unpacklo_epi16(b, b), _mm_unpackhi_epi16(b, b));
    const __m512i mask2 = _mm512_set1_epi8(0x03);
    const __m512i v0 = _mm512_and_si512(base, mask2);
    const __m512i v1 = _mm512_and_si512(_mm512_srli_epi16(base, 2), mask2);
    const __m512i v2 = _mm512_and_si512(_mm512_srli_epi16(base, 4), mask2);
    const __m512i v3 = _mm512_and_si512(_mm512_srli_epi16(base, 6), mask2);
    constexpr __mmask64 k0 = 0x1111111111111111ULL;
    __m512i res = _mm512_mask_mov_epi8(v0, k0 << 1, v1);
    res = _mm512_mask_mov_epi8(res, k0 << 2, v2);
    res = _mm512_mask_mov_epi8(res, k0 << 3, v3);
    return res;
}

inline __m512i q6_weight_chunk(const uint8_t* grp, int c) noexcept {
    const __m512i nib = unpack_q4_chunk(grp + c * 32);
    const __m512i hi = expand_high2_16(grp + 256 + c * 16);
    return _mm512_or_si512(nib, _mm512_slli_epi16(hi, 4));
}

inline __m512 q6_scale16(const uint8_t* p) noexcept {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

inline void gemv_q6_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t rg = 0; rg < row_groups; ++rg) {
        __m512 acc = _mm512_setzero_ps();
        const uint8_t* grp = base + rg * superblocks_per_row * kQ6KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ6KSuperBytes;
            const __m512 dvec = f16x16_to_f32(blk + kQ6KDOffset);
            for (size_t g = 0; g < 8; ++g) {
                const uint8_t* gp = blk + g * kQ6KGroupBytes;
                const jxvgpu_act_q8_0_block_t* a = &qx[sb * 8 + g];
                __m512i id0 = zero;
                __m512i id1 = zero;
                for (int c = 0; c < 4; ++c) {
                    id0 = _mm512_dpbusd_epi32(id0, q6_weight_chunk(gp, c), act_chunk(a, c));
                }
                for (int c = 4; c < 8; ++c) {
                    id1 = _mm512_dpbusd_epi32(id1, q6_weight_chunk(gp, c), act_chunk(a, c));
                }
                id0 = _mm512_sub_epi32(id0, _mm512_set1_epi32(32 * static_cast<int>(a->sum_q_lo)));
                id1 = _mm512_sub_epi32(id1, _mm512_set1_epi32(32 * static_cast<int>(a->sum_q_hi)));
                const float dx = a->d;
                const __m512 sc0 = q6_scale16(gp + 384);
                const __m512 sc1 = q6_scale16(gp + 400);
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(id0),
                    _mm512_mul_ps(_mm512_mul_ps(dvec, sc0), _mm512_set1_ps(dx)), acc);
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(id1),
                    _mm512_mul_ps(_mm512_mul_ps(dvec, sc1), _mm512_set1_ps(dx)), acc);
            }
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q6_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const size_t act_per_row = superblocks_per_row * 8;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * superblocks_per_row * kQ6KSuperBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ6KSuperBytes;
            const __m512 dvec = f16x16_to_f32(blk + kQ6KDOffset);
            for (size_t g = 0; g < 8; ++g) {
                const uint8_t* gp = blk + g * kQ6KGroupBytes;
                __m512i id0[BS];
                __m512i id1[BS];
                for (size_t j = 0; j < BS; ++j) {
                    id0[j] = zero;
                    id1[j] = zero;
                }
                for (int c = 0; c < 4; ++c) {
                    const __m512i w = q6_weight_chunk(gp, c);
                    for (size_t j = 0; j < BS; ++j) {
                        id0[j] = _mm512_dpbusd_epi32(
                            id0[j], w, act_chunk(&qx[j * act_per_row + sb * 8 + g], c));
                    }
                }
                for (int c = 4; c < 8; ++c) {
                    const __m512i w = q6_weight_chunk(gp, c);
                    for (size_t j = 0; j < BS; ++j) {
                        id1[j] = _mm512_dpbusd_epi32(
                            id1[j], w, act_chunk(&qx[j * act_per_row + sb * 8 + g], c));
                    }
                }
                const __m512 sc0 = q6_scale16(gp + 384);
                const __m512 sc1 = q6_scale16(gp + 400);
                const __m512 dsc0 = _mm512_mul_ps(dvec, sc0);
                const __m512 dsc1 = _mm512_mul_ps(dvec, sc1);
                for (size_t j = 0; j < BS; ++j) {
                    const jxvgpu_act_q8_0_block_t* a = &qx[j * act_per_row + sb * 8 + g];
                    const __m512i d0 = _mm512_sub_epi32(
                        id0[j], _mm512_set1_epi32(32 * static_cast<int>(a->sum_q_lo)));
                    const __m512i d1 = _mm512_sub_epi32(
                        id1[j], _mm512_set1_epi32(32 * static_cast<int>(a->sum_q_hi)));
                    const __m512 dxv = _mm512_set1_ps(a->d);
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(dsc0, dxv), acc[j]);
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(dsc1, dxv), acc[j]);
                }
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}


// ---------------------------------------------------------------------------------------------
// Q5_K: 256-weight super-blocks, 8 sub-blocks of 32 weights (scale + min per sub-block).
// Packed super-block (2880 B): 2048 B nibble chunks (same as Q4_K), then 512 B raw high-bit masks
// (8 chunks x 16 lane-ordered 4-byte words: the raw qh bytes for weights 4c..4c+3),
// then 16 f16 d, 16 f16 dmin, 8x16 u8 scales, 8x16 u8 mins.
// ---------------------------------------------------------------------------------------------

inline __m512i q5k_weight_chunk(
    const uint8_t* chunks, const __m512i* qh4, int c, size_t sub
) noexcept {
    const __m512i q4 = unpack_q4_chunk(chunks + c * 32);
    const __mmask64 hi = _mm512_test_epi8_mask(
        qh4[c], _mm512_set1_epi8(static_cast<char>(1u << sub)));
    return _mm512_mask_add_epi8(q4, hi, q4, _mm512_set1_epi8(16));
}

inline __m512 q5k_byte16_f32(const uint8_t* p) noexcept {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

inline void gemv_q5_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t rg = 0; rg < row_groups; ++rg) {
        __m512 acc = _mm512_setzero_ps();
        const uint8_t* grp = base + rg * superblocks_per_row * kQ5KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ5KSuperBytes;
            const uint8_t* next = (sb + 1 < superblocks_per_row)
                ? blk + kQ5KSuperBytes
                : base + (rg + 1) * superblocks_per_row * kQ5KSuperBytes;
            if (sb + 1 < superblocks_per_row || rg + 1 < row_groups) {
                for (size_t p = 0; p < kQ5KSuperBytes; p += 64) {
                    _mm_prefetch(reinterpret_cast<const char*>(next + p), _MM_HINT_T1);
                }
            }
            const __m512 dvec = f16x16_to_f32(blk + kQ5KDOffset);
            const __m512 dminvec = f16x16_to_f32(blk + kQ5KDminOffset);
            __m512i qh4[8];
            for (int c = 0; c < 8; ++c) {
                qh4[c] = _mm512_loadu_si512(reinterpret_cast<const void*>(
                    blk + kQ5KQhOffset + c * 64));
            }
            for (size_t s = 0; s < 8; s += 2) {
                const uint8_t* chunks0 = blk + s * 256;
                const uint8_t* chunks1 = chunks0 + 256;
                const jxvgpu_act_q8_0_block_t* a0 = &qx[sb * 8 + s];
                const jxvgpu_act_q8_0_block_t* a1 = &qx[sb * 8 + s + 1];
                __m512i d00 = zero;
                __m512i d01 = zero;
                __m512i d10 = zero;
                __m512i d11 = zero;
                for (int c = 0; c < 4; ++c) {
                    d00 = _mm512_dpbusd_epi32(
                        d00, q5k_weight_chunk(chunks0, qh4, c, s), act_chunk(a0, c));
                    d10 = _mm512_dpbusd_epi32(
                        d10, q5k_weight_chunk(chunks1, qh4, c, s + 1), act_chunk(a1, c));
                }
                for (int c = 4; c < 8; ++c) {
                    d01 = _mm512_dpbusd_epi32(
                        d01, q5k_weight_chunk(chunks0, qh4, c, s), act_chunk(a0, c));
                    d11 = _mm512_dpbusd_epi32(
                        d11, q5k_weight_chunk(chunks1, qh4, c, s + 1), act_chunk(a1, c));
                }
                const __m512 sc0 = q5k_byte16_f32(blk + kQ5KScaleOffset + s * 16);
                const __m512 mn0 = q5k_byte16_f32(blk + kQ5KMinOffset + s * 16);
                const __m512 sc1 = q5k_byte16_f32(blk + kQ5KScaleOffset + (s + 1) * 16);
                const __m512 mn1 = q5k_byte16_f32(blk + kQ5KMinOffset + (s + 1) * 16);
                const float dx0 = a0->d;
                const float dx1 = a1->d;
                const float sx0 = dx0 * static_cast<float>(block_sum(a0));
                const float sx1 = dx1 * static_cast<float>(block_sum(a1));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_add_epi32(d00, d01)),
                    _mm512_mul_ps(_mm512_mul_ps(dvec, sc0), _mm512_set1_ps(dx0)), acc);
                acc = _mm512_sub_ps(
                    acc, _mm512_mul_ps(_mm512_mul_ps(dminvec, mn0), _mm512_set1_ps(sx0)));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_add_epi32(d10, d11)),
                    _mm512_mul_ps(_mm512_mul_ps(dvec, sc1), _mm512_set1_ps(dx1)), acc);
                acc = _mm512_sub_ps(
                    acc, _mm512_mul_ps(_mm512_mul_ps(dminvec, mn1), _mm512_set1_ps(sx1)));
            }
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q5_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const size_t act_per_row = superblocks_per_row * 8;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * superblocks_per_row * kQ5KSuperBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ5KSuperBytes;
            const __m512 dvec = f16x16_to_f32(blk + kQ5KDOffset);
            const __m512 dminvec = f16x16_to_f32(blk + kQ5KDminOffset);
            __m512i qh4[8];
            for (int c = 0; c < 8; ++c) {
                qh4[c] = _mm512_loadu_si512(reinterpret_cast<const void*>(
                    blk + kQ5KQhOffset + c * 64));
            }
            for (size_t s = 0; s < 8; ++s) {
                const uint8_t* chunks = blk + s * 256;
                __m512i idot[BS];
                for (size_t j = 0; j < BS; ++j) idot[j] = zero;
                for (int c = 0; c < 8; ++c) {
                    const __m512i w = q5k_weight_chunk(chunks, qh4, c, s);
                    for (size_t j = 0; j < BS; ++j) {
                        idot[j] = _mm512_dpbusd_epi32(
                            idot[j], w, act_chunk(&qx[j * act_per_row + sb * 8 + s], c));
                    }
                }
                const __m512 scf = q5k_byte16_f32(blk + kQ5KScaleOffset + s * 16);
                const __m512 mnf = q5k_byte16_f32(blk + kQ5KMinOffset + s * 16);
                const __m512 dsc = _mm512_mul_ps(dvec, scf);
                const __m512 dmn = _mm512_mul_ps(dminvec, mnf);
                for (size_t j = 0; j < BS; ++j) {
                    const jxvgpu_act_q8_0_block_t* a = &qx[j * act_per_row + sb * 8 + s];
                    const float dx = a->d;
                    acc[j] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(idot[j]), _mm512_mul_ps(dsc, _mm512_set1_ps(dx)),
                        acc[j]);
                    acc[j] = _mm512_sub_ps(
                        acc[j], _mm512_mul_ps(dmn, _mm512_set1_ps(dx * static_cast<float>(block_sum(a)))));
                }
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q3_K: 256-weight super-blocks, 16 sub-blocks of 16 weights (signed 6-bit scale each).
// Packed super-block (1824 B): 1024 B raw 2-bit quant bytes (2 halves x 2 weight-halves x
// 4 chunks x 64 B lane-ordered dwords), 512 B raw hmask bytes (2 weight-halves x 4 chunks x
// 64 B), 256 B signed scales (16 sub-blocks x 16 lanes), 32 B f16 d.
// ---------------------------------------------------------------------------------------------

inline __m512i q3k_weight_chunk(
    const uint8_t* qs_chunk,
    const uint8_t* hm_chunk,
    int shift,
    int bit
) noexcept {
    const __m512i qs = _mm512_loadu_si512(reinterpret_cast<const void*>(qs_chunk));
    const __m512i q = _mm512_and_si512(
        _mm512_srlv_epi32(qs, _mm512_set1_epi32(shift)),
        _mm512_set1_epi32(0x03030303));
    const __mmask64 hi = _mm512_test_epi8_mask(
        _mm512_loadu_si512(reinterpret_cast<const void*>(hm_chunk)),
        _mm512_set1_epi8(static_cast<char>(1 << bit)));
    return _mm512_mask_add_epi8(q, hi, q, _mm512_set1_epi8(4));
}

inline __m512 q3k_scale16_f32(const uint8_t* p) noexcept {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

inline void gemv_q3_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t rg = 0; rg < row_groups; ++rg) {
        __m512 acc = _mm512_setzero_ps();
        const uint8_t* grp = base + rg * superblocks_per_row * kQ3KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ3KSuperBytes;
            const uint8_t* next = (sb + 1 < superblocks_per_row)
                ? blk + kQ3KSuperBytes
                : base + (rg + 1) * superblocks_per_row * kQ3KSuperBytes;
            if (sb + 1 < superblocks_per_row || rg + 1 < row_groups) {
                for (size_t p = 0; p < kQ3KSuperBytes; p += 64) {
                    _mm_prefetch(reinterpret_cast<const char*>(next + p), _MM_HINT_T0);
                }
            }
            const __m512 dvec = f16x16_to_f32(blk + kQ3KDOffset);
            for (size_t k = 0; k < 8; ++k) {
                const int nh = static_cast<int>(k >> 2);
                const int shift = 2 * static_cast<int>(k & 3);
                const uint8_t* qs0 = blk + nh * 512;
                const uint8_t* qs1 = qs0 + 256;
                const uint8_t* hm0 = blk + kQ3KQhOffset;
                const uint8_t* hm1 = hm0 + 256;
                const jxvgpu_act_q8_0_block_t* a = &qx[sb * 8 + k];
                __m512i d00 = zero;
                __m512i d01 = zero;
                __m512i d10 = zero;
                __m512i d11 = zero;
                for (int c = 0; c < 2; ++c) {
                    d00 = _mm512_dpbusd_epi32(
                        d00, q3k_weight_chunk(qs0 + c * 64, hm0 + c * 64, shift,
                                              static_cast<int>(k)), act_chunk(a, c));
                    d10 = _mm512_dpbusd_epi32(
                        d10, q3k_weight_chunk(qs1 + c * 64, hm1 + c * 64, shift,
                                              static_cast<int>(k)), act_chunk(a, c + 4));
                }
                for (int c = 2; c < 4; ++c) {
                    d01 = _mm512_dpbusd_epi32(
                        d01, q3k_weight_chunk(qs0 + c * 64, hm0 + c * 64, shift,
                                              static_cast<int>(k)), act_chunk(a, c));
                    d11 = _mm512_dpbusd_epi32(
                        d11, q3k_weight_chunk(qs1 + c * 64, hm1 + c * 64, shift,
                                              static_cast<int>(k)), act_chunk(a, c + 4));
                }
                const __m512i i0 = _mm512_sub_epi32(
                    _mm512_add_epi32(d00, d01),
                    _mm512_set1_epi32(4 * static_cast<int>(a->sum_q_lo)));
                const __m512i i1 = _mm512_sub_epi32(
                    _mm512_add_epi32(d10, d11),
                    _mm512_set1_epi32(4 * static_cast<int>(a->sum_q_hi)));
                const __m512 sc0 = q3k_scale16_f32(blk + kQ3KScaleOffset + (2 * k) * 16);
                const __m512 sc1 = q3k_scale16_f32(blk + kQ3KScaleOffset + (2 * k + 1) * 16);
                const __m512 factor = _mm512_mul_ps(dvec, _mm512_set1_ps(a->d));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(i0), _mm512_mul_ps(factor, sc0), acc);
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(i1), _mm512_mul_ps(factor, sc1), acc);
            }
        }
        store_lane_row(out, rg, acc);
    }
}

template <size_t BS>
inline void gemm_q3_k_impl(
    const uint8_t* base,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) noexcept {
    const size_t row_groups = out_rows / kRowGroup;
    const size_t act_per_row = superblocks_per_row * 8;
    const __m512i zero = _mm512_setzero_si512();
    for (size_t rg = 0; rg < row_groups; ++rg) {
        const uint8_t* grp = base + rg * superblocks_per_row * kQ3KSuperBytes;
        __m512 acc[BS];
        for (size_t j = 0; j < BS; ++j) acc[j] = _mm512_setzero_ps();
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            const uint8_t* blk = grp + sb * kQ3KSuperBytes;
            const __m512 dvec = f16x16_to_f32(blk + kQ3KDOffset);
            for (size_t k = 0; k < 8; ++k) {
                const int nh = static_cast<int>(k >> 2);
                const int shift = 2 * static_cast<int>(k & 3);
                for (int bhalf = 0; bhalf < 2; ++bhalf) {
                    const uint8_t* qs_base = blk + nh * 512 + bhalf * 256;
                    const uint8_t* hm_base = blk + kQ3KQhOffset + bhalf * 256;
                    __m512i idot[BS];
                    for (size_t j = 0; j < BS; ++j) idot[j] = zero;
                    for (int c = 0; c < 4; ++c) {
                        const __m512i w = q3k_weight_chunk(
                            qs_base + c * 64, hm_base + c * 64, shift,
                            static_cast<int>(k));
                        for (size_t j = 0; j < BS; ++j) {
                            idot[j] = _mm512_dpbusd_epi32(
                                idot[j], w,
                                act_chunk(&qx[j * act_per_row + sb * 8 + k], bhalf * 4 + c));
                        }
                    }
                    const __m512 scf = q3k_scale16_f32(
                        blk + kQ3KScaleOffset + (2 * k + bhalf) * 16);
                    const __m512 dsc = _mm512_mul_ps(dvec, scf);
                    for (size_t j = 0; j < BS; ++j) {
                        const jxvgpu_act_q8_0_block_t* a = &qx[j * act_per_row + sb * 8 + k];
                        const int half_sum = static_cast<int>(
                            bhalf == 0 ? a->sum_q_lo : a->sum_q_hi);
                        const __m512i corrected = _mm512_sub_epi32(
                            idot[j], _mm512_set1_epi32(4 * half_sum));
                        acc[j] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(corrected),
                            _mm512_mul_ps(dsc, _mm512_set1_ps(a->d)), acc[j]);
                    }
                }
            }
        }
        alignas(64) float lanes[16];
        for (size_t j = 0; j < BS; ++j) {
            _mm512_store_ps(lanes, acc[j]);
            for (int l = 0; l < 16; ++l) {
                out[j * out_stride + rg * kRowGroup + kLaneRow[l]] = lanes[l];
            }
        }
    }
}

inline void q3k_decode_scales(const uint8_t* q, int8_t sc[16]) noexcept {
    uint32_t aux[4];
    std::memcpy(&aux[0], q, 4);
    std::memcpy(&aux[1], q + 4, 4);
    std::memcpy(&aux[2], q + 8, 4);
    aux[3] = 0;
    const uint32_t tmp = aux[2];
    constexpr uint32_t kMask1 = 0x03030303u;
    constexpr uint32_t kMask2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & kMask2) | (((tmp >> 4) & kMask1) << 4);
    aux[3] = ((aux[1] >> 4) & kMask2) | (((tmp >> 6) & kMask1) << 4);
    aux[0] = (aux[0] & kMask2) | ((tmp & kMask1) << 4);
    aux[1] = (aux[1] & kMask2) | (((tmp >> 2) & kMask1) << 4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (aux[i] >> (8 * j)) & 0xffu;
            sc[i * 4 + j] = static_cast<int8_t>(static_cast<int>(byte) - 32);
        }
    }
}

#endif // JXVGPU_HAS_X86_AVX512VNNI_TU

} // namespace

extern "C" {

// Repacks row groups [rg_begin, rg_end) of a Q4_0 matrix into the packed layout. `dst` holds
// the packed bytes for that range starting at offset 0.
jxvgpu_status_t jxvgpu_repack_vnni_q4_0(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t blocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || blocks_per_row == 0) return JXVGPU_STATUS_INVALID_ARG;
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * blocks_per_row * kQ4_0BlockBytes;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* out = grp + b * kQ4_0BlockBytes;
            const uint8_t* qrows[16];
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + b * 18;
                out[256 + lane * 2] = rp[0];
                out[256 + lane * 2 + 1] = rp[1];
            }
            for (int r = 0; r < 16; ++r) {
                qrows[r] = rows[r] + b * 18 + 2;
            }
            pack_nibble_block_16(qrows, out, 0);
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)blocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q5_0(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t blocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || blocks_per_row == 0) return JXVGPU_STATUS_INVALID_ARG;
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    const __m128i nib_pair_weights = _mm_set1_epi16(0x1001);
    const __m512i nib_mask = _mm512_set1_epi32(0x0F);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * blocks_per_row * kQ5_0BlockBytes;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* out = grp + b * kQ5_0BlockBytes;
            const uint8_t* qrows[16];
            uint32_t qh_vals[16];
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + b * 22;
                out[320 + lane * 2] = rp[0];
                out[320 + lane * 2 + 1] = rp[1];
                qh_vals[lane] = load_u32(rp + 2);
            }
            __m512i qh = _mm512_castsi128_si512(_mm_setr_epi32(
                static_cast<int>(qh_vals[0]), static_cast<int>(qh_vals[1]),
                static_cast<int>(qh_vals[2]), static_cast<int>(qh_vals[3])));
            qh = _mm512_inserti32x4(qh, _mm_setr_epi32(
                static_cast<int>(qh_vals[4]), static_cast<int>(qh_vals[5]),
                static_cast<int>(qh_vals[6]), static_cast<int>(qh_vals[7])), 1);
            qh = _mm512_inserti32x4(qh, _mm_setr_epi32(
                static_cast<int>(qh_vals[8]), static_cast<int>(qh_vals[9]),
                static_cast<int>(qh_vals[10]), static_cast<int>(qh_vals[11])), 2);
            qh = _mm512_inserti32x4(qh, _mm_setr_epi32(
                static_cast<int>(qh_vals[12]), static_cast<int>(qh_vals[13]),
                static_cast<int>(qh_vals[14]), static_cast<int>(qh_vals[15])), 3);
            for (int c = 0; c < 8; ++c) {
                const __m512i nib = _mm512_and_si512(
                    _mm512_srli_epi32(qh, 4 * c), nib_mask);
                const __m128i bytes = _mm512_cvtepi32_epi8(nib);
                const __m128i pairs = _mm_maddubs_epi16(bytes, nib_pair_weights);
                const __m128i packed = _mm_packus_epi16(pairs, _mm_setzero_si128());
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 256 + c * 8), packed);
            }
            for (int r = 0; r < 16; ++r) {
                qrows[r] = rows[r] + b * 22 + 6;
            }
            pack_nibble_block_16(qrows, out, 0);
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)blocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q5_1(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t blocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || blocks_per_row == 0) return JXVGPU_STATUS_INVALID_ARG;
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    const __m128i nib_pair_weights = _mm_set1_epi16(0x1001);
    const __m512i nib_mask = _mm512_set1_epi32(0x0F);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * blocks_per_row * kQ5_1BlockBytes;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* out = grp + b * kQ5_1BlockBytes;
            const uint8_t* qrows[16];
            uint32_t qh_vals[16];
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + b * 24;
                out[320 + lane * 2] = rp[0];
                out[320 + lane * 2 + 1] = rp[1];
                out[352 + lane * 2] = rp[2];
                out[352 + lane * 2 + 1] = rp[3];
                qh_vals[lane] = load_u32(rp + 4);
            }
            __m512i qh = _mm512_castsi128_si512(_mm_setr_epi32(
                static_cast<int>(qh_vals[0]), static_cast<int>(qh_vals[1]),
                static_cast<int>(qh_vals[2]), static_cast<int>(qh_vals[3])));
            qh = _mm512_inserti32x4(qh, _mm_setr_epi32(
                static_cast<int>(qh_vals[4]), static_cast<int>(qh_vals[5]),
                static_cast<int>(qh_vals[6]), static_cast<int>(qh_vals[7])), 1);
            qh = _mm512_inserti32x4(qh, _mm_setr_epi32(
                static_cast<int>(qh_vals[8]), static_cast<int>(qh_vals[9]),
                static_cast<int>(qh_vals[10]), static_cast<int>(qh_vals[11])), 2);
            qh = _mm512_inserti32x4(qh, _mm_setr_epi32(
                static_cast<int>(qh_vals[12]), static_cast<int>(qh_vals[13]),
                static_cast<int>(qh_vals[14]), static_cast<int>(qh_vals[15])), 3);
            for (int c = 0; c < 8; ++c) {
                const __m512i nib = _mm512_and_si512(
                    _mm512_srli_epi32(qh, 4 * c), nib_mask);
                const __m128i bytes = _mm512_cvtepi32_epi8(nib);
                const __m128i pairs = _mm_maddubs_epi16(bytes, nib_pair_weights);
                const __m128i packed = _mm_packus_epi16(pairs, _mm_setzero_si128());
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 256 + c * 8), packed);
            }
            for (int r = 0; r < 16; ++r) {
                qrows[r] = rows[r] + b * 24 + 8;
            }
            pack_nibble_block_16(qrows, out, 0);
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)blocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q8_0(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t blocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || blocks_per_row == 0) return JXVGPU_STATUS_INVALID_ARG;
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    const __m512i sign = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i base_idx = _mm512_setr_epi32(
        0, 8, 16, 24, 0, 8, 16, 24, 0, 8, 16, 24, 0, 8, 16, 24);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * blocks_per_row * kQ8_0BlockBytes;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* out = grp + b * kQ8_0BlockBytes;
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = rows[r] + b * 34;
                out[512 + r * 2] = rp[0];
                out[512 + r * 2 + 1] = rp[1];
            }
            __m512i z[8];
            for (int i = 0; i < 8; ++i) {
                const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    rows[2 * i] + b * 34 + 2));
                const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    rows[2 * i + 1] + b * 34 + 2));
                z[i] = _mm512_xor_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), sign);
            }
            for (int c = 0; c < 8; ++c) {
                const __m512i idx = _mm512_add_epi32(base_idx, _mm512_set1_epi32(c));
                const __m512i p01 = _mm512_permutex2var_epi32(z[0], idx, z[1]);
                const __m512i p23 = _mm512_permutex2var_epi32(z[2], idx, z[3]);
                const __m512i p45 = _mm512_permutex2var_epi32(z[4], idx, z[5]);
                const __m512i p67 = _mm512_permutex2var_epi32(z[6], idx, z[7]);
                __m512i r = p01;
                r = _mm512_mask_mov_epi32(r, 0x00F0, p23);
                r = _mm512_mask_mov_epi32(r, 0x0F00, p45);
                r = _mm512_mask_mov_epi32(r, 0xF000, p67);
                _mm512_storeu_si512(reinterpret_cast<void*>(out + c * 64), r);
            }
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)blocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q4_k(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t superblocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || superblocks_per_row == 0) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * superblocks_per_row * kQ4KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            uint8_t* out = grp + sb * kQ4KSuperBytes;
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + sb * 144;
                out[2048 + lane * 2] = rp[0];
                out[2048 + lane * 2 + 1] = rp[1];
                out[2080 + lane * 2] = rp[2];
                out[2080 + lane * 2 + 1] = rp[3];
                const uint8_t* sc = rp + 4;
                for (size_t j = 0; j < 8; ++j) {
                    uint8_t d_scale, d_min;
                    if (j < 4) {
                        d_scale = sc[j] & 63u;
                        d_min = sc[j + 4] & 63u;
                    } else {
                        d_scale = static_cast<uint8_t>(
                            (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
                        d_min = static_cast<uint8_t>(
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                    }
                    out[2112 + j * 16 + lane] = d_scale;
                    out[2240 + j * 16 + lane] = d_min;
                }
            }
            for (int sub = 0; sub < 8; ++sub) {
                const uint8_t* segs[16];
                const size_t seg_off = sb * 144 + 16 + (sub / 2) * 32;
                for (int r = 0; r < 16; ++r) {
                    segs[r] = rows[r] + seg_off;
                }
                pack_nibble_block_16(segs, out + sub * 256, (sub & 1) ? 2 : 1);
            }
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)superblocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}



// ------------------------------- Q4_0 ---------------------------------------------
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
    gemv_q4_0_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, blocks_per_row);
    return JXVGPU_STATUS_OK;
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
    const auto* base = static_cast<const uint8_t*>(w_packed);
    if (seq_len == 1) {
        gemv_q4_0_impl(base, qx, out, out_rows, blocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q4_0_impl<8>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q4_0_impl<4>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q4_0_impl(base, qx + s * blocks_per_row, out + s * out_stride, out_rows, blocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q5_0 ---------------------------------------------
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 22)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q5_0_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, blocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_avx512_vnni_packed(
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
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 22) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    if (seq_len == 1) {
        gemv_q5_0_impl(base, qx, out, out_rows, blocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q5_0_impl<8>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q5_0_impl<4>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q5_0_impl(base, qx + s * blocks_per_row, out + s * out_stride, out_rows, blocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q5_1 ---------------------------------------------
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 24)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q5_1_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, blocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_avx512_vnni_packed(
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
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 24) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    if (seq_len == 1) {
        gemv_q5_1_impl(base, qx, out, out_rows, blocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q5_1_impl<8>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q5_1_impl<4>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q5_1_impl(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                       blocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q8_0 ---------------------------------------------
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 34)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q8_0_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, blocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni_packed(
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
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 34) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    if (seq_len == 1) {
        gemv_q8_0_impl(base, qx, out, out_rows, blocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q8_0_impl<8>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q8_0_impl<4>(base, qx + s * blocks_per_row, out + s * out_stride, out_rows,
                          blocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q8_0_impl(base, qx + s * blocks_per_row, out + s * out_stride, out_rows, blocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q4_K ---------------------------------------------
// Here `superblocks_per_row` counts 256-weight super-blocks; `qx` carries 8 activation blocks
// per super-block (32 weights each).
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ4KSuperBytes)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q4_k_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, superblocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)superblocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows % kRowGroup != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ4KSuperBytes) ||
        jxvgpu_abi::mul3_overflows(seq_len, superblocks_per_row * 8,
                                   sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    const size_t act_per_row = superblocks_per_row * 8;
    if (seq_len == 1) {
        gemv_q4_k_impl(base, qx, out, out_rows, superblocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q4_k_impl<8>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q4_k_impl<4>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q4_k_impl(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                       superblocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q6_K ---------------------------------------------
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ6KSuperBytes)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q6_k_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, superblocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)superblocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (out_rows % kRowGroup != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ6KSuperBytes) ||
        jxvgpu_abi::mul3_overflows(seq_len, superblocks_per_row * 8,
                                   sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    const size_t act_per_row = superblocks_per_row * 8;
    if (seq_len == 1) {
        gemv_q6_k_impl(base, qx, out, out_rows, superblocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q6_k_impl<8>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q6_k_impl<4>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q6_k_impl(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                       superblocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q6_k(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t superblocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || superblocks_per_row == 0) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * superblocks_per_row * kQ6KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            uint8_t* out = grp + sb * kQ6KSuperBytes;
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + sb * 210;
                out[kQ6KDOffset + lane * 2] = rp[208];
                out[kQ6KDOffset + lane * 2 + 1] = rp[209];
                for (int g = 0; g < 8; ++g) {
                    const int n_half = g / 4;
                    const int blk32 = g % 4;
                    const int sc_base = n_half * 8 + blk32 * 2;
                    const uint8_t* sc = rp + 192 + sc_base;
                    uint8_t* gp = out + g * kQ6KGroupBytes;
                    gp[384 + lane] = sc[0];
                    gp[400 + lane] = sc[1];
                    const uint8_t* qh = rp + 128 + n_half * 32;
                    const int shift = blk32 * 2;
                    for (int c = 0; c < 8; ++c) {
                        uint8_t mask = 0;
                        for (int k = 0; k < 4; ++k) {
                            const int l = c * 4 + k;
                            mask |= static_cast<uint8_t>(((qh[l] >> shift) & 3) << (k * 2));
                        }
                        gp[256 + c * 16 + lane] = mask;
                    }
                }
            }
            for (int g = 0; g < 8; ++g) {
                const int n_half = g / 4;
                const int blk32 = g % 4;
                const size_t ql_off = static_cast<size_t>(n_half * 64 + ((blk32 & 1) ? 32 : 0));
                const uint8_t* qrows[16];
                for (int r = 0; r < 16; ++r) {
                    qrows[r] = rows[r] + sb * 210 + ql_off;
                }
                pack_nibble_block_16(qrows, out + g * kQ6KGroupBytes, (blk32 >= 2) ? 2 : 1);
            }
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)superblocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q5_K ---------------------------------------------
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ5KSuperBytes)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q5_k_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, superblocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)superblocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (out_rows % kRowGroup != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ5KSuperBytes) ||
        jxvgpu_abi::mul3_overflows(seq_len, superblocks_per_row * 8,
                                   sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    const size_t act_per_row = superblocks_per_row * 8;
    if (seq_len == 1) {
        gemv_q5_k_impl(base, qx, out, out_rows, superblocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q5_k_impl<8>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q5_k_impl<4>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q5_k_impl(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                       superblocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q5_k(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t superblocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || superblocks_per_row == 0) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * superblocks_per_row * kQ5KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            uint8_t* out = grp + sb * kQ5KSuperBytes;
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + sb * 176;
                out[kQ5KDOffset + lane * 2] = rp[0];
                out[kQ5KDOffset + lane * 2 + 1] = rp[1];
                out[kQ5KDminOffset + lane * 2] = rp[2];
                out[kQ5KDminOffset + lane * 2 + 1] = rp[3];
                const uint8_t* sc = rp + 4;
                for (size_t j = 0; j < 8; ++j) {
                    uint8_t d_scale, d_min;
                    if (j < 4) {
                        d_scale = sc[j] & 63u;
                        d_min = sc[j + 4] & 63u;
                    } else {
                        d_scale = static_cast<uint8_t>(
                            (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
                        d_min = static_cast<uint8_t>(
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                    }
                    out[kQ5KScaleOffset + j * 16 + lane] = d_scale;
                    out[kQ5KMinOffset + j * 16 + lane] = d_min;
                }
            }
            for (int c = 0; c < 8; ++c) {
                for (int lane = 0; lane < 16; ++lane) {
                    const uint8_t* qh = rows[kLaneRow[lane]] + sb * 176 + 16;
                    std::memcpy(out + kQ5KQhOffset + c * 64 + lane * 4, qh + c * 4, 4);
                }
            }
            for (int sub = 0; sub < 8; ++sub) {
                const uint8_t* segs[16];
                const size_t seg_off = sb * 176 + 48 + (sub / 2) * 32;
                for (int r = 0; r < 16; ++r) {
                    segs[r] = rows[r] + seg_off;
                }
                pack_nibble_block_16(segs, out + sub * 256, (sub & 1) ? 2 : 1);
            }
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)superblocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

// ------------------------------- Q3_K ---------------------------------------------
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t superblocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (out_rows % kRowGroup != 0) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ3KSuperBytes)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    gemv_q3_k_impl(static_cast<const uint8_t*>(w_packed), qx, out, out_rows, superblocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)out_rows; (void)superblocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_avx512_vnni_packed(
    const void* w_packed,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t superblocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (out_rows % kRowGroup != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows / kRowGroup, superblocks_per_row, kQ3KSuperBytes) ||
        jxvgpu_abi::mul3_overflows(seq_len, superblocks_per_row * 8,
                                   sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const auto* base = static_cast<const uint8_t*>(w_packed);
    const size_t act_per_row = superblocks_per_row * 8;
    if (seq_len == 1) {
        gemv_q3_k_impl(base, qx, out, out_rows, superblocks_per_row);
        return JXVGPU_STATUS_OK;
    }
    size_t s = 0;
    for (; s + 8 <= seq_len; s += 8) {
        gemm_q3_k_impl<8>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s + 4 <= seq_len; s += 4) {
        gemm_q3_k_impl<4>(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                          superblocks_per_row, out_stride);
    }
    for (; s < seq_len; ++s) {
        gemv_q3_k_impl(base, qx + s * act_per_row, out + s * out_stride, out_rows,
                       superblocks_per_row);
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows;
    (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_repack_vnni_q3_k(
    const void* src,
    void* dst,
    size_t row_bytes,
    size_t superblocks_per_row,
    size_t rg_begin,
    size_t rg_end
) {
#if JXVGPU_HAS_X86_AVX512VNNI_TU
    if (src == nullptr || dst == nullptr || superblocks_per_row == 0) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (rg_end < rg_begin) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_begin; rg < rg_end; ++rg) {
        const uint8_t* rows[16];
        for (int r = 0; r < 16; ++r) {
            rows[r] = s + (rg * 16 + r) * row_bytes;
        }
        uint8_t* grp = d + (rg - rg_begin) * superblocks_per_row * kQ3KSuperBytes;
        for (size_t sb = 0; sb < superblocks_per_row; ++sb) {
            uint8_t* out = grp + sb * kQ3KSuperBytes;
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t* rp = rows[kLaneRow[lane]] + sb * 110;
                out[kQ3KDOffset + lane * 2] = rp[108];
                out[kQ3KDOffset + lane * 2 + 1] = rp[109];
                int8_t sc[16];
                q3k_decode_scales(rp + 96, sc);
                for (int sub = 0; sub < 16; ++sub) {
                    out[kQ3KScaleOffset + sub * 16 + lane] = static_cast<uint8_t>(sc[sub]);
                }
            }
            for (int nh = 0; nh < 2; ++nh) {
                for (int bhalf = 0; bhalf < 2; ++bhalf) {
                    for (int c = 0; c < 4; ++c) {
                        uint8_t* qs_out = out + nh * 512 + bhalf * 256 + c * 64;
                        uint8_t* hm_out = out + kQ3KQhOffset + bhalf * 256 + c * 64;
                        for (int lane = 0; lane < 16; ++lane) {
                            const uint8_t* rp = rows[kLaneRow[lane]] + sb * 110;
                            std::memcpy(qs_out + lane * 4,
                                        rp + 32 + nh * 32 + bhalf * 16 + c * 4, 4);
                            std::memcpy(hm_out + lane * 4,
                                        rp + bhalf * 16 + c * 4, 4);
                        }
                    }
                }
            }
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)src; (void)dst; (void)row_bytes; (void)superblocks_per_row; (void)rg_begin; (void)rg_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
