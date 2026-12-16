#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define JXVGPU_HAS_ARM_NEON_TU 1
#else
#define JXVGPU_HAS_ARM_NEON_TU 0
#endif

namespace {

#if JXVGPU_HAS_ARM_NEON_TU

inline float f16_bits_to_f32_neon(uint16_t half) noexcept {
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

#endif

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_neon(const float* a, const float* b, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        }
        for (; i < len; ++i) out[i] = a[i] + b[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_neon(const float* a, const float* b, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        }
        for (; i < len; ++i) out[i] = a[i] * b[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_f32_neon(const float* a, const float* b, size_t len, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (len == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    if (a == nullptr || b == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        }
        double total = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
        for (; i < len; ++i) total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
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

jxvgpu_status_t jxvgpu_kernel_relu_f32_neon(const float* input, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmaxq_f32(vld1q_f32(input + i), zero));
        }
        for (; i < len; ++i) out[i] = input[i] > 0.0f ? input[i] : 0.0f;
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_f32_neon_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n, size_t row_start, size_t row_end
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end);
    if (chk != JXVGPU_STATUS_OK || m == 0 || k == 0 || n == 0 || row_start == row_end) return chk;
    try {
        constexpr size_t KC = 128;
        constexpr size_t NR = 8;
        alignas(64) float packed_b[KC * NR];
        std::memset(c_rows, 0, (row_end - row_start) * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += KC) {
            const size_t k_len = std::min(KC, k - kk);
            for (size_t jj = 0; jj < n; jj += NR) {
                const size_t j_len = std::min(NR, n - jj);
                const bool full_nr = (j_len == NR);
                for (size_t p = 0; p < k_len; ++p) {
                    const float* b_src = &b[(kk + p) * n + jj];
                    float* b_dst = &packed_b[p * NR];
                    if (full_nr) {
                        vst1q_f32(b_dst, vld1q_f32(b_src));
                        vst1q_f32(b_dst + 4, vld1q_f32(b_src + 4));
                    } else {
                        std::memcpy(b_dst, b_src, j_len * sizeof(float));
                        std::memset(b_dst + j_len, 0, (NR - j_len) * sizeof(float));
                    }
                }
                for (size_t i = row_start; i < row_end; ++i) {
                    const float* a_row = &a[i * k + kk];
                    float32x4_t c0 = vdupq_n_f32(0.0f);
                    float32x4_t c1 = vdupq_n_f32(0.0f);
                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const float32x4_t va = vdupq_n_f32(a_row[p]);
                        c0 = vfmaq_f32(c0, va, vld1q_f32(pb));
                        c1 = vfmaq_f32(c1, va, vld1q_f32(pb + 4));
                    }
                    float* cdst = &c_rows[(i - row_start) * n + jj];
                    if (full_nr) {
                        vst1q_f32(cdst, vaddq_f32(vld1q_f32(cdst), c0));
                        vst1q_f32(cdst + 4, vaddq_f32(vld1q_f32(cdst + 4), c1));
                    } else {
                        alignas(16) float tmp[NR];
                        vst1q_f32(tmp, c0);
                        vst1q_f32(tmp + 4, c1);
                        for (size_t j = 0; j < j_len; ++j) cdst[j] += tmp[j];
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

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_neon(const float* input, size_t len, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (len == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    if (input == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            acc0 = vaddq_f32(acc0, vld1q_f32(input + i));
            acc1 = vaddq_f32(acc1, vld1q_f32(input + i + 4));
        }
        double total = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
        for (; i < len; ++i) total += static_cast<double>(input[i]);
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

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_neon(
    const float* input, const float* weight, float* out, size_t len, float eps
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk = jxvgpu_abi::validate_rms_norm(input, weight, out, len, eps);
    if (chk != JXVGPU_STATUS_OK || len == 0) return chk;
    try {
        float32x4_t sq = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            const float32x4_t v = vld1q_f32(input + i);
            sq = vfmaq_f32(sq, v, v);
        }
        double sum_sq = static_cast<double>(vaddvq_f32(sq));
        for (; i < len; ++i) sum_sq += static_cast<double>(input[i]) * static_cast<double>(input[i]);
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        const float32x4_t vinv = vdupq_n_f32(inv_rms);
        i = 0;
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(input + i), vinv), vld1q_f32(weight + i)));
        }
        for (; i < len; ++i) out[i] = input[i] * inv_rms * weight[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)weight; (void)out; (void)len; (void)eps;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_neon(const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (num_blocks == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    return jxvgpu_kernel_matvec_q8_0_f32_neon(q8_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q8_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_neon(const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (num_blocks == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    return jxvgpu_kernel_matvec_q4_0_f32_neon(q4_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q4_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_neon(const float* w, const float* x, float* out, size_t out_rows, size_t in_cols) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w, x, out, out_rows, in_cols, sizeof(float), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const size_t end4 = in_cols & ~static_cast<size_t>(3);
        for (size_t r = 0; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            float32x4_t acc = vdupq_n_f32(0.0f);
            size_t c = 0;
            for (; c < end4; c += 4) acc = vfmaq_f32(acc, vld1q_f32(wr + c), vld1q_f32(x + c));
            float s = vaddvq_f32(acc);
            for (; c < in_cols; ++c) s += wr[c] * x[c];
            out[r] = s;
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

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_neon(const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_f16, x, out, out_rows, in_cols, sizeof(uint16_t), 2);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        for (size_t r = 0; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            float32x4_t acc = vdupq_n_f32(0.0f);
            size_t c = 0;
            const size_t end4 = in_cols & ~static_cast<size_t>(3);
            for (; c < end4; c += 4) {
                float wv[4] = {
                    f16_bits_to_f32_neon(wr[c]), f16_bits_to_f32_neon(wr[c + 1]),
                    f16_bits_to_f32_neon(wr[c + 2]), f16_bits_to_f32_neon(wr[c + 3])
                };
                acc = vfmaq_f32(acc, vld1q_f32(wv), vld1q_f32(x + c));
            }
            float s = vaddvq_f32(acc);
            for (; c < in_cols; ++c) s += f16_bits_to_f32_neon(wr[c]) * x[c];
            out[r] = s;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_neon(const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q8, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ8_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ8_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float* xb = x + b * 32;
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                for (size_t g = 0; g < 32; g += 8) {
                    const int8x8_t q8 = vld1_s8(row[b].qs + g);
                    const int16x8_t q16 = vmovl_s8(q8);
                    const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                    const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                    b_acc = vfmaq_f32(b_acc, f0, vld1q_f32(xb + g));
                    b_acc = vfmaq_f32(b_acc, f1, vld1q_f32(xb + g + 4));
                }
                acc = vfmaq_f32(acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_neon(const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
        const int8x16_t eight = vdupq_n_s8(8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float* xb = x + b * 32;
                const uint8x16_t packed = vld1q_u8(row[b].qs);
                const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
                const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
                const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
                const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
                const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xb));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xb + 4));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xb + 8));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xb + 12));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xb + 16));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xb + 20));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xb + 24));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xb + 28));
                acc = vfmaq_f32(acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_neon(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q6k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ6_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
        const uint8x16_t mask_2b = vdupq_n_u8(0x03u);
        const int8x16_t bias32 = vdupq_n_s8(32);

        auto dot16 = [](int8x16_t q, const float* xp) -> float32x4_t {
            const int16x8_t lo = vmovl_s8(vget_low_s8(q));
            const int16x8_t hi = vmovl_s8(vget_high_s8(q));
            float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(xp));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(xp + 4));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(xp + 8));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(xp + 12));
            return acc;
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            float32x4_t row_acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ6_K& blk = row[b];
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(blk.d_f16));
                const float* xb = x + b * 256;
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                for (size_t n_half = 0; n_half < 2; ++n_half) {
                    const float* yh = xb + n_half * 128;
                    const uint8_t* ql = blk.ql + n_half * 64;
                    const uint8_t* qh = blk.qh + n_half * 32;
                    const int8_t* sc = blk.scales + n_half * 8;
                    for (size_t is = 0; is < 2; ++is) {
                        const size_t l = is * 16;
                        const uint8x16_t ql0 = vld1q_u8(ql + l);
                        const uint8x16_t ql1 = vld1q_u8(ql + l + 32);
                        const uint8x16_t qh0 = vld1q_u8(qh + l);

                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), vshlq_n_u8(vandq_u8(qh0, mask_2b), 4))), bias32);
                        const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), mask_2b), 4))), bias32);
                        const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), mask_2b), 4))), bias32);
                        const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), bias32);

                        b_acc = vfmaq_f32(b_acc, dot16(q1, yh + l), vdupq_n_f32(static_cast<float>(sc[is + 0])));
                        b_acc = vfmaq_f32(b_acc, dot16(q2, yh + l + 32), vdupq_n_f32(static_cast<float>(sc[is + 2])));
                        b_acc = vfmaq_f32(b_acc, dot16(q3, yh + l + 64), vdupq_n_f32(static_cast<float>(sc[is + 4])));
                        b_acc = vfmaq_f32(b_acc, dot16(q4, yh + l + 96), vdupq_n_f32(static_cast<float>(sc[is + 6])));
                    }
                }
                row_acc = vfmaq_f32(row_acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(row_acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_neon(
    const void* w_q4,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q4_0_f32_neon(
                w_q4, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

#if JXVGPU_HAS_ARM_NEON_TU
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_neon(
    const void* w_q4_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4_1);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
        auto dot16_u8 = [](uint8x16_t q16, const float* xp) -> float32x4_t {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
            float32x4_t a = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vld1q_f32(xp));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(xp + 4));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vld1q_f32(xp + 8));
            return vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(xp + 12));
        };
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_1* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 32;
                float32x4_t xs = vaddq_f32(vaddq_f32(vld1q_f32(xb), vld1q_f32(xb + 4)),
                                           vaddq_f32(vld1q_f32(xb + 8), vld1q_f32(xb + 12)));
                xs = vaddq_f32(xs, vaddq_f32(vaddq_f32(vld1q_f32(xb + 16), vld1q_f32(xb + 20)),
                                             vaddq_f32(vld1q_f32(xb + 24), vld1q_f32(xb + 28))));
                const uint8x16_t p = vld1q_u8(row[b].qs);
                const float32x4_t t = vaddq_f32(dot16_u8(vandq_u8(p, mask_lo), xb),
                                                dot16_u8(vshrq_n_u8(p, 4), xb + 16));
                acc = vfmaq_f32(acc, xs, vdupq_n_f32(f16_bits_to_f32_neon(row[b].m_f16)));
                acc = vfmaq_f32(acc, t, vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16)));
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_neon(
    const void* w_q8,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q8_0_f32_neon(
                w_q8, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_neon(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q6_k_f32_neon(
                w_q6k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

#if JXVGPU_HAS_ARM_NEON_TU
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

inline void get_scale_min_k4_neon(size_t j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_neon(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        auto dot16_u8 = [](uint8x16_t q16, const float* xp) -> float32x4_t {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
            float32x4_t a = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vld1q_f32(xp));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(xp + 4));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vld1q_f32(xp + 8));
            return vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(xp + 12));
        };
        auto sum16 = [](const float* xp) -> float32x4_t {
            return vaddq_f32(vaddq_f32(vld1q_f32(xp), vld1q_f32(xp + 4)),
                             vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12)));
        };
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ4_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_neon(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc2, m2);
                    const uint8_t* qp = blk.qs + c * 32;
                    const float* xc = x + b * 256 + c * 64;
                    const uint8x16_t p0 = vld1q_u8(qp);
                    const uint8x16_t p1 = vld1q_u8(qp + 16);
                    const float32x4_t t_lo = vaddq_f32(dot16_u8(vandq_u8(p0, mask_lo), xc),
                                                       dot16_u8(vandq_u8(p1, mask_lo), xc + 16));
                    const float32x4_t xs_lo = vaddq_f32(sum16(xc), sum16(xc + 16));
                    acc = vfmaq_f32(acc, t_lo, vdupq_n_f32(d * static_cast<float>(sc1)));
                    acc = vfmsq_f32(acc, xs_lo, vdupq_n_f32(dmin * static_cast<float>(m1)));
                    const float32x4_t t_hi = vaddq_f32(dot16_u8(vshrq_n_u8(p0, 4), xc + 32),
                                                       dot16_u8(vshrq_n_u8(p1, 4), xc + 48));
                    const float32x4_t xs_hi = vaddq_f32(sum16(xc + 32), sum16(xc + 48));
                    acc = vfmaq_f32(acc, t_hi, vdupq_n_f32(d * static_cast<float>(sc2)));
                    acc = vfmsq_f32(acc, xs_hi, vdupq_n_f32(dmin * static_cast<float>(m2)));
                }
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_neon(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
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
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q4_k_f32_neon(
                w_q4k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_neon(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_0, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5_0);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                int8_t qbuf[32];
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    qbuf[i] = static_cast<int8_t>(static_cast<int>((byte & 0x0Fu) | (((qh >> i) & 1u) << 4)) - 16);
                    qbuf[i + 16] = static_cast<int8_t>(static_cast<int>(((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4)) - 16);
                }
                const float* xb = x + b * 32;
                float32x4_t blk_acc = vdupq_n_f32(0.0f);
                for (size_t off = 0; off < 32; off += 16) {
                    const int8x16_t q16 = vld1q_s8(qbuf + off);
                    const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
                    const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(xb + off));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xb + off + 4));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(xb + off + 8));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xb + off + 12));
                }
                acc = vfmaq_f32(acc, blk_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_neon(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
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
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_0_f32_neon(
                w_q5_0, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

#if JXVGPU_HAS_ARM_NEON_TU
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

/* 16-lane signed int8 dot product: uses ARMv8.2 SDOT (vdotq_s32) when enabled, else portable ARMv8.0 vmull+vpadalq. */
inline int32_t dot16_s8_neon(int8x16_t a, int8x16_t b) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b));
#else
    const int16x8_t p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p_hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    const int32x4_t acc = vpadalq_s16(vpaddlq_s16(p_lo), p_hi);
    return vaddvq_s32(acc);
#endif
}

inline int32_t dot32_s8_neon(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), a0, b0);
    acc = vdotq_s32(acc, a1, b1);
    return vaddvq_s32(acc);
#else
    int32x4_t acc = vpaddlq_s16(vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a0), vget_high_s8(b0)));
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a1), vget_high_s8(b1)));
    return vaddvq_s32(acc);
#endif
}
} // namespace
#endif

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_neon(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        auto dot16_u8 = [](uint8x16_t q16, const float* xp) -> float32x4_t {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
            float32x4_t a = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vld1q_f32(xp));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(xp + 4));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vld1q_f32(xp + 8));
            return vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(xp + 12));
        };
        auto sum16 = [](const float* xp) -> float32x4_t {
            return vaddq_f32(vaddq_f32(vld1q_f32(xp), vld1q_f32(xp + 4)),
                             vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12)));
        };
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                const uint8x16_t qh0 = vld1q_u8(blk.qh);
                const uint8x16_t qh1 = vld1q_u8(blk.qh + 16);
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_neon(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc2, m2);
                    const uint8_t* qp = blk.qs + c * 32;
                    const float* xc = x + b * 256 + c * 64;
                    const uint8x16_t p0 = vld1q_u8(qp);
                    const uint8x16_t p1 = vld1q_u8(qp + 16);
                    const uint8x16_t u1v = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * c)));
                    const uint8x16_t u2v = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * c)));
                    const uint8x16_t sixteen = vdupq_n_u8(16);
                    const uint8x16_t ql0 = vorrq_u8(vandq_u8(p0, mask_lo), vandq_u8(vtstq_u8(qh0, u1v), sixteen));
                    const uint8x16_t ql1 = vorrq_u8(vandq_u8(p1, mask_lo), vandq_u8(vtstq_u8(qh1, u1v), sixteen));
                    const uint8x16_t qhi0 = vorrq_u8(vshrq_n_u8(p0, 4), vandq_u8(vtstq_u8(qh0, u2v), sixteen));
                    const uint8x16_t qhi1 = vorrq_u8(vshrq_n_u8(p1, 4), vandq_u8(vtstq_u8(qh1, u2v), sixteen));
                    const float32x4_t t_lo = vaddq_f32(dot16_u8(ql0, xc), dot16_u8(ql1, xc + 16));
                    const float32x4_t xs_lo = vaddq_f32(sum16(xc), sum16(xc + 16));
                    acc = vfmaq_f32(acc, t_lo, vdupq_n_f32(d * static_cast<float>(sc1)));
                    acc = vfmsq_f32(acc, xs_lo, vdupq_n_f32(dmin * static_cast<float>(m1)));
                    const float32x4_t t_hi = vaddq_f32(dot16_u8(qhi0, xc + 32), dot16_u8(qhi1, xc + 48));
                    const float32x4_t xs_hi = vaddq_f32(sum16(xc + 32), sum16(xc + 48));
                    acc = vfmaq_f32(acc, t_hi, vdupq_n_f32(d * static_cast<float>(sc2)));
                    acc = vfmsq_f32(acc, xs_hi, vdupq_n_f32(dmin * static_cast<float>(m2)));
                }
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_neon(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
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
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_k_f32_neon(
                w_q5k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

/* --- ARM64 NEON ActQ8_0 Quantized-Activation Integer SIMD Kernels (ABI 0.10.0) --- */

jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_neon(
    const float* x,
    jxvgpu_act_q8_0_block_t* out_blocks,
    size_t num_blocks
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (num_blocks == 0) return JXVGPU_STATUS_OK;
    if (x == nullptr || out_blocks == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t vmin = vdupq_n_f32(-127.0f);
        const float32x4_t vmax = vdupq_n_f32(127.0f);
        for (size_t b = 0; b < num_blocks; ++b) {
            const float* xb = x + b * 32;
            float32x4_t m = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < 32; i += 4) {
                m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
            }
            const float amax = vmaxvq_f32(m);
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const float32x4_t vid = vdupq_n_f32(id);

            auto quant16 = [&](const float* src, int8_t* dst) -> int16_t {
                const int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 0), vid), vmin), vmax));
                const int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 4), vid), vmin), vmax));
                const int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 8), vid), vmin), vmax));
                const int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 12), vid), vmin), vmax));
                const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                const int8x16_t q16 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
                vst1q_s8(dst, q16);
                return static_cast<int16_t>(vaddvq_s16(vaddq_s16(p01, p23)));
            };
            out_blocks[b].d = d;
            out_blocks[b].sum_q_lo = quant16(xb, out_blocks[b].qs);
            out_blocks[b].sum_q_hi = quant16(xb + 16, out_blocks[b].qs + 16);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_neon(
    const void* w_q4,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const int8x16_t eight = vdupq_n_s8(8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const uint8x16_t p = vld1q_u8(row[b].qs);
                const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask_lo)), eight);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), eight);
                const int8x16_t x0 = vld1q_s8(qx[b].qs);
                const int8x16_t x1 = vld1q_s8(qx[b].qs + 16);
                const int32_t isum = dot32_s8_neon(q0, q1, x0, x1);
                sum += f16_bits_to_f32_neon(row[b].d_f16) * qx[b].d * static_cast<float>(isum);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_neon(
    const void* w_q8,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ8_0* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const int32_t isum = dot32_s8_neon(
                    vld1q_s8(row[b].qs), vld1q_s8(row[b].qs + 16),
                    vld1q_s8(qx[b].qs), vld1q_s8(qx[b].qs + 16));
                sum += f16_bits_to_f32_neon(row[b].d_f16) * qx[b].d * static_cast<float>(isum);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_neon(
    const void* w_q5,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                int8_t qbuf[32];
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    qbuf[i] = static_cast<int8_t>(static_cast<int>((byte & 0x0Fu) | (((qh >> i) & 1u) << 4)) - 16);
                    qbuf[i + 16] = static_cast<int8_t>(static_cast<int>(((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4)) - 16);
                }
                const int32_t isum = dot32_s8_neon(
                    vld1q_s8(qbuf), vld1q_s8(qbuf + 16),
                    vld1q_s8(qx[b].qs), vld1q_s8(qx[b].qs + 16));
                sum += f16_bits_to_f32_neon(row[b].d_f16) * qx[b].d * static_cast<float>(isum);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_neon(
    const void* w_q4k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ4_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                float d_acc = 0.0f, m_acc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4_neon(2 * c, blk.scales, sc0, m0);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc1, m1);
                    const jxvgpu_act_q8_0_block_t& qa = qx[b * 8 + 2 * c];
                    const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + 2 * c + 1];
                    const uint8x16_t p0 = vld1q_u8(blk.qs + c * 32);
                    const uint8x16_t p1 = vld1q_u8(blk.qs + c * 32 + 16);
                    const int32_t dot0 = dot32_s8_neon(
                        vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)),
                        vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)),
                        vld1q_s8(qa.qs), vld1q_s8(qa.qs + 16));
                    const int32_t dot1 = dot32_s8_neon(
                        vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),
                        vld1q_s8(qb.qs), vld1q_s8(qb.qs + 16));
                    const int32_t sq0 = static_cast<int32_t>(qa.sum_q_lo) + static_cast<int32_t>(qa.sum_q_hi);
                    const int32_t sq1 = static_cast<int32_t>(qb.sum_q_lo) + static_cast<int32_t>(qb.sum_q_hi);
                    d_acc += qa.d * static_cast<float>(dot0 * static_cast<int32_t>(sc0))
                           + qb.d * static_cast<float>(dot1 * static_cast<int32_t>(sc1));
                    m_acc += qa.d * static_cast<float>(sq0 * static_cast<int32_t>(m0))
                           + qb.d * static_cast<float>(sq1 * static_cast<int32_t>(m1));
                }
                sum += d * d_acc - dmin * m_acc;
            }
            out[r] = sum;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_neon(
    const void* w_q5k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const uint8x16_t sixteen = vdupq_n_u8(16);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                const uint8x16_t qh0 = vld1q_u8(blk.qh);
                const uint8x16_t qh1 = vld1q_u8(blk.qh + 16);
                float d_acc = 0.0f, m_acc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4_neon(2 * c, blk.scales, sc0, m0);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc1, m1);
                    const jxvgpu_act_q8_0_block_t& qa = qx[b * 8 + 2 * c];
                    const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + 2 * c + 1];
                    const uint8x16_t p0 = vld1q_u8(blk.qs + c * 32);
                    const uint8x16_t p1 = vld1q_u8(blk.qs + c * 32 + 16);
                    const uint8x16_t u1v = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * c)));
                    const uint8x16_t u2v = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * c)));
                    const int8x16_t ql0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p0, mask_lo), vandq_u8(vtstq_u8(qh0, u1v), sixteen)));
                    const int8x16_t ql1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p1, mask_lo), vandq_u8(vtstq_u8(qh1, u1v), sixteen)));
                    const int8x16_t qhi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p0, 4), vandq_u8(vtstq_u8(qh0, u2v), sixteen)));
                    const int8x16_t qhi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p1, 4), vandq_u8(vtstq_u8(qh1, u2v), sixteen)));
                    const int32_t dot0 = dot32_s8_neon(ql0, ql1, vld1q_s8(qa.qs), vld1q_s8(qa.qs + 16));
                    const int32_t dot1 = dot32_s8_neon(qhi0, qhi1, vld1q_s8(qb.qs), vld1q_s8(qb.qs + 16));
                    const int32_t sq0 = static_cast<int32_t>(qa.sum_q_lo) + static_cast<int32_t>(qa.sum_q_hi);
                    const int32_t sq1 = static_cast<int32_t>(qb.sum_q_lo) + static_cast<int32_t>(qb.sum_q_hi);
                    d_acc += qa.d * static_cast<float>(dot0 * static_cast<int32_t>(sc0))
                           + qb.d * static_cast<float>(dot1 * static_cast<int32_t>(sc1));
                    m_acc += qa.d * static_cast<float>(sq0 * static_cast<int32_t>(m0))
                           + qb.d * static_cast<float>(sq1 * static_cast<int32_t>(m1));
                }
                sum += d * d_acc - dmin * m_acc;
            }
            out[r] = sum;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_neon(
    const void* w_q6k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        const uint8x16_t mask_03 = vdupq_n_u8(0x03);
        const int8x16_t thirty_two = vdupq_n_s8(32);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ6_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                float blk_sum = 0.0f;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8_t* ql = blk.ql + nh * 64;
                    const uint8_t* qh = blk.qh + nh * 32;
                    const int8_t* sc = blk.scales + nh * 8;
                    const jxvgpu_act_q8_0_block_t* qb = qx + b * 8 + nh * 4;
                    for (size_t half16 = 0; half16 < 2; ++half16) {
                        const uint8x16_t ql0 = vld1q_u8(ql + half16 * 16);
                        const uint8x16_t ql1 = vld1q_u8(ql + 32 + half16 * 16);
                        const uint8x16_t qhv = vld1q_u8(qh + half16 * 16);
                        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_0f), vshlq_n_u8(vandq_u8(qhv, mask_03), 4))), thirty_two);
                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask_03), 4))), thirty_two);
                        const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask_03), 4))), thirty_two);
                        const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), thirty_two);
                        const int32_t d0 = dot16_s8_neon(q0, vld1q_s8(qb[0].qs + half16 * 16));
                        const int32_t d1 = dot16_s8_neon(q1, vld1q_s8(qb[1].qs + half16 * 16));
                        const int32_t d2 = dot16_s8_neon(q2, vld1q_s8(qb[2].qs + half16 * 16));
                        const int32_t d3 = dot16_s8_neon(q3, vld1q_s8(qb[3].qs + half16 * 16));
                        blk_sum += qb[0].d * static_cast<float>(d0 * static_cast<int32_t>(sc[0 + half16]))
                                 + qb[1].d * static_cast<float>(d1 * static_cast<int32_t>(sc[2 + half16]))
                                 + qb[2].d * static_cast<float>(d2 * static_cast<int32_t>(sc[4 + half16]))
                                 + qb[3].d * static_cast<float>(d3 * static_cast<int32_t>(sc[6 + half16]));
                    }
                }
                sum += d * blk_sum;
            }
            out[r] = sum;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_neon(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float32x4_t vm = vdupq_n_f32(f16_bits_to_f32_neon(row[b].m_f16));
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                uint8_t qbuf[32];
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    qbuf[i] = static_cast<uint8_t>((byte & 0x0Fu) | (((qh >> i) & 1u) << 4));
                    qbuf[i + 16] = static_cast<uint8_t>(((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4));
                }
                const float* xb = x + b * 32;
                float32x4_t blk_q = vdupq_n_f32(0.0f);
                float32x4_t blk_x = vdupq_n_f32(0.0f);
                for (size_t off = 0; off < 32; off += 16) {
                    const uint8x16_t q16 = vld1q_u8(qbuf + off);
                    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
                    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
                    const float32x4_t x0 = vld1q_f32(xb + off);
                    const float32x4_t x1 = vld1q_f32(xb + off + 4);
                    const float32x4_t x2 = vld1q_f32(xb + off + 8);
                    const float32x4_t x3 = vld1q_f32(xb + off + 12);
                    blk_x = vaddq_f32(blk_x, vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), x0);
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), x1);
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), x2);
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), x3);
                }
                acc = vfmaq_f32(vfmaq_f32(acc, blk_x, vm), blk_q, vd);
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_neon(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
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
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_1_f32_neon(
                w_q5_1, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_neon(
    const void* w_q5_1,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_1))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_1 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                int8_t qbuf[32];
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    qbuf[i] = static_cast<int8_t>((byte & 0x0Fu) | (((qh >> i) & 1u) << 4));
                    qbuf[i + 16] = static_cast<int8_t>(((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4));
                }
                const int32_t isum = dot32_s8_neon(
                    vld1q_s8(qbuf), vld1q_s8(qbuf + 16),
                    vld1q_s8(qx[b].qs), vld1q_s8(qx[b].qs + 16));
                const int32_t sum_q = static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi);
                sum += qx[b].d * (f16_bits_to_f32_neon(row[b].d_f16) * static_cast<float>(isum)
                                + f16_bits_to_f32_neon(row[b].m_f16) * static_cast<float>(sum_q));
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

/* --- ABI 0.11.0 Batched ActQ8_0 GEMM (ARM64 NEON) --- */
#if JXVGPU_HAS_ARM_NEON_TU
namespace {
template <typename RawBlk, size_t ActPerBlk, typename MatvecFn>
inline jxvgpu_status_t matmul_q8_0_neon_driver(
    const void* w,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride,
    MatvecFn matvec_fn
) {
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlk)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * ActPerBlk, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const size_t act_stride = blocks_per_row * ActPerBlk;
    for (size_t s = 0; s < seq_len; ++s) {
        const jxvgpu_status_t st = matvec_fn(w, qx + s * act_stride, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
}
} // namespace
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_neon(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ4_0, 1>(
        w_q4, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q4_0_q8_0_neon);
#else
    (void)w_q4; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_neon(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ8_0, 1>(
        w_q8, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q8_0_q8_0_neon);
#else
    (void)w_q8; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_neon(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ5_0, 1>(
        w_q5, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_0_q8_0_neon);
#else
    (void)w_q5; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_neon(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ5_1, 1>(
        w_q5_1, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_1_q8_0_neon);
#else
    (void)w_q5_1; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_neon(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ4_K, 8>(
        w_q4k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q4_k_q8_0_neon);
#else
    (void)w_q4k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_neon(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ5_K, 8>(
        w_q5k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_k_q8_0_neon);
#else
    (void)w_q5k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_neon(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ6_K, 8>(
        w_q6k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q6_k_q8_0_neon);
#else
    (void)w_q6k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"

#if JXVGPU_HAS_ARM_NEON_TU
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

inline void unpack_q3_k_scales_neon(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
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

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_neon(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const uint8x16_t mask_03 = vdupq_n_u8(0x03);
        const uint8x16_t four_u8 = vdupq_n_u8(4);
        const int8x16_t four_s8 = vdupq_n_s8(4);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_neon(blk.scales, sc);
                const uint8x16_t hm0 = vld1q_u8(blk.hmask);
                const uint8x16_t hm1 = vld1q_u8(blk.hmask + 16);
                const float* xb = x + b * 256;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8x16_t qv0 = vld1q_u8(blk.qs + nh * 32);
                    const uint8x16_t qv1 = vld1q_u8(blk.qs + nh * 32 + 16);
                    for (size_t grp = 0; grp < 4; ++grp) {
                        const size_t k = nh * 4 + grp;
                        const uint8x16_t mv = vdupq_n_u8(static_cast<uint8_t>(1u << k));
                        const uint8x16_t lo0 = (grp == 0) ? vandq_u8(qv0, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv0, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv0, 4), mask_03)
                                                          : vshrq_n_u8(qv0, 6);
                        const uint8x16_t lo1 = (grp == 0) ? vandq_u8(qv1, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv1, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv1, 4), mask_03)
                                                          : vshrq_n_u8(qv1, 6);
                        const int8x16_t qs0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, vandq_u8(vtstq_u8(hm0, mv), four_u8))), four_s8);
                        const int8x16_t qs1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, vandq_u8(vtstq_u8(hm1, mv), four_u8))), four_s8);
                        const float32x4_t dl0 = vdupq_n_f32(d * static_cast<float>(sc[2 * k + 0]));
                        const float32x4_t dl1 = vdupq_n_f32(d * static_cast<float>(sc[2 * k + 1]));
                        const float* xk = xb + k * 32;
                        auto mac16 = [&](int8x16_t q, float32x4_t dl, const float* xp) {
                            const int16x8_t qlo = vmovl_s8(vget_low_s8(q));
                            const int16x8_t qhi = vmovl_s8(vget_high_s8(q));
                            float32x4_t t = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))), vld1q_f32(xp + 0));
                            t = vfmaq_f32(t, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vld1q_f32(xp + 4));
                            t = vfmaq_f32(t, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))), vld1q_f32(xp + 8));
                            t = vfmaq_f32(t, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vld1q_f32(xp + 12));
                            acc = vfmaq_f32(acc, t, dl);
                        };
                        mac16(qs0, dl0, xk + 0);
                        mac16(qs1, dl1, xk + 16);
                    }
                }
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_neon(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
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
    const size_t in_cols = blocks_per_row * 256;
    for (size_t s = 0; s < seq_len; ++s) {
        const jxvgpu_status_t st = jxvgpu_kernel_matvec_q3_k_f32_neon(
            w_q3k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_q3k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_neon(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const uint8x16_t mask_03 = vdupq_n_u8(0x03);
        const uint8x16_t four_u8 = vdupq_n_u8(4);
        const int8x16_t four_s8 = vdupq_n_s8(4);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_neon(blk.scales, sc);
                const uint8x16_t hm0 = vld1q_u8(blk.hmask);
                const uint8x16_t hm1 = vld1q_u8(blk.hmask + 16);
                float blk_sum = 0.0f;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8x16_t qv0 = vld1q_u8(blk.qs + nh * 32);
                    const uint8x16_t qv1 = vld1q_u8(blk.qs + nh * 32 + 16);
                    for (size_t grp = 0; grp < 4; ++grp) {
                        const size_t k = nh * 4 + grp;
                        const uint8x16_t mv = vdupq_n_u8(static_cast<uint8_t>(1u << k));
                        const uint8x16_t lo0 = (grp == 0) ? vandq_u8(qv0, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv0, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv0, 4), mask_03)
                                                          : vshrq_n_u8(qv0, 6);
                        const uint8x16_t lo1 = (grp == 0) ? vandq_u8(qv1, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv1, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv1, 4), mask_03)
                                                          : vshrq_n_u8(qv1, 6);
                        const int8x16_t qs0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, vandq_u8(vtstq_u8(hm0, mv), four_u8))), four_s8);
                        const int8x16_t qs1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, vandq_u8(vtstq_u8(hm1, mv), four_u8))), four_s8);
                        const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + k];
                        const int32_t d0 = dot16_s8_neon(qs0, vld1q_s8(qb.qs));
                        const int32_t d1 = dot16_s8_neon(qs1, vld1q_s8(qb.qs + 16));
                        blk_sum += qb.d * static_cast<float>(
                            d0 * static_cast<int32_t>(sc[2 * k + 0]) + d1 * static_cast<int32_t>(sc[2 * k + 1]));
                    }
                }
                sum += d * blk_sum;
            }
            out[r] = sum;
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

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_neon(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ3_K, 8>(
        w_q3k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q3_k_q8_0_neon);
#else
    (void)w_q3k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
