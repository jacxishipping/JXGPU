#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

inline float f16_bits_to_f32(uint16_t half) noexcept {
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

inline float dot_q8_row_scalar(const RawBlockQ8_0* blocks, const float* x, size_t num_blocks) noexcept {
    double total = 0.0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float d = f16_bits_to_f32(blocks[b].d_f16);
        const float* xb = x + b * 32;
        float block_acc = 0.0f;
        for (size_t i = 0; i < 32; ++i) {
            block_acc += static_cast<float>(blocks[b].qs[i]) * xb[i];
        }
        total += static_cast<double>(block_acc) * static_cast<double>(d);
    }
    return static_cast<float>(total);
}

inline float dot_q4_row_scalar(const RawBlockQ4_0* blocks, const float* x, size_t num_blocks) noexcept {
    double total = 0.0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float d = f16_bits_to_f32(blocks[b].d_f16);
        const float* xb = x + b * 32;
        float block_acc = 0.0f;
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t byte = blocks[b].qs[i];
            const int32_t q0 = static_cast<int32_t>(byte & 0x0fu) - 8;
            const int32_t q1 = static_cast<int32_t>((byte >> 4) & 0x0fu) - 8;
            block_acc += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
        }
        total += static_cast<double>(block_acc) * static_cast<double>(d);
    }
    return static_cast<float>(total);
}

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_scalar(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        for (size_t i = 0; i < len; ++i) {
            out[i] = a[i] * b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_relu_f32_scalar(
    const float* input,
    float* out,
    size_t len
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        for (size_t i = 0; i < len; ++i) {
            const float v = input[i];
            out[i] = v > 0.0f ? v : 0.0f;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_f32_scalar_rows(
    const float* a,
    const float* b,
    float* c_rows,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end);
    if (chk != JXVGPU_STATUS_OK || m == 0 || k == 0 || n == 0 || row_start == row_end) {
        return chk;
    }

    try {
        constexpr size_t TILE_K = 64;
        constexpr size_t TILE_N = 64;
        const size_t local_rows = row_end - row_start;

        std::memset(c_rows, 0, local_rows * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += TILE_K) {
            const size_t k_lim = std::min(kk + TILE_K, k);
            for (size_t jj = 0; jj < n; jj += TILE_N) {
                const size_t j_lim = std::min(jj + TILE_N, n);
                for (size_t i = row_start; i < row_end; ++i) {
                    float* c_row = &c_rows[(i - row_start) * n];
                    const float* a_row = &a[i * k];
                    for (size_t p = kk; p < k_lim; ++p) {
                        const float a_ip = a_row[p];
                        const float* b_row = &b[p * n];
                        for (size_t j = jj; j < j_lim; ++j) {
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
}

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_scalar(
    const float* input,
    size_t len,
    float* out_sum
) {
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
        double acc = 0.0;
        for (size_t i = 0; i < len; ++i) {
            acc += static_cast<double>(input[i]);
        }
        *out_sum = static_cast<float>(acc);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_scalar(
    const float* input,
    const float* weight,
    float* out,
    size_t len,
    float eps
) {
    const jxvgpu_status_t chk = jxvgpu_abi::validate_rms_norm(input, weight, out, len, eps);
    if (chk != JXVGPU_STATUS_OK || len == 0) {
        return chk;
    }
    try {
        double sum_sq = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const double v = static_cast<double>(input[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        for (size_t i = 0; i < len; ++i) {
            out[i] = input[i] * inv_rms * weight[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_scalar(
    const void* q8_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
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
        *out_sum = dot_q8_row_scalar(static_cast<const RawBlockQ8_0*>(q8_blocks), x, num_blocks);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_scalar(
    const void* q4_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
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
        *out_sum = dot_q4_row_scalar(static_cast<const RawBlockQ4_0*>(q4_blocks), x, num_blocks);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_scalar(
    const float* w,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w, x, out, out_rows, in_cols, sizeof(float), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        for (size_t r = 0; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            double acc = 0.0;
            for (size_t c = 0; c < in_cols; ++c) {
                acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            }
            out[r] = static_cast<float>(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_scalar(
    const uint16_t* w_f16,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_f16, x, out, out_rows, in_cols, sizeof(uint16_t), 2);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        for (size_t r = 0; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            double acc = 0.0;
            for (size_t c = 0; c < in_cols; ++c) {
                acc += static_cast<double>(f16_bits_to_f32(wr[c])) * static_cast<double>(x[c]);
            }
            out[r] = static_cast<float>(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_scalar(
    const void* w_q8,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q8, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ8_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t r = 0; r < out_rows; ++r) {
            out[r] = dot_q8_row_scalar(base + r * blocks_per_row, x, blocks_per_row);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_scalar(
    const void* w_q4,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        for (size_t r = 0; r < out_rows; ++r) {
            out[r] = dot_q4_row_scalar(base + r * blocks_per_row, x, blocks_per_row);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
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

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_scalar(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q6k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ6_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            double total = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ6_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                const float* xb = x + b * 256;
                float b_sum = 0.0f;
                for (size_t n_half = 0; n_half < 2; ++n_half) {
                    const float* yh = xb + n_half * 128;
                    const uint8_t* ql = blk.ql + n_half * 64;
                    const uint8_t* qh = blk.qh + n_half * 32;
                    const int8_t* sc = blk.scales + n_half * 8;
                    for (size_t l = 0; l < 32; ++l) {
                        const size_t is = l / 16;
                        const int32_t q1 = static_cast<int32_t>((ql[l] & 0x0Fu) | ((qh[l] & 3u) << 4)) - 32;
                        const int32_t q2 = static_cast<int32_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int32_t q3 = static_cast<int32_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int32_t q4 = static_cast<int32_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        b_sum += static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * yh[l];
                        b_sum += static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * yh[l + 32];
                        b_sum += static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * yh[l + 64];
                        b_sum += static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * yh[l + 96];
                    }
                }
                total += static_cast<double>(d * b_sum);
            }
            out[r] = static_cast<float>(total);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_scalar(
    const void* w_q4,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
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
        for (size_t s = 0; s < seq_len; ++s) {
            const float* xs = x + s * in_cols;
            float* os = out + s * out_stride;
            for (size_t r = 0; r < out_rows; ++r) {
                os[r] = dot_q4_row_scalar(base + r * blocks_per_row, xs, blocks_per_row);
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_scalar(
    const void* w_q4_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4_1);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_1* row = base + r * blocks_per_row;
            double total = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float d = f16_bits_to_f32(row[b].d_f16);
                const float m = f16_bits_to_f32(row[b].m_f16);
                const float* xb = x + b * 32;
                float sum_qx = 0.0f;
                float sum_x = 0.0f;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    const float q0 = static_cast<float>(byte & 0x0fu);
                    const float q1 = static_cast<float>((byte >> 4) & 0x0fu);
                    sum_qx += q0 * xb[i] + q1 * xb[i + 16];
                    sum_x += xb[i] + xb[i + 16];
                }
                total += static_cast<double>(sum_qx * d + sum_x * m);
            }
            out[r] = static_cast<float>(total);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_scalar(
    const void* w_q8,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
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
        for (size_t s = 0; s < seq_len; ++s) {
            const float* xs = x + s * in_cols;
            float* os = out + s * out_stride;
            for (size_t r = 0; r < out_rows; ++r) {
                os[r] = dot_q8_row_scalar(base + r * blocks_per_row, xs, blocks_per_row);
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_scalar(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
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
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q6_k_f32_scalar(
                w_q6k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) {
                return st;
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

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

inline void get_scale_min_k4_scalar(size_t j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
} // namespace

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_scalar(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            double total = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ4_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                const float dmin = f16_bits_to_f32(blk.dmin_f16);
                const float* xb = x + b * 256;
                float b_sum = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_scalar(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_scalar(2 * c + 1, blk.scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float min1 = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float min2 = dmin * static_cast<float>(m2);
                    const uint8_t* qp = blk.qs + c * 32;
                    const float* xc = xb + c * 64;
                    float s_q0 = 0.0f, s_x0 = 0.0f, s_q1 = 0.0f, s_x1 = 0.0f;
                    for (size_t l = 0; l < 32; ++l) {
                        const uint8_t byte = qp[l];
                        s_q0 += static_cast<float>(byte & 0x0Fu) * xc[l];
                        s_x0 += xc[l];
                        s_q1 += static_cast<float>((byte >> 4) & 0x0Fu) * xc[l + 32];
                        s_x1 += xc[l + 32];
                    }
                    b_sum += (d1 * s_q0 - min1 * s_x0) + (d2 * s_q1 - min2 * s_x1);
                }
                total += static_cast<double>(b_sum);
            }
            out[r] = static_cast<float>(total);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_scalar(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
    if (out_stride < out_rows) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q4k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q4_k_f32_scalar(
                w_q4k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) {
                return st;
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_scalar(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_0, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5_0);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            double total = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float d = f16_bits_to_f32(row[b].d_f16);
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                const float* xb = x + b * 32;
                float block_acc = 0.0f;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    const uint32_t xh_0 = ((qh >> i) & 1u) << 4;
                    const uint32_t xh_1 = ((qh >> (i + 16)) & 1u) << 4;
                    const int32_t q0 = static_cast<int32_t>((byte & 0x0Fu) | xh_0) - 16;
                    const int32_t q1 = static_cast<int32_t>(((byte >> 4) & 0x0Fu) | xh_1) - 16;
                    block_acc += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
                }
                total += static_cast<double>(block_acc) * static_cast<double>(d);
            }
            out[r] = static_cast<float>(total);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_scalar(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
    if (out_stride < out_rows) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q5_0 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_0_f32_scalar(
                w_q5_0, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) {
                return st;
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

/* --- ABI 0.9.0 Quantized-Activation Integer Reference Kernels --- */
jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_scalar(
    const float* x,
    jxvgpu_act_q8_0_block_t* out_blocks,
    size_t num_blocks
) {
    if (num_blocks == 0) return JXVGPU_STATUS_OK;
    if (x == nullptr || out_blocks == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        for (size_t b = 0; b < num_blocks; ++b) {
            const float* xb = x + b * 32;
            float amax = 0.0f;
            for (size_t i = 0; i < 32; ++i) {
                const float v = std::fabs(xb[i]);
                if (v > amax) amax = v;
            }
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            int32_t sum_lo = 0;
            int32_t sum_hi = 0;
            for (size_t i = 0; i < 16; ++i) {
                const int32_t qi = std::clamp(static_cast<int32_t>(std::nearbyintf(xb[i] * id)), -127, 127);
                out_blocks[b].qs[i] = static_cast<int8_t>(qi);
                sum_lo += qi;
            }
            for (size_t i = 16; i < 32; ++i) {
                const int32_t qi = std::clamp(static_cast<int32_t>(std::nearbyintf(xb[i] * id)), -127, 127);
                out_blocks[b].qs[i] = static_cast<int8_t>(qi);
                sum_hi += qi;
            }
            out_blocks[b].d = d;
            out_blocks[b].sum_q_lo = static_cast<int16_t>(sum_lo);
            out_blocks[b].sum_q_hi = static_cast<int16_t>(sum_hi);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_scalar(
    const void* w_q4,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float dw = f16_bits_to_f32(row[b].d_f16);
                int32_t isum = 0;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    isum += static_cast<int32_t>(byte & 0x0Fu) * static_cast<int32_t>(qx[b].qs[i]);
                    isum += static_cast<int32_t>(byte >> 4) * static_cast<int32_t>(qx[b].qs[i + 16]);
                }
                const int32_t sum_q = static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi);
                sum += dw * qx[b].d * static_cast<float>(isum - (sum_q << 3));
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_scalar(
    const void* w_q8,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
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
                const float dw = f16_bits_to_f32(row[b].d_f16);
                int32_t isum = 0;
                for (size_t i = 0; i < 32; ++i) {
                    isum += static_cast<int32_t>(row[b].qs[i]) * static_cast<int32_t>(qx[b].qs[i]);
                }
                sum += dw * qx[b].d * static_cast<float>(isum);
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_scalar(
    const void* w_q5,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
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
                const float dw = f16_bits_to_f32(row[b].d_f16);
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                int32_t isum = 0;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    const uint32_t q0 = (byte & 0x0Fu) | (((qh >> i) & 1u) << 4);
                    const uint32_t q1 = ((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4);
                    isum += static_cast<int32_t>(q0) * static_cast<int32_t>(qx[b].qs[i]);
                    isum += static_cast<int32_t>(q1) * static_cast<int32_t>(qx[b].qs[i + 16]);
                }
                const int32_t sum_q = static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi);
                sum += dw * qx[b].d * static_cast<float>(isum - (sum_q << 4));
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_scalar(
    const void* w_q4k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ4_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                const float dmin = f16_bits_to_f32(blk.dmin_f16);
                float d_acc = 0.0f;
                float m_acc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4_scalar(2 * c, blk.scales, sc0, m0);
                    get_scale_min_k4_scalar(2 * c + 1, blk.scales, sc1, m1);
                    const jxvgpu_act_q8_0_block_t& qa = qx[b * 8 + 2 * c];
                    const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + 2 * c + 1];
                    const uint8_t* qp = blk.qs + c * 32;
                    int32_t dot0 = 0, dot1 = 0;
                    for (size_t i = 0; i < 32; ++i) {
                        dot0 += static_cast<int32_t>(qp[i] & 0x0Fu) * static_cast<int32_t>(qa.qs[i]);
                        dot1 += static_cast<int32_t>(qp[i] >> 4) * static_cast<int32_t>(qb.qs[i]);
                    }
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
}

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_scalar(
    const void* w_q6k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ6_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                float blk_sum = 0.0f;
                for (size_t n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t* ql = blk.ql + n_half * 64;
                    const uint8_t* qh = blk.qh + n_half * 32;
                    const int8_t* sc = blk.scales + n_half * 8;
                    const jxvgpu_act_q8_0_block_t* qh_x = qx + b * 8 + n_half * 4;
                    int32_t dot_lo[4] = {0, 0, 0, 0};
                    int32_t dot_hi[4] = {0, 0, 0, 0};
                    for (size_t l = 0; l < 32; ++l) {
                        const uint32_t q1 = (ql[l] & 0x0Fu) | ((static_cast<uint32_t>(qh[l]) & 3u) << 4);
                        const uint32_t q2 = (ql[l + 32] & 0x0Fu) | (((static_cast<uint32_t>(qh[l]) >> 2) & 3u) << 4);
                        const uint32_t q3 = (ql[l] >> 4) | (((static_cast<uint32_t>(qh[l]) >> 4) & 3u) << 4);
                        const uint32_t q4 = (ql[l + 32] >> 4) | (((static_cast<uint32_t>(qh[l]) >> 6) & 3u) << 4);
                        int32_t* dst = (l < 16) ? dot_lo : dot_hi;
                        dst[0] += static_cast<int32_t>(q1) * static_cast<int32_t>(qh_x[0].qs[l]);
                        dst[1] += static_cast<int32_t>(q2) * static_cast<int32_t>(qh_x[1].qs[l]);
                        dst[2] += static_cast<int32_t>(q3) * static_cast<int32_t>(qh_x[2].qs[l]);
                        dst[3] += static_cast<int32_t>(q4) * static_cast<int32_t>(qh_x[3].qs[l]);
                    }
                    for (size_t k = 0; k < 4; ++k) {
                        const int32_t lo_adj = dot_lo[k] - (static_cast<int32_t>(qh_x[k].sum_q_lo) << 5);
                        const int32_t hi_adj = dot_hi[k] - (static_cast<int32_t>(qh_x[k].sum_q_hi) << 5);
                        const int32_t s_comb = static_cast<int32_t>(sc[2 * k]) * lo_adj
                                             + static_cast<int32_t>(sc[2 * k + 1]) * hi_adj;
                        blk_sum += qh_x[k].d * static_cast<float>(s_comb);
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
}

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

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_scalar(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            double total = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                const float dmin = f16_bits_to_f32(blk.dmin_f16);
                const float* xb = x + b * 256;
                float b_sum = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_scalar(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_scalar(2 * c + 1, blk.scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float min1 = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float min2 = dmin * static_cast<float>(m2);
                    const uint8_t* qp = blk.qs + c * 32;
                    const float* xc = xb + c * 64;
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
                    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
                    float s_q0 = 0.0f, s_x0 = 0.0f, s_q1 = 0.0f, s_x1 = 0.0f;
                    for (size_t l = 0; l < 32; ++l) {
                        const uint8_t byte = qp[l];
                        const uint8_t hb = blk.qh[l];
                        const uint32_t q0 = (byte & 0x0Fu) + ((hb & u1) ? 16u : 0u);
                        const uint32_t q1 = ((byte >> 4) & 0x0Fu) + ((hb & u2) ? 16u : 0u);
                        s_q0 += static_cast<float>(q0) * xc[l];
                        s_x0 += xc[l];
                        s_q1 += static_cast<float>(q1) * xc[l + 32];
                        s_x1 += xc[l + 32];
                    }
                    b_sum += (d1 * s_q0 - min1 * s_x0) + (d2 * s_q1 - min2 * s_x1);
                }
                total += static_cast<double>(b_sum);
            }
            out[r] = static_cast<float>(total);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_scalar(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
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
    const size_t in_cols = blocks_per_row * 256;
    for (size_t s = 0; s < seq_len; ++s) {
        const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_k_f32_scalar(
            w_q5k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_scalar(
    const void* w_q5k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                const float dmin = f16_bits_to_f32(blk.dmin_f16);
                float d_acc = 0.0f;
                float m_acc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4_scalar(2 * c, blk.scales, sc0, m0);
                    get_scale_min_k4_scalar(2 * c + 1, blk.scales, sc1, m1);
                    const jxvgpu_act_q8_0_block_t& qa = qx[b * 8 + 2 * c];
                    const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + 2 * c + 1];
                    const uint8_t* qp = blk.qs + c * 32;
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
                    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
                    int32_t dot0 = 0, dot1 = 0;
                    for (size_t i = 0; i < 32; ++i) {
                        const uint8_t hb = blk.qh[i];
                        const uint32_t q0 = (qp[i] & 0x0Fu) + ((hb & u1) ? 16u : 0u);
                        const uint32_t q1 = ((qp[i] >> 4) & 0x0Fu) + ((hb & u2) ? 16u : 0u);
                        dot0 += static_cast<int32_t>(q0) * static_cast<int32_t>(qa.qs[i]);
                        dot1 += static_cast<int32_t>(q1) * static_cast<int32_t>(qb.qs[i]);
                    }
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
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_scalar(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            double total = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float d = f16_bits_to_f32(row[b].d_f16);
                const float m = f16_bits_to_f32(row[b].m_f16);
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                const float* xb = x + b * 32;
                float s_q = 0.0f;
                float s_x = 0.0f;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    const uint32_t q0 = (byte & 0x0Fu) | (((qh >> i) & 1u) << 4);
                    const uint32_t q1 = ((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4);
                    s_q += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
                    s_x += xb[i] + xb[i + 16];
                }
                total += static_cast<double>(d * s_q + m * s_x);
            }
            out[r] = static_cast<float>(total);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_scalar(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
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
    const size_t in_cols = blocks_per_row * 32;
    for (size_t s = 0; s < seq_len; ++s) {
        const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_1_f32_scalar(
            w_q5_1, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_scalar(
    const void* w_q5_1,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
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
                const float d = f16_bits_to_f32(row[b].d_f16);
                const float m = f16_bits_to_f32(row[b].m_f16);
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                int32_t isum = 0;
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    const uint32_t q0 = (byte & 0x0Fu) | (((qh >> i) & 1u) << 4);
                    const uint32_t q1 = ((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4);
                    isum += static_cast<int32_t>(q0) * static_cast<int32_t>(qx[b].qs[i]);
                    isum += static_cast<int32_t>(q1) * static_cast<int32_t>(qx[b].qs[i + 16]);
                }
                const int32_t sum_q = static_cast<int32_t>(qx[b].sum_q_lo) + static_cast<int32_t>(qx[b].sum_q_hi);
                sum += qx[b].d * (d * static_cast<float>(isum) + m * static_cast<float>(sum_q));
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"

/* --- ABI 0.11.0 Batched ActQ8_0 GEMM (Scalar Reference) --- */
namespace {
template <typename RawBlk, size_t ActPerBlk, typename MatvecFn>
inline jxvgpu_status_t matmul_q8_0_scalar_driver(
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

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_scalar(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ4_0, 1>(
        w_q4, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q4_0_q8_0_scalar);
}
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_scalar(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ8_0, 1>(
        w_q8, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q8_0_q8_0_scalar);
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_scalar(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ5_0, 1>(
        w_q5, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_0_q8_0_scalar);
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_scalar(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ5_1, 1>(
        w_q5_1, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_1_q8_0_scalar);
}
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_scalar(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ4_K, 8>(
        w_q4k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q4_k_q8_0_scalar);
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_scalar(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ5_K, 8>(
        w_q5k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_k_q8_0_scalar);
}
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_scalar(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
    return matmul_q8_0_scalar_driver<RawBlockQ6_K, 8>(
        w_q6k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q6_k_q8_0_scalar);
}

} // extern "C"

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

inline void unpack_q3_k_scales_scalar(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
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

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_scalar(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row
) {
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            double sum = 0.0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ3_K& blk = row[b];
                const double d_all = static_cast<double>(f16_bits_to_f32(blk.d_f16));
                int8_t sc[16];
                unpack_q3_k_scales_scalar(blk.scales, sc);
                const float* xb = x + b * 256;
                size_t is = 0;
                uint8_t m = 1;
                size_t xi = 0;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8_t* q = blk.qs + nh * 32;
                    for (size_t j = 0; j < 4; ++j) {
                        const uint32_t shift = static_cast<uint32_t>(j * 2);
                        const double dl0 = d_all * static_cast<double>(sc[is++]);
                        double acc0 = 0.0;
                        for (size_t l = 0; l < 16; ++l) {
                            const int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u) - ((blk.hmask[l] & m) ? 0 : 4);
                            acc0 += static_cast<double>(qv) * static_cast<double>(xb[xi++]);
                        }
                        sum += dl0 * acc0;
                        const double dl1 = d_all * static_cast<double>(sc[is++]);
                        double acc1 = 0.0;
                        for (size_t l = 16; l < 32; ++l) {
                            const int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u) - ((blk.hmask[l] & m) ? 0 : 4);
                            acc1 += static_cast<double>(qv) * static_cast<double>(xb[xi++]);
                        }
                        sum += dl1 * acc1;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            out[r] = static_cast<float>(sum);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_scalar(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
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
        const jxvgpu_status_t st = jxvgpu_kernel_matvec_q3_k_f32_scalar(
            w_q3k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
}

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_scalar(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row
) {
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_bits_to_f32(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_scalar(blk.scales, sc);
                float blk_sum = 0.0f;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8_t* q = blk.qs + nh * 32;
                    for (size_t j = 0; j < 4; ++j) {
                        const size_t k = nh * 4 + j;
                        const uint32_t shift = static_cast<uint32_t>(j * 2);
                        const uint8_t m = static_cast<uint8_t>(1u << k);
                        const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + k];
                        int32_t s0 = 0, s1 = 0;
                        for (size_t l = 0; l < 16; ++l) {
                            const int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u) - ((blk.hmask[l] & m) ? 0 : 4);
                            s0 += qv * static_cast<int32_t>(qb.qs[l]);
                        }
                        for (size_t l = 16; l < 32; ++l) {
                            const int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u) - ((blk.hmask[l] & m) ? 0 : 4);
                            s1 += qv * static_cast<int32_t>(qb.qs[l]);
                        }
                        blk_sum += qb.d * static_cast<float>(
                            s0 * static_cast<int32_t>(sc[2 * k + 0]) + s1 * static_cast<int32_t>(sc[2 * k + 1]));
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
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_scalar(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
    return matmul_q8_0_scalar_driver<RawBlockQ3_K, 8>(
        w_q3k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q3_k_q8_0_scalar);
}

} // extern "C"
