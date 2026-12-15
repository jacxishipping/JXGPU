#ifndef JXVGPU_KERNELS_ABI_VALIDATE_HPP
#define JXVGPU_KERNELS_ABI_VALIDATE_HPP

#include "jxvgpu_kernels_abi.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace jxvgpu_abi {

inline bool mul_overflows(size_t a, size_t b) noexcept {
    return a != 0 && b > (std::numeric_limits<size_t>::max() / a);
}

inline bool mul3_overflows(size_t a, size_t b, size_t c) noexcept {
    if (mul_overflows(a, b)) {
        return true;
    }
    return mul_overflows(a * b, c);
}

inline jxvgpu_status_t validate_matmul_rows(
    const float* a,
    const float* b,
    float* c_rows,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) noexcept {
    if (row_start > row_end || row_end > m) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (mul3_overflows(m, k, sizeof(float)) ||
        mul3_overflows(k, n, sizeof(float)) ||
        mul3_overflows(row_end - row_start, n, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (m == 0 || k == 0 || n == 0 || row_start == row_end) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || c_rows == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    return JXVGPU_STATUS_OK;
}

inline jxvgpu_status_t validate_rms_norm(
    const float* input,
    const float* weight,
    float* out,
    size_t len,
    float eps
) noexcept {
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || weight == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    return JXVGPU_STATUS_OK;
}

inline jxvgpu_status_t validate_matvec(
    const void* w,
    const float* x,
    float* out,
    size_t out_rows,
    size_t inner,
    size_t elem_bytes,
    size_t required_w_align
) noexcept {
    if (mul3_overflows(out_rows, inner, elem_bytes)) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w == nullptr || (inner > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (required_w_align > 1 &&
        (reinterpret_cast<uintptr_t>(w) % required_w_align) != 0) {
        return JXVGPU_STATUS_MISALIGNED;
    }
    return JXVGPU_STATUS_OK;
}

} // namespace jxvgpu_abi

#endif // JXVGPU_KERNELS_ABI_VALIDATE_HPP
