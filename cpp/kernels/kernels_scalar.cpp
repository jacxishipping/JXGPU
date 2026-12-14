#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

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
    float* c,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
    if (m == 0 || k == 0 || n == 0 || row_start >= row_end) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || c == nullptr || row_end > m) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        constexpr size_t TILE_K = 64;
        constexpr size_t TILE_N = 64;

        for (size_t i = row_start; i < row_end; ++i) {
            std::memset(&c[i * n], 0, n * sizeof(float));
        }

        for (size_t kk = 0; kk < k; kk += TILE_K) {
            const size_t k_lim = std::min(kk + TILE_K, k);
            for (size_t jj = 0; jj < n; jj += TILE_N) {
                const size_t j_lim = std::min(jj + TILE_N, n);
                for (size_t i = row_start; i < row_end; ++i) {
                    float* c_row = &c[i * n];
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

} // extern "C"
