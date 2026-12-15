#include "jxvgpu_kernels_abi.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

} // namespace

int main() {
    if (jxvgpu_get_abi_info(nullptr) != JXVGPU_STATUS_INVALID_ARG) {
        return fail("jxvgpu_get_abi_info(nullptr) should return INVALID_ARG");
    }

    jxvgpu_abi_info_t info{};
    if (jxvgpu_get_abi_info(&info) != JXVGPU_STATUS_OK) {
        return fail("jxvgpu_get_abi_info(&info) failed");
    }
    if (info.abi_major != JXVGPU_ABI_MAJOR || info.abi_minor != JXVGPU_ABI_MINOR) {
        return fail("ABI version mismatch");
    }
    if (info.pointer_size_bytes != sizeof(void*)) {
        return fail("Pointer size mismatch");
    }
    if (info.compiler_id == nullptr || std::strlen(info.compiler_id) == 0) {
        return fail("Empty compiler_id");
    }

    constexpr size_t N = 259; // non-multiple of 8/16 to test scalar tails
    std::vector<float> a(N), b(N), out_ref(N, 0.0f), out_simd(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>(i) * 0.5f - 30.0f;
        b[i] = static_cast<float>(N - i) * 0.25f;
    }

    if (jxvgpu_kernel_vec_add_f32_scalar(a.data(), b.data(), out_ref.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_add scalar failed");
    }
    if (jxvgpu_kernel_vec_add_f32_avx2(a.data(), b.data(), out_simd.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_add avx2 failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(out_ref[i] - out_simd[i]) > 1e-6f) {
            return fail("vec_add avx2 mismatch vs scalar");
        }
    }

    // Matmul verification (scalar vs avx2)
    constexpr size_t M = 17, K = 23, COL = 19;
    std::vector<float> ma(M * K, 1.5f), mb(K * COL, 2.0f), mc_ref(M * COL, 0.0f), mc_avx2(M * COL, 0.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(ma.data(), mb.data(), mc_ref.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
        return fail("matmul scalar failed");
    }
    if (jxvgpu_kernel_matmul_f32_avx2_rows(ma.data(), mb.data(), mc_avx2.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
        return fail("matmul avx2 failed");
    }
    for (size_t i = 0; i < M * COL; ++i) {
        if (std::fabs(mc_ref[i] - mc_avx2[i]) > 1e-4f || std::fabs(mc_ref[i] - (1.5f * 2.0f * K)) > 1e-4f) {
            return fail("matmul numerical mismatch");
        }
    }

    // Sub-slice row-partitioned MatMul test (JXV-C01 regression: tightly bounded c_rows with row_start > 0)
    constexpr size_t ROW_START = 5;
    constexpr size_t ROW_END = 13;
    std::vector<float> sub_ref((ROW_END - ROW_START) * COL, -1.0f);
    std::vector<float> sub_avx2((ROW_END - ROW_START) * COL, -1.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(
            ma.data(), mb.data(), sub_ref.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK) {
        return fail("matmul scalar sub-slice failed");
    }
    if (jxvgpu_kernel_matmul_f32_avx2_rows(
            ma.data(), mb.data(), sub_avx2.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK) {
        return fail("matmul avx2 sub-slice failed");
    }
    for (size_t i = 0; i < (ROW_END - ROW_START) * COL; ++i) {
        if (std::fabs(sub_ref[i] - sub_avx2[i]) > 1e-4f || std::fabs(sub_ref[i] - (1.5f * 2.0f * K)) > 1e-4f) {
            return fail("matmul sub-slice numerical mismatch");
        }
    }

    // Reduce sum & RMSNorm verification (scalar vs avx2)
    float sum_ref = 0.0f, sum_avx2 = 0.0f;
    if (jxvgpu_kernel_reduce_sum_f32_scalar(a.data(), N, &sum_ref) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_reduce_sum_f32_avx2(a.data(), N, &sum_avx2) != JXVGPU_STATUS_OK ||
        std::fabs(sum_ref - sum_avx2) > 1e-2f) {
        return fail("reduce_sum avx2 mismatch vs scalar");
    }

    std::vector<float> norm_w(N, 1.25f), norm_ref(N, 0.0f), norm_avx2(N, 0.0f);
    if (jxvgpu_kernel_rms_norm_f32_scalar(a.data(), norm_w.data(), norm_ref.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_rms_norm_f32_avx2(a.data(), norm_w.data(), norm_avx2.data(), N, 1e-5f) != JXVGPU_STATUS_OK) {
        return fail("rms_norm failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(norm_ref[i] - norm_avx2[i]) > 1e-5f) {
            return fail("rms_norm avx2 mismatch vs scalar");
        }
    }

    // LayerNorm, Softmax & GELU verification (scalar vs avx2)
    std::vector<float> ln_bias(N), ln_ref(N, 0.0f), ln_avx2(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        ln_bias[i] = static_cast<float>(i % 5) * 0.02f - 0.04f;
    }
    if (jxvgpu_kernel_layer_norm_f32_scalar(a.data(), norm_w.data(), ln_bias.data(), ln_ref.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_layer_norm_f32_avx2(a.data(), norm_w.data(), ln_bias.data(), ln_avx2.data(), N, 1e-5f) != JXVGPU_STATUS_OK) {
        return fail("layer_norm failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(ln_ref[i] - ln_avx2[i]) > 2e-4f) {
            return fail("layer_norm avx2 mismatch vs scalar");
        }
    }

    std::vector<float> sm_ref(N, 0.0f), sm_avx2(N, 0.0f);
    if (jxvgpu_kernel_softmax_f32_scalar(a.data(), sm_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_softmax_f32_avx2(a.data(), sm_avx2.data(), N) != JXVGPU_STATUS_OK) {
        return fail("softmax failed");
    }
    double sm_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(sm_ref[i] - sm_avx2[i]) > 2e-6f) {
            return fail("softmax avx2 mismatch vs scalar");
        }
        sm_sum += static_cast<double>(sm_avx2[i]);
    }
    if (std::fabs(sm_sum - 1.0) > 1e-5) {
        return fail("softmax avx2 does not sum to 1");
    }

    std::vector<float> gelu_ref(N, 0.0f), gelu_avx2(N, 0.0f);
    if (jxvgpu_kernel_gelu_f32_scalar(a.data(), gelu_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_gelu_f32_avx2(a.data(), gelu_avx2.data(), N) != JXVGPU_STATUS_OK) {
        return fail("gelu failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(gelu_ref[i] - gelu_avx2[i]) > 2e-5f) {
            return fail("gelu avx2 mismatch vs scalar");
        }
    }
    // F16 multi-row GEMV verification (scalar vs avx2 F16C)
    constexpr size_t R = 11, C = 37;
    std::vector<uint16_t> w16(R * C, 0x3C00u); // f16(1.0)
    std::vector<float> xv(C, 0.5f), mv_ref(R, 0.0f), mv_avx2(R, 0.0f);
    if (jxvgpu_kernel_matvec_f16_f32_scalar(w16.data(), xv.data(), mv_ref.data(), R, C) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_f16_f32_avx2(w16.data(), xv.data(), mv_avx2.data(), R, C) != JXVGPU_STATUS_OK) {
        return fail("matvec_f16 failed");
    }
    for (size_t r = 0; r < R; ++r) {
        if (std::fabs(mv_ref[r] - mv_avx2[r]) > 1e-4f || std::fabs(mv_ref[r] - (0.5f * C)) > 1e-4f) {
            return fail("matvec_f16 numerical mismatch");
        }
    }

    std::printf(
        "PASS: jxvgpu_abi_tests (ABI %u.%u.%u, compiler=%s, std=%s, profile=%s)\n",
        info.abi_major,
        info.abi_minor,
        info.abi_patch,
        info.compiler_id,
        info.cxx_standard,
        info.build_profile
    );
    return 0;
}
