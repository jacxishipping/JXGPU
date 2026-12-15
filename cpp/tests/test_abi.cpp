#include "jxvgpu_kernels_abi.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

struct RuntimeX86Features {
    bool avx2_fma = false;
    bool f16c = false;
    bool avx512f = false;
};

RuntimeX86Features detect_x86_features() {
    RuntimeX86Features f{};
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    uint32_t eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
#if defined(_MSC_VER)
    int regs1[4] = {0};
    int regs7[4] = {0};
    __cpuid(regs1, 1);
    __cpuidex(regs7, 7, 0);
    eax1 = static_cast<uint32_t>(regs1[0]);
    ebx1 = static_cast<uint32_t>(regs1[1]);
    ecx1 = static_cast<uint32_t>(regs1[2]);
    edx1 = static_cast<uint32_t>(regs1[3]);
    eax7 = static_cast<uint32_t>(regs7[0]);
    ebx7 = static_cast<uint32_t>(regs7[1]);
    ecx7 = static_cast<uint32_t>(regs7[2]);
    edx7 = static_cast<uint32_t>(regs7[3]);
#else
    __cpuid(1, eax1, ebx1, ecx1, edx1);
    __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
#endif
    (void)eax1; (void)ebx1; (void)edx1; (void)eax7; (void)ecx7; (void)edx7;
    const bool osxsave = (ecx1 & (1u << 27)) != 0;
    if (osxsave) {
        uint64_t xcr0 = 0;
#if defined(_MSC_VER)
        xcr0 = _xgetbv(0);
#else
        uint32_t xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
        const bool ymm_ok = (xcr0 & 0x6u) == 0x6u;
        const bool zmm_ok = (xcr0 & 0xE6u) == 0xE6u;
        const bool has_fma = (ecx1 & (1u << 12)) != 0;
        const bool has_f16c = (ecx1 & (1u << 29)) != 0;
        const bool has_avx2 = (ebx7 & (1u << 5)) != 0;
        const bool has_avx512f = (ebx7 & (1u << 16)) != 0;
        f.avx2_fma = ymm_ok && has_avx2 && has_fma;
        f.f16c = ymm_ok && has_f16c;
        f.avx512f = zmm_ok && has_avx512f;
    }
#endif
    return f;
}

} // namespace

int main() {
    const RuntimeX86Features cpu = detect_x86_features();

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
    if (cpu.avx2_fma) {
        if (jxvgpu_kernel_vec_add_f32_avx2(a.data(), b.data(), out_simd.data(), N) != JXVGPU_STATUS_OK) {
            return fail("vec_add avx2 failed");
        }
        for (size_t i = 0; i < N; ++i) {
            if (std::fabs(out_ref[i] - out_simd[i]) > 1e-6f) {
                return fail("vec_add avx2 mismatch vs scalar");
            }
        }
    }
    if (cpu.avx512f) {
        std::fill(out_simd.begin(), out_simd.end(), 0.0f);
        if (jxvgpu_kernel_vec_add_f32_avx512(a.data(), b.data(), out_simd.data(), N) != JXVGPU_STATUS_OK) {
            return fail("vec_add avx512 failed");
        }
        for (size_t i = 0; i < N; ++i) {
            if (std::fabs(out_ref[i] - out_simd[i]) > 1e-6f) {
                return fail("vec_add avx512 mismatch vs scalar");
            }
        }
    }

    // Matmul verification (scalar vs runtime-detected SIMD)
    constexpr size_t M = 17, K = 23, COL = 19;
    std::vector<float> ma(M * K, 1.5f), mb(K * COL, 2.0f), mc_ref(M * COL, 0.0f), mc_simd(M * COL, 0.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(ma.data(), mb.data(), mc_ref.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
        return fail("matmul scalar failed");
    }
    if (cpu.avx2_fma) {
        if (jxvgpu_kernel_matmul_f32_avx2_rows(ma.data(), mb.data(), mc_simd.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
            return fail("matmul avx2 failed");
        }
        for (size_t i = 0; i < M * COL; ++i) {
            if (std::fabs(mc_ref[i] - mc_simd[i]) > 1e-4f || std::fabs(mc_ref[i] - (1.5f * 2.0f * K)) > 1e-4f) {
                return fail("matmul avx2 numerical mismatch");
            }
        }
    }
    if (cpu.avx512f) {
        std::fill(mc_simd.begin(), mc_simd.end(), 0.0f);
        if (jxvgpu_kernel_matmul_f32_avx512_rows(ma.data(), mb.data(), mc_simd.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
            return fail("matmul avx512 failed");
        }
        for (size_t i = 0; i < M * COL; ++i) {
            if (std::fabs(mc_ref[i] - mc_simd[i]) > 1e-4f) {
                return fail("matmul avx512 numerical mismatch");
            }
        }
    }

    // Sub-slice row-partitioned MatMul test (JXV-C01 regression: tightly bounded c_rows with row_start > 0)
    constexpr size_t ROW_START = 5;
    constexpr size_t ROW_END = 13;
    std::vector<float> sub_ref((ROW_END - ROW_START) * COL, -1.0f);
    std::vector<float> sub_simd((ROW_END - ROW_START) * COL, -1.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(
            ma.data(), mb.data(), sub_ref.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK) {
        return fail("matmul scalar sub-slice failed");
    }
    if (cpu.avx2_fma) {
        if (jxvgpu_kernel_matmul_f32_avx2_rows(
                ma.data(), mb.data(), sub_simd.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK) {
            return fail("matmul avx2 sub-slice failed");
        }
        for (size_t i = 0; i < (ROW_END - ROW_START) * COL; ++i) {
            if (std::fabs(sub_ref[i] - sub_simd[i]) > 1e-4f || std::fabs(sub_ref[i] - (1.5f * 2.0f * K)) > 1e-4f) {
                return fail("matmul sub-slice numerical mismatch");
            }
        }
    }

    // Reduce sum & RMSNorm verification
    float sum_ref = 0.0f, sum_simd = 0.0f;
    if (jxvgpu_kernel_reduce_sum_f32_scalar(a.data(), N, &sum_ref) != JXVGPU_STATUS_OK) {
        return fail("reduce_sum scalar failed");
    }
    if (cpu.avx2_fma) {
        if (jxvgpu_kernel_reduce_sum_f32_avx2(a.data(), N, &sum_simd) != JXVGPU_STATUS_OK ||
            std::fabs(sum_ref - sum_simd) > 1e-2f) {
            return fail("reduce_sum avx2 mismatch vs scalar");
        }
    }

    std::vector<float> norm_w(N, 1.25f), norm_ref(N, 0.0f), norm_simd(N, 0.0f);
    if (jxvgpu_kernel_rms_norm_f32_scalar(a.data(), norm_w.data(), norm_ref.data(), N, 1e-5f) != JXVGPU_STATUS_OK) {
        return fail("rms_norm scalar failed");
    }
    if (cpu.avx2_fma) {
        if (jxvgpu_kernel_rms_norm_f32_avx2(a.data(), norm_w.data(), norm_simd.data(), N, 1e-5f) != JXVGPU_STATUS_OK) {
            return fail("rms_norm avx2 failed");
        }
        for (size_t i = 0; i < N; ++i) {
            if (std::fabs(norm_ref[i] - norm_simd[i]) > 1e-5f) {
                return fail("rms_norm avx2 mismatch vs scalar");
            }
        }
    }

    // F16 multi-row GEMV verification (guarded by AVX2+FMA+F16C)
    constexpr size_t R = 11, C = 37;
    std::vector<uint16_t> w16(R * C, 0x3C00u); // f16(1.0)
    std::vector<float> xv(C, 0.5f), mv_ref(R, 0.0f), mv_simd(R, 0.0f);
    if (jxvgpu_kernel_matvec_f16_f32_scalar(w16.data(), xv.data(), mv_ref.data(), R, C) != JXVGPU_STATUS_OK) {
        return fail("matvec_f16 scalar failed");
    }
    if (cpu.avx2_fma && cpu.f16c) {
        if (jxvgpu_kernel_matvec_f16_f32_avx2(w16.data(), xv.data(), mv_simd.data(), R, C) != JXVGPU_STATUS_OK) {
            return fail("matvec_f16 avx2 failed");
        }
        for (size_t r = 0; r < R; ++r) {
            if (std::fabs(mv_ref[r] - mv_simd[r]) > 1e-4f || std::fabs(mv_ref[r] - (0.5f * C)) > 1e-4f) {
                return fail("matvec_f16 numerical mismatch");
            }
        }
    }

    // R6.4 C ABI boundary hardening tests: null pointers, inverted ranges, size_t overflow,
    // invalid eps (0, negative, NaN, Inf), and misaligned FP16 weight buffers.
    const size_t huge = std::numeric_limits<size_t>::max();
    if (jxvgpu_kernel_vec_add_f32_scalar(nullptr, b.data(), out_ref.data(), 4) != JXVGPU_STATUS_INVALID_ARG) {
        return fail("vec_add null pointer must return INVALID_ARG");
    }
    if (jxvgpu_kernel_matmul_f32_scalar_rows(ma.data(), mb.data(), mc_ref.data(), M, K, COL, 5, 3) != JXVGPU_STATUS_INVALID_ARG) {
        return fail("matmul row_start > row_end must return INVALID_ARG");
    }
    if (jxvgpu_kernel_matmul_f32_scalar_rows(ma.data(), mb.data(), mc_ref.data(), huge, 2, 2, 0, 1) != JXVGPU_STATUS_OVERFLOW) {
        return fail("matmul m*k overflow must return OVERFLOW");
    }
    if (jxvgpu_kernel_matvec_f32_scalar(ma.data(), xv.data(), mv_ref.data(), huge, 2) != JXVGPU_STATUS_OVERFLOW) {
        return fail("matvec_f32 overflow must return OVERFLOW");
    }
    const float bad_eps_vals[4] = {
        0.0f,
        -1e-5f,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity()
    };
    for (float bad_eps : bad_eps_vals) {
        if (jxvgpu_kernel_rms_norm_f32_scalar(a.data(), norm_w.data(), norm_ref.data(), N, bad_eps) != JXVGPU_STATUS_INVALID_ARG) {
            return fail("rms_norm invalid eps must return INVALID_ARG");
        }
    }
    alignas(16) uint8_t odd_buf[64] = {0};
    const auto* misaligned_f16 = reinterpret_cast<const uint16_t*>(odd_buf + 1);
    if (jxvgpu_kernel_matvec_f16_f32_scalar(misaligned_f16, xv.data(), mv_ref.data(), 1, 4) != JXVGPU_STATUS_MISALIGNED) {
        return fail("misaligned w_f16 must return MISALIGNED");
    }

    // ABI 0.6.0 Q6_K multi-row SIMD parity & overflow checks
    constexpr size_t Q6_ROWS = 5;
    constexpr size_t Q6_BPR = 2;
    std::vector<uint8_t> q6_w(Q6_ROWS * Q6_BPR * 210, 0);
    std::vector<float> q6_x(Q6_BPR * 256, 0.0f);
    for (size_t i = 0; i < q6_x.size(); ++i) {
        q6_x[i] = (static_cast<float>(i % 23) - 11.0f) * 0.05f;
    }
    for (size_t r = 0; r < Q6_ROWS; ++r) {
        for (size_t blk_idx = 0; blk_idx < Q6_BPR; ++blk_idx) {
            uint8_t* blk = q6_w.data() + (r * Q6_BPR + blk_idx) * 210;
            for (size_t i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>((r * 19 + blk_idx * 7 + i * 5) & 0xFFu);
            for (size_t i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>((r * 13 + blk_idx * 11 + i * 3) & 0xFFu);
            for (size_t i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((r + blk_idx + i) % 15) - 7));
            blk[208] = 0x00; blk[209] = 0x38; // f16 0.5
        }
    }
    std::vector<float> q6_ref(Q6_ROWS, 0.0f), q6_simd(Q6_ROWS, 0.0f);
    if (jxvgpu_kernel_matvec_q6_k_f32_scalar(q6_w.data(), q6_x.data(), q6_ref.data(), Q6_ROWS, Q6_BPR) != JXVGPU_STATUS_OK) {
        return fail("matvec_q6_k scalar failed");
    }
    if (jxvgpu_kernel_matvec_q6_k_f32_scalar(q6_w.data(), q6_x.data(), q6_ref.data(), huge, 2) != JXVGPU_STATUS_OVERFLOW) {
        return fail("matvec_q6_k overflow must return OVERFLOW");
    }
    if (cpu.avx2_fma && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q6_k_f32_avx2(q6_w.data(), q6_x.data(), q6_simd.data(), Q6_ROWS, Q6_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q6_k avx2 failed");
        }
        for (size_t r = 0; r < Q6_ROWS; ++r) {
            if (std::fabs(q6_ref[r] - q6_simd[r]) > 1e-3f) return fail("matvec_q6_k avx2 mismatch");
        }
    }
    if (cpu.avx512f && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q6_k_f32_avx512(q6_w.data(), q6_x.data(), q6_simd.data(), Q6_ROWS, Q6_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q6_k avx512 failed");
        }
        for (size_t r = 0; r < Q6_ROWS; ++r) {
            if (std::fabs(q6_ref[r] - q6_simd[r]) > 1e-3f) return fail("matvec_q6_k avx512 mismatch");
        }
    }

    // ABI 0.7.0 Q4_1 multi-row SIMD parity & overflow checks
    constexpr size_t Q41_ROWS = 7;
    constexpr size_t Q41_BPR = 3;
    std::vector<uint8_t> q41_w(Q41_ROWS * Q41_BPR * 20, 0);
    std::vector<float> q41_x(Q41_BPR * 32, 0.0f);
    for (size_t i = 0; i < q41_x.size(); ++i) {
        q41_x[i] = (static_cast<float>(i % 19) - 9.0f) * 0.1f;
    }
    for (size_t r = 0; r < Q41_ROWS; ++r) {
        for (size_t blk_idx = 0; blk_idx < Q41_BPR; ++blk_idx) {
            uint8_t* blk = q41_w.data() + (r * Q41_BPR + blk_idx) * 20;
            blk[0] = 0x00; blk[1] = 0x38; // d = 0.5
            blk[2] = 0x00; blk[3] = 0xBC; // m = -1.0
            for (size_t i = 0; i < 16; ++i) {
                blk[4 + i] = static_cast<uint8_t>(((r * 5 + blk_idx * 3 + i) & 0x0Fu) |
                                                  (((r * 7 + blk_idx * 2 + i + 1) & 0x0Fu) << 4));
            }
        }
    }
    std::vector<float> q41_ref(Q41_ROWS, 0.0f), q41_simd(Q41_ROWS, 0.0f);
    if (jxvgpu_kernel_matvec_q4_1_f32_scalar(q41_w.data(), q41_x.data(), q41_ref.data(), Q41_ROWS, Q41_BPR) != JXVGPU_STATUS_OK) {
        return fail("matvec_q4_1 scalar failed");
    }
    if (jxvgpu_kernel_matvec_q4_1_f32_scalar(q41_w.data(), q41_x.data(), q41_ref.data(), huge, 2) != JXVGPU_STATUS_OVERFLOW) {
        return fail("matvec_q4_1 overflow must return OVERFLOW");
    }
    if (cpu.avx2_fma && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q4_1_f32_avx2(q41_w.data(), q41_x.data(), q41_simd.data(), Q41_ROWS, Q41_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q4_1 avx2 failed");
        }
        for (size_t r = 0; r < Q41_ROWS; ++r) {
            if (std::fabs(q41_ref[r] - q41_simd[r]) > 1e-3f) return fail("matvec_q4_1 avx2 mismatch");
        }
    }
    if (cpu.avx512f && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q4_1_f32_avx512(q41_w.data(), q41_x.data(), q41_simd.data(), Q41_ROWS, Q41_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q4_1 avx512 failed");
        }
        for (size_t r = 0; r < Q41_ROWS; ++r) {
            if (std::fabs(q41_ref[r] - q41_simd[r]) > 1e-3f) return fail("matvec_q4_1 avx512 mismatch");
        }
    }

    // ABI 0.7.0 batched Q8_0 GEMM parity across seq_len = {1, 3, 8, 10}
    constexpr size_t Q8_ROWS = 5;
    constexpr size_t Q8_BPR = 3;
    std::vector<uint8_t> q8_w(Q8_ROWS * Q8_BPR * 34, 0);
    for (size_t r = 0; r < Q8_ROWS; ++r) {
        for (size_t blk_idx = 0; blk_idx < Q8_BPR; ++blk_idx) {
            uint8_t* blk = q8_w.data() + (r * Q8_BPR + blk_idx) * 34;
            blk[0] = 0x00; blk[1] = 0x34; // d = 0.25
            for (size_t i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((r * 13 + blk_idx * 7 + i * 5) % 41) - 20));
            }
        }
    }
    const size_t test_seqs[4] = {1, 3, 8, 10};
    for (size_t seq : test_seqs) {
        std::vector<float> bx(seq * Q8_BPR * 32, 0.0f);
        for (size_t i = 0; i < bx.size(); ++i) {
            bx[i] = (static_cast<float>(i % 29) - 14.0f) * 0.05f;
        }
        std::vector<float> bo_ref(seq * Q8_ROWS, 0.0f), bo_simd(seq * Q8_ROWS, 0.0f);
        if (jxvgpu_kernel_matmul_q8_0_f32_scalar(q8_w.data(), bx.data(), bo_ref.data(), seq, Q8_ROWS, Q8_BPR, Q8_ROWS) != JXVGPU_STATUS_OK) {
            return fail("matmul_q8_0 scalar failed");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q8_0_f32_avx2(q8_w.data(), bx.data(), bo_simd.data(), seq, Q8_ROWS, Q8_BPR, Q8_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q8_0 avx2 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 1e-3f) return fail("matmul_q8_0 avx2 mismatch");
            }
        }
        if (cpu.avx512f && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q8_0_f32_avx512(q8_w.data(), bx.data(), bo_simd.data(), seq, Q8_ROWS, Q8_BPR, Q8_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q8_0 avx512 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 1e-3f) return fail("matmul_q8_0 avx512 mismatch");
            }
        }
    }

    // ABI 0.7.0 batched Q6_K GEMM parity across seq_len = {1, 3, 8, 10}
    for (size_t seq : test_seqs) {
        std::vector<float> bx(seq * Q6_BPR * 256, 0.0f);
        for (size_t i = 0; i < bx.size(); ++i) {
            bx[i] = (static_cast<float>(i % 23) - 11.0f) * 0.04f;
        }
        std::vector<float> bo_ref(seq * Q6_ROWS, 0.0f), bo_simd(seq * Q6_ROWS, 0.0f);
        if (jxvgpu_kernel_matmul_q6_k_f32_scalar(q6_w.data(), bx.data(), bo_ref.data(), seq, Q6_ROWS, Q6_BPR, Q6_ROWS) != JXVGPU_STATUS_OK) {
            return fail("matmul_q6_k scalar failed");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q6_k_f32_avx2(q6_w.data(), bx.data(), bo_simd.data(), seq, Q6_ROWS, Q6_BPR, Q6_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q6_k avx2 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 2e-3f) return fail("matmul_q6_k avx2 mismatch");
            }
        }
        if (cpu.avx512f && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q6_k_f32_avx512(q6_w.data(), bx.data(), bo_simd.data(), seq, Q6_ROWS, Q6_BPR, Q6_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q6_k avx512 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 2e-3f) return fail("matmul_q6_k avx512 mismatch");
            }
        }
    }
    if (jxvgpu_kernel_matmul_q6_k_f32_scalar(q6_w.data(), q6_x.data(), q6_ref.data(), 1, Q6_ROWS, Q6_BPR, Q6_ROWS - 1) != JXVGPU_STATUS_INVALID_ARG) {
        return fail("matmul_q6_k out_stride < out_rows must return INVALID_ARG");
    }

    // ABI 0.8.0 Q4_K matvec & batched GEMM parity (scalar vs AVX2 vs AVX-512)
    constexpr size_t Q4K_ROWS = 5;
    constexpr size_t Q4K_BPR = 2;
    std::vector<uint8_t> q4k_w(Q4K_ROWS * Q4K_BPR * 144, 0);
    for (size_t r = 0; r < Q4K_ROWS; ++r) {
        for (size_t blk_idx = 0; blk_idx < Q4K_BPR; ++blk_idx) {
            uint8_t* blk = q4k_w.data() + (r * Q4K_BPR + blk_idx) * 144;
            blk[0] = 0x00; blk[1] = 0x34; // d = 0.25
            blk[2] = 0x00; blk[3] = 0x30; // dmin = 0.125
            for (size_t i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>((r * 23 + blk_idx * 17 + i * 11 + 5) & 0xFFu);
            for (size_t i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>((r * 13 + blk_idx * 7 + i * 5) & 0xFFu);
        }
    }
    std::vector<float> q4k_x(Q4K_BPR * 256, 0.0f), q4k_ref(Q4K_ROWS, 0.0f), q4k_simd(Q4K_ROWS, 0.0f);
    for (size_t i = 0; i < q4k_x.size(); ++i) q4k_x[i] = (static_cast<float>(i % 27) - 13.0f) * 0.05f;
    if (jxvgpu_kernel_matvec_q4_k_f32_scalar(q4k_w.data(), q4k_x.data(), q4k_ref.data(), Q4K_ROWS, Q4K_BPR) != JXVGPU_STATUS_OK) {
        return fail("matvec_q4_k scalar failed");
    }
    if (cpu.avx2_fma && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q4_k_f32_avx2(q4k_w.data(), q4k_x.data(), q4k_simd.data(), Q4K_ROWS, Q4K_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q4_k avx2 failed");
        }
        for (size_t r = 0; r < Q4K_ROWS; ++r) {
            if (std::fabs(q4k_ref[r] - q4k_simd[r]) > 2e-3f) return fail("matvec_q4_k avx2 mismatch");
        }
    }
    if (cpu.avx512f && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q4_k_f32_avx512(q4k_w.data(), q4k_x.data(), q4k_simd.data(), Q4K_ROWS, Q4K_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q4_k avx512 failed");
        }
        for (size_t r = 0; r < Q4K_ROWS; ++r) {
            if (std::fabs(q4k_ref[r] - q4k_simd[r]) > 2e-3f) return fail("matvec_q4_k avx512 mismatch");
        }
    }
    for (size_t seq : test_seqs) {
        std::vector<float> bx(seq * Q4K_BPR * 256, 0.0f);
        for (size_t i = 0; i < bx.size(); ++i) bx[i] = (static_cast<float>(i % 31) - 15.0f) * 0.03f;
        std::vector<float> bo_ref(seq * Q4K_ROWS, 0.0f), bo_simd(seq * Q4K_ROWS, 0.0f);
        if (jxvgpu_kernel_matmul_q4_k_f32_scalar(q4k_w.data(), bx.data(), bo_ref.data(), seq, Q4K_ROWS, Q4K_BPR, Q4K_ROWS) != JXVGPU_STATUS_OK) {
            return fail("matmul_q4_k scalar failed");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q4_k_f32_avx2(q4k_w.data(), bx.data(), bo_simd.data(), seq, Q4K_ROWS, Q4K_BPR, Q4K_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q4_k avx2 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 2e-3f) return fail("matmul_q4_k avx2 mismatch");
            }
        }
        if (cpu.avx512f && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q4_k_f32_avx512(q4k_w.data(), bx.data(), bo_simd.data(), seq, Q4K_ROWS, Q4K_BPR, Q4K_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q4_k avx512 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 2e-3f) return fail("matmul_q4_k avx512 mismatch");
            }
        }
    }

    // ABI 0.8.0 Q5_0 matvec & batched GEMM parity (scalar vs AVX2 vs AVX-512)
    constexpr size_t Q5_ROWS = 7;
    constexpr size_t Q5_BPR = 3;
    std::vector<uint8_t> q5_w(Q5_ROWS * Q5_BPR * 22, 0);
    for (size_t r = 0; r < Q5_ROWS; ++r) {
        for (size_t blk_idx = 0; blk_idx < Q5_BPR; ++blk_idx) {
            uint8_t* blk = q5_w.data() + (r * Q5_BPR + blk_idx) * 22;
            blk[0] = 0x00; blk[1] = 0x38; // d = 0.5
            blk[2] = static_cast<uint8_t>((r * 37 + blk_idx * 19 + 0xA5u) & 0xFFu);
            blk[3] = static_cast<uint8_t>((r * 29 + blk_idx * 13 + 0x5Au) & 0xFFu);
            blk[4] = static_cast<uint8_t>((r * 17 + blk_idx * 11 + 0x3Cu) & 0xFFu);
            blk[5] = static_cast<uint8_t>((r * 43 + blk_idx * 23 + 0xC3u) & 0xFFu);
            for (size_t i = 0; i < 16; ++i) blk[6 + i] = static_cast<uint8_t>((r * 11 + blk_idx * 7 + i * 3) & 0xFFu);
        }
    }
    std::vector<float> q5_x(Q5_BPR * 32, 0.0f), q5_ref(Q5_ROWS, 0.0f), q5_simd(Q5_ROWS, 0.0f);
    for (size_t i = 0; i < q5_x.size(); ++i) q5_x[i] = (static_cast<float>(i % 21) - 10.0f) * 0.08f;
    if (jxvgpu_kernel_matvec_q5_0_f32_scalar(q5_w.data(), q5_x.data(), q5_ref.data(), Q5_ROWS, Q5_BPR) != JXVGPU_STATUS_OK) {
        return fail("matvec_q5_0 scalar failed");
    }
    if (cpu.avx2_fma && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q5_0_f32_avx2(q5_w.data(), q5_x.data(), q5_simd.data(), Q5_ROWS, Q5_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q5_0 avx2 failed");
        }
        for (size_t r = 0; r < Q5_ROWS; ++r) {
            if (std::fabs(q5_ref[r] - q5_simd[r]) > 1e-3f) return fail("matvec_q5_0 avx2 mismatch");
        }
    }
    if (cpu.avx512f && cpu.f16c) {
        if (jxvgpu_kernel_matvec_q5_0_f32_avx512(q5_w.data(), q5_x.data(), q5_simd.data(), Q5_ROWS, Q5_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q5_0 avx512 failed");
        }
        for (size_t r = 0; r < Q5_ROWS; ++r) {
            if (std::fabs(q5_ref[r] - q5_simd[r]) > 1e-3f) return fail("matvec_q5_0 avx512 mismatch");
        }
    }
    for (size_t seq : test_seqs) {
        std::vector<float> bx(seq * Q5_BPR * 32, 0.0f);
        for (size_t i = 0; i < bx.size(); ++i) bx[i] = (static_cast<float>(i % 19) - 9.0f) * 0.07f;
        std::vector<float> bo_ref(seq * Q5_ROWS, 0.0f), bo_simd(seq * Q5_ROWS, 0.0f);
        if (jxvgpu_kernel_matmul_q5_0_f32_scalar(q5_w.data(), bx.data(), bo_ref.data(), seq, Q5_ROWS, Q5_BPR, Q5_ROWS) != JXVGPU_STATUS_OK) {
            return fail("matmul_q5_0 scalar failed");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q5_0_f32_avx2(q5_w.data(), bx.data(), bo_simd.data(), seq, Q5_ROWS, Q5_BPR, Q5_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q5_0 avx2 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 1e-3f) return fail("matmul_q5_0 avx2 mismatch");
            }
        }
        if (cpu.avx512f && cpu.f16c) {
            if (jxvgpu_kernel_matmul_q5_0_f32_avx512(q5_w.data(), bx.data(), bo_simd.data(), seq, Q5_ROWS, Q5_BPR, Q5_ROWS) != JXVGPU_STATUS_OK) {
                return fail("matmul_q5_0 avx512 failed");
            }
            for (size_t i = 0; i < bo_ref.size(); ++i) {
                if (std::fabs(bo_ref[i] - bo_simd[i]) > 1e-3f) return fail("matmul_q5_0 avx512 mismatch");
            }
        }
    }

    // ABI 0.9.0 ActQ8_0 quantization & integer maddubs_epi16 GEMV parity (scalar vs AVX2)
    static_assert(sizeof(jxvgpu_act_q8_0_block_t) == 40, "jxvgpu_act_q8_0_block_t must be 40 bytes");
    if (jxvgpu_quantize_act_q8_0_f32_scalar(nullptr, nullptr, 1) != JXVGPU_STATUS_INVALID_ARG) {
        return fail("quantize_act_q8_0 nullptr must return INVALID_ARG");
    }
    {
        constexpr size_t Q_ROWS = 9; // exercises 4-row unroll + 1-row tail
        constexpr size_t Q_BPR = 4;  // includes a zero block at b == 2
        std::vector<float> act_x(Q_BPR * 32, 0.0f);
        for (size_t i = 0; i < act_x.size(); ++i) {
            if (i >= 64 && i < 96) {
                act_x[i] = 0.0f; // all-zero block
            } else {
                act_x[i] = (static_cast<float>((i * 17) % 41) - 20.0f) * 0.13f;
            }
        }
        std::vector<jxvgpu_act_q8_0_block_t> qx_scalar(Q_BPR);
        std::vector<jxvgpu_act_q8_0_block_t> qx_avx2(Q_BPR);
        if (jxvgpu_quantize_act_q8_0_f32_scalar(act_x.data(), qx_scalar.data(), Q_BPR) != JXVGPU_STATUS_OK) {
            return fail("quantize_act_q8_0 scalar failed");
        }
        if (qx_scalar[2].d != 0.0f || qx_scalar[2].sum_q_lo != 0 || qx_scalar[2].sum_q_hi != 0) {
            return fail("quantize_act_q8_0 zero block must have d == 0 and sum_q == 0");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_quantize_act_q8_0_f32_avx2(act_x.data(), qx_avx2.data(), Q_BPR) != JXVGPU_STATUS_OK) {
                return fail("quantize_act_q8_0 avx2 failed");
            }
            for (size_t bi = 0; bi < Q_BPR; ++bi) {
                if (std::fabs(qx_scalar[bi].d - qx_avx2[bi].d) > 1e-6f) {
                    return fail("quantize_act_q8_0 avx2 d mismatch");
                }
                if (std::abs(static_cast<int>(qx_scalar[bi].sum_q_lo) - static_cast<int>(qx_avx2[bi].sum_q_lo)) > 2 ||
                    std::abs(static_cast<int>(qx_scalar[bi].sum_q_hi) - static_cast<int>(qx_avx2[bi].sum_q_hi)) > 2) {
                    return fail("quantize_act_q8_0 avx2 sum_q mismatch");
                }
                for (size_t i = 0; i < 32; ++i) {
                    if (std::abs(static_cast<int>(qx_scalar[bi].qs[i]) - static_cast<int>(qx_avx2[bi].qs[i])) > 1) {
                        return fail("quantize_act_q8_0 avx2 qs mismatch");
                    }
                }
            }
        }

        // Q4_0 x ActQ8_0
        std::vector<uint8_t> w_q4(Q_ROWS * Q_BPR * 18, 0);
        for (size_t r = 0; r < Q_ROWS; ++r) {
            for (size_t bi = 0; bi < Q_BPR; ++bi) {
                uint8_t* blk = w_q4.data() + (r * Q_BPR + bi) * 18;
                blk[0] = 0x00; blk[1] = 0x38; // d = 0.5
                for (size_t i = 0; i < 16; ++i) blk[2 + i] = static_cast<uint8_t>((r * 29 + bi * 13 + i * 7 + 3) & 0xFFu);
            }
        }
        std::vector<float> out_f32(Q_ROWS, 0.0f), out_q_s(Q_ROWS, 0.0f), out_q_a(Q_ROWS, 0.0f);
        if (jxvgpu_kernel_matvec_q4_0_f32_scalar(w_q4.data(), act_x.data(), out_f32.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK ||
            jxvgpu_kernel_matvec_q4_0_q8_0_scalar(w_q4.data(), qx_scalar.data(), out_q_s.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q4_0_q8_0 scalar failed");
        }
        for (size_t r = 0; r < Q_ROWS; ++r) {
            if (std::fabs(out_f32[r] - out_q_s[r]) > 1.0f) return fail("matvec_q4_0_q8_0 scalar far from f32");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matvec_q4_0_q8_0_avx2(w_q4.data(), qx_scalar.data(), out_q_a.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK) {
                return fail("matvec_q4_0_q8_0 avx2 failed");
            }
            for (size_t r = 0; r < Q_ROWS; ++r) {
                if (std::fabs(out_q_s[r] - out_q_a[r]) > 1e-3f) return fail("matvec_q4_0_q8_0 avx2 mismatch vs scalar");
            }
        }

        // Q8_0 x ActQ8_0 (including -128 edge weight to verify zero maddubs_epi16 saturation)
        std::vector<uint8_t> w_q8(Q_ROWS * Q_BPR * 34, 0);
        for (size_t r = 0; r < Q_ROWS; ++r) {
            for (size_t bi = 0; bi < Q_BPR; ++bi) {
                uint8_t* blk = w_q8.data() + (r * Q_BPR + bi) * 34;
                blk[0] = 0x00; blk[1] = 0x34; // d = 0.25
                for (size_t i = 0; i < 32; ++i) {
                    int8_t v = (i == 0 && bi == 0) ? static_cast<int8_t>(-128)
                                                   : static_cast<int8_t>(((r * 19 + bi * 31 + i * 11) % 255) - 127);
                    blk[2 + i] = static_cast<uint8_t>(v);
                }
            }
        }
        if (jxvgpu_kernel_matvec_q8_0_f32_scalar(w_q8.data(), act_x.data(), out_f32.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK ||
            jxvgpu_kernel_matvec_q8_0_q8_0_scalar(w_q8.data(), qx_scalar.data(), out_q_s.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q8_0_q8_0 scalar failed");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matvec_q8_0_q8_0_avx2(w_q8.data(), qx_scalar.data(), out_q_a.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK) {
                return fail("matvec_q8_0_q8_0 avx2 failed");
            }
            for (size_t r = 0; r < Q_ROWS; ++r) {
                if (std::fabs(out_q_s[r] - out_q_a[r]) > 1e-3f) return fail("matvec_q8_0_q8_0 avx2 mismatch vs scalar");
            }
        }

        // Q5_0 x ActQ8_0
        std::vector<uint8_t> w_q5(Q_ROWS * Q_BPR * 22, 0);
        for (size_t r = 0; r < Q_ROWS; ++r) {
            for (size_t bi = 0; bi < Q_BPR; ++bi) {
                uint8_t* blk = w_q5.data() + (r * Q_BPR + bi) * 22;
                blk[0] = 0x00; blk[1] = 0x38; // d = 0.5
                blk[2] = static_cast<uint8_t>((r * 37 + bi * 19 + 0xA5u) & 0xFFu);
                blk[3] = static_cast<uint8_t>((r * 29 + bi * 13 + 0x5Au) & 0xFFu);
                blk[4] = static_cast<uint8_t>((r * 17 + bi * 11 + 0x3Cu) & 0xFFu);
                blk[5] = static_cast<uint8_t>((r * 43 + bi * 23 + 0xC3u) & 0xFFu);
                for (size_t i = 0; i < 16; ++i) blk[6 + i] = static_cast<uint8_t>((r * 11 + bi * 7 + i * 3) & 0xFFu);
            }
        }
        if (jxvgpu_kernel_matvec_q5_0_f32_scalar(w_q5.data(), act_x.data(), out_f32.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK ||
            jxvgpu_kernel_matvec_q5_0_q8_0_scalar(w_q5.data(), qx_scalar.data(), out_q_s.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q5_0_q8_0 scalar failed");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matvec_q5_0_q8_0_avx2(w_q5.data(), qx_scalar.data(), out_q_a.data(), Q_ROWS, Q_BPR) != JXVGPU_STATUS_OK) {
                return fail("matvec_q5_0_q8_0 avx2 failed");
            }
            for (size_t r = 0; r < Q_ROWS; ++r) {
                if (std::fabs(out_q_s[r] - out_q_a[r]) > 1e-3f) return fail("matvec_q5_0_q8_0 avx2 mismatch vs scalar");
            }
        }

        // Q4_K x ActQ8_0 (uses q4k_w / q4k_x from ABI 0.8.0 test: 5 rows x 2 superblocks = 16 ActQ8_0 blocks)
        std::vector<jxvgpu_act_q8_0_block_t> qx_k(Q4K_BPR * 8);
        if (jxvgpu_quantize_act_q8_0_f32_scalar(q4k_x.data(), qx_k.data(), qx_k.size()) != JXVGPU_STATUS_OK) {
            return fail("quantize_act_q8_0 for Q4_K failed");
        }
        std::vector<float> q4k_qs(Q4K_ROWS, 0.0f), q4k_qa(Q4K_ROWS, 0.0f);
        if (jxvgpu_kernel_matvec_q4_k_q8_0_scalar(q4k_w.data(), qx_k.data(), q4k_qs.data(), Q4K_ROWS, Q4K_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q4_k_q8_0 scalar failed");
        }
        for (size_t r = 0; r < Q4K_ROWS; ++r) {
            if (std::fabs(q4k_ref[r] - q4k_qs[r]) > 2.0f) return fail("matvec_q4_k_q8_0 scalar far from f32");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matvec_q4_k_q8_0_avx2(q4k_w.data(), qx_k.data(), q4k_qa.data(), Q4K_ROWS, Q4K_BPR) != JXVGPU_STATUS_OK) {
                return fail("matvec_q4_k_q8_0 avx2 failed");
            }
            for (size_t r = 0; r < Q4K_ROWS; ++r) {
                if (std::fabs(q4k_qs[r] - q4k_qa[r]) > 2e-3f) return fail("matvec_q4_k_q8_0 avx2 mismatch vs scalar");
            }
        }

        // Q6_K x ActQ8_0 (uses q6_w / q6_x from ABI 0.7.0 test: 5 rows x 2 superblocks = 16 ActQ8_0 blocks)
        std::vector<jxvgpu_act_q8_0_block_t> qx_6(Q6_BPR * 8);
        if (jxvgpu_quantize_act_q8_0_f32_scalar(q6_x.data(), qx_6.data(), qx_6.size()) != JXVGPU_STATUS_OK) {
            return fail("quantize_act_q8_0 for Q6_K failed");
        }
        std::vector<float> q6_qs(Q6_ROWS, 0.0f), q6_qa(Q6_ROWS, 0.0f);
        if (jxvgpu_kernel_matvec_q6_k_q8_0_scalar(q6_w.data(), qx_6.data(), q6_qs.data(), Q6_ROWS, Q6_BPR) != JXVGPU_STATUS_OK) {
            return fail("matvec_q6_k_q8_0 scalar failed");
        }
        for (size_t r = 0; r < Q6_ROWS; ++r) {
            if (std::fabs(q6_ref[r] - q6_qs[r]) > 2.0f) return fail("matvec_q6_k_q8_0 scalar far from f32");
        }
        if (cpu.avx2_fma && cpu.f16c) {
            if (jxvgpu_kernel_matvec_q6_k_q8_0_avx2(q6_w.data(), qx_6.data(), q6_qa.data(), Q6_ROWS, Q6_BPR) != JXVGPU_STATUS_OK) {
                return fail("matvec_q6_k_q8_0 avx2 failed");
            }
            for (size_t r = 0; r < Q6_ROWS; ++r) {
                if (std::fabs(q6_qs[r] - q6_qa[r]) > 2e-3f) return fail("matvec_q6_k_q8_0 avx2 mismatch vs scalar");
            }
        }
    }

    std::printf(
        "PASS: jxvgpu_abi_tests (ABI %u.%u.%u, compiler=%s, std=%s, profile=%s, avx2=%d, f16c=%d, avx512=%d)\n",
        info.abi_major,
        info.abi_minor,
        info.abi_patch,
        info.compiler_id,
        info.cxx_standard,
        info.build_profile,
        cpu.avx2_fma ? 1 : 0,
        cpu.f16c ? 1 : 0,
        cpu.avx512f ? 1 : 0
    );
    return 0;
}
