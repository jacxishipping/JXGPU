#ifndef JXVGPU_KERNELS_ABI_H
#define JXVGPU_KERNELS_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JXVGPU_ABI_MAJOR 0u
#define JXVGPU_ABI_MINOR 11u
#define JXVGPU_ABI_PATCH 0u

#define JXVGPU_RECOMMENDED_ALIGNMENT_BYTES 64u

typedef int32_t jxvgpu_status_t;

enum jxvgpu_status_code {
    JXVGPU_STATUS_OK = 0,
    JXVGPU_STATUS_INVALID_ARG = 1,
    JXVGPU_STATUS_UNSUPPORTED_ISA = 2,
    JXVGPU_STATUS_MISALIGNED = 3,
    JXVGPU_STATUS_OVERFLOW = 4,
    JXVGPU_STATUS_INTERNAL_ERROR = 5
};

typedef struct jxvgpu_abi_info_t {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t abi_patch;
    uint32_t pointer_size_bytes;
    uint32_t recommended_alignment_bytes;
    const char* compiler_id;
    const char* build_profile;
    const char* cxx_standard;
} jxvgpu_abi_info_t;

jxvgpu_status_t jxvgpu_get_abi_info(jxvgpu_abi_info_t* out_info);

/* --- Scalar Portable Kernels --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_scalar(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_scalar(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_scalar(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_scalar(
    const float* input, float* out, size_t len);
/* c_rows points directly to row `row_start` and must hold `(row_end - row_start) * n` floats. */
jxvgpu_status_t jxvgpu_kernel_matmul_f32_scalar_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_scalar(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_scalar(
    const float* input, const float* weight, float* out, size_t len, float eps);

/* --- AVX2 + FMA (+ F16C) Kernels (x86_64) --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx2(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx2(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_avx2(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_avx2(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx2_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx2(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx2(
    const float* input, const float* weight, float* out, size_t len, float eps);

/* --- AVX-512F (+ F16C) Kernels (x86_64) --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx512(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx512(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_avx512(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_avx512(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx512_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx512(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx512(
    const float* input, const float* weight, float* out, size_t len, float eps);

/* --- ARM NEON Kernels (aarch64) --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_neon(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_neon(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_neon(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_neon(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_matmul_f32_neon_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_neon(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_neon(
    const float* input, const float* weight, float* out, size_t len, float eps);

/* --- Quantized Block Dot Products (GGML Q8_0 & Q4_0, 32 weights/block) --- */
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_scalar(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx2(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx512(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_neon(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_scalar(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx2(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx512(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_neon(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);

/* --- Multi-Row Matrix-Vector Kernels (F32, F16, Q8_0, Q4_0) --- */
jxvgpu_status_t jxvgpu_kernel_matvec_f32_scalar(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx2(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx512(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f32_neon(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_scalar(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx2(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx512(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_neon(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_scalar(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx2(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx512(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_neon(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_scalar(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx2(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx512(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_neon(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

/* GGML Q6_K (210 bytes / 256 weights per block) multi-row matrix-vector kernels (ABI 0.6.0) */
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_scalar(
    const void* w_q6k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_avx2(
    const void* w_q6k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_avx512(
    const void* w_q6k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_neon(
    const void* w_q6k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

/* Genuine batched quantized Q4_0 GEMM: out[seq_len, out_rows] = X[seq_len, blocks_per_row*32] * W_q4[out_rows, blocks_per_row]^T */
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_scalar(
    const void* w_q4, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_avx2(
    const void* w_q4, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_avx512(
    const void* w_q4, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_neon(
    const void* w_q4, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

/* GGML Q4_1 (20 bytes / 32 weights per block: f16 d + f16 m + u8 qs[16]) multi-row GEMV (ABI 0.7.0) */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_scalar(
    const void* w_q4_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_avx2(
    const void* w_q4_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_avx512(
    const void* w_q4_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_neon(
    const void* w_q4_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

/* Genuine batched quantized Q8_0 GEMM (ABI 0.7.0) */
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_scalar(
    const void* w_q8, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_avx2(
    const void* w_q8, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_avx512(
    const void* w_q8, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_neon(
    const void* w_q8, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

/* Genuine batched quantized Q6_K GEMM (210 bytes / 256 weights per block, ABI 0.7.0) */
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_scalar(
    const void* w_q6k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_avx2(
    const void* w_q6k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_avx512(
    const void* w_q6k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_neon(
    const void* w_q6k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

/* GGML Q4_K (144 bytes / 256 weights per superblock) multi-row GEMV & batched GEMM (ABI 0.8.0) */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_scalar(
    const void* w_q4k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_avx2(
    const void* w_q4k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_avx512(
    const void* w_q4k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_neon(
    const void* w_q4k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_scalar(
    const void* w_q4k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_avx2(
    const void* w_q4k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_avx512(
    const void* w_q4k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_neon(
    const void* w_q4k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

/* GGML Q5_0 (22 bytes / 32 weights per block: f16 d + u8 qh[4] + u8 qs[16]) multi-row GEMV & batched GEMM (ABI 0.8.0) */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_scalar(
    const void* w_q5_0, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_avx2(
    const void* w_q5_0, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_avx512(
    const void* w_q5_0, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_neon(
    const void* w_q5_0, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_scalar(
    const void* w_q5_0, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_avx2(
    const void* w_q5_0, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_avx512(
    const void* w_q5_0, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_neon(
    const void* w_q5_0, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

/* --- Quantized-Activation Integer SIMD GEMV (ActQ8_0, ABI 0.9.0) --- */
typedef struct jxvgpu_act_q8_0_block_t {
    float d;
    int16_t sum_q_lo; /* exact sum(qs[0..15])  for O(1) Q4_0/Q5_0/Q4_K/Q6_K bias subtraction */
    int16_t sum_q_hi; /* exact sum(qs[16..31]) for O(1) Q4_0/Q5_0/Q4_K/Q6_K bias subtraction */
    int8_t qs[32];
} jxvgpu_act_q8_0_block_t;

jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_scalar(
    const float* x, jxvgpu_act_q8_0_block_t* out_blocks, size_t num_blocks);
jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_avx2(
    const float* x, jxvgpu_act_q8_0_block_t* out_blocks, size_t num_blocks);

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_scalar(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_avx2(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_scalar(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_avx2(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

/* --- AVX-512 VNNI (vpdpbusd) packed rows-in-lanes kernels (require AVX512VNNI) --- */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
/* Q4_K: `superblocks_per_row` counts 256-weight blocks (8 activation blocks each). */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_avx512_vnni_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride);

/* --- AVX-512 repack kernels: row-major GGML blocks -> rows-in-lanes packed layout --- */
jxvgpu_status_t jxvgpu_repack_vnni_q4_0(
    const void* src, void* dst, size_t row_bytes, size_t blocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q5_0(
    const void* src, void* dst, size_t row_bytes, size_t blocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q5_1(
    const void* src, void* dst, size_t row_bytes, size_t blocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q8_0(
    const void* src, void* dst, size_t row_bytes, size_t blocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q4_k(
    const void* src, void* dst, size_t row_bytes, size_t superblocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q6_k(
    const void* src, void* dst, size_t row_bytes, size_t superblocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q5_k(
    const void* src, void* dst, size_t row_bytes, size_t superblocks_per_row,
    size_t rg_begin, size_t rg_end);
jxvgpu_status_t jxvgpu_repack_vnni_q3_k(
    const void* src, void* dst, size_t row_bytes, size_t superblocks_per_row,
    size_t rg_begin, size_t rg_end);

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_scalar(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_avx2(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_scalar(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_avx2(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_scalar(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_avx2(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

/* --- GGML Q5_K (176 bytes / 256 weights, type 13) + ARM NEON ActQ8_0 (ABI 0.10.0) --- */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_scalar(
    const void* w_q5k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_avx2(
    const void* w_q5k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_avx512(
    const void* w_q5k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_neon(
    const void* w_q5k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_scalar(
    const void* w_q5k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_avx2(
    const void* w_q5k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_avx512(
    const void* w_q5k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_neon(
    const void* w_q5k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_scalar(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_avx2(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_neon(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

/* ARM64 NEON ActQ8_0 quantized-activation integer SIMD kernels (ABI 0.10.0) */
jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_neon(
    const float* x, jxvgpu_act_q8_0_block_t* out_blocks, size_t num_blocks);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_neon(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_neon(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_neon(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_neon(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_neon(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

/* GGML Q5_1 (24 bytes / 32 weights, type 7: f16 d + f16 m + u8 qh[4] + u8 qs[16]) (ABI 0.10.0) */
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_scalar(
    const void* w_q5_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_avx2(
    const void* w_q5_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_avx512(
    const void* w_q5_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_neon(
    const void* w_q5_1, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_scalar(
    const void* w_q5_1, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_avx2(
    const void* w_q5_1, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_avx512(
    const void* w_q5_1, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_neon(
    const void* w_q5_1, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_scalar(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_avx2(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_neon(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

/* --- Batched Quantized-Activation Integer SIMD GEMM (ActQ8_0, ABI 0.11.0) ---
 * `qx` holds `seq_len` contiguous quantized activation vectors (`seq_len * act_blocks_per_vec`),
 * where `act_blocks_per_vec == blocks_per_row` for 32-weight formats (`Q4_0/Q8_0/Q5_0/Q5_1`) and
 * `blocks_per_row * 8` for 256-weight K-quants (`Q4_K/Q5_K/Q6_K`).
 * Writes `out[s * out_stride + r]` for `s in 0..seq_len`, `r in 0..out_rows`. */
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_scalar(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_avx2(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_neon(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_scalar(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_avx2(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_neon(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_scalar(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_avx2(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_neon(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_scalar(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_avx2(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_neon(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_scalar(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_avx2(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_neon(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_scalar(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_avx2(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_neon(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_scalar(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_avx2(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_neon(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

/* --- GGML Q3_K (110 bytes / 256 weights, type 11, ABI 0.11.0) --- */
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_scalar(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_avx2(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_avx512(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_neon(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_scalar(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_avx2(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_avx512(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_neon(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_scalar(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_avx2(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_neon(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_scalar(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_avx2(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);
jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_neon(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride);

#ifdef __cplusplus
}
#endif

#endif /* JXVGPU_KERNELS_ABI_H */
