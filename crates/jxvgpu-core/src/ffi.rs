use std::ffi::CStr;
use std::os::raw::c_char;

use serde::{Deserialize, Serialize};

use crate::error::{JxError, JxResult};

pub const EXPECTED_ABI_MAJOR: u32 = 0;
pub const EXPECTED_ABI_MINOR: u32 = 11;

/// Quantized-activation Q8_0 block matching `jxvgpu_act_q8_0_block_t` (40 bytes, ABI 0.9.0).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ActQ8_0Block {
    pub d: f32,
    pub sum_q_lo: i16,
    pub sum_q_hi: i16,
    pub qs: [i8; 32],
}

const _: () = assert!(std::mem::size_of::<ActQ8_0Block>() == 40);

const STATUS_OK: i32 = 0;
const STATUS_INVALID_ARG: i32 = 1;
const STATUS_UNSUPPORTED_ISA: i32 = 2;
const STATUS_MISALIGNED: i32 = 3;
const STATUS_OVERFLOW: i32 = 4;

#[repr(C)]
struct RawAbiInfo {
    abi_major: u32,
    abi_minor: u32,
    abi_patch: u32,
    pointer_size_bytes: u32,
    recommended_alignment_bytes: u32,
    compiler_id: *const c_char,
    build_profile: *const c_char,
    cxx_standard: *const c_char,
}

extern "C" {
    fn jxvgpu_get_abi_info(out_info: *mut RawAbiInfo) -> i32;

    // Scalar baseline
    fn jxvgpu_kernel_vec_add_f32_scalar(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_scalar(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_scalar(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_scalar(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_scalar_rows(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;

    // AVX2 + FMA
    fn jxvgpu_kernel_vec_add_f32_avx2(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_avx2(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_avx2(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_avx2(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_avx2_rows(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;

    // AVX-512
    fn jxvgpu_kernel_vec_add_f32_avx512(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_avx512(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_avx512(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_avx512(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_avx512_rows(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;

    // Quantized block dot products (Q8_0: 34B/32 weights, Q4_0: 18B/32 weights)
    fn jxvgpu_kernel_dot_q8_0_f32_scalar(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q8_0_f32_avx2(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q8_0_f32_avx512(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;

    fn jxvgpu_kernel_dot_q4_0_f32_scalar(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q4_0_f32_avx2(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q4_0_f32_avx512(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;

    // Reduce sum & RMSNorm
    fn jxvgpu_kernel_reduce_sum_f32_scalar(input: *const f32, len: usize, out_sum: *mut f32)
        -> i32;
    fn jxvgpu_kernel_reduce_sum_f32_avx2(input: *const f32, len: usize, out_sum: *mut f32) -> i32;
    fn jxvgpu_kernel_reduce_sum_f32_avx512(input: *const f32, len: usize, out_sum: *mut f32)
        -> i32;
    fn jxvgpu_kernel_reduce_sum_f32_neon(input: *const f32, len: usize, out_sum: *mut f32) -> i32;

    fn jxvgpu_kernel_rms_norm_f32_scalar(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_rms_norm_f32_avx2(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_rms_norm_f32_avx512(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_rms_norm_f32_neon(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;

    // ARM NEON kernels
    fn jxvgpu_kernel_vec_add_f32_neon(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_neon(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_neon(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_neon(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_neon_rows(
        a: *const f32,
        b: *const f32,
        c_rows: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_q8_0_f32_neon(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q4_0_f32_neon(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;

    // Multi-row GEMV kernels (F32, F16, Q8_0, Q4_0)
    fn jxvgpu_kernel_matvec_f32_scalar(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f32_avx2(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f32_avx512(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f32_neon(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_f16_f32_scalar(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f16_f32_avx2(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f16_f32_avx512(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f16_f32_neon(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q8_0_f32_scalar(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_f32_avx2(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_f32_avx512(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_f32_neon(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q4_0_f32_scalar(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_avx2(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_avx512(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_neon(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q6_k_f32_scalar(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_f32_avx2(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_f32_avx512(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_f32_neon(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q4_0_f32_scalar(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_f32_avx2(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_f32_avx512(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_f32_neon(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q4_1_f32_scalar(
        w_q4_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_1_f32_avx2(
        w_q4_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_1_f32_avx512(
        w_q4_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_1_f32_neon(
        w_q4_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q8_0_f32_scalar(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_f32_avx2(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_f32_avx512(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_f32_neon(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q6_k_f32_scalar(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q6_k_f32_avx2(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q6_k_f32_avx512(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q6_k_f32_neon(
        w_q6k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q4_k_f32_scalar(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_k_f32_avx2(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_k_f32_avx512(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_k_f32_neon(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q4_k_f32_scalar(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_k_f32_avx2(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_k_f32_avx512(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_k_f32_neon(
        w_q4k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q5_0_f32_scalar(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_0_f32_avx2(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_0_f32_avx512(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_0_f32_neon(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q5_0_f32_scalar(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_0_f32_avx2(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_0_f32_avx512(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_0_f32_neon(
        w_q5_0: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    // ABI 0.9.0 quantized-activation integer SIMD GEMV (ActQ8_0)
    fn jxvgpu_quantize_act_q8_0_f32_scalar(
        x: *const f32,
        out_blocks: *mut ActQ8_0Block,
        num_blocks: usize,
    ) -> i32;
    fn jxvgpu_quantize_act_q8_0_f32_avx2(
        x: *const f32,
        out_blocks: *mut ActQ8_0Block,
        num_blocks: usize,
    ) -> i32;

    fn jxvgpu_kernel_dequantize_q8_0_f32_avx2(
        w_q8: *const core::ffi::c_void,
        out: *mut f32,
        num_blocks: usize,
    ) -> i32;
    fn jxvgpu_kernel_dequantize_q8_0_f32_transposed_avx2(
        w_q8: *const core::ffi::c_void,
        dst: *mut f32,
        rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_transpose_f32_avx2(
        src: *const f32,
        dst: *mut f32,
        rows: usize,
        cols: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q4_0_q8_0_scalar(
        w_q4: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_q8_0_avx2(
        w_q4: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q8_0_q8_0_scalar(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_q8_0_avx2(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_avx512_vnni_available() -> i32;
    fn jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q5_0_q8_0_scalar(
        w_q5: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_0_q8_0_avx2(
        w_q5: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q4_k_q8_0_scalar(
        w_q4k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_k_q8_0_avx2(
        w_q4k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q6_k_q8_0_scalar(
        w_q6k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_q8_0_avx2(
        w_q6k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    // ABI 0.10.0: Q5_K (176 B / 256 weights) + ARM64 NEON ActQ8_0 integer SIMD kernels
    fn jxvgpu_kernel_matvec_q5_k_f32_scalar(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_k_f32_avx2(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_k_f32_avx512(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_k_f32_neon(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q5_k_f32_scalar(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_k_f32_avx2(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_k_f32_avx512(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_k_f32_neon(
        w_q5k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q5_k_q8_0_scalar(
        w_q5k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_k_q8_0_avx2(
        w_q5k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_k_q8_0_neon(
        w_q5k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_quantize_act_q8_0_f32_neon(
        x: *const f32,
        out_blocks: *mut ActQ8_0Block,
        num_blocks: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_q8_0_neon(
        w_q4: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_q8_0_neon(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_0_q8_0_neon(
        w_q5: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_k_q8_0_neon(
        w_q4k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_q8_0_neon(
        w_q6k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    // Q5_1 (24 B / 32 weights, type 7)
    fn jxvgpu_kernel_matvec_q5_1_f32_scalar(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_f32_avx2(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_f32_avx512(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_f32_neon(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_f32_scalar(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_f32_avx2(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_f32_avx512(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_f32_neon(
        w_q5_1: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_q8_0_scalar(
        w_q5_1: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_q8_0_avx2(
        w_q5_1: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_q8_0_neon(
        w_q5_1: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    // Batched ActQ8_0 integer SIMD GEMM (ABI 0.11.0)
    fn jxvgpu_kernel_matmul_q4_0_q8_0_scalar(
        w_q4: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_q8_0_avx2(
        w_q4: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_q8_0_neon(
        w_q4: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q8_0_q8_0_scalar(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_q8_0_avx2(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_q8_0_neon(
        w_q8: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q5_0_q8_0_scalar(
        w_q5: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_0_q8_0_avx2(
        w_q5: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_0_q8_0_neon(
        w_q5: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q5_1_q8_0_scalar(
        w_q5_1: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_q8_0_avx2(
        w_q5_1: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_q8_0_neon(
        w_q5_1: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q4_k_q8_0_scalar(
        w_q4k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_k_q8_0_avx2(
        w_q4k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_k_q8_0_neon(
        w_q4k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q5_k_q8_0_scalar(
        w_q5k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_k_q8_0_avx2(
        w_q5k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_k_q8_0_neon(
        w_q5k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matmul_q6_k_q8_0_scalar(
        w_q6k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q6_k_q8_0_avx2(
        w_q6k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q6_k_q8_0_neon(
        w_q6k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    // GGML Q3_K (110 B / 256 weights, type 11, ABI 0.11.0)
    fn jxvgpu_kernel_matvec_q3_k_f32_scalar(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_f32_avx2(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_f32_avx512(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_f32_neon(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_f32_scalar(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_f32_avx2(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_f32_avx512(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_f32_neon(
        w_q3k: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_q8_0_scalar(
        w_q3k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_q8_0_avx2(
        w_q3k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_q8_0_neon(
        w_q3k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_q8_0_scalar(
        w_q3k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_q8_0_avx2(
        w_q3k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_q8_0_neon(
        w_q3k: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AbiInfo {
    pub abi_major: u32,
    pub abi_minor: u32,
    pub abi_patch: u32,
    pub pointer_size_bytes: u32,
    pub recommended_alignment_bytes: u32,
    pub compiler_id: String,
    pub build_profile: String,
    pub cxx_standard: String,
}

fn map_status(code: i32, context: &str) -> JxResult<()> {
    match code {
        STATUS_OK => Ok(()),
        STATUS_INVALID_ARG => Err(JxError::InvalidArgument(format!(
            "C++ ABI rejected argument in {context}"
        ))),
        STATUS_UNSUPPORTED_ISA => Err(JxError::Unsupported(format!(
            "unsupported ISA requested in {context}"
        ))),
        STATUS_MISALIGNED => Err(JxError::Abi {
            code,
            message: format!("buffer alignment requirement violated in {context}"),
        }),
        STATUS_OVERFLOW => Err(JxError::Abi {
            code,
            message: format!("integer overflow detected in {context}"),
        }),
        other => Err(JxError::Abi {
            code: other,
            message: format!("internal C++ kernel failure in {context}"),
        }),
    }
}

fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return "unknown".to_string();
    }
    // SAFETY: The C++ ABI returns pointers to static string literals with lifetime 'static.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Safe Rust facade over the linked C++20 `jxvgpu_kernels` library.
pub struct CppKernelBridge;

#[allow(clippy::too_many_arguments)]
impl CppKernelBridge {
    /// Queries C++20 kernel library metadata and verifies ABI version compatibility.
    pub fn verify_and_get_info() -> JxResult<AbiInfo> {
        let mut raw = RawAbiInfo {
            abi_major: 0,
            abi_minor: 0,
            abi_patch: 0,
            pointer_size_bytes: 0,
            recommended_alignment_bytes: 0,
            compiler_id: std::ptr::null(),
            build_profile: std::ptr::null(),
            cxx_standard: std::ptr::null(),
        };

        // SAFETY: `raw` is a valid, stack-allocated `RawAbiInfo` matching `jxvgpu_abi_info_t`.
        let status = unsafe { jxvgpu_get_abi_info(&mut raw) };
        map_status(status, "jxvgpu_get_abi_info")?;

        if raw.abi_major != EXPECTED_ABI_MAJOR || raw.abi_minor < EXPECTED_ABI_MINOR {
            return Err(JxError::AbiVersionMismatch {
                expected_major: EXPECTED_ABI_MAJOR,
                expected_minor: EXPECTED_ABI_MINOR,
                actual_major: raw.abi_major,
                actual_minor: raw.abi_minor,
                actual_patch: raw.abi_patch,
            });
        }

        if raw.pointer_size_bytes as usize != std::mem::size_of::<usize>() {
            return Err(JxError::Abi {
                code: -1,
                message: format!(
                    "pointer width mismatch: Rust={} bytes, C++={} bytes",
                    std::mem::size_of::<usize>(),
                    raw.pointer_size_bytes
                ),
            });
        }

        Ok(AbiInfo {
            abi_major: raw.abi_major,
            abi_minor: raw.abi_minor,
            abi_patch: raw.abi_patch,
            pointer_size_bytes: raw.pointer_size_bytes,
            recommended_alignment_bytes: raw.recommended_alignment_bytes,
            compiler_id: cstr_to_string(raw.compiler_id),
            build_profile: cstr_to_string(raw.build_profile),
            cxx_standard: cstr_to_string(raw.cxx_standard),
        })
    }

    // --- Scalar wrappers ---

    pub fn vec_add_f32_scalar(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_scalar")?;
        // SAFETY: Slices are validated equal length and non-overlapping.
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_scalar(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_scalar")
    }

    pub fn vec_mul_f32_scalar(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_scalar")?;
        // SAFETY: Slices are validated equal length and non-overlapping.
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_scalar(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_scalar")
    }

    pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> JxResult<f32> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in dot_f32_scalar: a={}, b={}",
                a.len(),
                b.len()
            )));
        }
        let mut out_sum = 0.0f32;
        // SAFETY: `a` and `b` have equal length `a.len()`, and `out_sum` is a valid mutable f32.
        let status =
            unsafe { jxvgpu_kernel_dot_f32_scalar(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_scalar")?;
        Ok(out_sum)
    }

    pub fn relu_f32_scalar(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_scalar length mismatch".into(),
            ));
        }
        // SAFETY: Slices have equal length and valid pointers.
        let status =
            unsafe { jxvgpu_kernel_relu_f32_scalar(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_scalar")
    }

    pub fn matmul_f32_scalar_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        // SAFETY: `c_rows` points directly to row `row_start` with exact validated length `(row_end - row_start) * n`.
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_scalar_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_scalar_rows")
    }

    // --- AVX2 + FMA wrappers (require runtime feature check!) ---

    pub fn vec_add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_avx2")?;
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_avx2")
    }

    pub fn vec_mul_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_avx2")?;
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_avx2")
    }

    pub fn dot_f32_avx2(a: &[f32], b: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma()?;
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "dot_f32_avx2 length mismatch".into(),
            ));
        }
        let mut out_sum = 0.0f32;
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_dot_f32_avx2(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_avx2")?;
        Ok(out_sum)
    }

    pub fn relu_f32_avx2(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_avx2 length mismatch".into(),
            ));
        }
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_relu_f32_avx2(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_avx2")
    }

    pub fn matmul_f32_avx2_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        // SAFETY: AVX2+FMA verified at runtime; `c_rows` points directly to row `row_start` with validated bounds.
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_avx2_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_avx2_rows")
    }

    // --- AVX-512 wrappers (require runtime feature check!) ---

    pub fn vec_add_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_avx512")?;
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_avx512(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_avx512")
    }

    pub fn vec_mul_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_avx512")?;
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_avx512(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_avx512")
    }

    pub fn dot_f32_avx512(a: &[f32], b: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f()?;
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "dot_f32_avx512 length mismatch".into(),
            ));
        }
        let mut out_sum = 0.0f32;
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_dot_f32_avx512(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_avx512")?;
        Ok(out_sum)
    }

    pub fn relu_f32_avx512(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_avx512 length mismatch".into(),
            ));
        }
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_relu_f32_avx512(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_avx512")
    }

    pub fn matmul_f32_avx512_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        // SAFETY: AVX-512F verified at runtime; `c_rows` points directly to row `row_start` with validated bounds.
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_avx512_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_avx512_rows")
    }

    // --- Quantized Q8_0 & Q4_0 block dot-product wrappers ---

    pub fn dot_q8_0_f32_scalar(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_scalar")?;
        let mut out_sum = 0.0f32;
        // SAFETY: Byte length verified to equal `num_blocks * 34` and `x.len() == num_blocks * 32`.
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_scalar(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_scalar")?;
        Ok(out_sum)
    }

    pub fn dot_q8_0_f32_avx2(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma_f16c()?;
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_avx2")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX2+FMA+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_avx2(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_avx2")?;
        Ok(out_sum)
    }

    pub fn dot_q8_0_f32_avx512(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f_f16c()?;
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_avx512")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX-512F+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_avx512(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_avx512")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_scalar(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_scalar")?;
        let mut out_sum = 0.0f32;
        // SAFETY: Byte length verified to equal `num_blocks * 18` and `x.len() == num_blocks * 32`.
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_scalar(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_scalar")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_avx2(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma_f16c()?;
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_avx2")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX2+FMA+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_avx2(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_avx2")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_avx512(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f_f16c()?;
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_avx512")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX-512F+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_avx512(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_avx512")?;
        Ok(out_sum)
    }

    // --- ARM NEON wrappers ---

    pub fn vec_add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_neon")?;
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_neon(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_neon")
    }

    pub fn vec_mul_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_neon")?;
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_neon(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_neon")
    }

    pub fn dot_f32_neon(a: &[f32], b: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "dot_f32_neon length mismatch".into(),
            ));
        }
        let mut out_sum = 0.0f32;
        let status =
            unsafe { jxvgpu_kernel_dot_f32_neon(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_neon")?;
        Ok(out_sum)
    }

    pub fn relu_f32_neon(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_neon length mismatch".into(),
            ));
        }
        let status =
            unsafe { jxvgpu_kernel_relu_f32_neon(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_neon")
    }

    pub fn matmul_f32_neon_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_neon_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_neon_rows")
    }

    pub fn dot_q8_0_f32_neon(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_neon")?;
        let mut out_sum = 0.0f32;
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_neon(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_neon")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_neon(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_neon")?;
        let mut out_sum = 0.0f32;
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_neon(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_neon")?;
        Ok(out_sum)
    }

    // --- Reduce sum & RMSNorm wrappers ---

    pub fn reduce_sum_f32_scalar(input: &[f32]) -> JxResult<f32> {
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_scalar(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_scalar")?;
        Ok(out)
    }

    pub fn reduce_sum_f32_avx2(input: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma()?;
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_avx2(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_avx2")?;
        Ok(out)
    }

    pub fn reduce_sum_f32_avx512(input: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f()?;
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_avx512(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_avx512")?;
        Ok(out)
    }

    pub fn reduce_sum_f32_neon(input: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_neon(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_neon")?;
        Ok(out)
    }

    pub fn rms_norm_f32_scalar(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_scalar(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_scalar")
    }

    pub fn rms_norm_f32_avx2(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_avx2(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_avx2")
    }

    pub fn rms_norm_f32_avx512(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_avx512(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_avx512")
    }

    pub fn rms_norm_f32_neon(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_neon(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_neon")
    }

    // --- Multi-row GEMV wrappers (F32, F16, Q8_0, Q4_0) ---

    pub fn matvec_f32_scalar(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_scalar(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_scalar")
    }

    pub fn matvec_f32_avx2(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_avx2(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_avx2")
    }

    pub fn matvec_f32_avx512(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_avx512(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_avx512")
    }

    pub fn matvec_f32_neon(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_neon(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_neon")
    }

    pub fn matvec_f16_f32_scalar(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_scalar(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_scalar")
    }

    pub fn matvec_f16_f32_avx2(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_avx2(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_avx2")
    }

    pub fn matvec_f16_f32_avx512(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_avx512(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_avx512")
    }

    pub fn matvec_f16_f32_neon(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_neon(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_neon")
    }

    pub fn matvec_q8_0_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_scalar")
    }

    pub fn matvec_q8_0_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_avx2")
    }

    pub fn matvec_q8_0_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_avx512",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_avx512")
    }

    pub fn matvec_q8_0_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_neon")
    }

    pub fn matvec_q4_0_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_scalar")
    }

    pub fn matvec_q4_0_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_avx2")
    }

    pub fn matvec_q4_0_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_avx512",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_avx512")
    }

    pub fn matvec_q4_0_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_neon")
    }

    pub fn matvec_q6_k_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_q6_k(w_bytes.len(), x.len(), out.len(), "matvec_q6_k_scalar")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_f32_scalar")
    }

    pub fn matvec_q6_k_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_q6_k(w_bytes.len(), x.len(), out.len(), "matvec_q6_k_avx2")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_f32_avx2")
    }

    pub fn matvec_q6_k_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_q6_k(w_bytes.len(), x.len(), out.len(), "matvec_q6_k_avx512")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_f32_avx512")
    }

    pub fn matvec_q6_k_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_q6_k(w_bytes.len(), x.len(), out.len(), "matvec_q6_k_neon")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_f32_neon")
    }

    fn check_matvec_q6_k(
        w_bytes: usize,
        in_cols: usize,
        out_rows: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !in_cols.is_multiple_of(256) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: in_cols ({in_cols}) must be a multiple of 256"
            )));
        }
        let bpr = in_cols / 256;
        let expected = out_rows
            .checked_mul(bpr)
            .and_then(|v| v.checked_mul(210))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: q6_k bytes ({w_bytes}) != expected ({expected})"
            )));
        }
        Ok(bpr)
    }

    pub fn matmul_q4_0_f32_scalar(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matmul_q4(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_0_scalar",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_0_f32_scalar")
    }

    pub fn matmul_q4_0_f32_avx2(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matmul_q4(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_0_avx2",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_0_f32_avx2")
    }

    pub fn matmul_q4_0_f32_avx512(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matmul_q4(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_0_avx512",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_0_f32_avx512")
    }

    pub fn matmul_q4_0_f32_neon(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matmul_q4(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_0_neon",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_0_f32_neon")
    }

    pub fn matvec_q4_1_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_scalar",
        )?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_scalar")
    }

    pub fn matvec_q4_1_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_avx2",
        )?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_avx2")
    }

    pub fn matvec_q4_1_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_avx512",
        )?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_avx512")
    }

    pub fn matvec_q4_1_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_neon",
        )?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_neon")
    }

    pub fn matmul_q8_0_f32_scalar(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            34,
            "matmul_q8_0_scalar",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q8_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q8_0_f32_scalar")
    }

    pub fn matmul_q8_0_f32_avx2(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            34,
            "matmul_q8_0_avx2",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q8_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q8_0_f32_avx2")
    }

    pub fn matmul_q8_0_f32_avx512(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            34,
            "matmul_q8_0_avx512",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q8_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q8_0_f32_avx512")
    }

    pub fn matmul_q8_0_f32_neon(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            34,
            "matmul_q8_0_neon",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q8_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q8_0_f32_neon")
    }

    pub fn matmul_q6_k_f32_scalar(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matmul_q6_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q6_k_scalar",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q6_k_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q6_k_f32_scalar")
    }

    pub fn matmul_q6_k_f32_avx2(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matmul_q6_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q6_k_avx2",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q6_k_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q6_k_f32_avx2")
    }

    pub fn matmul_q6_k_f32_avx512(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matmul_q6_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q6_k_avx512",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q6_k_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q6_k_f32_avx512")
    }

    pub fn matmul_q6_k_f32_neon(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matmul_q6_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q6_k_neon",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q6_k_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q6_k_f32_neon")
    }

    #[allow(clippy::too_many_arguments)]
    fn check_matmul_quant(
        w_bytes: usize,
        x_len: usize,
        out_len: usize,
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
        block_bytes: usize,
        name: &str,
    ) -> JxResult<usize> {
        let bpr = Self::check_matvec_quant(w_bytes, in_cols, out_rows, block_bytes, name)?;
        let exp_x = seq_len
            .checked_mul(in_cols)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: x len overflow")))?;
        let exp_out = seq_len
            .checked_mul(out_rows)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: out len overflow")))?;
        if x_len != exp_x || out_len != exp_out {
            return Err(JxError::InvalidArgument(format!(
                "{name}: x({x_len}/{exp_x}) or out({out_len}/{exp_out}) mismatch"
            )));
        }
        Ok(bpr)
    }

    fn check_matmul_q6_k(
        w_bytes: usize,
        x_len: usize,
        out_len: usize,
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
        name: &str,
    ) -> JxResult<usize> {
        let bpr = Self::check_matvec_q6_k(w_bytes, in_cols, out_rows, name)?;
        let exp_x = seq_len
            .checked_mul(in_cols)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: x len overflow")))?;
        let exp_out = seq_len
            .checked_mul(out_rows)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: out len overflow")))?;
        if x_len != exp_x || out_len != exp_out {
            return Err(JxError::InvalidArgument(format!(
                "{name}: x({x_len}/{exp_x}) or out({out_len}/{exp_out}) mismatch"
            )));
        }
        Ok(bpr)
    }

    fn check_matvec_q4_k(
        w_bytes: usize,
        in_cols: usize,
        out_rows: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !in_cols.is_multiple_of(256) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: in_cols ({in_cols}) must be a multiple of 256"
            )));
        }
        let bpr = in_cols / 256;
        let expected = out_rows
            .checked_mul(bpr)
            .and_then(|v| v.checked_mul(144))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: q4_k bytes ({w_bytes}) != expected ({expected})"
            )));
        }
        Ok(bpr)
    }

    fn check_matmul_q4_k(
        w_bytes: usize,
        x_len: usize,
        out_len: usize,
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
        name: &str,
    ) -> JxResult<usize> {
        let bpr = Self::check_matvec_q4_k(w_bytes, in_cols, out_rows, name)?;
        let exp_x = seq_len
            .checked_mul(in_cols)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: x len overflow")))?;
        let exp_out = seq_len
            .checked_mul(out_rows)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: out len overflow")))?;
        if x_len != exp_x || out_len != exp_out {
            return Err(JxError::InvalidArgument(format!(
                "{name}: x({x_len}/{exp_x}) or out({out_len}/{exp_out}) mismatch"
            )));
        }
        Ok(bpr)
    }

    pub fn matvec_q4_k_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_q4_k(w_bytes.len(), x.len(), out.len(), "matvec_q4_k_scalar")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_f32_scalar")
    }

    pub fn matvec_q4_k_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_q4_k(w_bytes.len(), x.len(), out.len(), "matvec_q4_k_avx2")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_f32_avx2")
    }

    pub fn matvec_q4_k_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_q4_k(w_bytes.len(), x.len(), out.len(), "matvec_q4_k_avx512")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_f32_avx512")
    }

    pub fn matvec_q4_k_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_q4_k(w_bytes.len(), x.len(), out.len(), "matvec_q4_k_neon")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_f32_neon")
    }

    pub fn matmul_q4_k_f32_scalar(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matmul_q4_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_k_scalar",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_k_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_k_f32_scalar")
    }

    pub fn matmul_q4_k_f32_avx2(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matmul_q4_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_k_avx2",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_k_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_k_f32_avx2")
    }

    pub fn matmul_q4_k_f32_avx512(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matmul_q4_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_k_avx512",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_k_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_k_f32_avx512")
    }

    pub fn matmul_q4_k_f32_neon(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matmul_q4_k(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            "matmul_q4_k_neon",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_k_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_k_f32_neon")
    }

    pub fn matvec_q5_0_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr =
            Self::check_matvec_quant(w_bytes.len(), x.len(), out.len(), 22, "matvec_q5_0_scalar")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_f32_scalar")
    }

    pub fn matvec_q5_0_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr =
            Self::check_matvec_quant(w_bytes.len(), x.len(), out.len(), 22, "matvec_q5_0_avx2")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_f32_avx2")
    }

    pub fn matvec_q5_0_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr =
            Self::check_matvec_quant(w_bytes.len(), x.len(), out.len(), 22, "matvec_q5_0_avx512")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_f32_avx512")
    }

    pub fn matvec_q5_0_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr =
            Self::check_matvec_quant(w_bytes.len(), x.len(), out.len(), 22, "matvec_q5_0_neon")?;
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_f32_neon")
    }

    pub fn matmul_q5_0_f32_scalar(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            22,
            "matmul_q5_0_scalar",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_0_f32_scalar")
    }

    pub fn matmul_q5_0_f32_avx2(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            22,
            "matmul_q5_0_avx2",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_0_f32_avx2")
    }

    pub fn matmul_q5_0_f32_avx512(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            22,
            "matmul_q5_0_avx512",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_0_f32_avx512")
    }

    pub fn matmul_q5_0_f32_neon(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matmul_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            22,
            "matmul_q5_0_neon",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_0_f32_neon")
    }

    fn check_matmul_q4(
        w_bytes: usize,
        x_len: usize,
        out_len: usize,
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
        name: &str,
    ) -> JxResult<usize> {
        let bpr = Self::check_matvec_quant(w_bytes, in_cols, out_rows, 18, name)?;
        let exp_x = seq_len
            .checked_mul(in_cols)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: x len overflow")))?;
        let exp_out = seq_len
            .checked_mul(out_rows)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: out len overflow")))?;
        if x_len != exp_x || out_len != exp_out {
            return Err(JxError::InvalidArgument(format!(
                "{name}: x({x_len}/{exp_x}) or out({out_len}/{exp_out}) mismatch"
            )));
        }
        Ok(bpr)
    }

    // --- ABI 0.9.0 ActQ8_0 Quantization & Integer SIMD GEMV wrappers ---

    pub fn quantize_act_q8_0_f32_scalar(
        x: &[f32],
        out_blocks: &mut [ActQ8_0Block],
    ) -> JxResult<()> {
        if x.len() != out_blocks.len().saturating_mul(32) {
            return Err(JxError::InvalidArgument(format!(
                "quantize_act_q8_0_f32_scalar: x.len() ({}) != out_blocks.len()*32 ({})",
                x.len(),
                out_blocks.len().saturating_mul(32)
            )));
        }
        let st = unsafe {
            jxvgpu_quantize_act_q8_0_f32_scalar(
                x.as_ptr(),
                out_blocks.as_mut_ptr(),
                out_blocks.len(),
            )
        };
        map_status(st, "jxvgpu_quantize_act_q8_0_f32_scalar")
    }

    pub fn quantize_act_q8_0_f32_avx2(x: &[f32], out_blocks: &mut [ActQ8_0Block]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        if x.len() != out_blocks.len().saturating_mul(32) {
            return Err(JxError::InvalidArgument(format!(
                "quantize_act_q8_0_f32_avx2: x.len() ({}) != out_blocks.len()*32 ({})",
                x.len(),
                out_blocks.len().saturating_mul(32)
            )));
        }
        let st = unsafe {
            jxvgpu_quantize_act_q8_0_f32_avx2(x.as_ptr(), out_blocks.as_mut_ptr(), out_blocks.len())
        };
        map_status(st, "jxvgpu_quantize_act_q8_0_f32_avx2")
    }

    pub fn matvec_q4_0_q8_0_scalar(
        w_q4_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_q4_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            18,
            "matvec_q4_0_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_q8_0_scalar(
                w_q4_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_q8_0_scalar")
    }

    pub fn matvec_q4_0_q8_0_avx2(
        w_q4_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q4_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            18,
            "matvec_q4_0_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_q8_0_avx2(
                w_q4_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_q8_0_avx2")
    }

    pub fn matvec_q8_0_q8_0_scalar(
        w_q8_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_q8_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            34,
            "matvec_q8_0_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_q8_0_scalar(
                w_q8_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_q8_0_scalar")
    }

    pub fn matvec_q8_0_q8_0_avx2(
        w_q8_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q8_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            34,
            "matvec_q8_0_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_q8_0_avx2(
                w_q8_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_q8_0_avx2")
    }

    /// Returns true only when this build compiled the AVX-512 VNNI kernels. Callers must still
    /// confirm the runtime CPU reports `avx512vnni` before dispatching to them.
    pub fn avx512_vnni_kernels_available() -> bool {
        unsafe { jxvgpu_kernel_avx512_vnni_available() == 1 }
    }

    /// Dequantises `Q8_0` weight blocks (34 B each) into `num_blocks * 32` contiguous f32 values.
    pub fn dequantize_q8_0_f32_avx2(w_q8_bytes: &[u8], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        if !w_q8_bytes.len().is_multiple_of(34) {
            return Err(JxError::InvalidArgument(format!(
                "dequantize_q8_0_f32_avx2: byte length ({}) is not a multiple of the 34-byte block",
                w_q8_bytes.len()
            )));
        }
        let num_blocks = w_q8_bytes.len() / 34;
        if out.len() != num_blocks * 32 {
            return Err(JxError::InvalidArgument(format!(
                "dequantize_q8_0_f32_avx2: out length ({}) != num_blocks * 32 ({})",
                out.len(),
                num_blocks * 32
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_dequantize_q8_0_f32_avx2(
                w_q8_bytes.as_ptr() as *const core::ffi::c_void,
                out.as_mut_ptr(),
                num_blocks,
            )
        };
        map_status(st, "jxvgpu_kernel_dequantize_q8_0_f32_avx2")
    }

    /// Dequantises a `rows x (blocks_per_row * 32)` Q8_0 weight matrix straight into the transposed
    /// `[blocks_per_row * 32 x rows]` layout required as the `B` operand of
    /// [`Self::matmul_f32_avx512_rows`].
    pub fn dequantize_q8_0_f32_transposed_avx2(
        w_q8_bytes: &[u8],
        dst: &mut [f32],
        rows: usize,
        blocks_per_row: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let expected_w = rows
            .checked_mul(blocks_per_row)
            .and_then(|v| v.checked_mul(34))
            .ok_or_else(|| JxError::InvalidArgument("dequant transpose: dimension overflow".into()))?;
        let expected_dst = rows
            .checked_mul(blocks_per_row)
            .and_then(|v| v.checked_mul(32))
            .ok_or_else(|| JxError::InvalidArgument("dequant transpose: dimension overflow".into()))?;
        if w_q8_bytes.len() != expected_w {
            return Err(JxError::InvalidArgument(format!(
                "dequantize_q8_0_f32_transposed_avx2: weight bytes ({}) != rows * blocks_per_row * 34 ({expected_w})",
                w_q8_bytes.len()
            )));
        }
        if dst.len() != expected_dst {
            return Err(JxError::InvalidArgument(format!(
                "dequantize_q8_0_f32_transposed_avx2: dst length ({}) != rows * blocks_per_row * 32 ({expected_dst})",
                dst.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_dequantize_q8_0_f32_transposed_avx2(
                w_q8_bytes.as_ptr() as *const core::ffi::c_void,
                dst.as_mut_ptr(),
                rows,
                blocks_per_row,
            )
        };
        map_status(st, "jxvgpu_kernel_dequantize_q8_0_f32_transposed_avx2")
    }

    /// Transposes an `rows x cols` f32 matrix into `cols x rows`: `dst[c * rows + r] == src[r * cols + c]`.
    pub fn transpose_f32_avx2(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| JxError::InvalidArgument("transpose: dimension overflow".into()))?;
        if src.len() < expected || dst.len() < expected {
            return Err(JxError::InvalidArgument(format!(
                "transpose_f32_avx2: buffers too small (src={}, dst={}, need {expected})",
                src.len(),
                dst.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_transpose_f32_avx2(src.as_ptr(), dst.as_mut_ptr(), rows, cols)
        };
        map_status(st, "jxvgpu_kernel_transpose_f32_avx2")
    }

    /// Batched `Q8_0 x ActQ8_0` integer GEMM using 512-bit VNNI with 8-wide sequence blocking.
    /// Bit-identical to [`Self::matmul_q8_0_q8_0_avx2`].
    pub fn matmul_q8_0_q8_0_avx512_vnni(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512_vnni()?;
        let bpr = Self::check_matmul_quant(
            w.len(),
            qx.len().saturating_mul(32),
            out.len(),
            seq_len,
            out_rows,
            in_cols,
            34,
            "matmul_q8_0_q8_0_avx512_vnni",
        )?;
        if seq_len == 0 || out_rows == 0 {
            return Ok(());
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni(
                w.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni")
    }

    pub fn matvec_q5_0_q8_0_scalar(
        w_q5_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            22,
            "matvec_q5_0_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_q8_0_scalar(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_q8_0_scalar")
    }

    pub fn matvec_q5_0_q8_0_avx2(
        w_q5_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            22,
            "matvec_q5_0_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_q8_0_avx2(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_q8_0_avx2")
    }

    pub fn matvec_q4_k_q8_0_scalar(
        w_q4k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant_k(
            w_q4k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            144,
            "matvec_q4_k_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_q8_0_scalar(
                w_q4k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_q8_0_scalar")
    }

    pub fn matvec_q4_k_q8_0_avx2(
        w_q4k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q4k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            144,
            "matvec_q4_k_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_q8_0_avx2(
                w_q4k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_q8_0_avx2")
    }

    pub fn matvec_q6_k_q8_0_scalar(
        w_q6k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant_k(
            w_q6k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            210,
            "matvec_q6_k_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_q8_0_scalar(
                w_q6k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_q8_0_scalar")
    }

    pub fn matvec_q6_k_q8_0_avx2(
        w_q6k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q6k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            210,
            "matvec_q6_k_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_q8_0_avx2(
                w_q6k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_q8_0_avx2")
    }

    // --- ABI 0.10.0: Q5_K (176 B / 256 weights) & ARM64 NEON ActQ8_0 ---

    pub fn matvec_q5_k_f32_scalar(w_q5k_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            x.len(),
            out.len(),
            176,
            "matvec_q5_k_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_f32_scalar(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_f32_scalar")
    }

    pub fn matvec_q5_k_f32_avx2(w_q5k_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            x.len(),
            out.len(),
            176,
            "matvec_q5_k_f32_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_f32_avx2(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_f32_avx2")
    }

    pub fn matvec_q5_k_f32_avx512(w_q5k_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            x.len(),
            out.len(),
            176,
            "matvec_q5_k_f32_avx512",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_f32_avx512(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_f32_avx512")
    }

    pub fn matvec_q5_k_f32_neon(w_q5k_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            x.len(),
            out.len(),
            176,
            "matvec_q5_k_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_f32_neon(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_f32_neon")
    }

    pub fn matmul_q5_k_f32_scalar(
        w_q5k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            in_cols,
            out_rows,
            176,
            "matmul_q5_k_f32_scalar",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_k_f32_scalar slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_k_f32_scalar(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_k_f32_scalar")
    }

    pub fn matmul_q5_k_f32_avx2(
        w_q5k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            in_cols,
            out_rows,
            176,
            "matmul_q5_k_f32_avx2",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_k_f32_avx2 slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_k_f32_avx2(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_k_f32_avx2")
    }

    pub fn matmul_q5_k_f32_avx512(
        w_q5k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            in_cols,
            out_rows,
            176,
            "matmul_q5_k_f32_avx512",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_k_f32_avx512 slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_k_f32_avx512(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_k_f32_avx512")
    }

    pub fn matmul_q5_k_f32_neon(
        w_q5k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            in_cols,
            out_rows,
            176,
            "matmul_q5_k_f32_neon",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_k_f32_neon slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_k_f32_neon(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_k_f32_neon")
    }

    pub fn matvec_q5_k_q8_0_scalar(
        w_q5k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            176,
            "matvec_q5_k_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_q8_0_scalar(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_q8_0_scalar")
    }

    pub fn matvec_q5_k_q8_0_avx2(
        w_q5k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            176,
            "matvec_q5_k_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_q8_0_avx2(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_q8_0_avx2")
    }

    pub fn quantize_act_q8_0_f32_neon(x: &[f32], out_blocks: &mut [ActQ8_0Block]) -> JxResult<()> {
        Self::ensure_neon()?;
        if x.len() != out_blocks.len().saturating_mul(32) {
            return Err(JxError::InvalidArgument(
                "quantize_act_q8_0_f32_neon length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_quantize_act_q8_0_f32_neon(x.as_ptr(), out_blocks.as_mut_ptr(), out_blocks.len())
        };
        map_status(st, "jxvgpu_quantize_act_q8_0_f32_neon")
    }

    pub fn matvec_q4_0_q8_0_neon(
        w_q4_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_q4_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            18,
            "matvec_q4_0_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_q8_0_neon(
                w_q4_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_q8_0_neon")
    }

    pub fn matvec_q8_0_q8_0_neon(
        w_q8_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_q8_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            34,
            "matvec_q8_0_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_q8_0_neon(
                w_q8_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_q8_0_neon")
    }

    pub fn matvec_q5_0_q8_0_neon(
        w_q5_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            22,
            "matvec_q5_0_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_0_q8_0_neon(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_0_q8_0_neon")
    }

    pub fn matvec_q4_k_q8_0_neon(
        w_q4k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant_k(
            w_q4k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            144,
            "matvec_q4_k_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_k_q8_0_neon(
                w_q4k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_k_q8_0_neon")
    }

    pub fn matvec_q5_k_q8_0_neon(
        w_q5k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant_k(
            w_q5k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            176,
            "matvec_q5_k_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_k_q8_0_neon(
                w_q5k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_k_q8_0_neon")
    }

    pub fn matvec_q6_k_q8_0_neon(
        w_q6k_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant_k(
            w_q6k_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            210,
            "matvec_q6_k_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_q8_0_neon(
                w_q6k_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_q8_0_neon")
    }

    pub fn matvec_q5_1_f32_scalar(w_q5_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            x.len(),
            out.len(),
            24,
            "matvec_q5_1_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_f32_scalar(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_f32_scalar")
    }

    pub fn matvec_q5_1_f32_avx2(w_q5_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            x.len(),
            out.len(),
            24,
            "matvec_q5_1_f32_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_f32_avx2(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_f32_avx2")
    }

    pub fn matvec_q5_1_f32_avx512(w_q5_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            x.len(),
            out.len(),
            24,
            "matvec_q5_1_f32_avx512",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_f32_avx512(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_f32_avx512")
    }

    pub fn matvec_q5_1_f32_neon(w_q5_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            x.len(),
            out.len(),
            24,
            "matvec_q5_1_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_f32_neon(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_f32_neon")
    }

    pub fn matmul_q5_1_f32_scalar(
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            in_cols,
            out_rows,
            24,
            "matmul_q5_1_f32_scalar",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_1_f32_scalar slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_1_f32_scalar(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_1_f32_scalar")
    }

    pub fn matmul_q5_1_f32_avx2(
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            in_cols,
            out_rows,
            24,
            "matmul_q5_1_f32_avx2",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_1_f32_avx2 slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_1_f32_avx2(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_1_f32_avx2")
    }

    pub fn matmul_q5_1_f32_avx512(
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            in_cols,
            out_rows,
            24,
            "matmul_q5_1_f32_avx512",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_1_f32_avx512 slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_1_f32_avx512(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_1_f32_avx512")
    }

    pub fn matmul_q5_1_f32_neon(
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            in_cols,
            out_rows,
            24,
            "matmul_q5_1_f32_neon",
        )?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q5_1_f32_neon slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q5_1_f32_neon(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q5_1_f32_neon")
    }

    pub fn matvec_q5_1_q8_0_scalar(
        w_q5_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            24,
            "matvec_q5_1_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_q8_0_scalar(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_q8_0_scalar")
    }

    pub fn matvec_q5_1_q8_0_avx2(
        w_q5_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            24,
            "matvec_q5_1_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_q8_0_avx2(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_q8_0_avx2")
    }

    pub fn matvec_q5_1_q8_0_neon(
        w_q5_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_q5_bytes.len(),
            qx.len().saturating_mul(32),
            out.len(),
            24,
            "matvec_q5_1_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q5_1_q8_0_neon(
                w_q5_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q5_1_q8_0_neon")
    }

    // --- Batched ActQ8_0 integer SIMD GEMM (ABI 0.11.0) ---
    fn call_matmul_quant_q8_0(
        w_bytes: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
        block_elems: usize,
        bytes_per_block: usize,
        name: &str,
        kernel: unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const ActQ8_0Block,
            *mut f32,
            usize,
            usize,
            usize,
            usize,
        ) -> i32,
    ) -> JxResult<()> {
        let bpr = if block_elems == 256 {
            Self::check_matvec_quant_k(w_bytes.len(), in_cols, out_rows, bytes_per_block, name)?
        } else {
            Self::check_matvec_quant(w_bytes.len(), in_cols, out_rows, bytes_per_block, name)?
        };
        let expected_qx = seq_len
            .checked_mul(in_cols / 32)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: qx size overflow")))?;
        let expected_out = seq_len
            .checked_mul(out_rows)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: out size overflow")))?;
        if qx.len() != expected_qx || out.len() != expected_out {
            return Err(JxError::InvalidArgument(format!(
                "{name}: slice length mismatch (qx={}/{expected_qx}, out={}/{expected_out})",
                qx.len(),
                out.len()
            )));
        }
        // SAFETY: All pointers and extents were validated above against `seq_len`, `out_rows`, `bpr`, and `bytes_per_block`.
        let st = unsafe {
            kernel(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, name)
    }

    pub fn matmul_q4_0_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            18,
            "matmul_q4_0_q8_0_scalar",
            jxvgpu_kernel_matmul_q4_0_q8_0_scalar,
        )
    }
    pub fn matmul_q4_0_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            18,
            "matmul_q4_0_q8_0_avx2",
            jxvgpu_kernel_matmul_q4_0_q8_0_avx2,
        )
    }
    pub fn matmul_q4_0_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            18,
            "matmul_q4_0_q8_0_neon",
            jxvgpu_kernel_matmul_q4_0_q8_0_neon,
        )
    }

    pub fn matmul_q8_0_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            34,
            "matmul_q8_0_q8_0_scalar",
            jxvgpu_kernel_matmul_q8_0_q8_0_scalar,
        )
    }
    pub fn matmul_q8_0_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            34,
            "matmul_q8_0_q8_0_avx2",
            jxvgpu_kernel_matmul_q8_0_q8_0_avx2,
        )
    }
    pub fn matmul_q8_0_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            34,
            "matmul_q8_0_q8_0_neon",
            jxvgpu_kernel_matmul_q8_0_q8_0_neon,
        )
    }

    pub fn matmul_q5_0_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            22,
            "matmul_q5_0_q8_0_scalar",
            jxvgpu_kernel_matmul_q5_0_q8_0_scalar,
        )
    }
    pub fn matmul_q5_0_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            22,
            "matmul_q5_0_q8_0_avx2",
            jxvgpu_kernel_matmul_q5_0_q8_0_avx2,
        )
    }
    pub fn matmul_q5_0_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            22,
            "matmul_q5_0_q8_0_neon",
            jxvgpu_kernel_matmul_q5_0_q8_0_neon,
        )
    }

    pub fn matmul_q5_1_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            24,
            "matmul_q5_1_q8_0_scalar",
            jxvgpu_kernel_matmul_q5_1_q8_0_scalar,
        )
    }
    pub fn matmul_q5_1_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            24,
            "matmul_q5_1_q8_0_avx2",
            jxvgpu_kernel_matmul_q5_1_q8_0_avx2,
        )
    }
    pub fn matmul_q5_1_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            32,
            24,
            "matmul_q5_1_q8_0_neon",
            jxvgpu_kernel_matmul_q5_1_q8_0_neon,
        )
    }

    pub fn matmul_q4_k_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            144,
            "matmul_q4_k_q8_0_scalar",
            jxvgpu_kernel_matmul_q4_k_q8_0_scalar,
        )
    }
    pub fn matmul_q4_k_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            144,
            "matmul_q4_k_q8_0_avx2",
            jxvgpu_kernel_matmul_q4_k_q8_0_avx2,
        )
    }
    pub fn matmul_q4_k_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            144,
            "matmul_q4_k_q8_0_neon",
            jxvgpu_kernel_matmul_q4_k_q8_0_neon,
        )
    }

    pub fn matmul_q5_k_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            176,
            "matmul_q5_k_q8_0_scalar",
            jxvgpu_kernel_matmul_q5_k_q8_0_scalar,
        )
    }
    pub fn matmul_q5_k_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            176,
            "matmul_q5_k_q8_0_avx2",
            jxvgpu_kernel_matmul_q5_k_q8_0_avx2,
        )
    }
    pub fn matmul_q5_k_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            176,
            "matmul_q5_k_q8_0_neon",
            jxvgpu_kernel_matmul_q5_k_q8_0_neon,
        )
    }

    pub fn matmul_q6_k_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            210,
            "matmul_q6_k_q8_0_scalar",
            jxvgpu_kernel_matmul_q6_k_q8_0_scalar,
        )
    }
    pub fn matmul_q6_k_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            210,
            "matmul_q6_k_q8_0_avx2",
            jxvgpu_kernel_matmul_q6_k_q8_0_avx2,
        )
    }
    pub fn matmul_q6_k_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            210,
            "matmul_q6_k_q8_0_neon",
            jxvgpu_kernel_matmul_q6_k_q8_0_neon,
        )
    }

    // --- GGML Q3_K (110 B / 256 weights, type 11, ABI 0.11.0) ---
    pub fn matvec_q3_k_f32_scalar(w: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr =
            Self::check_matvec_quant_k(w.len(), x.len(), out.len(), 110, "matvec_q3_k_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_f32_scalar(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_f32_scalar")
    }
    pub fn matvec_q3_k_f32_avx2(w: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr =
            Self::check_matvec_quant_k(w.len(), x.len(), out.len(), 110, "matvec_q3_k_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_f32_avx2(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_f32_avx2")
    }
    pub fn matvec_q3_k_f32_avx512(w: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr =
            Self::check_matvec_quant_k(w.len(), x.len(), out.len(), 110, "matvec_q3_k_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_f32_avx512(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_f32_avx512")
    }
    pub fn matvec_q3_k_f32_neon(w: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr =
            Self::check_matvec_quant_k(w.len(), x.len(), out.len(), 110, "matvec_q3_k_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_f32_neon(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_f32_neon")
    }

    pub fn matmul_q3_k_f32_scalar(
        w: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        let bpr =
            Self::check_matvec_quant_k(w.len(), in_cols, out_rows, 110, "matmul_q3_k_f32_scalar")?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q3_k_f32_scalar slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q3_k_f32_scalar(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q3_k_f32_scalar")
    }
    pub fn matmul_q3_k_f32_avx2(
        w: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr =
            Self::check_matvec_quant_k(w.len(), in_cols, out_rows, 110, "matmul_q3_k_f32_avx2")?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q3_k_f32_avx2 slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q3_k_f32_avx2(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q3_k_f32_avx2")
    }
    pub fn matmul_q3_k_f32_avx512(
        w: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr =
            Self::check_matvec_quant_k(w.len(), in_cols, out_rows, 110, "matmul_q3_k_f32_avx512")?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q3_k_f32_avx512 slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q3_k_f32_avx512(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q3_k_f32_avx512")
    }
    pub fn matmul_q3_k_f32_neon(
        w: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr =
            Self::check_matvec_quant_k(w.len(), in_cols, out_rows, 110, "matmul_q3_k_f32_neon")?;
        if x.len() != seq_len.saturating_mul(in_cols)
            || out.len() != seq_len.saturating_mul(out_rows)
        {
            return Err(JxError::InvalidArgument(
                "matmul_q3_k_f32_neon slice length mismatch".into(),
            ));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q3_k_f32_neon(
                w.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                bpr,
                out_rows,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q3_k_f32_neon")
    }

    pub fn matvec_q3_k_q8_0_scalar(w: &[u8], qx: &[ActQ8_0Block], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant_k(
            w.len(),
            qx.len().saturating_mul(32),
            out.len(),
            110,
            "matvec_q3_k_q8_0_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_q8_0_scalar(
                w.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_q8_0_scalar")
    }
    pub fn matvec_q3_k_q8_0_avx2(w: &[u8], qx: &[ActQ8_0Block], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant_k(
            w.len(),
            qx.len().saturating_mul(32),
            out.len(),
            110,
            "matvec_q3_k_q8_0_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_q8_0_avx2(
                w.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_q8_0_avx2")
    }
    pub fn matvec_q3_k_q8_0_neon(w: &[u8], qx: &[ActQ8_0Block], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant_k(
            w.len(),
            qx.len().saturating_mul(32),
            out.len(),
            110,
            "matvec_q3_k_q8_0_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q3_k_q8_0_neon(
                w.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q3_k_q8_0_neon")
    }

    pub fn matmul_q3_k_q8_0_scalar(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            110,
            "matmul_q3_k_q8_0_scalar",
            jxvgpu_kernel_matmul_q3_k_q8_0_scalar,
        )
    }
    pub fn matmul_q3_k_q8_0_avx2(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            110,
            "matmul_q3_k_q8_0_avx2",
            jxvgpu_kernel_matmul_q3_k_q8_0_avx2,
        )
    }
    pub fn matmul_q3_k_q8_0_neon(
        w: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::call_matmul_quant_q8_0(
            w,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            256,
            110,
            "matmul_q3_k_q8_0_neon",
            jxvgpu_kernel_matmul_q3_k_q8_0_neon,
        )
    }

    fn check_matvec_dense(
        w_len: usize,
        in_cols: usize,
        out_rows: usize,
        name: &str,
    ) -> JxResult<()> {
        let expected = out_rows
            .checked_mul(in_cols)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_len != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: w length ({w_len}) != out_rows*in_cols ({expected})"
            )));
        }
        Ok(())
    }

    fn check_matvec_f16(
        w_bytes: &[u8],
        in_cols: usize,
        out_rows: usize,
        name: &str,
    ) -> JxResult<()> {
        let expected = out_rows
            .checked_mul(in_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: w_f16 bytes ({}) != expected ({expected})",
                w_bytes.len()
            )));
        }
        if !(w_bytes.as_ptr() as usize).is_multiple_of(2) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: w_f16 buffer is not 2-byte aligned"
            )));
        }
        Ok(())
    }

    fn check_matvec_quant_k(
        w_bytes: usize,
        in_cols: usize,
        out_rows: usize,
        bytes_per_block: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !in_cols.is_multiple_of(256) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: in_cols ({in_cols}) must be a multiple of 256"
            )));
        }
        let bpr = in_cols / 256;
        let expected = out_rows
            .checked_mul(bpr)
            .and_then(|v| v.checked_mul(bytes_per_block))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: quantized superblock bytes ({w_bytes}) != expected ({expected})"
            )));
        }
        Ok(bpr)
    }

    fn check_matvec_quant(
        w_bytes: usize,
        in_cols: usize,
        out_rows: usize,
        bytes_per_block: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !in_cols.is_multiple_of(32) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: in_cols ({in_cols}) must be a multiple of 32"
            )));
        }
        let bpr = in_cols / 32;
        let expected = out_rows
            .checked_mul(bpr)
            .and_then(|v| v.checked_mul(bytes_per_block))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: quantized bytes ({w_bytes}) != expected ({expected})"
            )));
        }
        Ok(bpr)
    }

    fn check_quant_dot(
        block_bytes: usize,
        x_len: usize,
        bytes_per_block: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !x_len.is_multiple_of(32) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: x length ({x_len}) must be a multiple of 32"
            )));
        }
        let num_blocks = x_len / 32;
        if block_bytes != num_blocks * bytes_per_block {
            return Err(JxError::InvalidArgument(format!(
                "{name}: block byte len ({block_bytes}) != num_blocks*bytes_per_block ({})",
                num_blocks * bytes_per_block
            )));
        }
        Ok(num_blocks)
    }

    fn ensure_avx2_fma() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::verify_os_xsave_state().avx_ymm_enabled
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU or OS does not support AVX2 + FMA instructions".into(),
        ))
    }

    fn ensure_avx2_fma_f16c() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::verify_os_xsave_state().avx_ymm_enabled
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU or OS does not support AVX2 + FMA + F16C instructions".into(),
        ))
    }

    fn ensure_avx512f() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::verify_os_xsave_state().avx512_zmm_enabled
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU or OS does not support AVX-512F instructions".into(),
        ))
    }

    fn ensure_avx512f_f16c() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::verify_os_xsave_state().avx512_zmm_enabled
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU or OS does not support AVX-512F + F16C instructions".into(),
        ))
    }

    /// VNNI kernels need `avx512bw`/`avx512dq` for the byte and lane intrinsics, and `avx512vl`
    /// for the 256-bit tail block.
    fn ensure_avx512_vnni() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::verify_os_xsave_state().avx512_zmm_enabled
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU or OS does not support AVX-512 VNNI (+BW/DQ/VL) instructions".into(),
        ))
    }

    fn ensure_neon() -> JxResult<()> {
        #[cfg(target_arch = "aarch64")]
        {
            return Ok(());
        }
        #[cfg(not(target_arch = "aarch64"))]
        Err(JxError::Unsupported(
            "CPU does not support ARM NEON instructions".into(),
        ))
    }

    fn check_binary_len(a: usize, b: usize, out: usize, name: &str) -> JxResult<()> {
        if a != b || a != out {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in {name}: a={a}, b={b}, out={out}"
            )));
        }
        Ok(())
    }

    fn check_matmul_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &[f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        if row_start > row_end || row_end > m {
            return Err(JxError::InvalidArgument(format!(
                "invalid matmul row range {row_start}..{row_end} for m={m}"
            )));
        }
        let expected_a = m
            .checked_mul(k)
            .ok_or_else(|| JxError::InvalidArgument("m * k overflow".into()))?;
        let expected_b = k
            .checked_mul(n)
            .ok_or_else(|| JxError::InvalidArgument("k * n overflow".into()))?;
        let expected_c = (row_end - row_start)
            .checked_mul(n)
            .ok_or_else(|| JxError::InvalidArgument("rows * n overflow".into()))?;

        if a.len() < expected_a || b.len() < expected_b || c_rows.len() < expected_c {
            return Err(JxError::InvalidArgument(format!(
                "matmul buffer too small: a={}/{expected_a}, b={}/{expected_b}, c_rows={}/{expected_c}",
                a.len(),
                b.len(),
                c_rows.len()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    fn vnni_ok() -> bool {
        CppKernelBridge::avx512_vnni_kernels_available()
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }

    /// Deterministic Q8_0 weights + ActQ8_0 activations for GEMM parity work.
    #[cfg(target_arch = "x86_64")]
    fn gemm_fixture(
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> (Vec<ActQ8_0Block>, Vec<u8>, Vec<f32>) {
        let x: Vec<f32> = (0..seq_len * blocks_per_row * 32)
            .map(|i| ((((i * 11) % 71) as f32) - 35.0) * 0.05)
            .collect();
        let mut qx = vec![ActQ8_0Block::default(); seq_len * blocks_per_row];
        CppKernelBridge::quantize_act_q8_0_f32_avx2(&x, &mut qx).expect("quantize acts");

        let mut w = Vec::with_capacity(out_rows * blocks_per_row * 34);
        for r in 0..out_rows {
            for b in 0..blocks_per_row {
                w.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
                for i in 0..32 {
                    let q = ((r * 17 + b * 5 + i * 3) % 200) as i32 - 100;
                    w.push((q as i8) as u8);
                }
            }
        }
        let out = vec![0.0f32; seq_len * out_rows];
        (qx, w, out)
    }

    /// The VNNI GEMM must agree with the AVX2 GEMM to within FP32 reassociation error. The integer
    /// lane products are exact; the residual comes only from summing 16-wide lanes once at the end
    /// versus the AVX2 kernel's per-block 4-wide accumulation, so a tight *relative* tolerance is
    /// the correct assertion (exact equality is not achievable across different vector widths).
    /// S=8 covers a full 8-wide block, S=11 a partial block, and 7 blocks the odd trailing block.
    #[test]
    fn avx512_vnni_batched_gemm_matches_avx2_within_reassociation_error() {
        #[cfg(target_arch = "x86_64")]
        {
            if !vnni_ok() {
                eprintln!("skipping: host lacks AVX-512 VNNI or the kernels were not built");
                return;
            }
            for (seq_len, out_rows, blocks) in
                [(8usize, 5usize, 8usize), (11, 3, 7), (1, 4, 6), (16, 2, 2)]
            {
                let (qx, w, mut a) = gemm_fixture(seq_len, out_rows, blocks);
                let mut b = vec![0.0f32; seq_len * out_rows];
                CppKernelBridge::matmul_q8_0_q8_0_avx2(
                    &w,
                    &qx,
                    &mut a,
                    seq_len,
                    out_rows,
                    blocks * 32,
                )
                .expect("avx2 gemm");
                CppKernelBridge::matmul_q8_0_q8_0_avx512_vnni(
                    &w,
                    &qx,
                    &mut b,
                    seq_len,
                    out_rows,
                    blocks * 32,
                )
                .expect("vnni gemm");
                for (i, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
                    let tol = 1e-5 * va.abs().max(1.0);
                    assert!(
                        (va - vb).abs() <= tol,
                        "VNNI GEMM diverged from AVX2 at index {i} (seq_len={seq_len} rows={out_rows} \
                         blocks={blocks}): {va} vs {vb}"
                    );
                }
                assert!(
                    a.iter().any(|v| v.abs() > 1e-3),
                    "fixture produced trivial output"
                );
            }
        }
    }

    /// The SIMD Q8_0 -> f32 dequant must match a scalar reference exactly (both paths compute
    /// `f16_scale * int8` in f32; there is no reassociation to forgive). Also checks the transposed
    /// variant lands every value at `dst[col * rows + row]`.
    #[test]
    fn simd_q8_0_dequant_matches_scalar_reference_both_layouts() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"))
            {
                eprintln!("skipping: needs AVX2 + FMA + F16C");
                return;
            }
            let (rows, blocks) = (5usize, 3usize);
            // Varying per-block scales (0.25/0.5/1.0) so a wrong scale or misaligned block read
            // cannot pass by accident.
            let scales: [u16; 3] = [0x3400, 0x3800, 0x3C00];
            let mut w = Vec::new();
            for r in 0..rows {
                for b in 0..blocks {
                    w.extend_from_slice(&scales[b].to_le_bytes());
                    for i in 0..32 {
                        let q = ((r * 29 + b * 13 + i * 7) % 200) as i32 - 100;
                        w.push((q as i8) as u8);
                    }
                }
            }
            let scale_f32 = |h: u16| match h {
                0x3400 => 0.25f32,
                0x3800 => 0.5f32,
                _ => 1.0f32,
            };

            // Flat layout.
            let mut flat = vec![0.0f32; rows * blocks * 32];
            CppKernelBridge::dequantize_q8_0_f32_avx2(&w, &mut flat).expect("simd dequant");
            for r in 0..rows {
                for b in 0..blocks {
                    let s = scale_f32(u16::from_le_bytes([
                        w[(r * blocks + b) * 34],
                        w[(r * blocks + b) * 34 + 1],
                    ]));
                    for i in 0..32 {
                        let q = w[(r * blocks + b) * 34 + 2 + i] as i8;
                        let expected = s * (q as f32);
                        let actual = flat[(r * blocks + b) * 32 + i];
                        assert_eq!(
                            actual, expected,
                            "flat dequant mismatch at row {r} block {b} lane {i}"
                        );
                    }
                }
            }

            // Transposed layout: dst[col * rows + row].
            let mut tr = vec![0.0f32; rows * blocks * 32];
            CppKernelBridge::dequantize_q8_0_f32_transposed_avx2(&w, &mut tr, rows, blocks)
                .expect("simd transposed dequant");
            for r in 0..rows {
                for b in 0..blocks {
                    let s = scale_f32(u16::from_le_bytes([
                        w[(r * blocks + b) * 34],
                        w[(r * blocks + b) * 34 + 1],
                    ]));
                    for i in 0..32 {
                        let q = w[(r * blocks + b) * 34 + 2 + i] as i8;
                        let expected = s * (q as f32);
                        let col = b * 32 + i;
                        let actual = tr[col * rows + r];
                        assert_eq!(
                            actual, expected,
                            "transposed dequant mismatch at row {r} col {col}"
                        );
                    }
                }
            }
        }
    }

    /// The f32 transpose must be an exact permutation.
    #[test]
    fn f32_transpose_is_exact() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                eprintln!("skipping: needs AVX2 + FMA");
                return;
            }
            // 11x19 exercises the 8x8 tiled body plus both scalar edge paths.
            let (rows, cols) = (11usize, 19usize);
            let src: Vec<f32> = (0..rows * cols).map(|i| i as f32 * 0.25 - 7.0).collect();
            let mut dst = vec![f32::NAN; rows * cols];
            CppKernelBridge::transpose_f32_avx2(&src, &mut dst, rows, cols).expect("transpose");
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * rows + r], src[r * cols + c], "at {r},{c}");
                }
            }
        }
    }

    /// End-to-end test of the proposed prefill path: flat SIMD dequant -> activations transposed
    /// once -> the project's f32 row GEMM -> output transposed back, versus the current fused int8
    /// GEMM. This is the decision number for wiring it into `linear_forward`.
    /// Run with: `cargo test --release -p jxvgpu-core --lib -- --ignored --nocapture dequant_path_end_to_end`
    #[test]
    #[ignore = "timing experiment"]
    fn dequant_path_end_to_end_vs_int8() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"))
            {
                eprintln!("skipping: needs AVX-512F + AVX2 + FMA + F16C");
                return;
            }
            // TinyLlama FFN down projection shape.
            let (out_f, blocks) = (5632usize, 64usize);
            let in_f = blocks * 32;

            for seq_len in [16usize, 128, 256] {
                let iters = if seq_len <= 16 { 40 } else { 10 };
                let (qx, w, _) = gemm_fixture(seq_len, out_f, blocks);
                let flops = 2.0 * (seq_len * out_f * in_f) as f64;

                // Baseline: current fused int8 GEMM.
                let mut out_i8 = vec![0.0f32; seq_len * out_f];
                CppKernelBridge::matmul_q8_0_q8_0_avx2(&w, &qx, &mut out_i8, seq_len, out_f, in_f)
                    .expect("warmup int8");
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    CppKernelBridge::matmul_q8_0_q8_0_avx2(
                        &w, &qx, &mut out_i8, seq_len, out_f, in_f,
                    )
                    .expect("timed int8");
                }
                let t_i8 = start.elapsed().as_secs_f64() / iters as f64;

                // Candidate path, timed as a whole including dequant and both transposes.
                let x: Vec<f32> = (0..seq_len * in_f)
                    .map(|i| ((((i * 11) % 71) as f32) - 35.0) * 0.05)
                    .collect();
                let mut w_f32 = vec![0.0f32; out_f * in_f];
                let mut xt = vec![0.0f32; in_f * seq_len];
                let mut c_col = vec![0.0f32; out_f * seq_len];
                let mut out_t = vec![0.0f32; seq_len * out_f];
                let run = |w_f32: &mut [f32],
                           xt: &mut [f32],
                           c_col: &mut [f32],
                           out_t: &mut [f32]| {
                    CppKernelBridge::dequantize_q8_0_f32_avx2(&w, w_f32).expect("dequant");
                    CppKernelBridge::transpose_f32_avx2(&x, xt, seq_len, in_f).expect("transpose x");
                    CppKernelBridge::matmul_f32_avx512_rows(
                        w_f32, xt, c_col, out_f, in_f, seq_len, 0, out_f,
                    )
                    .expect("f32 gemm");
                    CppKernelBridge::transpose_f32_avx2(c_col, out_t, out_f, seq_len)
                        .expect("transpose out");
                };
                run(&mut w_f32, &mut xt, &mut c_col, &mut out_t);
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    run(&mut w_f32, &mut xt, &mut c_col, &mut out_t);
                }
                let t_new = start.elapsed().as_secs_f64() / iters as f64;

                // Same path but allocating its buffers on every call, which is what a production
                // `linear_forward` would do without a cached scratch buffer. Pins down whether the
                // gain survives fresh page faults on a 46 MB f32 weight copy.
                let run_alloc = || {
                    let mut wf = vec![0.0f32; out_f * in_f];
                    let mut xa = vec![0.0f32; in_f * seq_len];
                    let mut cc = vec![0.0f32; out_f * seq_len];
                    let mut ot = vec![0.0f32; seq_len * out_f];
                    CppKernelBridge::dequantize_q8_0_f32_avx2(&w, &mut wf).expect("dequant");
                    CppKernelBridge::transpose_f32_avx2(&x, &mut xa, seq_len, in_f)
                        .expect("transpose x");
                    CppKernelBridge::matmul_f32_avx512_rows(
                        &wf, &xa, &mut cc, out_f, in_f, seq_len, 0, out_f,
                    )
                    .expect("f32 gemm");
                    CppKernelBridge::transpose_f32_avx2(&cc, &mut ot, out_f, seq_len)
                        .expect("transpose out");
                };
                run_alloc();
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    run_alloc();
                }
                let t_alloc = start.elapsed().as_secs_f64() / iters as f64;

                // The two paths use different activation precision (int8-quantised vs exact f32),
                // so compare with a tolerance sized to 8-bit activation quantisation error rather
                // than expecting equality.
                let max_abs = out_i8
                    .iter()
                    .zip(out_t.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let scale = out_i8.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                eprintln!(
                    "seq_len {seq_len:>3}: int8 fused {:>7.2} ms | dequant+f32 (cached buffers) {:>7.2} ms -> {:.2}x | with per-call alloc {:>7.2} ms -> {:.2}x | dev {:.2}%",
                    t_i8 * 1e3,
                    t_new * 1e3,
                    t_i8 / t_new,
                    t_alloc * 1e3,
                    t_i8 / t_alloc,
                    100.0 * max_abs / scale.max(1e-6),
                );
            }
        }
    }

    /// Measures the SIMD dequant cost that gates the dequant-once prefill path, against the 29 ms
    /// scalar estimate for a TinyLlama FFN matrix (5632 x 2048 Q8_0 = 12.25 MB).
    /// Run with: `cargo test --release -p jxvgpu-core --lib -- --ignored --nocapture simd_dequant_microbench`
    #[test]
    #[ignore = "timing micro-benchmark"]
    fn simd_dequant_microbench() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"))
            {
                eprintln!("skipping: needs AVX2 + FMA + F16C");
                return;
            }
            let (rows, blocks) = (5632usize, 64usize);
            let mut w = Vec::with_capacity(rows * blocks * 34);
            for i in 0..rows * blocks {
                w.extend_from_slice(&0x3800u16.to_le_bytes());
                for j in 0..32 {
                    w.push(((((i * 31 + j * 7) % 200) as i32 - 100) as i8) as u8);
                }
            }
            let mb = (w.len() as f64) / (1024.0 * 1024.0);
            const ITERS: usize = 20;

            let mut flat = vec![0.0f32; rows * blocks * 32];
            let mut tr = vec![0.0f32; rows * blocks * 32];

            CppKernelBridge::dequantize_q8_0_f32_avx2(&w, &mut flat).expect("warm flat");
            let start = std::time::Instant::now();
            for _ in 0..ITERS {
                CppKernelBridge::dequantize_q8_0_f32_avx2(&w, &mut flat).expect("timed flat");
            }
            let t_flat = start.elapsed().as_secs_f64() / ITERS as f64;

            CppKernelBridge::dequantize_q8_0_f32_transposed_avx2(&w, &mut tr, rows, blocks)
                .expect("warm tr");
            let start = std::time::Instant::now();
            for _ in 0..ITERS {
                CppKernelBridge::dequantize_q8_0_f32_transposed_avx2(&w, &mut tr, rows, blocks)
                    .expect("timed tr");
            }
            let t_tr = start.elapsed().as_secs_f64() / ITERS as f64;

            eprintln!(
                "Q8_0 {rows}x{} ({mb:.1} MB): flat dequant {:.2} ms ({:.1} GB/s effective) | transposed {:.2} ms ({:.1} GB/s) | scalar baseline was ~29 ms",
                blocks * 32,
                t_flat * 1e3,
                (w.len() + flat.len() * 4) as f64 / t_flat / 1e9,
                t_tr * 1e3,
                (w.len() + tr.len() * 4) as f64 / t_tr / 1e9,
            );
        }
    }

    /// Dequantise-once versus fused-dequant comparison at prefill shapes.
    ///
    /// `linear_forward` currently fuses weight dequantisation into every block iteration, so the
    /// dequant work repeats `seq_len / BS` times per prefill. This measures the alternative:
    /// dequantise the whole weight matrix to f32 ONCE, then run the project's fast f32 tiled GEMM,
    /// against the fused int8 GEMM. The fixture uses a constant block scale (0x3800 == 0.5), so the
    /// dequantise step here is cheaper than a real varying-scale dequant.
    /// Run with: `cargo test --release -p jxvgpu-core --lib -- --ignored --nocapture dequant_once`
    #[test]
    #[ignore = "timing micro-benchmark"]
    fn dequant_once_then_f32_matmul_microbench() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"))
            {
                eprintln!("skipping: needs AVX-512F + AVX2 + FMA + F16C");
                return;
            }
            // TinyLlama FFN projection.
            let (out_rows, blocks) = (5632usize, 64usize);
            let in_cols = blocks * 32;

            for seq_len in [16usize, 128, 256] {
                let iters = if seq_len <= 16 { 40 } else { 10 };
                let (qx, w, _) = gemm_fixture(seq_len, out_rows, blocks);
                let flops = 2.0 * (seq_len * out_rows * in_cols) as f64;

                // Fused int8 path (what the runtime does today).
                let mut out_i8 = vec![0.0f32; seq_len * out_rows];
                CppKernelBridge::matmul_q8_0_q8_0_avx2(
                    &w,
                    &qx,
                    &mut out_i8,
                    seq_len,
                    out_rows,
                    in_cols,
                )
                .expect("warmup int8");
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    CppKernelBridge::matmul_q8_0_q8_0_avx2(
                        &w,
                        &qx,
                        &mut out_i8,
                        seq_len,
                        out_rows,
                        in_cols,
                    )
                    .expect("timed int8");
                }
                let t_i8 = start.elapsed().as_secs_f64() / iters as f64;

                // Dequantise once into f32 (scale 0.5 for every block in this fixture).
                let start = std::time::Instant::now();
                let mut w_f32 = vec![0.0f32; out_rows * in_cols];
                for r in 0..out_rows {
                    for b in 0..blocks {
                        let src = &w[(r * blocks + b) * 34 + 2..(r * blocks + b) * 34 + 34];
                        for i in 0..32 {
                            w_f32[r * in_cols + b * 32 + i] = 0.5 * (src[i] as i8) as f32;
                        }
                    }
                }
                let t_dequant = start.elapsed().as_secs_f64();

                // Activations as f32, transposed to [in_cols x seq_len] for `matmul_rows`.
                let x: Vec<f32> = (0..seq_len * in_cols)
                    .map(|i| ((((i * 11) % 71) as f32) - 35.0) * 0.05)
                    .collect();
                let mut xt = vec![0.0f32; in_cols * seq_len];
                for s in 0..seq_len {
                    for k in 0..in_cols {
                        xt[k * seq_len + s] = x[s * in_cols + k];
                    }
                }
                let mut out_f32 = vec![0.0f32; seq_len * out_rows];
                let mut c_col = vec![0.0f32; out_rows * seq_len];
                CppKernelBridge::matmul_f32_avx512_rows(
                    &w_f32, &xt, &mut c_col, out_rows, in_cols, seq_len, 0, out_rows,
                )
                .expect("warmup f32");
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    CppKernelBridge::matmul_f32_avx512_rows(
                        &w_f32, &xt, &mut c_col, out_rows, in_cols, seq_len, 0, out_rows,
                    )
                    .expect("timed f32");
                }
                let t_f32 = start.elapsed().as_secs_f64() / iters as f64;

                // Results must agree, otherwise the comparison is meaningless.
                for r in 0..out_rows {
                    for s in 0..seq_len {
                        out_f32[s * out_rows + r] = c_col[r * seq_len + s];
                    }
                }
                let max_rel = out_i8
                    .iter()
                    .zip(out_f32.iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);

                eprintln!(
                    "seq_len {seq_len:>3}: int8 fused {:>7.2} ms ({:>5.1} GFLOPS) | f32 matmul {:>7.2} ms ({:>5.1} GFLOPS) + dequant {:.2} ms once | total {:.2} ms -> {:.2}x | max_rel_diff {:.1e}",
                    t_i8 * 1e3,
                    flops / t_i8 / 1e9,
                    t_f32 * 1e3,
                    flops / t_f32 / 1e9,
                    t_dequant * 1e3,
                    (t_f32 + t_dequant) * 1e3,
                    t_i8 / (t_f32 + t_dequant),
                    max_rel,
                );
            }
        }
    }

    /// Measures the AVX2 (BS=4) versus VNNI (BS=8, 512-bit) batched GEMM at prefill shapes, for an
    /// L3/DRAM-resident FFN shape and an L2-resident shape. Both give the same GFLOPS, which shows
    /// the quantized GEMM is instruction-bound rather than memory-bound.
    /// Run with: `cargo test --release -p jxvgpu-core --lib -- --ignored --nocapture vnni_batched_gemm`
    #[test]
    #[ignore = "timing micro-benchmark"]
    fn vnni_batched_gemm_microbench() {
        #[cfg(target_arch = "x86_64")]
        {
            if !vnni_ok() {
                eprintln!("skipping: host lacks AVX-512 VNNI or the kernels were not built");
                return;
            }
            // Two working-set sizes. The FFN shape spills to L3/DRAM; the small shape is
            // L2-resident (~1.4 MB) and isolates the kernel from memory traffic.
            for (label, out_rows, blocks, seq_lens) in [
                ("FFN 5632x2048", 5632usize, 64usize, [16usize, 256]),
                ("L2-resident  256x256", 256, 8, [16, 256]),
            ] {
                for seq_len in seq_lens {
                    let iters = match (out_rows, seq_len) {
                        (_, s) if s <= 16 => 200,
                        (o, _) if o <= 256 => 400,
                        (_, s) if s <= 64 => 40,
                        _ => 12,
                    };
                    let (qx, w, out) = gemm_fixture(seq_len, out_rows, blocks);
                    let flops = 2.0 * (seq_len * out_rows * blocks * 32) as f64;
                    let mut buf = out.clone();

                    CppKernelBridge::matmul_q8_0_q8_0_avx2(
                        &w,
                        &qx,
                        &mut buf,
                        seq_len,
                        out_rows,
                        blocks * 32,
                    )
                    .expect("warmup avx2");
                    let start = std::time::Instant::now();
                    for _ in 0..iters {
                        CppKernelBridge::matmul_q8_0_q8_0_avx2(
                            &w,
                            &qx,
                            &mut buf,
                            seq_len,
                            out_rows,
                            blocks * 32,
                        )
                        .expect("timed avx2");
                    }
                    let t_avx2 = start.elapsed().as_secs_f64() / iters as f64;

                    CppKernelBridge::matmul_q8_0_q8_0_avx512_vnni(
                        &w,
                        &qx,
                        &mut buf,
                        seq_len,
                        out_rows,
                        blocks * 32,
                    )
                    .expect("warmup vnni");
                    let start = std::time::Instant::now();
                    for _ in 0..iters {
                        CppKernelBridge::matmul_q8_0_q8_0_avx512_vnni(
                            &w,
                            &qx,
                            &mut buf,
                            seq_len,
                            out_rows,
                            blocks * 32,
                        )
                        .expect("timed vnni");
                    }
                    let t_vnni = start.elapsed().as_secs_f64() / iters as f64;
                    eprintln!(
                    "{label} seq_len {seq_len:>3}: AVX2 BS=4 {:>8.3} ms ({:>6.1} GFLOPS) | VNNI tiled {:>8.3} ms ({:>6.1} GFLOPS) | speedup {:.2}x",
                    t_avx2 * 1e3,
                    flops / t_avx2 / 1e9,
                    t_vnni * 1e3,
                    flops / t_vnni / 1e9,
                    t_avx2 / t_vnni,
                );
                }
            }
        }
    }

    /// Experiment on the prefill dispatch decision. `linear_forward` sends every `seq_len >= 4`
    /// prompt through the FP32 dequant path on AVX-512 hosts, citing +10..31% over the integer
    /// `ActQ8_0` GEMM. Prompt prefill is the worst measured gap versus llama.cpp (0.30x), so this
    /// times both paths at real prefill shapes.
    /// Run with: `cargo test --release -p jxvgpu-core --lib -- --ignored --nocapture prefill_gemm`
    #[test]
    #[ignore = "timing experiment"]
    fn prefill_fp32_dequant_vs_int8_gemm() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"))
            {
                eprintln!("skipping: needs AVX-512F + AVX2 + FMA + F16C");
                return;
            }

            // TinyLlama-1.1B feed-forward projection: 5632 outputs x 2048 inputs.
            let (out_rows, in_cols) = (5632usize, 2048usize);
            let blocks = out_rows * (in_cols / 32);

            let x: Vec<f32> = (0..in_cols * 256)
                .map(|i| ((((i * 7) % 53) as f32) - 26.0) * 0.03)
                .collect();
            let mut w = Vec::with_capacity(blocks * 34);
            for i in 0..blocks {
                w.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
                for j in 0..32 {
                    let q = ((i * 31 + j * 7) % 200) as i32 - 100;
                    w.push((q as i8) as u8);
                }
            }

            for seq_len in [8usize, 32, 128, 256] {
                let iters = if seq_len <= 32 { 200 } else { 20 };
                let xv = &x[..seq_len * in_cols];
                let mut qx = vec![ActQ8_0Block::default(); seq_len * (in_cols / 32)];
                let mut out = vec![0.0f32; seq_len * out_rows];
                let flops = 2.0 * (seq_len * out_rows * in_cols) as f64;

                CppKernelBridge::matmul_q8_0_f32_avx512(
                    &w, xv, &mut out, seq_len, out_rows, in_cols,
                )
                .expect("warmup fp32");
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    CppKernelBridge::matmul_q8_0_f32_avx512(
                        &w, xv, &mut out, seq_len, out_rows, in_cols,
                    )
                    .expect("timed fp32");
                }
                let t_fp32 = start.elapsed().as_secs_f64() / iters as f64;

                CppKernelBridge::quantize_act_q8_0_f32_avx2(xv, &mut qx).expect("warmup quant");
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    CppKernelBridge::quantize_act_q8_0_f32_avx2(xv, &mut qx).expect("timed quant");
                }
                let t_quant = start.elapsed().as_secs_f64() / iters as f64;

                CppKernelBridge::matmul_q8_0_q8_0_avx2(
                    &w, &qx, &mut out, seq_len, out_rows, in_cols,
                )
                .expect("warmup int8");
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    CppKernelBridge::matmul_q8_0_q8_0_avx2(
                        &w, &qx, &mut out, seq_len, out_rows, in_cols,
                    )
                    .expect("timed int8");
                }
                let t_int8 = start.elapsed().as_secs_f64() / iters as f64;

                eprintln!(
                    "seq_len {seq_len:>3}: FP32-dequant {:>7.3} ms ({:>6.1} GFLOPS) | int8 GEMM {:>7.3} ms ({:>6.1} GFLOPS) + quant {:.3} ms | int8 total {:.3} ms -> {:.2}x vs FP32",
                    t_fp32 * 1e3,
                    flops / t_fp32 / 1e9,
                    t_int8 * 1e3,
                    flops / t_int8 / 1e9,
                    t_quant * 1e3,
                    (t_int8 + t_quant) * 1e3,
                    t_fp32 / (t_int8 + t_quant),
                );
            }
        }
    }

    #[test]
    fn abi_handshake_succeeds() {
        let info = CppKernelBridge::verify_and_get_info().expect("C++ ABI handshake failed");
        assert_eq!(info.abi_major, EXPECTED_ABI_MAJOR);
        assert!(info.abi_minor >= EXPECTED_ABI_MINOR);
        assert_eq!(
            info.pointer_size_bytes as usize,
            std::mem::size_of::<usize>()
        );
        assert_eq!(info.recommended_alignment_bytes, 64);
        assert!(!info.compiler_id.is_empty());
    }

    #[test]
    fn scalar_and_simd_kernels_match_numerically() {
        let n = 259; // non-multiple of 16 to exercise scalar tails
        let a: Vec<f32> = (0..n).map(|i| (i as f32 - 50.0) * 0.125).collect();
        let b: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25).collect();

        let mut out_scalar = vec![0.0f32; n];
        CppKernelBridge::vec_add_f32_scalar(&a, &b, &mut out_scalar).expect("scalar add");
        let dot_scalar = CppKernelBridge::dot_f32_scalar(&a, &b).expect("scalar dot");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut out_avx2 = vec![0.0f32; n];
                CppKernelBridge::vec_add_f32_avx2(&a, &b, &mut out_avx2).expect("avx2 add");
                for i in 0..n {
                    assert!((out_scalar[i] - out_avx2[i]).abs() < 1e-6);
                }
                let dot_avx2 = CppKernelBridge::dot_f32_avx2(&a, &b).expect("avx2 dot");
                assert!((dot_scalar - dot_avx2).abs() < 1e-2);
            }

            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut out_avx512 = vec![0.0f32; n];
                CppKernelBridge::vec_add_f32_avx512(&a, &b, &mut out_avx512).expect("avx512 add");
                for i in 0..n {
                    assert!((out_scalar[i] - out_avx512[i]).abs() < 1e-6);
                }
                let dot_avx512 = CppKernelBridge::dot_f32_avx512(&a, &b).expect("avx512 dot");
                assert!((dot_scalar - dot_avx512).abs() < 1e-2);
            }
        }
    }

    #[test]
    fn quantized_q8_0_and_q4_0_simd_kernels_match_scalar() {
        let num_blocks = 8usize;
        let x: Vec<f32> = (0..num_blocks * 32)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
            .collect();

        // Build deterministic Q8_0 blocks (34 bytes each: 2B f16(0.25)=0x3400 + 32B i8)
        let mut q8_bytes = Vec::with_capacity(num_blocks * 34);
        for b in 0..num_blocks {
            q8_bytes.extend_from_slice(&0x3400u16.to_le_bytes()); // f16 0.25
            for i in 0..32 {
                q8_bytes.push((((b * 7 + i) % 100) as i8 - 50) as u8);
            }
        }

        // Build deterministic Q4_0 blocks (18 bytes each: 2B f16(0.5)=0x3800 + 16B packed nibbles)
        let mut q4_bytes = Vec::with_capacity(num_blocks * 18);
        for b in 0..num_blocks {
            q4_bytes.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
            for i in 0..16 {
                let lo = ((b + i) % 15) as u8;
                let hi = ((b * 3 + i + 5) % 15) as u8;
                q4_bytes.push(lo | (hi << 4));
            }
        }

        let q8_ref = CppKernelBridge::dot_q8_0_f32_scalar(&q8_bytes, &x).expect("q8 scalar");
        let q4_ref = CppKernelBridge::dot_q4_0_f32_scalar(&q4_bytes, &x).expect("q4 scalar");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let q8_avx2 = CppKernelBridge::dot_q8_0_f32_avx2(&q8_bytes, &x).expect("q8 avx2");
                let q4_avx2 = CppKernelBridge::dot_q4_0_f32_avx2(&q4_bytes, &x).expect("q4 avx2");
                assert!(
                    (q8_ref - q8_avx2).abs() < 1e-2,
                    "q8 avx2={q8_avx2} vs ref={q8_ref}"
                );
                assert!(
                    (q4_ref - q4_avx2).abs() < 1e-2,
                    "q4 avx2={q4_avx2} vs ref={q4_ref}"
                );
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let q8_512 =
                    CppKernelBridge::dot_q8_0_f32_avx512(&q8_bytes, &x).expect("q8 avx512");
                let q4_512 =
                    CppKernelBridge::dot_q4_0_f32_avx512(&q4_bytes, &x).expect("q4 avx512");
                assert!(
                    (q8_ref - q8_512).abs() < 1e-2,
                    "q8 512={q8_512} vs ref={q8_ref}"
                );
                assert!(
                    (q4_ref - q4_512).abs() < 1e-2,
                    "q4 512={q4_512} vs ref={q4_ref}"
                );
            }
        }

        // Q6_K (210B / 256 weights) multi-row scalar vs AVX2 vs AVX-512 parity (ABI 0.6.0)
        let q6_rows = 5usize; // exercises 2-row unroll + 1-row tail
        let q6_blocks_per_row = 2usize; // 512 cols
        let q6_x: Vec<f32> = (0..q6_blocks_per_row * 256)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
            .collect();
        let mut q6_bytes = vec![0u8; q6_rows * q6_blocks_per_row * 210];
        for r in 0..q6_rows {
            for b in 0..q6_blocks_per_row {
                let off = (r * q6_blocks_per_row + b) * 210;
                for i in 0..128 {
                    q6_bytes[off + i] = ((r * 17 + b * 7 + i * 3) & 0xFF) as u8;
                }
                for i in 0..64 {
                    q6_bytes[off + 128 + i] = ((r * 13 + b * 5 + i * 11) & 0xFF) as u8;
                }
                for i in 0..16 {
                    q6_bytes[off + 192 + i] = (((r + b + i) % 15) as i8 - 7) as u8;
                }
                let d_bits = 0x3400u16.to_le_bytes(); // f16 0.25
                q6_bytes[off + 208] = d_bits[0];
                q6_bytes[off + 209] = d_bits[1];
            }
        }
        let mut q6_ref = vec![0.0f32; q6_rows];
        CppKernelBridge::matvec_q6_k_f32_scalar(&q6_bytes, &q6_x, &mut q6_ref)
            .expect("q6_k scalar");
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                let mut q6_avx2 = vec![0.0f32; q6_rows];
                CppKernelBridge::matvec_q6_k_f32_avx2(&q6_bytes, &q6_x, &mut q6_avx2)
                    .expect("q6_k avx2");
                for r in 0..q6_rows {
                    assert!(
                        (q6_ref[r] - q6_avx2[r]).abs() < 1e-3,
                        "q6_k avx2[{r}]={} vs ref={}",
                        q6_avx2[r],
                        q6_ref[r]
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                let mut q6_512 = vec![0.0f32; q6_rows];
                CppKernelBridge::matvec_q6_k_f32_avx512(&q6_bytes, &q6_x, &mut q6_512)
                    .expect("q6_k avx512");
                for r in 0..q6_rows {
                    assert!(
                        (q6_ref[r] - q6_512[r]).abs() < 1e-3,
                        "q6_k avx512[{r}]={} vs ref={}",
                        q6_512[r],
                        q6_ref[r]
                    );
                }
            }
        }

        // Genuine batched Q4_0 GEMM parity (seq_len=9 exercises 8-seq fast path + 1-seq tail; rows=5 exercises 2-row + 1-row tail)
        let bm_seq = 9usize;
        let bm_rows = 5usize;
        let bm_cols = 128usize; // 4 blocks/row
        let bm_x: Vec<f32> = (0..bm_seq * bm_cols)
            .map(|i| ((i % 27) as f32 - 13.0) * 0.08)
            .collect();
        let mut bm_w = Vec::with_capacity(bm_rows * (bm_cols / 32) * 18);
        for r in 0..bm_rows {
            for b in 0..(bm_cols / 32) {
                bm_w.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
                for i in 0..16 {
                    let lo = ((r * 3 + b + i) % 15) as u8;
                    let hi = ((r * 5 + b * 2 + i + 4) % 15) as u8;
                    bm_w.push(lo | (hi << 4));
                }
            }
        }
        let mut bm_ref = vec![0.0f32; bm_seq * bm_rows];
        CppKernelBridge::matmul_q4_0_f32_scalar(
            &bm_w,
            &bm_x,
            &mut bm_ref,
            bm_seq,
            bm_rows,
            bm_cols,
        )
        .expect("matmul_q4 scalar");
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                let mut bm_avx2 = vec![0.0f32; bm_seq * bm_rows];
                CppKernelBridge::matmul_q4_0_f32_avx2(
                    &bm_w,
                    &bm_x,
                    &mut bm_avx2,
                    bm_seq,
                    bm_rows,
                    bm_cols,
                )
                .expect("matmul_q4 avx2");
                for i in 0..bm_ref.len() {
                    assert!(
                        (bm_ref[i] - bm_avx2[i]).abs() < 1e-3,
                        "matmul_q4 avx2[{i}]={} vs ref={}",
                        bm_avx2[i],
                        bm_ref[i]
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                let mut bm_512 = vec![0.0f32; bm_seq * bm_rows];
                CppKernelBridge::matmul_q4_0_f32_avx512(
                    &bm_w,
                    &bm_x,
                    &mut bm_512,
                    bm_seq,
                    bm_rows,
                    bm_cols,
                )
                .expect("matmul_q4 avx512");
                for i in 0..bm_ref.len() {
                    assert!(
                        (bm_ref[i] - bm_512[i]).abs() < 1e-3,
                        "matmul_q4 avx512[{i}]={} vs ref={}",
                        bm_512[i],
                        bm_ref[i]
                    );
                }
            }
        }
    }

    #[test]
    fn mismatched_lengths_return_invalid_argument() {
        let a = [1.0f32, 2.0];
        let b = [1.0f32];
        let mut out = [0.0f32; 2];
        assert!(matches!(
            CppKernelBridge::vec_add_f32_scalar(&a, &b, &mut out),
            Err(JxError::InvalidArgument(_))
        ));
        assert!(matches!(
            CppKernelBridge::dot_f32_scalar(&a, &b),
            Err(JxError::InvalidArgument(_))
        ));
    }
}
