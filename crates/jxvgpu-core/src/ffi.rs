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

    fn jxvgpu_kernel_matvec_q4_0_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q5_0_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_0_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_1_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_1_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        blocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        superblocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        superblocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        superblocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q6_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        superblocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q5_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        superblocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q5_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        superblocks_per_row: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q3_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        out_rows: usize,
        superblocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q3_k_q8_0_avx512_vnni_packed(
        w_packed: *const core::ffi::c_void,
        qx: *const ActQ8_0Block,
        out: *mut f32,
        seq_len: usize,
        out_rows: usize,
        superblocks_per_row: usize,
        out_stride: usize,
    ) -> i32;

    fn jxvgpu_repack_vnni_q4_0(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q5_0(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q5_1(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q8_0(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q4_k(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q6_k(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q5_k(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> i32;
    fn jxvgpu_repack_vnni_q3_k(
        src: *const core::ffi::c_void,
        dst: *mut core::ffi::c_void,
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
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

    /// Validates a packed rows-in-lanes matvec and returns its block count (32-weight blocks for
    /// the 32-weight-block formats, or 256-weight super-blocks for Q4_K).
    fn check_packed_matvec(
        w_len: usize,
        qx_len: usize,
        out_rows: usize,
        in_cols: usize,
        bytes_per_block: usize,
        superblock: bool,
        name: &str,
    ) -> JxResult<usize> {
        if !out_rows.is_multiple_of(16) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: out_rows ({out_rows}) must be a multiple of 16 for packed weights"
            )));
        }
        let (blocks, expected_w) = if superblock {
            if !in_cols.is_multiple_of(256) {
                return Err(JxError::InvalidArgument(format!(
                    "{name}: in_cols ({in_cols}) must be a multiple of 256"
                )));
            }
            let blocks = in_cols / 256;
            let expected = (out_rows / 16)
                .checked_mul(blocks)
                .and_then(|v| v.checked_mul(bytes_per_block))
                .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
            (blocks, expected)
        } else {
            if !in_cols.is_multiple_of(32) {
                return Err(JxError::InvalidArgument(format!(
                    "{name}: in_cols ({in_cols}) must be a multiple of 32"
                )));
            }
            let blocks = in_cols / 32;
            let expected = out_rows
                .checked_mul(blocks)
                .and_then(|v| v.checked_mul(bytes_per_block))
                .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
            (blocks, expected)
        };
        if w_len != expected_w {
            return Err(JxError::InvalidArgument(format!(
                "{name}: packed weight bytes ({w_len}) != expected ({expected_w})"
            )));
        }
        if qx_len != in_cols / 32 {
            return Err(JxError::InvalidArgument(format!(
                "{name}: qx block count ({qx_len}) != expected ({})",
                in_cols / 32
            )));
        }
        Ok(blocks)
    }

    fn run_matvec_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        bytes_per_block: usize,
        superblock: bool,
        name: &str,
        kernel: unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const ActQ8_0Block,
            *mut f32,
            usize,
            usize,
        ) -> i32,
    ) -> JxResult<()> {
        Self::ensure_avx512f_vnni()?;
        let in_cols = qx.len().saturating_mul(32);
        let blocks = Self::check_packed_matvec(
            w_packed.len(),
            qx.len(),
            out.len(),
            in_cols,
            bytes_per_block,
            superblock,
            name,
        )?;
        let st = unsafe {
            kernel(
                w_packed.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                blocks,
            )
        };
        map_status(st, name)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_matmul_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
        bytes_per_block: usize,
        superblock: bool,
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
        Self::ensure_avx512f_vnni()?;
        let blocks = Self::check_packed_matvec(
            w_packed.len(),
            in_cols / 32,
            out_rows,
            in_cols,
            bytes_per_block,
            superblock,
            name,
        )?;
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
        let st = unsafe {
            kernel(
                w_packed.as_ptr() as *const core::ffi::c_void,
                qx.as_ptr(),
                out.as_mut_ptr(),
                seq_len,
                out_rows,
                blocks,
                out_rows,
            )
        };
        map_status(st, name)
    }

    /// `Q4_0 × ActQ8_0` GEMV over VNNI-packed weights (`into_vnni_packed` layout).
    pub fn matvec_q4_0_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            18,
            false,
            "matvec_q4_0_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q4_0_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q4_0 × ActQ8_0` batched GEMM over VNNI-packed weights (`seq_len` activation vectors).
    pub fn matmul_q4_0_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            18,
            false,
            "matmul_q4_0_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q4_0_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q5_0 × ActQ8_0` GEMV over VNNI-packed weights.
    pub fn matvec_q5_0_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            22,
            false,
            "matvec_q5_0_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q5_0_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q5_0 × ActQ8_0` batched GEMM over VNNI-packed weights.
    pub fn matmul_q5_0_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            22,
            false,
            "matmul_q5_0_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q5_0_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q8_0 × ActQ8_0` GEMV over VNNI-packed weights.
    pub fn matvec_q8_0_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            34,
            false,
            "matvec_q8_0_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q8_0_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q5_1 × ActQ8_0` GEMV over VNNI-packed weights.
    pub fn matvec_q5_1_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            24,
            false,
            "matvec_q5_1_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q5_1_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q5_1 × ActQ8_0` batched GEMM over VNNI-packed weights.
    pub fn matmul_q5_1_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            24,
            false,
            "matmul_q5_1_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q5_1_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q8_0 × ActQ8_0` batched GEMM over VNNI-packed weights.
    pub fn matmul_q8_0_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            34,
            false,
            "matmul_q8_0_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q8_0_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q4_K × ActQ8_0` GEMV over VNNI-packed weights (256-weight super-blocks).
    pub fn matvec_q4_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            2368,
            true,
            "matvec_q4_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q4_k_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q4_K × ActQ8_0` batched GEMM over VNNI-packed weights (256-weight super-blocks).
    pub fn matmul_q4_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            2368,
            true,
            "matmul_q4_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q4_k_q8_0_avx512_vnni_packed,
        )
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

    fn ensure_avx512f_vnni() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::verify_os_xsave_state().avx512_zmm_enabled
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU or OS does not support AVX-512 F + BW + VNNI instructions".into(),
        ))
    }

    /// Whether the AVX-512 repack kernels can run on this host (F + BW + VNNI).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn repack_vnni_available() -> bool {
        crate::verify_os_xsave_state().avx512_zmm_enabled
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    pub fn repack_vnni_available() -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn run_repack_vnni(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        blocks_per_row: usize,
        block_elems: usize,
        block_bytes_per_block: usize,
        packed_group_bytes: usize,
        rg_begin: usize,
        rg_end: usize,
        name: &str,
        kernel: unsafe extern "C" fn(
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            usize,
            usize,
            usize,
            usize,
        ) -> i32,
    ) -> JxResult<()> {
        if !Self::repack_vnni_available() {
            return Err(JxError::Unsupported(format!(
                "{name}: host lacks AVX-512 repack support"
            )));
        }
        if row_bytes == 0 || blocks_per_row == 0 || block_elems == 0 {
            return Err(JxError::InvalidArgument(format!("{name}: zero dimension")));
        }
        let out_rows = src.len() / row_bytes;
        if !out_rows.is_multiple_of(16) || rg_end > out_rows / 16 || rg_begin > rg_end {
            return Err(JxError::InvalidArgument(format!(
                "{name}: invalid row-group range {rg_begin}..{rg_end} for {out_rows} rows"
            )));
        }
        if !row_bytes.is_multiple_of(block_bytes_per_block)
            || row_bytes / block_bytes_per_block != blocks_per_row
        {
            return Err(JxError::InvalidArgument(format!(
                "{name}: block count {blocks_per_row} x {block_bytes_per_block} B does not match row bytes {row_bytes}"
            )));
        }
        let group_bytes = blocks_per_row
            .checked_mul(packed_group_bytes)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: overflow")))?;
        let expected_dst = (rg_end - rg_begin)
            .checked_mul(group_bytes)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: overflow")))?;
        if dst.len() < expected_dst {
            return Err(JxError::InvalidArgument(format!(
                "{name}: packed dst too small ({} < {expected_dst})",
                dst.len()
            )));
        }
        let st = unsafe {
            kernel(
                src.as_ptr() as *const core::ffi::c_void,
                dst.as_mut_ptr() as *mut core::ffi::c_void,
                row_bytes,
                blocks_per_row,
                rg_begin,
                rg_end,
            )
        };
        map_status(st, name)
    }

    /// `Q5_K × ActQ8_0` GEMV over VNNI-packed weights (256-weight super-blocks).
    pub fn matvec_q5_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            2880,
            true,
            "matvec_q5_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q5_k_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q5_K × ActQ8_0` batched GEMM over VNNI-packed weights (256-weight super-blocks).
    pub fn matmul_q5_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            2880,
            true,
            "matmul_q5_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q5_k_q8_0_avx512_vnni_packed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q5_k(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            superblocks_per_row,
            256,
            176,
            2880,
            rg_begin,
            rg_end,
            "repack_vnni_q5_k",
            jxvgpu_repack_vnni_q5_k,
        )
    }

    /// `Q3_K × ActQ8_0` GEMV over VNNI-packed weights (256-weight super-blocks).
    pub fn matvec_q3_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            1824,
            true,
            "matvec_q3_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q3_k_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q3_K × ActQ8_0` batched GEMM over VNNI-packed weights (256-weight super-blocks).
    pub fn matmul_q3_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            1824,
            true,
            "matmul_q3_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q3_k_q8_0_avx512_vnni_packed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q3_k(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            superblocks_per_row,
            256,
            110,
            1824,
            rg_begin,
            rg_end,
            "repack_vnni_q3_k",
            jxvgpu_repack_vnni_q3_k,
        )
    }

    /// `Q6_K × ActQ8_0` GEMV over VNNI-packed weights (256-weight super-blocks).
    pub fn matvec_q6_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        Self::run_matvec_packed(
            w_packed,
            qx,
            out,
            3360,
            true,
            "matvec_q6_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matvec_q6_k_q8_0_avx512_vnni_packed,
        )
    }

    /// `Q6_K × ActQ8_0` batched GEMM over VNNI-packed weights (256-weight super-blocks).
    pub fn matmul_q6_k_q8_0_avx512_vnni_packed(
        w_packed: &[u8],
        qx: &[ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        Self::run_matmul_packed(
            w_packed,
            qx,
            out,
            seq_len,
            out_rows,
            in_cols,
            3360,
            true,
            "matmul_q6_k_q8_0_avx512_vnni_packed",
            jxvgpu_kernel_matmul_q6_k_q8_0_avx512_vnni_packed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q6_k(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            superblocks_per_row,
            256,
            210,
            3360,
            rg_begin,
            rg_end,
            "repack_vnni_q6_k",
            jxvgpu_repack_vnni_q6_k,
        )
    }

    /// Repacks row groups `rg_begin..rg_end` of a Q4_0 matrix into the VNNI packed layout.
    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q4_0(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            blocks_per_row,
            32,
            18,
            288,
            rg_begin,
            rg_end,
            "repack_vnni_q4_0",
            jxvgpu_repack_vnni_q4_0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q5_0(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            blocks_per_row,
            32,
            22,
            352,
            rg_begin,
            rg_end,
            "repack_vnni_q5_0",
            jxvgpu_repack_vnni_q5_0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q8_0(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            blocks_per_row,
            32,
            34,
            544,
            rg_begin,
            rg_end,
            "repack_vnni_q8_0",
            jxvgpu_repack_vnni_q8_0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q5_1(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        blocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            blocks_per_row,
            32,
            24,
            384,
            rg_begin,
            rg_end,
            "repack_vnni_q5_1",
            jxvgpu_repack_vnni_q5_1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repack_vnni_q4_k(
        src: &[u8],
        dst: &mut [u8],
        row_bytes: usize,
        superblocks_per_row: usize,
        rg_begin: usize,
        rg_end: usize,
    ) -> JxResult<()> {
        Self::run_repack_vnni(
            src,
            dst,
            row_bytes,
            superblocks_per_row,
            256,
            144,
            2368,
            rg_begin,
            rg_end,
            "repack_vnni_q4_k",
            jxvgpu_repack_vnni_q4_k,
        )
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
