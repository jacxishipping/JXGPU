use jxvgpu_core::JxResult;

use crate::simd::scalar;

/// ARM NEON kernel entrypoints (delegates to portable scalar baseline on non-aarch64 hosts).
pub fn vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
    scalar::vec_add_f32(a, b, out)
}

pub fn vec_mul_f32(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
    scalar::vec_mul_f32(a, b, out)
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> JxResult<f32> {
    scalar::dot_f32(a, b)
}

pub fn relu_f32(input: &[f32], out: &mut [f32]) -> JxResult<()> {
    scalar::relu_f32(input, out)
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_rows_f32(
    a: &[f32],
    b: &[f32],
    c_rows: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
) -> JxResult<()> {
    scalar::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end)
}
