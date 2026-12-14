use jxvgpu_core::{JxError, JxResult};

use crate::kernels::reduction::reduce_max_f32;

/// Kernel 7: Numerically stable Softmax `exp(x_i - max(x)) / sum_j exp(x_j - max(x))`.
pub fn softmax_f32(input: &[f32], out: &mut [f32]) -> JxResult<()> {
    if input.is_empty() {
        return Ok(());
    }
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "softmax_f32 length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }

    let max_val = reduce_max_f32(input)?;
    let mut sum = 0.0f64;
    for (&x, y) in input.iter().zip(out.iter_mut()) {
        let e = (x - max_val).exp();
        *y = e;
        sum += e as f64;
    }

    let inv_sum = (1.0 / sum) as f32;
    for y in out.iter_mut() {
        *y *= inv_sum;
    }
    Ok(())
}
