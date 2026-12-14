use jxvgpu_core::{JxError, JxResult};

use crate::simd::dispatcher::{DispatchReceipt, SimdDispatcher};

/// Kernel 8: Rectified Linear Unit `out[i] = max(0, input[i])` with SIMD dispatch.
pub fn relu_f32(
    dispatcher: &SimdDispatcher,
    input: &[f32],
    out: &mut [f32],
) -> JxResult<DispatchReceipt> {
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "relu_f32 length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }
    let receipt = DispatchReceipt {
        kernel_name: "relu".to_string(),
        selected_isa: dispatcher.selected_isa(),
        mode: crate::simd::dispatcher::DispatchMode::SingleThreadedSimd,
        worker_threads_used: 1,
        workload_elements: input.len(),
    };
    dispatcher.dispatch_relu(input, out)?;
    Ok(receipt)
}

/// Kernel 9: Gaussian Error Linear Unit (GELU) `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_f32(input: &[f32], out: &mut [f32]) -> JxResult<()> {
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "gelu_f32 length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;

    for (x, y) in input.iter().copied().zip(out.iter_mut()) {
        let x3 = x * x * x;
        let inner = SQRT_2_OVER_PI * (x + COEFF * x3);
        *y = 0.5 * x * (1.0 + inner.tanh());
    }
    Ok(())
}
