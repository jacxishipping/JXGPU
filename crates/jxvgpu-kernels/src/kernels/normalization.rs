use jxvgpu_core::{JxError, JxResult};

/// Kernel 10: Layer Normalization `(x - mean) / sqrt(var + eps) * weight + bias`.
pub fn layer_norm_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    eps: f32,
) -> JxResult<()> {
    let n = input.len();
    if n == 0 {
        return Ok(());
    }
    if weight.len() != n || out.len() != n || bias.is_some_and(|b| b.len() != n) {
        return Err(JxError::InvalidArgument(
            "layer_norm_f32 slice length mismatch".into(),
        ));
    }

    let mean: f64 = input.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
    let var: f64 = input
        .iter()
        .map(|&x| {
            let d = (x as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);

    let inv_std = 1.0f32 / ((var as f32) + eps).sqrt();
    let mean_f32 = mean as f32;

    if let Some(b) = bias {
        for i in 0..n {
            out[i] = (input[i] - mean_f32) * inv_std * weight[i] + b[i];
        }
    } else {
        for i in 0..n {
            out[i] = (input[i] - mean_f32) * inv_std * weight[i];
        }
    }
    Ok(())
}

/// Kernel 11: Root Mean Square Normalization `x / sqrt(mean(x^2) + eps) * weight`.
pub fn rms_norm_f32(
    input: &[f32],
    weight: &[f32],
    out: &mut [f32],
    eps: f32,
) -> JxResult<()> {
    let n = input.len();
    if n == 0 {
        return Ok(());
    }
    if weight.len() != n || out.len() != n {
        return Err(JxError::InvalidArgument(
            "rms_norm_f32 slice length mismatch".into(),
        ));
    }

    let mean_sq: f64 = input
        .iter()
        .map(|&x| {
            let d = x as f64;
            d * d
        })
        .sum::<f64>()
        / (n as f64);

    let inv_rms = 1.0f32 / ((mean_sq as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = input[i] * inv_rms * weight[i];
    }
    Ok(())
}
