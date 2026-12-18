//! Vectorized SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
//!
//! The scalar `exp` loop dominated prefill FFN time; the AVX2 path evaluates the same Cephes
//! degree-7 polynomial used by the attention softmax kernel (relative error ~1e-7).

/// Applies `silu(gate) * up` element-wise, writing the result back into `gate`.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 + FMA were detected at runtime and the slice lengths match.
            unsafe { silu_mul_avx2(gate, up) };
            return;
        }
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = *g;
        *g = (x / (1.0 + (-x).exp())) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.376_262_664_794));
    let x = _mm256_max_ps(x, _mm256_set1_ps(-88.376_262_664_794));
    let fx = _mm256_floor_ps(_mm256_fmadd_ps(
        x,
        _mm256_set1_ps(1.442_695_040_888_963_4),
        _mm256_set1_ps(0.5),
    ));
    let mut t = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_375), x);
    t = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), t);
    let mut y = _mm256_set1_ps(1.987_569_2e-4);
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(1.398_199_9e-3));
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(8.333_452e-3));
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(4.166_579_6e-2));
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(1.666_665_4e-1));
    y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(5.000_000_1e-1));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(t, t), t);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0));
    let e = _mm256_max_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(-127));
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(e, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(y, pow2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let n = gate.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(gate.as_ptr().add(i));
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let denom = _mm256_add_ps(one, exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x)));
        let silu = _mm256_div_ps(x, denom);
        _mm256_storeu_ps(gate.as_mut_ptr().add(i), _mm256_mul_ps(silu, u));
        i += 8;
    }
    while i < n {
        let x = *gate.get_unchecked(i);
        *gate.get_unchecked_mut(i) = (x / (1.0 + (-x).exp())) * *up.get_unchecked(i);
        i += 1;
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_mul_inplace_matches_scalar_reference() {
        let mut gate: Vec<f32> = (-200..200).map(|i| i as f32 * 0.05).collect();
        let up: Vec<f32> = (0..gate.len())
            .map(|i| ((i * 17 % 23) as f32 - 11.0) * 0.1)
            .collect();
        let expected: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        silu_mul_inplace(&mut gate, &up);
        for (i, (got, want)) in gate.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "index {i}: got {got}, want {want}"
            );
        }
    }
}
