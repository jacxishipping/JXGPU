use jxvgpu_core::{SimdCapabilities, SimdTier};

/// Selects the highest safe executable x86/x86_64 SIMD tier supported by both CPU and optional ceiling.
/// Never upgrades above detected hardware and never selects non-x86 tiers.
pub fn select_x86_tier(simd: &SimdCapabilities, ceiling: Option<SimdTier>) -> SimdTier {
    let detected = if simd.avx512 {
        SimdTier::Avx512
    } else if simd.avx2 && simd.fma {
        SimdTier::Avx2Fma
    } else {
        SimdTier::Scalar
    };

    match ceiling {
        None => detected,
        Some(SimdTier::Scalar | SimdTier::Sse2 | SimdTier::Sse42 | SimdTier::Avx | SimdTier::Avx2) => {
            SimdTier::Scalar
        }
        Some(SimdTier::Avx2Fma) => {
            if simd.avx2 && simd.fma {
                SimdTier::Avx2Fma
            } else {
                SimdTier::Scalar
            }
        }
        Some(SimdTier::Avx512) => detected,
        // Non-x86 ceiling tiers cannot enable x86 SIMD; fall back safely to Scalar.
        Some(SimdTier::Neon | SimdTier::Sve) => SimdTier::Scalar,
    }
}
