use crate::cpu::capabilities::SimdCapabilities;

/// Verified OS extended register-state support (x86/x86_64 XSAVE / XCR0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OsExtendedState {
    pub osxsave: bool,
    pub xcr0_bits: u64,
    pub avx_ymm_enabled: bool,
    pub avx512_zmm_enabled: bool,
}

/// Inspects CPUID OSXSAVE + XGETBV(0) to verify the operating system saves/restores
/// YMM (AVX/AVX2) and ZMM/opmask (AVX-512) register state on context switches (R6.1).
pub fn verify_os_xsave_state() -> OsExtendedState {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::{__cpuid, _xgetbv};
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::{__cpuid, _xgetbv};

        let leaf1 = __cpuid(1);
        let osxsave = (leaf1.ecx & (1 << 27)) != 0;
        if !osxsave {
            return OsExtendedState::default();
        }
        // SAFETY: `OSXSAVE` (CPUID.01H:ECX[27]) is verified set above, so `XGETBV(0)` is guaranteed legal.
        let xcr0 = unsafe { _xgetbv(0) };
        let avx_ymm_enabled = (xcr0 & 0x6) == 0x6;
        let avx512_zmm_enabled = (xcr0 & 0xE6) == 0xE6;
        OsExtendedState {
            osxsave,
            xcr0_bits: xcr0,
            avx_ymm_enabled,
            avx512_zmm_enabled,
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        OsExtendedState::default()
    }
}

/// Detects runtime CPU SIMD instruction sets without assuming any fixed hardware,
/// cross-checking x86/x86_64 extended register OS support via `verify_os_xsave_state()`.
pub fn detect_simd_capabilities() -> SimdCapabilities {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let os_state = verify_os_xsave_state();
        let ymm_ok = os_state.avx_ymm_enabled;
        let zmm_ok = os_state.avx512_zmm_enabled;

        SimdCapabilities {
            sse2: std::arch::is_x86_feature_detected!("sse2"),
            sse4_2: std::arch::is_x86_feature_detected!("sse4.2"),
            avx: ymm_ok && std::arch::is_x86_feature_detected!("avx"),
            avx2: ymm_ok && std::arch::is_x86_feature_detected!("avx2"),
            fma: ymm_ok && std::arch::is_x86_feature_detected!("fma"),
            f16c: ymm_ok && std::arch::is_x86_feature_detected!("f16c"),
            avx512: zmm_ok && std::arch::is_x86_feature_detected!("avx512f"),
            avx512_bw: zmm_ok && std::arch::is_x86_feature_detected!("avx512bw"),
            avx512_dq: zmm_ok && std::arch::is_x86_feature_detected!("avx512dq"),
            avx512_vl: zmm_ok && std::arch::is_x86_feature_detected!("avx512vl"),
            avx512_vnni: zmm_ok && std::arch::is_x86_feature_detected!("avx512vnni"),
            avx512_bf16: zmm_ok && std::arch::is_x86_feature_detected!("avx512bf16"),
            neon: false,
            sve: false,
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        SimdCapabilities {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            sve: std::arch::is_aarch64_feature_detected!("sve"),
            ..SimdCapabilities::default()
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdCapabilities::default()
    }
}

/// Queries CPU vendor and brand string directly from hardware CPUID on x86/x86_64,
/// or OS introspection on non-x86 platforms.
pub fn detect_vendor_and_model() -> (String, String) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::__cpuid;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::__cpuid;

        let vendor = {
            let res = __cpuid(0);
            let mut bytes = [0u8; 12];
            bytes[0..4].copy_from_slice(&res.ebx.to_le_bytes());
            bytes[4..8].copy_from_slice(&res.edx.to_le_bytes());
            bytes[8..12].copy_from_slice(&res.ecx.to_le_bytes());
            String::from_utf8_lossy(&bytes).trim().to_string()
        };

        let model = {
            let max_ext = __cpuid(0x8000_0000).eax;
            if max_ext >= 0x8000_0004 {
                let mut bytes = [0u8; 48];
                for (idx, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
                    .iter()
                    .enumerate()
                {
                    let r = __cpuid(*leaf);
                    let offset = idx * 16;
                    bytes[offset..offset + 4].copy_from_slice(&r.eax.to_le_bytes());
                    bytes[offset + 4..offset + 8].copy_from_slice(&r.ebx.to_le_bytes());
                    bytes[offset + 8..offset + 12].copy_from_slice(&r.ecx.to_le_bytes());
                    bytes[offset + 12..offset + 16].copy_from_slice(&r.edx.to_le_bytes());
                }
                let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                String::from_utf8_lossy(&bytes[..nul_pos])
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                "Unknown x86 CPU".to_string()
            }
        };

        (vendor, model)
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        #[cfg(target_os = "linux")]
        {
            if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
                let mut vendor = String::new();
                let mut model = String::new();
                for line in text.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim();
                        let val = v.trim();
                        if vendor.is_empty() && (key == "vendor_id" || key == "CPU implementer") {
                            vendor = val.to_string();
                        }
                        if model.is_empty()
                            && (key == "model name" || key == "Model" || key == "Hardware")
                        {
                            model = val.to_string();
                        }
                    }
                }
                return (
                    if vendor.is_empty() {
                        "Unknown".to_string()
                    } else {
                        vendor
                    },
                    if model.is_empty() {
                        std::env::consts::ARCH.to_string()
                    } else {
                        model
                    },
                );
            }
        }
        ("Unknown".to_string(), std::env::consts::ARCH.to_string())
    }
}
