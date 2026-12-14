use serde::{Deserialize, Serialize};

use jxvgpu_core::{CpuCapabilities, JxResult, SimdTier};

use crate::simd::{avx2, avx512, neon, scalar, x86};

/// Minimum vector length (in elements) before engaging multithreaded work partitioning.
/// Below this threshold, single-threaded SIMD avoids thread-pool wakeup overhead.
pub const VECTOR_MT_THRESHOLD_ELEMENTS: usize = 65_536;

/// Minimum matrix multiplication FLOP count (`2 * M * K * N`) before engaging multithreading.
pub const MATMUL_MT_THRESHOLD_FLOPS: u64 = 2 * 64 * 64 * 64;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DispatchMode {
    SingleThreadedScalar,
    SingleThreadedSimd,
    ParallelSimd,
    ParallelScalar,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DispatchReceipt {
    pub kernel_name: String,
    pub selected_isa: SimdTier,
    pub mode: DispatchMode,
    pub worker_threads_used: usize,
    pub workload_elements: usize,
}

#[derive(Debug, Clone)]
pub struct SimdDispatcher {
    selected_isa: SimdTier,
    max_threads: usize,
}

impl SimdDispatcher {
    pub fn new(host: &CpuCapabilities, ceiling: Option<SimdTier>, max_threads: usize) -> Self {
        let selected_isa = if host.architecture == "x86_64" || host.architecture == "x86" {
            x86::select_x86_tier(&host.simd, ceiling)
        } else if host.architecture == "aarch64" && host.simd.neon {
            match ceiling {
                Some(SimdTier::Scalar) => SimdTier::Scalar,
                _ => SimdTier::Neon,
            }
        } else {
            SimdTier::Scalar
        };

        Self {
            selected_isa,
            max_threads: max_threads.max(1),
        }
    }

    pub fn with_isa_override(mut self, tier: SimdTier) -> Self {
        self.selected_isa = tier;
        self
    }

    pub fn selected_isa(&self) -> SimdTier {
        self.selected_isa
    }

    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    pub fn plan_vector(&self, kernel_name: &str, elements: usize) -> DispatchReceipt {
        let use_mt = self.max_threads > 1 && elements >= VECTOR_MT_THRESHOLD_ELEMENTS;
        let threads = if use_mt { self.max_threads } else { 1 };
        let mode = match (self.selected_isa, use_mt) {
            (SimdTier::Scalar, false) => DispatchMode::SingleThreadedScalar,
            (SimdTier::Scalar, true) => DispatchMode::ParallelScalar,
            (_, false) => DispatchMode::SingleThreadedSimd,
            (_, true) => DispatchMode::ParallelSimd,
        };
        DispatchReceipt {
            kernel_name: kernel_name.to_string(),
            selected_isa: self.selected_isa,
            mode,
            worker_threads_used: threads,
            workload_elements: elements,
        }
    }

    pub fn plan_matmul(&self, m: usize, k: usize, n: usize) -> DispatchReceipt {
        let flops = 2u64
            .saturating_mul(m as u64)
            .saturating_mul(k as u64)
            .saturating_mul(n as u64);
        let use_mt = self.max_threads > 1 && m >= 4 && flops >= MATMUL_MT_THRESHOLD_FLOPS;
        let threads = if use_mt {
            self.max_threads.min(m)
        } else {
            1
        };
        let mode = match (self.selected_isa, use_mt) {
            (SimdTier::Scalar, false) => DispatchMode::SingleThreadedScalar,
            (SimdTier::Scalar, true) => DispatchMode::ParallelScalar,
            (_, false) => DispatchMode::SingleThreadedSimd,
            (_, true) => DispatchMode::ParallelSimd,
        };
        DispatchReceipt {
            kernel_name: "matmul_f32".to_string(),
            selected_isa: self.selected_isa,
            mode,
            worker_threads_used: threads,
            workload_elements: m.saturating_mul(n),
        }
    }

    pub fn dispatch_vec_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::vec_add_f32(a, b, out),
            SimdTier::Avx2Fma | SimdTier::Avx2 => avx2::vec_add_f32(a, b, out),
            SimdTier::Neon => neon::vec_add_f32(a, b, out),
            _ => scalar::vec_add_f32(a, b, out),
        }
    }

    pub fn dispatch_vec_mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::vec_mul_f32(a, b, out),
            SimdTier::Avx2Fma | SimdTier::Avx2 => avx2::vec_mul_f32(a, b, out),
            SimdTier::Neon => neon::vec_mul_f32(a, b, out),
            _ => scalar::vec_mul_f32(a, b, out),
        }
    }

    pub fn dispatch_dot(&self, a: &[f32], b: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::dot_f32(a, b),
            SimdTier::Avx2Fma | SimdTier::Avx2 => avx2::dot_f32(a, b),
            SimdTier::Neon => neon::dot_f32(a, b),
            _ => scalar::dot_f32(a, b),
        }
    }

    pub fn dispatch_relu(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::relu_f32(input, out),
            SimdTier::Avx2Fma | SimdTier::Avx2 => avx2::relu_f32(input, out),
            SimdTier::Neon => neon::relu_f32(input, out),
            _ => scalar::relu_f32(input, out),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_matmul_rows(
        &self,
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            SimdTier::Avx2Fma | SimdTier::Avx2 => {
                avx2::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end)
            }
            SimdTier::Neon => neon::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            _ => scalar::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
        }
    }

    /// Dispatches GGML `Q8_0` block dot product to C++20 AVX-512, AVX2+FMA, or Scalar kernel.
    pub fn dispatch_dot_q8_0_f32(&self, q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => jxvgpu_core::CppKernelBridge::dot_q8_0_f32_avx512(q8_bytes, x),
            SimdTier::Avx2Fma | SimdTier::Avx2 => {
                jxvgpu_core::CppKernelBridge::dot_q8_0_f32_avx2(q8_bytes, x)
            }
            _ => jxvgpu_core::CppKernelBridge::dot_q8_0_f32_scalar(q8_bytes, x),
        }
    }

    /// Dispatches GGML `Q4_0` block dot product to C++20 AVX-512, AVX2+FMA, or Scalar kernel.
    pub fn dispatch_dot_q4_0_f32(&self, q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => jxvgpu_core::CppKernelBridge::dot_q4_0_f32_avx512(q4_bytes, x),
            SimdTier::Avx2Fma | SimdTier::Avx2 => {
                jxvgpu_core::CppKernelBridge::dot_q4_0_f32_avx2(q4_bytes, x)
            }
            _ => jxvgpu_core::CppKernelBridge::dot_q4_0_f32_scalar(q4_bytes, x),
        }
    }
}
