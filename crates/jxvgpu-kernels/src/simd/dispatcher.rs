use serde::{Deserialize, Serialize};

use jxvgpu_core::{
    CppKernelBridge, CpuCapabilities, JxError, JxResult, SimdCapabilities, SimdTier,
};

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
    architecture: String,
    detected_simd: SimdCapabilities,
    selected_isa: SimdTier,
    has_f16c: bool,
    max_threads: usize,
}

impl SimdDispatcher {
    /// Creates a dispatcher that selects the highest safe executable SIMD tier supported by
    /// `host`, optionally capped by `ceiling` (safe downgrades only; never upgrades above host).
    pub fn new(host: &CpuCapabilities, ceiling: Option<SimdTier>, max_threads: usize) -> Self {
        let selected_isa = if host.architecture == "x86_64" || host.architecture == "x86" {
            x86::select_x86_tier(&host.simd, ceiling)
        } else if host.architecture == "aarch64" && host.simd.neon {
            match ceiling {
                Some(SimdTier::Scalar) => SimdTier::Scalar,
                None | Some(SimdTier::Neon | SimdTier::Sve) => SimdTier::Neon,
                Some(_) => SimdTier::Scalar,
            }
        } else {
            SimdTier::Scalar
        };

        Self {
            architecture: host.architecture.clone(),
            detected_simd: host.simd.clone(),
            selected_isa,
            has_f16c: host.simd.f16c,
            max_threads: max_threads.max(1),
        }
    }

    /// Creates a dispatcher with an **explicitly validated** ISA override (R6.1).
    /// Rejects any requested tier that is unsupported on `host` or lacks an executable kernel
    /// backend, while allowing safe downgrades (e.g., `AVX-512 -> AVX2+FMA -> Scalar`).
    pub fn try_new(
        host: &CpuCapabilities,
        requested_override: Option<SimdTier>,
        max_threads: usize,
    ) -> JxResult<Self> {
        let base = Self::new(host, None, max_threads);
        match requested_override {
            None => Ok(base),
            Some(tier) => base.with_isa_override(tier),
        }
    }

    /// Explicitly overrides the active ISA tier after verifying that the detected CPU supports
    /// `tier` and an executable kernel backend exists for it. Never permits unsupported ISA execution.
    pub fn with_isa_override(mut self, tier: SimdTier) -> JxResult<Self> {
        if !self.detected_simd.supports_tier(&self.architecture, tier) {
            return Err(JxError::Unsupported(format!(
                "requested SIMD override {tier} is not supported on detected {} CPU (best supported: {})",
                self.architecture,
                self.detected_simd.best_tier()
            )));
        }
        if !self
            .detected_simd
            .supports_executable_tier(&self.architecture, tier)
        {
            return Err(JxError::Unsupported(format!(
                "requested SIMD override {tier} has no dedicated executable kernel backend (use Scalar, AVX2+FMA, AVX-512, or ARM NEON)"
            )));
        }
        self.selected_isa = tier;
        Ok(self)
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    pub fn detected_simd(&self) -> &SimdCapabilities {
        &self.detected_simd
    }

    pub fn selected_isa(&self) -> SimdTier {
        self.selected_isa
    }

    /// Returns the exact ISA that will execute for F16C-dependent quantized / FP16 kernels
    /// (`Q8_0`, `Q4_0`, `F16` matvec), ensuring truthful backend reporting (R6.1).
    pub fn effective_quant_isa(&self) -> SimdTier {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => SimdTier::Avx512,
            (SimdTier::Avx2Fma, true) => SimdTier::Avx2Fma,
            (SimdTier::Neon, _) => SimdTier::Neon,
            _ => SimdTier::Scalar,
        }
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
        let threads = if use_mt { self.max_threads.min(m) } else { 1 };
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
            SimdTier::Avx2Fma => avx2::vec_add_f32(a, b, out),
            SimdTier::Neon => neon::vec_add_f32(a, b, out),
            _ => scalar::vec_add_f32(a, b, out),
        }
    }

    pub fn dispatch_vec_mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::vec_mul_f32(a, b, out),
            SimdTier::Avx2Fma => avx2::vec_mul_f32(a, b, out),
            SimdTier::Neon => neon::vec_mul_f32(a, b, out),
            _ => scalar::vec_mul_f32(a, b, out),
        }
    }

    pub fn dispatch_dot(&self, a: &[f32], b: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::dot_f32(a, b),
            SimdTier::Avx2Fma => avx2::dot_f32(a, b),
            SimdTier::Neon => neon::dot_f32(a, b),
            _ => scalar::dot_f32(a, b),
        }
    }

    pub fn dispatch_relu(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::relu_f32(input, out),
            SimdTier::Avx2Fma => avx2::relu_f32(input, out),
            SimdTier::Neon => neon::relu_f32(input, out),
            _ => scalar::relu_f32(input, out),
        }
    }

    pub fn dispatch_reduce_sum(&self, input: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::reduce_sum_f32_avx512(input),
            SimdTier::Avx2Fma => CppKernelBridge::reduce_sum_f32_avx2(input),
            SimdTier::Neon => CppKernelBridge::reduce_sum_f32_neon(input),
            _ => CppKernelBridge::reduce_sum_f32_scalar(input),
        }
    }

    pub fn dispatch_rms_norm(
        &self,
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::rms_norm_f32_avx512(input, weight, out, eps),
            SimdTier::Avx2Fma => CppKernelBridge::rms_norm_f32_avx2(input, weight, out, eps),
            SimdTier::Neon => CppKernelBridge::rms_norm_f32_neon(input, weight, out, eps),
            _ => CppKernelBridge::rms_norm_f32_scalar(input, weight, out, eps),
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
            SimdTier::Avx2Fma => avx2::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            SimdTier::Neon => neon::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            _ => scalar::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
        }
    }

    /// Dispatches GGML `Q8_0` single-row dot product.
    pub fn dispatch_dot_q8_0_f32(&self, q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::dot_q8_0_f32_avx512(q8_bytes, x),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::dot_q8_0_f32_avx2(q8_bytes, x),
            (SimdTier::Neon, _) => CppKernelBridge::dot_q8_0_f32_neon(q8_bytes, x),
            _ => CppKernelBridge::dot_q8_0_f32_scalar(q8_bytes, x),
        }
    }

    /// Dispatches GGML `Q4_0` single-row dot product.
    pub fn dispatch_dot_q4_0_f32(&self, q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::dot_q4_0_f32_avx512(q4_bytes, x),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::dot_q4_0_f32_avx2(q4_bytes, x),
            (SimdTier::Neon, _) => CppKernelBridge::dot_q4_0_f32_neon(q4_bytes, x),
            _ => CppKernelBridge::dot_q4_0_f32_scalar(q4_bytes, x),
        }
    }

    /// Dispatches multi-row FP32 matrix-vector multiply `out[rows] = W[rows, cols] * x[cols]`.
    pub fn dispatch_matvec_f32(&self, w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::matvec_f32_avx512(w, x, out),
            SimdTier::Avx2Fma => CppKernelBridge::matvec_f32_avx2(w, x, out),
            SimdTier::Neon => CppKernelBridge::matvec_f32_neon(w, x, out),
            _ => CppKernelBridge::matvec_f32_scalar(w, x, out),
        }
    }

    /// Dispatches multi-row FP16 matrix-vector multiply using hardware F16C on AVX2/AVX-512.
    pub fn dispatch_matvec_f16_f32(
        &self,
        w_f16_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_f16_f32_avx512(w_f16_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_f16_f32_avx2(w_f16_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_f16_f32_neon(w_f16_bytes, x, out),
            _ => CppKernelBridge::matvec_f16_f32_scalar(w_f16_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q8_0` matrix-vector multiply.
    pub fn dispatch_matvec_q8_0_f32(
        &self,
        w_q8_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q8_0_f32_avx512(w_q8_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q8_0_f32_avx2(w_q8_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q8_0_f32_neon(w_q8_bytes, x, out),
            _ => CppKernelBridge::matvec_q8_0_f32_scalar(w_q8_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q4_0` matrix-vector multiply.
    pub fn dispatch_matvec_q4_0_f32(
        &self,
        w_q4_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q4_0_f32_avx512(w_q4_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q4_0_f32_avx2(w_q4_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q4_0_f32_neon(w_q4_bytes, x, out),
            _ => CppKernelBridge::matvec_q4_0_f32_scalar(w_q4_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q6_K` matrix-vector multiply (210 bytes / 256 weights per block).
    pub fn dispatch_matvec_q6_k_f32(
        &self,
        w_q6k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q6_k_f32_avx512(w_q6k_bytes, x, out)
            }
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q6_k_f32_avx2(w_q6k_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q6_k_f32_neon(w_q6k_bytes, x, out),
            _ => CppKernelBridge::matvec_q6_k_f32_scalar(w_q6k_bytes, x, out),
        }
    }

    /// Dispatches genuine batched GGML `Q4_0` GEMM (`out[seq_len, out_rows] = X[seq_len, in_cols] * W^T`),
    /// unpacking each 4-bit block once and reusing it across multiple sequence/batch vectors.
    pub fn dispatch_matmul_q4_0_f32(
        &self,
        w_q4_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q4_0_f32_avx512(
                w_q4_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q4_0_f32_avx2(
                w_q4_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q4_0_f32_neon(
                w_q4_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            _ => CppKernelBridge::matmul_q4_0_f32_scalar(
                w_q4_bytes, x, out, seq_len, out_rows, in_cols,
            ),
        }
    }

    /// Dispatches multi-row GGML `Q4_1` matrix-vector multiply (20 bytes / 32 weights per block, ABI 0.7.0).
    pub fn dispatch_matvec_q4_1_f32(
        &self,
        w_q4_1_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q4_1_f32_avx512(w_q4_1_bytes, x, out)
            }
            (SimdTier::Avx2Fma, true) => {
                CppKernelBridge::matvec_q4_1_f32_avx2(w_q4_1_bytes, x, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q4_1_f32_neon(w_q4_1_bytes, x, out),
            _ => CppKernelBridge::matvec_q4_1_f32_scalar(w_q4_1_bytes, x, out),
        }
    }

    /// Dispatches genuine batched GGML `Q8_0` GEMM (`out[seq_len, out_rows] = X * W^T`, ABI 0.7.0).
    pub fn dispatch_matmul_q8_0_f32(
        &self,
        w_q8_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q8_0_f32_avx512(
                w_q8_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q8_0_f32_avx2(
                w_q8_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q8_0_f32_neon(
                w_q8_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            _ => CppKernelBridge::matmul_q8_0_f32_scalar(
                w_q8_bytes, x, out, seq_len, out_rows, in_cols,
            ),
        }
    }

    /// Dispatches genuine batched GGML `Q6_K` GEMM (`out[seq_len, out_rows] = X * W^T`, ABI 0.7.0),
    /// unpacking each 256-weight superblock once and reusing it across multiple sequence/batch vectors.
    pub fn dispatch_matmul_q6_k_f32(
        &self,
        w_q6k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q6_k_f32_avx512(
                w_q6k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q6_k_f32_avx2(
                w_q6k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q6_k_f32_neon(
                w_q6k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            _ => CppKernelBridge::matmul_q6_k_f32_scalar(
                w_q6k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
        }
    }

    /// Dispatches multi-row GGML `Q4_K` matrix-vector multiply (144 bytes / 256 weights, ABI 0.8.0).
    pub fn dispatch_matvec_q4_k_f32(
        &self,
        w_q4k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q4_k_f32_avx512(w_q4k_bytes, x, out)
            }
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q4_k_f32_avx2(w_q4k_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q4_k_f32_neon(w_q4k_bytes, x, out),
            _ => CppKernelBridge::matvec_q4_k_f32_scalar(w_q4k_bytes, x, out),
        }
    }

    /// Dispatches genuine batched GGML `Q4_K` GEMM (ABI 0.8.0).
    pub fn dispatch_matmul_q4_k_f32(
        &self,
        w_q4k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q4_k_f32_avx512(
                w_q4k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q4_k_f32_avx2(
                w_q4k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q4_k_f32_neon(
                w_q4k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            _ => CppKernelBridge::matmul_q4_k_f32_scalar(
                w_q4k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
        }
    }

    /// Dispatches multi-row GGML `Q5_0` matrix-vector multiply (22 bytes / 32 weights, ABI 0.8.0).
    pub fn dispatch_matvec_q5_0_f32(
        &self,
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q5_0_f32_avx512(w_q5_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q5_0_f32_avx2(w_q5_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q5_0_f32_neon(w_q5_bytes, x, out),
            _ => CppKernelBridge::matvec_q5_0_f32_scalar(w_q5_bytes, x, out),
        }
    }

    /// Dispatches genuine batched GGML `Q5_0` GEMM (ABI 0.8.0).
    pub fn dispatch_matmul_q5_0_f32(
        &self,
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q5_0_f32_avx512(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q5_0_f32_avx2(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q5_0_f32_neon(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            _ => CppKernelBridge::matmul_q5_0_f32_scalar(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
        }
    }
    /// Dispatches multi-row GGML `Q5_K` matrix-vector multiply (176 bytes / 256 weights, ABI 0.10.0).
    pub fn dispatch_matvec_q5_k_f32(
        &self,
        w_q5k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q5_k_f32_avx512(w_q5k_bytes, x, out)
            }
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q5_k_f32_avx2(w_q5k_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q5_k_f32_neon(w_q5k_bytes, x, out),
            _ => CppKernelBridge::matvec_q5_k_f32_scalar(w_q5k_bytes, x, out),
        }
    }

    /// Dispatches genuine batched GGML `Q5_K` GEMM (ABI 0.10.0).
    pub fn dispatch_matmul_q5_k_f32(
        &self,
        w_q5k_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q5_k_f32_avx512(
                w_q5k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q5_k_f32_avx2(
                w_q5k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q5_k_f32_neon(
                w_q5k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
            _ => CppKernelBridge::matmul_q5_k_f32_scalar(
                w_q5k_bytes,
                x,
                out,
                seq_len,
                out_rows,
                in_cols,
            ),
        }
    }

    /// Returns true when the active ISA tier can execute the integer SIMD quantized-activation
    /// `ActQ8_0` GEMV path (`AVX2+FMA+F16C` on x86_64 or `NEON` on ARM64).
    /// On x86_64 AVX-512 hosts, routes single-request decode through 256-bit AVX2 to stay at
    /// full turbo clocks without AVX-512 frequency downclocking.
    pub fn supports_int8_avx2_gemv(&self) -> bool {
        (matches!(self.selected_isa, SimdTier::Avx2Fma | SimdTier::Avx512) && self.has_f16c)
            || self.selected_isa == SimdTier::Neon
    }

    /// Host can run the VNNI-packed rows-in-lanes kernels (repacked weights + `vpdpbusd`).
    pub fn supports_vnni_packed(&self) -> bool {
        self.selected_isa == SimdTier::Avx512
            && self.has_f16c
            && self.detected_simd.avx512_vnni
            && self.detected_simd.avx512_bw
    }

    /// Dispatches packed-layout Q5_0 x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q5_0_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q5_0_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q5_0 x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q5_0_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q5_0_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q8_0 x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q8_0_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q8_0_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q8_0 x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q8_0_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q8_0_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q5_K x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q5_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q5_k_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q5_K x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q5_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q5_k_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q5_1 x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q5_1_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q5_1_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q5_1 x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q5_1_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q5_1_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q3_K x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q3_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q3_k_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q3_K x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q3_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q3_k_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q6_K x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q6_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q6_k_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q6_K x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q6_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q6_k_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q4_K x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q4_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q4_k_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q4_K x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q4_k_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q4_k_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Dispatches packed-layout Q4_0 x ActQ8_0 GEMV (VNNI `vpdpbusd`).
    pub fn dispatch_matvec_q4_0_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        CppKernelBridge::matvec_q4_0_q8_0_avx512_vnni_packed(w_packed, qx, out)
    }

    /// Dispatches packed-layout Q4_0 x ActQ8_0 batched GEMM (VNNI `vpdpbusd`).
    pub fn dispatch_matmul_q4_0_q8_0_vnni_packed(
        &self,
        w_packed: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        CppKernelBridge::matmul_q4_0_q8_0_avx512_vnni_packed(
            w_packed, qx, out, seq_len, out_rows, in_cols,
        )
    }

    /// Quantizes an FP32 activation vector (`len == out_blocks.len() * 32`) into `ActQ8_0Block`
    /// blocks for integer SIMD GEMV (ABI 0.9.0 / 0.10.0).
    pub fn dispatch_quantize_act_q8_0_f32(
        &self,
        x: &[f32],
        out_blocks: &mut [jxvgpu_core::ActQ8_0Block],
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx2Fma | SimdTier::Avx512 => {
                CppKernelBridge::quantize_act_q8_0_f32_avx2(x, out_blocks)
            }
            SimdTier::Neon => CppKernelBridge::quantize_act_q8_0_f32_neon(x, out_blocks),
            _ => CppKernelBridge::quantize_act_q8_0_f32_scalar(x, out_blocks),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q4_0 × ActQ8_0` GEMV (ABI 0.9.0 / 0.10.0).
    pub fn dispatch_matvec_q4_0_q8_0(
        &self,
        w_q4_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q4_0_q8_0_avx2(w_q4_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q4_0_q8_0_neon(w_q4_bytes, qx, out),
            _ => CppKernelBridge::matvec_q4_0_q8_0_scalar(w_q4_bytes, qx, out),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q8_0 × ActQ8_0` GEMV (ABI 0.9.0 / 0.10.0).
    pub fn dispatch_matvec_q8_0_q8_0(
        &self,
        w_q8_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q8_0_q8_0_avx2(w_q8_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q8_0_q8_0_neon(w_q8_bytes, qx, out),
            _ => CppKernelBridge::matvec_q8_0_q8_0_scalar(w_q8_bytes, qx, out),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q5_0 × ActQ8_0` GEMV (ABI 0.9.0 / 0.10.0).
    pub fn dispatch_matvec_q5_0_q8_0(
        &self,
        w_q5_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q5_0_q8_0_avx2(w_q5_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q5_0_q8_0_neon(w_q5_bytes, qx, out),
            _ => CppKernelBridge::matvec_q5_0_q8_0_scalar(w_q5_bytes, qx, out),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q4_K × ActQ8_0` GEMV (ABI 0.9.0 / 0.10.0).
    pub fn dispatch_matvec_q4_k_q8_0(
        &self,
        w_q4k_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q4_k_q8_0_avx2(w_q4k_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q4_k_q8_0_neon(w_q4k_bytes, qx, out),
            _ => CppKernelBridge::matvec_q4_k_q8_0_scalar(w_q4k_bytes, qx, out),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q5_K × ActQ8_0` GEMV (ABI 0.10.0).
    pub fn dispatch_matvec_q5_k_q8_0(
        &self,
        w_q5k_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q5_k_q8_0_avx2(w_q5k_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q5_k_q8_0_neon(w_q5k_bytes, qx, out),
            _ => CppKernelBridge::matvec_q5_k_q8_0_scalar(w_q5k_bytes, qx, out),
        }
    }

    /// Dispatches multi-row GGML `Q5_1` matrix-vector multiply (24 bytes / 32 weights, ABI 0.10.0).
    pub fn dispatch_matvec_q5_1_f32(
        &self,
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q5_1_f32_avx512(w_q5_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q5_1_f32_avx2(w_q5_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q5_1_f32_neon(w_q5_bytes, x, out),
            _ => CppKernelBridge::matvec_q5_1_f32_scalar(w_q5_bytes, x, out),
        }
    }

    /// Dispatches genuine batched GGML `Q5_1` GEMM (ABI 0.10.0).
    pub fn dispatch_matmul_q5_1_f32(
        &self,
        w_q5_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matmul_q5_1_f32_avx512(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matmul_q5_1_f32_avx2(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            (SimdTier::Neon, _) => CppKernelBridge::matmul_q5_1_f32_neon(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
            _ => CppKernelBridge::matmul_q5_1_f32_scalar(
                w_q5_bytes, x, out, seq_len, out_rows, in_cols,
            ),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q5_1 × ActQ8_0` GEMV (ABI 0.10.0).
    pub fn dispatch_matvec_q5_1_q8_0(
        &self,
        w_q5_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q5_1_q8_0_avx2(w_q5_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q5_1_q8_0_neon(w_q5_bytes, qx, out),
            _ => CppKernelBridge::matvec_q5_1_q8_0_scalar(w_q5_bytes, qx, out),
        }
    }

    /// Dispatches strictly-linear integer SIMD `Q6_K × ActQ8_0` GEMV (ABI 0.9.0 / 0.10.0).
    pub fn dispatch_matvec_q6_k_q8_0(
        &self,
        w_q6k_bytes: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q6_k_q8_0_avx2(w_q6k_bytes, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q6_k_q8_0_neon(w_q6k_bytes, qx, out),
            _ => CppKernelBridge::matvec_q6_k_q8_0_scalar(w_q6k_bytes, qx, out),
        }
    }

    // --- Batched ActQ8_0 integer SIMD GEMM dispatchers (ABI 0.11.0) ---

    pub fn dispatch_matmul_q4_0_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q4_0_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q4_0_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q4_0_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matmul_q8_0_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q8_0_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q8_0_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q8_0_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matmul_q5_0_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q5_0_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q5_0_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q5_0_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matmul_q5_1_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q5_1_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q5_1_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q5_1_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matmul_q4_k_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q4_k_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q4_k_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q4_k_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matmul_q5_k_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q5_k_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q5_k_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q5_k_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matmul_q6_k_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q6_k_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q6_k_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q6_k_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }

    // --- GGML Q3_K (110 B / 256 weights, type 11, ABI 0.11.0) ---

    pub fn dispatch_matvec_q3_k_f32(&self, w: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q3_k_f32_avx512(w, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q3_k_f32_avx2(w, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q3_k_f32_neon(w, x, out),
            _ => CppKernelBridge::matvec_q3_k_f32_scalar(w, x, out),
        }
    }

    pub fn dispatch_matmul_q3_k_f32(
        &self,
        w: &[u8],
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q3_k_f32_avx512(w, x, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Avx2Fma, true) => {
                CppKernelBridge::matmul_q3_k_f32_avx2(w, x, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q3_k_f32_neon(w, x, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q3_k_f32_scalar(w, x, out, seq_len, out_rows, in_cols),
        }
    }

    pub fn dispatch_matvec_q3_k_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matvec_q3_k_q8_0_avx2(w, qx, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q3_k_q8_0_neon(w, qx, out),
            _ => CppKernelBridge::matvec_q3_k_q8_0_scalar(w, qx, out),
        }
    }

    pub fn dispatch_matmul_q3_k_q8_0(
        &self,
        w: &[u8],
        qx: &[jxvgpu_core::ActQ8_0Block],
        out: &mut [f32],
        seq_len: usize,
        out_rows: usize,
        in_cols: usize,
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx2Fma | SimdTier::Avx512, true) => {
                CppKernelBridge::matmul_q3_k_q8_0_avx2(w, qx, out, seq_len, out_rows, in_cols)
            }
            (SimdTier::Neon, _) => {
                CppKernelBridge::matmul_q3_k_q8_0_neon(w, qx, out, seq_len, out_rows, in_cols)
            }
            _ => CppKernelBridge::matmul_q3_k_q8_0_scalar(w, qx, out, seq_len, out_rows, in_cols),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jxvgpu_core::{
        detect_cpu_capabilities, verify_os_xsave_state, AffinityCapabilities, CacheHierarchy,
        FrequencyInfo, MemoryCapabilities, NumaTopology,
    };

    fn synthetic_host(arch: &str, simd: SimdCapabilities) -> CpuCapabilities {
        CpuCapabilities {
            architecture: arch.to_string(),
            os: "test-os".to_string(),
            vendor: "TestVendor".to_string(),
            model_name: "Synthetic Test CPU".to_string(),
            physical_cores: 4,
            logical_cores: 8,
            smt_enabled: true,
            simd,
            cache: CacheHierarchy::default(),
            frequency: FrequencyInfo::default(),
            numa: NumaTopology {
                node_count: 1,
                numa_available: false,
                source: "synthetic".to_string(),
            },
            memory: MemoryCapabilities {
                total_ram: 16 * 1024 * 1024 * 1024,
                available_ram: 12 * 1024 * 1024 * 1024,
                memory_kind: "System RAM (Host)".to_string(),
            },
            affinity: AffinityCapabilities {
                supported: true,
                process_affinity_mask: None,
                system_affinity_mask: None,
            },
        }
    }

    #[test]
    fn hardware_independent_dispatch_rejects_unsupported_overrides_and_allows_safe_downgrades() {
        // 1. x86_64 scalar-only CPU
        let scalar_cpu = synthetic_host("x86_64", SimdCapabilities::default());
        let d_scalar = SimdDispatcher::try_new(&scalar_cpu, None, 4).expect("default scalar");
        assert_eq!(d_scalar.selected_isa(), SimdTier::Scalar);
        assert_eq!(d_scalar.effective_quant_isa(), SimdTier::Scalar);
        assert!(SimdDispatcher::try_new(&scalar_cpu, Some(SimdTier::Scalar), 4).is_ok());
        assert!(matches!(
            SimdDispatcher::try_new(&scalar_cpu, Some(SimdTier::Avx2Fma), 4),
            Err(JxError::Unsupported(_))
        ));
        assert!(matches!(
            SimdDispatcher::try_new(&scalar_cpu, Some(SimdTier::Avx512), 4),
            Err(JxError::Unsupported(_))
        ));
        assert!(matches!(
            SimdDispatcher::try_new(&scalar_cpu, Some(SimdTier::Neon), 4),
            Err(JxError::Unsupported(_))
        ));

        // 2. x86_64 AVX2+FMA CPU without F16C or AVX-512
        let avx2_no_f16c = synthetic_host(
            "x86_64",
            SimdCapabilities {
                sse2: true,
                sse4_2: true,
                avx: true,
                avx2: true,
                fma: true,
                f16c: false,
                ..SimdCapabilities::default()
            },
        );
        let d_avx2 = SimdDispatcher::try_new(&avx2_no_f16c, None, 4).expect("avx2");
        assert_eq!(d_avx2.selected_isa(), SimdTier::Avx2Fma);
        // Quantized kernels must truthfully report Scalar when F16C is absent.
        assert_eq!(d_avx2.effective_quant_isa(), SimdTier::Scalar);
        // Safe downgrade to Scalar is allowed.
        let downgraded = d_avx2
            .clone()
            .with_isa_override(SimdTier::Scalar)
            .expect("downgrade to scalar");
        assert_eq!(downgraded.selected_isa(), SimdTier::Scalar);
        // Upgrading to unsupported AVX-512 or cross-arch NEON must fail.
        assert!(matches!(
            d_avx2.clone().with_isa_override(SimdTier::Avx512),
            Err(JxError::Unsupported(_))
        ));
        assert!(matches!(
            d_avx2.clone().with_isa_override(SimdTier::Neon),
            Err(JxError::Unsupported(_))
        ));
        // Passing a non-x86 ceiling to SimdDispatcher::new must never select an unsafe tier.
        assert_eq!(
            SimdDispatcher::new(&avx2_no_f16c, Some(SimdTier::Neon), 4).selected_isa(),
            SimdTier::Scalar
        );

        // 3. x86_64 AVX-512 + AVX2+FMA + F16C CPU
        let avx512_cpu = synthetic_host(
            "x86_64",
            SimdCapabilities {
                sse2: true,
                sse4_2: true,
                avx: true,
                avx2: true,
                fma: true,
                f16c: true,
                avx512: true,
                ..SimdCapabilities::default()
            },
        );
        let d_512 = SimdDispatcher::try_new(&avx512_cpu, None, 4).expect("avx512");
        assert_eq!(d_512.selected_isa(), SimdTier::Avx512);
        assert_eq!(d_512.effective_quant_isa(), SimdTier::Avx512);
        let d_down = d_512
            .with_isa_override(SimdTier::Avx2Fma)
            .expect("safe downgrade to avx2");
        assert_eq!(d_down.selected_isa(), SimdTier::Avx2Fma);
        assert_eq!(d_down.effective_quant_isa(), SimdTier::Avx2Fma);

        // 4. aarch64 NEON CPU
        let arm_cpu = synthetic_host(
            "aarch64",
            SimdCapabilities {
                neon: true,
                ..SimdCapabilities::default()
            },
        );
        let d_arm = SimdDispatcher::try_new(&arm_cpu, None, 4).expect("neon");
        assert_eq!(d_arm.selected_isa(), SimdTier::Neon);
        assert_eq!(d_arm.effective_quant_isa(), SimdTier::Neon);
        assert!(d_arm.clone().with_isa_override(SimdTier::Scalar).is_ok());
        assert!(matches!(
            d_arm.with_isa_override(SimdTier::Avx2Fma),
            Err(JxError::Unsupported(_))
        ));

        // 5. Unknown architecture always falls back to Scalar
        let riscv = synthetic_host("riscv64", SimdCapabilities::default());
        assert_eq!(
            SimdDispatcher::new(&riscv, None, 2).selected_isa(),
            SimdTier::Scalar
        );
    }

    #[test]
    fn live_host_supported_tiers_execute_safely_and_reject_cross_arch() {
        let host = detect_cpu_capabilities().expect("host");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let os_xsave = verify_os_xsave_state();
            if host.simd.avx512 {
                assert!(os_xsave.avx512_zmm_enabled);
            }
            if host.simd.avx2 {
                assert!(os_xsave.avx_ymm_enabled);
            }
            // Cross-arch NEON override must always be rejected on x86/x86_64.
            assert!(matches!(
                SimdDispatcher::try_new(&host, Some(SimdTier::Neon), 1),
                Err(JxError::Unsupported(_))
            ));
        }

        let a: Vec<f32> = (0..131).map(|i| i as f32 * 0.25 - 10.0).collect();
        let b: Vec<f32> = (0..131).map(|i| (131 - i) as f32 * 0.5).collect();
        let mut ref_out = vec![0.0f32; a.len()];
        let scalar_disp = SimdDispatcher::try_new(&host, Some(SimdTier::Scalar), 1).unwrap();
        scalar_disp.dispatch_vec_add(&a, &b, &mut ref_out).unwrap();

        for tier in [
            SimdTier::Scalar,
            SimdTier::Avx2Fma,
            SimdTier::Avx512,
            SimdTier::Neon,
        ] {
            match SimdDispatcher::try_new(&host, Some(tier), 1) {
                Ok(disp) => {
                    let mut out = vec![0.0f32; a.len()];
                    disp.dispatch_vec_add(&a, &b, &mut out)
                        .expect("supported tier must execute");
                    for i in 0..a.len() {
                        assert!((out[i] - ref_out[i]).abs() < 1e-5);
                    }
                }
                Err(JxError::Unsupported(_)) => {
                    assert!(!host.simd.supports_executable_tier(&host.architecture, tier));
                }
                Err(other) => panic!("unexpected error for tier {tier}: {other}"),
            }
        }
    }
}
