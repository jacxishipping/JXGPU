use std::sync::Arc;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{ActQ8_0Block, JxError, JxResult};
use jxvgpu_kernels::SimdDispatcher;
use jxvgpu_scheduler::ParallelExecutor;
use jxvgpu_tensor::{bf16_to_f32, f16_to_f32, f32_to_f16};

use crate::gguf::{GgmlType, SharedByteRegion};
use crate::model_memory::WeightMemoryGuard;

pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;
pub const QK_K: usize = 256;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

impl WeightFormat {
    pub fn from_ggml_type(t: GgmlType) -> Self {
        match t {
            GgmlType::F32 => WeightFormat::F32,
            GgmlType::F16 => WeightFormat::F16,
            GgmlType::BF16 => WeightFormat::BF16,
            GgmlType::Q8_0 => WeightFormat::Q8_0,
            GgmlType::Q4_0 => WeightFormat::Q4_0,
            GgmlType::Q4_1 => WeightFormat::Q4_1,
            GgmlType::Q5_0 => WeightFormat::Q5_0,
            GgmlType::Q5_1 => WeightFormat::Q5_1,
            GgmlType::Q3K => WeightFormat::Q3K,
            GgmlType::Q4K => WeightFormat::Q4K,
            GgmlType::Q5K => WeightFormat::Q5K,
            GgmlType::Q6K => WeightFormat::Q6K,
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            WeightFormat::F32 | WeightFormat::F16 | WeightFormat::BF16 => 1,
            WeightFormat::Q8_0
            | WeightFormat::Q4_0
            | WeightFormat::Q4_1
            | WeightFormat::Q5_0
            | WeightFormat::Q5_1 => 32,
            WeightFormat::Q3K | WeightFormat::Q4K | WeightFormat::Q5K | WeightFormat::Q6K => QK_K,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            WeightFormat::F32 => 4,
            WeightFormat::F16 | WeightFormat::BF16 => 2,
            WeightFormat::Q8_0 => 34,
            WeightFormat::Q4_0 => 18,
            WeightFormat::Q4_1 => 20,
            WeightFormat::Q5_0 => 22,
            WeightFormat::Q5_1 => 24,
            WeightFormat::Q3K => 110,
            WeightFormat::Q4K => 144,
            WeightFormat::Q5K => 176,
            WeightFormat::Q6K => 210,
        }
    }
}

impl std::fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightFormat::F32 => f.write_str("FP32"),
            WeightFormat::F16 => f.write_str("FP16"),
            WeightFormat::BF16 => f.write_str("BF16"),
            WeightFormat::Q8_0 => f.write_str("Q8_0"),
            WeightFormat::Q4_0 => f.write_str("Q4_0"),
            WeightFormat::Q4_1 => f.write_str("Q4_1"),
            WeightFormat::Q5_0 => f.write_str("Q5_0"),
            WeightFormat::Q5_1 => f.write_str("Q5_1"),
            WeightFormat::Q3K => f.write_str("Q3_K"),
            WeightFormat::Q4K => f.write_str("Q4_K"),
            WeightFormat::Q5K => f.write_str("Q5_K"),
            WeightFormat::Q6K => f.write_str("Q6_K"),
        }
    }
}

/// GGML-compatible `Q8_0` block: 32 weights quantized to `i8` with an IEEE-754 `f16` scale delta (34 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ8_0 {
    pub d_f16: u16,
    pub qs: [i8; QK8_0],
}

const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);

impl BlockQ8_0 {
    pub fn quantize_block(src: &[f32; QK8_0]) -> Self {
        let mut amax = 0.0f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        let mut qs = [0i8; QK8_0];
        for i in 0..QK8_0 {
            qs[i] = (src[i] * id).round().clamp(-127.0, 127.0) as i8;
        }
        Self { d_f16, qs }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32; QK8_0]) -> f32 {
        let d = f16_to_f32(self.d_f16);
        let mut sum = 0.0f32;
        for i in 0..QK8_0 {
            sum += (self.qs[i] as f32) * x[i];
        }
        sum * d
    }
}

/// GGML-compatible `Q4_0` block: 32 weights packed 2 per byte (`0..15` shifted by `-8`) + `f16` scale (18 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ4_0 {
    pub d_f16: u16,
    pub qs: [u8; QK4_0 / 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);

impl BlockQ4_0 {
    pub fn quantize_block(src: &[f32; QK4_0]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in src {
            max_abs = max_abs.max(v.abs());
        }
        let d = max_abs / 7.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        let mut qs = [0u8; QK4_0 / 2];

        for i in 0..(QK4_0 / 2) {
            let v0 = (src[i] * id).round().clamp(-8.0, 7.0) as i8 + 8;
            let v1 = (src[i + QK4_0 / 2] * id).round().clamp(-8.0, 7.0) as i8 + 8;
            qs[i] = ((v0 as u8) & 0x0f) | (((v1 as u8) & 0x0f) << 4);
        }
        Self { d_f16, qs }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32; QK4_0]) -> f32 {
        let d = f16_to_f32(self.d_f16);
        let mut sum = 0.0f32;
        for i in 0..(QK4_0 / 2) {
            let byte = self.qs[i];
            let q0 = ((byte & 0x0f) as i32) - 8;
            let q1 = ((byte >> 4) as i32) - 8;
            sum += (q0 as f32) * x[i] + (q1 as f32) * x[i + QK4_0 / 2];
        }
        sum * d
    }
}

/// Raw byte backing for a weight matrix: either zero-copy mmap `SharedByteRegion` from a GGUF file
/// or an owned aligned `Vec<u8>` (for unit tests / programmatic construction).
#[derive(Debug, Clone)]
enum WeightBytes {
    Mapped(SharedByteRegion),
    Owned(Arc<Vec<u8>>),
    OwnedF32(Arc<Vec<f32>>),
}

impl WeightBytes {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            WeightBytes::Mapped(r) => r.as_bytes(),
            WeightBytes::Owned(v) => v.as_slice(),
            WeightBytes::OwnedF32(v) => {
                // SAFETY: `f32` has no uninitialized padding bytes.
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
            }
        }
    }
}

/// Linear layer weight matrix `[out_features, in_features]` supporting `F32`, `F16`, `BF16`,
/// `Q8_0`, `Q4_0`, and `Q6_K`, backed either zero-copy via `mmap` GGUF or owned memory,
/// with RAII `ModelMemoryManager` tracking (JXV-C03, JXV-C06).
#[derive(Debug, Clone)]
pub struct QuantizedWeightMatrix {
    out_features: usize,
    in_features: usize,
    format: WeightFormat,
    row_bytes: usize,
    bytes: WeightBytes,
    /// True when a Q4_0 matrix has been converted to the AVX-512 VNNI packed layout
    /// (`into_vnni_packed`): 4 blocks per 72-byte group, same total byte count and row stride.
    vnni_packed: bool,
    _mem_guard: Option<Arc<WeightMemoryGuard>>,
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Used to partition disjoint output feature columns across worker threads.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}
impl SendMutPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
// SAFETY: Read-only input and weight buffers outlive `parallel_for` (which unconditionally joins all chunks).
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    fn get(self) -> *const T {
        self.0
    }
}

impl QuantizedWeightMatrix {
    /// Creates a zero-copy weight matrix directly over a `SharedByteRegion` inside an `mmap` GGUF file.
    pub fn from_gguf_region(
        out_features: usize,
        in_features: usize,
        format: WeightFormat,
        region: SharedByteRegion,
        mem_guard: Option<WeightMemoryGuard>,
    ) -> JxResult<Self> {
        let blk_elems = format.block_elements();
        if !in_features.is_multiple_of(blk_elems) {
            return Err(JxError::InvalidArgument(format!(
                "{format} weight matrix requires in_features ({in_features}) to be a multiple of {blk_elems}"
            )));
        }
        let row_bytes = (in_features / blk_elems) * format.block_bytes();
        let expected_bytes = out_features
            .checked_mul(row_bytes)
            .ok_or_else(|| JxError::InvalidArgument("weight byte size overflow".into()))?;
        if region.len() != expected_bytes {
            return Err(JxError::InvalidArgument(format!(
                "GGUF {format} tensor byte size ({}) != expected ({expected_bytes}) for [{out_features}, {in_features}]",
                region.len()
            )));
        }

        Ok(Self {
            out_features,
            in_features,
            format,
            row_bytes,
            bytes: WeightBytes::Mapped(region),
            vnni_packed: false,
            _mem_guard: mem_guard.map(Arc::new),
        })
    }

    /// Attaches an RAII `WeightMemoryGuard` to track this weight matrix's footprint until drop.
    pub fn with_memory_guard(mut self, guard: WeightMemoryGuard) -> Self {
        self._mem_guard = Some(Arc::new(guard));
        self
    }

    /// Quantizes or copies host FP32 weights `[out_features, in_features]` into the requested `WeightFormat`.
    pub fn from_f32(
        out_features: usize,
        in_features: usize,
        weights: &[f32],
        format: WeightFormat,
    ) -> JxResult<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| JxError::InvalidArgument("weight matrix size overflow".into()))?;
        if weights.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "weight length ({}) != out_features*in_features ({expected})",
                weights.len()
            )));
        }

        match format {
            WeightFormat::F32 => Ok(Self {
                out_features,
                in_features,
                format,
                row_bytes: in_features * 4,
                bytes: WeightBytes::OwnedF32(Arc::new(weights.to_vec())),
                vnni_packed: false,
                _mem_guard: None,
            }),
            WeightFormat::F16 => {
                let mut raw = Vec::with_capacity(expected * 2);
                for &v in weights {
                    raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: in_features * 2,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    vnni_packed: false,
                _mem_guard: None,
                })
            }
            WeightFormat::BF16 => {
                let mut raw = Vec::with_capacity(expected * 2);
                for &v in weights {
                    raw.extend_from_slice(&jxvgpu_tensor::f32_to_bf16(v).to_le_bytes());
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: in_features * 2,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    vnni_packed: false,
                _mem_guard: None,
                })
            }
            WeightFormat::Q8_0 => {
                if !in_features.is_multiple_of(QK8_0) {
                    return Err(JxError::InvalidArgument(format!(
                        "Q8_0 requires in_features ({in_features}) to be a multiple of {QK8_0}"
                    )));
                }
                let num_blocks = expected / QK8_0;
                let mut raw = Vec::with_capacity(num_blocks * 34);
                for b in 0..num_blocks {
                    let slice = &weights[b * QK8_0..(b + 1) * QK8_0];
                    let arr: &[f32; QK8_0] = slice.try_into().expect("exact block slice");
                    let blk = BlockQ8_0::quantize_block(arr);
                    raw.extend_from_slice(&blk.d_f16.to_le_bytes());
                    for &q in &blk.qs {
                        raw.push(q as u8);
                    }
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: (in_features / QK8_0) * 34,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    vnni_packed: false,
                _mem_guard: None,
                })
            }
            WeightFormat::Q4_0 => {
                if !in_features.is_multiple_of(QK4_0) {
                    return Err(JxError::InvalidArgument(format!(
                        "Q4_0 requires in_features ({in_features}) to be a multiple of {QK4_0}"
                    )));
                }
                let num_blocks = expected / QK4_0;
                let mut raw = Vec::with_capacity(num_blocks * 18);
                for b in 0..num_blocks {
                    let slice = &weights[b * QK4_0..(b + 1) * QK4_0];
                    let arr: &[f32; QK4_0] = slice.try_into().expect("exact block slice");
                    let blk = BlockQ4_0::quantize_block(arr);
                    raw.extend_from_slice(&blk.d_f16.to_le_bytes());
                    raw.extend_from_slice(&blk.qs);
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: (in_features / QK4_0) * 18,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    vnni_packed: false,
                _mem_guard: None,
                })
            }
            WeightFormat::Q4_1
            | WeightFormat::Q5_0
            | WeightFormat::Q5_1
            | WeightFormat::Q3K
            | WeightFormat::Q4K
            | WeightFormat::Q5K
            | WeightFormat::Q6K => {
                Err(JxError::Unsupported(format!(
                    "programmatic {format} quantization is not supported; load {format} tensors directly from GGUF"
                )))
            }
        }
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn format(&self) -> WeightFormat {
        self.format
    }

    pub fn storage_bytes(&self) -> usize {
        self.bytes.as_bytes().len()
    }

    pub fn fp32_equivalent_bytes(&self) -> usize {
        self.out_features * self.in_features * 4
    }

    /// Dequantizes a single row `row_idx` (`0..out_features`) into `dst` (`len == in_features`).
    /// Used for zero-copy embedding lookups directly from quantized/F16/mmap `token_embd.weight`.
    pub fn dequantize_row_to_f32(&self, row_idx: usize, dst: &mut [f32]) -> JxResult<()> {
        if row_idx >= self.out_features {
            return Err(JxError::InvalidArgument(format!(
                "row index {row_idx} out of bounds ({})",
                self.out_features
            )));
        }
        if dst.len() != self.in_features {
            return Err(JxError::InvalidArgument(
                "dequantize_row_to_f32 dst length mismatch".into(),
            ));
        }

        let raw = self.bytes.as_bytes();
        if self.vnni_packed {
            dequantize_row_vnni_packed(self.format, raw, row_idx, self.in_features, dst);
        } else {
            let row = &raw[row_idx * self.row_bytes..(row_idx + 1) * self.row_bytes];
            dequantize_row_bytes(self.format, row, dst);
        }
        Ok(())
    }

    /// Repacks a quantized matrix into the AVX-512 VNNI rows-in-lanes layout, returning `self`
    /// unchanged when the format or dimensions do not support packing.
    ///
    /// Layouts (16-row groups, `LANE_ROW` maps zmm dword lane -> row):
    /// - `Q4_0` (288 B per 32-weight block): 8x32 B nibble chunks + 16 f16 scales.
    /// - `Q5_0` (352 B per 32-weight block): 8x32 B nibble chunks + 8x8 B high-bit masks + scales.
    /// - `Q5_1` (384 B per 32-weight block): 8x32 B nibble chunks + 8x8 B high-bit masks
    ///   + 16 f16 scales + 16 f16 mins.
    /// - `Q8_0` (544 B per 32-weight block): 8x64 B sign-flipped byte chunks + scales.
    /// - `Q4_K` (2368 B per 256-weight super-block): 8x8x32 B nibble chunks + 16 f16 d/dmin
    ///   + 8x16 u8 scales + 8x16 u8 mins.
    /// - `Q5_K` (2880 B per 256-weight super-block): 8x8x32 B nibble chunks + 8x64 B raw high-bit
    ///   chunks + 16 f16 d/dmin + 8x16 u8 scales + 8x16 u8 mins.
    /// - `Q3_K` (1824 B per 256-weight super-block): raw 2-bit chunks + raw hmask chunks
    ///   + 16x16 signed scales + 16 f16 d.
    pub fn into_vnni_packed(mut self) -> Self {
        if self.vnni_packed || !self.out_features.is_multiple_of(16) {
            return self;
        }
        if matches!(
            self.format,
            WeightFormat::Q3K | WeightFormat::Q4K | WeightFormat::Q5K | WeightFormat::Q6K
        ) && !self.in_features.is_multiple_of(256)
        {
            return self;
        }
        if !self.in_features.is_multiple_of(32) {
            return self;
        }
        let in_f = self.in_features;
        let out_f = self.out_features;
        let row_bytes = self.row_bytes;
        let src = self.bytes.as_bytes();
        let groups = out_f / 16;
        let packed: Vec<u8> = match self.format {
            WeightFormat::Q4_0 => {
                let bpr = in_f / 32;
                let mut out = vec![0u8; groups * bpr * 288];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q4_0(
                        src, part, row_bytes, bpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q4_0_range(src, part, row_bytes, bpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q5_0 => {
                let bpr = in_f / 32;
                let mut out = vec![0u8; groups * bpr * 352];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q5_0(
                        src, part, row_bytes, bpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q5_0_range(src, part, row_bytes, bpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q5_1 => {
                let bpr = in_f / 32;
                let mut out = vec![0u8; groups * bpr * 384];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q5_1(
                        src, part, row_bytes, bpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q5_1_range(src, part, row_bytes, bpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q8_0 => {
                let bpr = in_f / 32;
                let mut out = vec![0u8; groups * bpr * 544];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q8_0(
                        src, part, row_bytes, bpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q8_0_range(src, part, row_bytes, bpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q4K => {
                let sbpr = in_f / 256;
                let mut out = vec![0u8; groups * sbpr * 2368];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q4_k(
                        src, part, row_bytes, sbpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q4_k_range(src, part, row_bytes, sbpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q5K => {
                let sbpr = in_f / 256;
                let mut out = vec![0u8; groups * sbpr * 2880];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q5_k(
                        src, part, row_bytes, sbpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q5_k_range(src, part, row_bytes, sbpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q3K => {
                let sbpr = in_f / 256;
                let mut out = vec![0u8; groups * sbpr * 1824];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q3_k(
                        src, part, row_bytes, sbpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q3_k_range(src, part, row_bytes, sbpr, lo, hi);
                    }
                });
                out
            }
            WeightFormat::Q6K => {
                let sbpr = in_f / 256;
                let mut out = vec![0u8; groups * sbpr * 3360];
                parallel_row_groups(src.len(), groups, &mut out, |part, lo, hi| {
                    if jxvgpu_core::ffi::CppKernelBridge::repack_vnni_q6_k(
                        src, part, row_bytes, sbpr, lo, hi,
                    )
                    .is_err()
                    {
                        repack_q6_k_range(src, part, row_bytes, sbpr, lo, hi);
                    }
                });
                out
            }
            _ => return self,
        };
        self.bytes = WeightBytes::Owned(Arc::new(packed));
        self.vnni_packed = true;
        self
    }

    /// Whether this matrix is stored in the VNNI packed Q4_0 layout.
    pub fn is_vnni_packed(&self) -> bool {
        self.vnni_packed
    }

    /// Returns the packed byte buffer when this matrix uses the VNNI packed layout.
    pub(crate) fn packed_bytes(&self) -> Option<&[u8]> {
        if self.vnni_packed {
            Some(self.bytes.as_bytes())
        } else {
            None
        }
    }

    /// Creates a matrix directly over an externally owned VNNI packed-layout region (for example
    /// an on-disk packed-weight cache mapped read-only), skipping load-time repack.
    pub(crate) fn from_vnni_packed_region(
        out_features: usize,
        in_features: usize,
        format: WeightFormat,
        region: SharedByteRegion,
        mem_guard: Option<WeightMemoryGuard>,
    ) -> JxResult<Self> {
        let expected = packed_matrix_bytes(format, out_features, in_features).ok_or_else(|| {
            JxError::InvalidArgument(format!(
                "{format} matrix [{out_features}, {in_features}] does not support VNNI packed layout"
            ))
        })?;
        if region.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "packed {format} matrix byte size ({}) != expected ({expected}) for [{out_features}, {in_features}]",
                region.len()
            )));
        }
        let blk_elems = format.block_elements();
        let row_bytes = (in_features / blk_elems) * format.block_bytes();
        Ok(Self {
            out_features,
            in_features,
            format,
            row_bytes,
            bytes: WeightBytes::Mapped(region),
            vnni_packed: true,
            _mem_guard: mem_guard.map(Arc::new),
        })
    }

    /// Computes `out[seq_len, out_features] = input[seq_len, in_features] * W^T[in_features, out_features]`.
    /// Uses intra-host tensor-parallel partitioning across `executor` workers when beneficial.
    pub fn linear_forward(
        &self,
        input: &[f32],
        seq_len: usize,
        out: &mut [f32],
        dispatcher: &SimdDispatcher,
        executor: Option<&ParallelExecutor>,
    ) -> JxResult<()> {
        if input.len() != seq_len * self.in_features || out.len() != seq_len * self.out_features {
            return Err(JxError::InvalidArgument(
                "linear_forward input/output dimension mismatch".into(),
            ));
        }

        let in_f = self.in_features;
        let out_f = self.out_features;
        let row_bytes = self.row_bytes;
        let fmt = self.format;
        let all_bytes = self.bytes.as_bytes();
        let packed_stride = self.vnni_packed;

        let use_parallel =
            executor.is_some_and(|e| e.num_workers() > 1) && seq_len * out_f * in_f >= 131_072;

        // L1d-resident weight row tile size (~24 KiB per tile, rounded to a multiple of 4 for 4-row GEMV).
        // When `seq_len > 1` (prefill or batched decode), tiling across weight rows loads each weight
        // block from DRAM once and reuses it across all `seq_len` activation vectors while hot in L1d (R7.3/R7.5).
        let tile_rows = if seq_len > 1 {
            let raw = (24_576 / row_bytes.max(1)).clamp(4, 64);
            (raw / 4).max(1) * 4
        } else {
            out_f.max(1)
        };

        if seq_len == 0 || out_f == 0 {
            return Ok(());
        }

        // ABI 0.9.0 / 0.11.0 fast path: quantize input activations ONCE into ActQ8_0 blocks and
        // execute strictly-linear 256-bit AVX2 / ARM64 NEON integer `maddubs_epi16` / `vdotq_s32`
        // GEMV (`seq_len == 1`) or BS=1..4 tiled GEMM (`seq_len > 1`).
        // Empirically gated on AVX-512 hosts:
        // - `seq_len == 1`: ActQ8_0 AVX2 avoids 512-bit turbo downclocking and maximizes DRAM BW.
        // - `seq_len == 2..3`: ActQ8_0 AVX2 beats AVX-512 FP32 by +12%..+22% with zero downclocking.
        // - `seq_len >= 4` on AVX-512 hosts: 32-ZMM 8-sequence 1-pass AVX-512 FP32 GEMM beats
        //   256-bit BS=4 tiling by +10%..+31% (halving DRAM passes at B=8) and preserves exact
        //   FP32 prompt-prefill parity vs `llama.cpp`.
        // - On AVX2-only and ARM64 NEON hosts, ALL `seq_len >= 1` use ActQ8_0 integer SIMD.
        let vnni_packed = self.vnni_packed;
        let use_act_q8_0 = dispatcher.supports_int8_avx2_gemv()
            && Self::is_act_q8_0_format(fmt)
            && in_f.is_multiple_of(32)
            && (seq_len <= 3
                || vnni_packed
                || dispatcher.selected_isa() != jxvgpu_core::SimdTier::Avx512);
        if use_act_q8_0 {
            let blocks_per_vec = in_f / 32;
            let total_blocks = seq_len * blocks_per_vec;
            const STACK_CAP: usize = 512; // zero heap allocation up to 16,384 dims (e.g. 1x16K or 4x4K)
            let mut stack_buf = [ActQ8_0Block::default(); STACK_CAP];
            let mut heap_buf = Vec::new();
            let qx: &mut [ActQ8_0Block] = if total_blocks <= STACK_CAP {
                &mut stack_buf[..total_blocks]
            } else {
                heap_buf.resize(total_blocks, ActQ8_0Block::default());
                &mut heap_buf[..]
            };
            dispatcher.dispatch_quantize_act_q8_0_f32(input, qx)?;
            let qx_slice: &[ActQ8_0Block] = qx;

            if seq_len == 1 {
                if let (true, Some(exec)) = (use_parallel, executor) {
                    let chunk = row_chunk(out_f, exec.num_workers(), vnni_packed);
                    let pqx = SendConstPtr(qx_slice.as_ptr());
                    let pb = SendConstPtr(all_bytes.as_ptr());
                    let pout = SendMutPtr(out.as_mut_ptr());
                    let disp = dispatcher.clone();

                    return exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                        let rows = o_end - o_start;
                        // SAFETY: `all_bytes`, `qx_slice`, and `out` outlive `parallel_for` (which joins all chunks).
                        let stride = if packed_stride {
                            packed_row_stride(fmt, row_bytes)
                        } else {
                            row_bytes
                        };
                        let w_chunk = unsafe {
                            std::slice::from_raw_parts(
                                pb.get().add(o_start * stride),
                                rows * stride,
                            )
                        };
                        let qx_ref =
                            unsafe { std::slice::from_raw_parts(pqx.get(), blocks_per_vec) };
                        let out_chunk = unsafe {
                            std::slice::from_raw_parts_mut(pout.get().add(o_start), rows)
                        };
                        matvec_weight_chunk_q8_0(
                            fmt,
                            w_chunk,
                            qx_ref,
                            out_chunk,
                            &disp,
                            vnni_packed,
                        )
                    });
                } else {
                    return matvec_weight_chunk_q8_0(
                        fmt,
                        all_bytes,
                        qx_slice,
                        out,
                        dispatcher,
                        vnni_packed,
                    );
                }
            } else if let (true, Some(exec)) = (use_parallel, executor) {
                let chunk = row_chunk(out_f, exec.num_workers(), vnni_packed);
                let pqx = SendConstPtr(qx_slice.as_ptr());
                let pb = SendConstPtr(all_bytes.as_ptr());
                let pout = SendMutPtr(out.as_mut_ptr());
                let disp = dispatcher.clone();

                return exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                    let rows = o_end - o_start;
                    // SAFETY: `all_bytes` and `qx_slice` outlive `parallel_for`; output column slices `[o_start..o_end)` are disjoint.
                    let stride = if packed_stride {
                        packed_row_stride(fmt, row_bytes)
                    } else {
                        row_bytes
                    };
                    let w_chunk = unsafe {
                        std::slice::from_raw_parts(pb.get().add(o_start * stride), rows * stride)
                    };
                    let qx_ref = unsafe { std::slice::from_raw_parts(pqx.get(), total_blocks) };
                    let mut local_out = vec![0.0f32; seq_len * rows];
                    matmul_weight_chunk_q8_0(
                        fmt,
                        w_chunk,
                        qx_ref,
                        &mut local_out,
                        seq_len,
                        rows,
                        in_f,
                        &disp,
                        vnni_packed,
                    )?;
                    for s in 0..seq_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                pout.get().add(s * out_f + o_start),
                                rows,
                            )
                        };
                        dst.copy_from_slice(&local_out[s * rows..(s + 1) * rows]);
                    }
                    Ok(())
                });
            } else {
                return matmul_weight_chunk_q8_0(
                    fmt,
                    all_bytes,
                    qx_slice,
                    out,
                    seq_len,
                    out_f,
                    in_f,
                    dispatcher,
                    vnni_packed,
                );
            }
        }

        if let (true, Some(exec)) = (use_parallel, executor) {
            let chunk = row_chunk(out_f, exec.num_workers(), vnni_packed);
            let pin = SendConstPtr(input.as_ptr());
            let pb = SendConstPtr(all_bytes.as_ptr());
            let pout = SendMutPtr(out.as_mut_ptr());
            let disp = dispatcher.clone();

            exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                let rows = o_end - o_start;
                // SAFETY: `all_bytes` is read-only; chunk `[o_start..o_end)` spans `rows * row_bytes`.
                let w_chunk = unsafe {
                    std::slice::from_raw_parts(pb.get().add(o_start * row_bytes), rows * row_bytes)
                };
                if seq_len == 1 {
                    let x_row = unsafe { std::slice::from_raw_parts(pin.get(), in_f) };
                    let out_chunk =
                        unsafe { std::slice::from_raw_parts_mut(pout.get().add(o_start), rows) };
                    matvec_weight_chunk(fmt, w_chunk, x_row, out_chunk, row_bytes, &disp)?;
                } else if matches!(
                    fmt,
                    WeightFormat::Q4_0
                        | WeightFormat::Q5_0
                        | WeightFormat::Q5_1
                        | WeightFormat::Q8_0
                        | WeightFormat::Q3K
                        | WeightFormat::Q4K
                        | WeightFormat::Q5K
                        | WeightFormat::Q6K
                ) {
                    // Genuine batched quantized GEMM: unpack each weight block once and reuse across up to 8 vectors.
                    let x_all = unsafe { std::slice::from_raw_parts(pin.get(), seq_len * in_f) };
                    let mut local_out = vec![0.0f32; seq_len * rows];
                    match fmt {
                        WeightFormat::Q4_0 => disp.dispatch_matmul_q4_0_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q5_0 => disp.dispatch_matmul_q5_0_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q5_1 => disp.dispatch_matmul_q5_1_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q8_0 => disp.dispatch_matmul_q8_0_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q3K => disp.dispatch_matmul_q3_k_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q4K => disp.dispatch_matmul_q4_k_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q5K => disp.dispatch_matmul_q5_k_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        WeightFormat::Q6K => disp.dispatch_matmul_q6_k_f32(
                            w_chunk,
                            x_all,
                            &mut local_out,
                            seq_len,
                            rows,
                            in_f,
                        )?,
                        _ => unreachable!(),
                    }
                    for s in 0..seq_len {
                        // SAFETY: Disjoint column slice `[o_start..o_start+rows)` for each sequence `s`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                pout.get().add(s * out_f + o_start),
                                rows,
                            )
                        };
                        dst.copy_from_slice(&local_out[s * rows..(s + 1) * rows]);
                    }
                } else {
                    for t_start in (0..rows).step_by(tile_rows) {
                        let t_end = (t_start + tile_rows).min(rows);
                        let t_rows = t_end - t_start;
                        let w_tile = &w_chunk[t_start * row_bytes..t_end * row_bytes];
                        for s in 0..seq_len {
                            // SAFETY: `input` is read-only; output slice `out[s * out_f + o_start + t_start .. + t_rows]`
                            // is disjoint across workers; `parallel_for` joins all chunks before returning.
                            let x_row = unsafe {
                                std::slice::from_raw_parts(pin.get().add(s * in_f), in_f)
                            };
                            let out_tile = unsafe {
                                std::slice::from_raw_parts_mut(
                                    pout.get().add(s * out_f + o_start + t_start),
                                    t_rows,
                                )
                            };
                            matvec_weight_chunk(fmt, w_tile, x_row, out_tile, row_bytes, &disp)?;
                        }
                    }
                }
                Ok(())
            })
        } else if seq_len == 1 {
            matvec_weight_chunk(fmt, all_bytes, input, out, row_bytes, dispatcher)
        } else if fmt == WeightFormat::Q4_0 {
            dispatcher.dispatch_matmul_q4_0_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q5_0 {
            dispatcher.dispatch_matmul_q5_0_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q5_1 {
            dispatcher.dispatch_matmul_q5_1_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q8_0 {
            dispatcher.dispatch_matmul_q8_0_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q3K {
            dispatcher.dispatch_matmul_q3_k_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q4K {
            dispatcher.dispatch_matmul_q4_k_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q5K {
            dispatcher.dispatch_matmul_q5_k_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else if fmt == WeightFormat::Q6K {
            dispatcher.dispatch_matmul_q6_k_f32(all_bytes, input, out, seq_len, out_f, in_f)
        } else {
            for t_start in (0..out_f).step_by(tile_rows) {
                let t_end = (t_start + tile_rows).min(out_f);
                let t_rows = t_end - t_start;
                let w_tile = &all_bytes[t_start * row_bytes..t_end * row_bytes];
                for s in 0..seq_len {
                    let x_row = &input[s * in_f..(s + 1) * in_f];
                    let out_tile = &mut out[s * out_f + t_start..s * out_f + t_start + t_rows];
                    matvec_weight_chunk(fmt, w_tile, x_row, out_tile, row_bytes, dispatcher)?;
                }
            }
            Ok(())
        }
    }

    /// Fused single-vector Q/K/V projection: quantizes `input` ONCE into `ActQ8_0` blocks and
    /// partitions `[0 .. q_rows + k_rows + v_rows)` across ONE `parallel_for` barrier (eliminating
    /// 2 redundant quantizations and 2 thread-pool barriers per transformer layer).
    /// Falls back cleanly to 3 sequential `linear_forward` calls when any matrix is not `ActQ8_0`-eligible.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward_triple_vec(
        wq: &Self,
        wk: &Self,
        wv: &Self,
        input: &[f32],
        out_q: &mut [f32],
        out_k: &mut [f32],
        out_v: &mut [f32],
        dispatcher: &SimdDispatcher,
        executor: Option<&ParallelExecutor>,
    ) -> JxResult<()> {
        let in_f = wq.in_features;
        let can_fuse = dispatcher.supports_int8_avx2_gemv()
            && wk.in_features == in_f
            && wv.in_features == in_f
            && in_f.is_multiple_of(32)
            && input.len() == in_f
            && out_q.len() == wq.out_features
            && out_k.len() == wk.out_features
            && out_v.len() == wv.out_features
            && Self::is_act_q8_0_format(wq.format)
            && Self::is_act_q8_0_format(wk.format)
            && Self::is_act_q8_0_format(wv.format)
            && (!(wq.vnni_packed || wk.vnni_packed || wv.vnni_packed)
                || (wq.out_features.is_multiple_of(16)
                    && wk.out_features.is_multiple_of(16)
                    && wv.out_features.is_multiple_of(16)));

        if !can_fuse {
            wq.linear_forward(input, 1, out_q, dispatcher, executor)?;
            wk.linear_forward(input, 1, out_k, dispatcher, executor)?;
            return wv.linear_forward(input, 1, out_v, dispatcher, executor);
        }

        let num_blocks = in_f / 32;
        const STACK_CAP: usize = 512;
        let mut stack_buf = [ActQ8_0Block::default(); STACK_CAP];
        let mut heap_buf = Vec::new();
        let qx: &mut [ActQ8_0Block] = if num_blocks <= STACK_CAP {
            &mut stack_buf[..num_blocks]
        } else {
            heap_buf.resize(num_blocks, ActQ8_0Block::default());
            &mut heap_buf[..]
        };
        dispatcher.dispatch_quantize_act_q8_0_f32(input, qx)?;
        let qx_slice: &[ActQ8_0Block] = qx;
        let pack_q = wq.vnni_packed;
        let pack_k = wk.vnni_packed;
        let pack_v = wv.vnni_packed;

        let q_rows = wq.out_features;
        let k_rows = wk.out_features;
        let v_rows = wv.out_features;
        let total_rows = q_rows + k_rows + v_rows;
        let use_parallel =
            executor.is_some_and(|e| e.num_workers() > 1) && total_rows * in_f >= 131_072;

        if let (true, Some(exec)) = (use_parallel, executor) {
            let chunk = row_chunk(total_rows, exec.num_workers(), pack_q || pack_k || pack_v);
            let pqx = SendConstPtr(qx_slice.as_ptr());
            let pwq = SendConstPtr(wq.bytes.as_bytes().as_ptr());
            let pwk = SendConstPtr(wk.bytes.as_bytes().as_ptr());
            let pwv = SendConstPtr(wv.bytes.as_bytes().as_ptr());
            let poq = SendMutPtr(out_q.as_mut_ptr());
            let pok = SendMutPtr(out_k.as_mut_ptr());
            let pov = SendMutPtr(out_v.as_mut_ptr());
            let fq = wq.format;
            let fk = wk.format;
            let fv = wv.format;
            let rbq = if pack_q {
                packed_row_stride(fq, wq.row_bytes)
            } else {
                wq.row_bytes
            };
            let rbk = if pack_k {
                packed_row_stride(fk, wk.row_bytes)
            } else {
                wk.row_bytes
            };
            let rbv = if pack_v {
                packed_row_stride(fv, wv.row_bytes)
            } else {
                wv.row_bytes
            };
            let disp = dispatcher.clone();

            exec.parallel_for(total_rows, chunk, move |g_start, g_end| {
                // SAFETY: `qx_slice`, weights, and disjoint output ranges outlive `parallel_for`.
                let qx_ref = unsafe { std::slice::from_raw_parts(pqx.get(), num_blocks) };
                if g_start < q_rows {
                    let s = g_start;
                    let e = g_end.min(q_rows);
                    let rows = e - s;
                    let w_chunk =
                        unsafe { std::slice::from_raw_parts(pwq.get().add(s * rbq), rows * rbq) };
                    let o_chunk = unsafe { std::slice::from_raw_parts_mut(poq.get().add(s), rows) };
                    matvec_weight_chunk_q8_0(fq, w_chunk, qx_ref, o_chunk, &disp, pack_q)?;
                }
                let k_off = q_rows;
                let k_lim = q_rows + k_rows;
                if g_end > k_off && g_start < k_lim {
                    let s = g_start.saturating_sub(k_off);
                    let e = g_end.min(k_lim) - k_off;
                    let rows = e - s;
                    let w_chunk =
                        unsafe { std::slice::from_raw_parts(pwk.get().add(s * rbk), rows * rbk) };
                    let o_chunk = unsafe { std::slice::from_raw_parts_mut(pok.get().add(s), rows) };
                    matvec_weight_chunk_q8_0(fk, w_chunk, qx_ref, o_chunk, &disp, pack_k)?;
                }
                if g_end > k_lim {
                    let s = g_start.saturating_sub(k_lim);
                    let e = g_end - k_lim;
                    let rows = e - s;
                    let w_chunk =
                        unsafe { std::slice::from_raw_parts(pwv.get().add(s * rbv), rows * rbv) };
                    let o_chunk = unsafe { std::slice::from_raw_parts_mut(pov.get().add(s), rows) };
                    matvec_weight_chunk_q8_0(fv, w_chunk, qx_ref, o_chunk, &disp, pack_v)?;
                }
                Ok(())
            })
        } else {
            matvec_weight_chunk_q8_0(
                wq.format,
                wq.bytes.as_bytes(),
                qx_slice,
                out_q,
                dispatcher,
                wq.vnni_packed,
            )?;
            matvec_weight_chunk_q8_0(
                wk.format,
                wk.bytes.as_bytes(),
                qx_slice,
                out_k,
                dispatcher,
                wk.vnni_packed,
            )?;
            matvec_weight_chunk_q8_0(
                wv.format,
                wv.bytes.as_bytes(),
                qx_slice,
                out_v,
                dispatcher,
                wv.vnni_packed,
            )
        }
    }

    /// Fused single-vector SwiGLU FFN projection: quantizes `input` ONCE into `ActQ8_0`, executes
    /// `gate = input * W_gate^T` and `up = input * W_up^T` inside ONE `parallel_for` barrier, and
    /// computes `out_gate[i] = silu(gate[i]) * up[i]` in-place while hot in L1d cache.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward_swiglu_vec(
        w_gate: &Self,
        w_up: &Self,
        input: &[f32],
        out_gate: &mut [f32],
        up_scratch: &mut [f32],
        dispatcher: &SimdDispatcher,
        executor: Option<&ParallelExecutor>,
    ) -> JxResult<()> {
        let in_f = w_gate.in_features;
        let out_f = w_gate.out_features;
        let can_fuse = dispatcher.supports_int8_avx2_gemv()
            && w_up.in_features == in_f
            && w_up.out_features == out_f
            && in_f.is_multiple_of(32)
            && input.len() == in_f
            && out_gate.len() == out_f
            && up_scratch.len() == out_f
            && Self::is_act_q8_0_format(w_gate.format)
            && Self::is_act_q8_0_format(w_up.format)
            && (!(w_gate.vnni_packed || w_up.vnni_packed) || out_f.is_multiple_of(16));

        if !can_fuse {
            w_gate.linear_forward(input, 1, out_gate, dispatcher, executor)?;
            w_up.linear_forward(input, 1, up_scratch, dispatcher, executor)?;
            crate::silu::silu_mul_inplace(&mut out_gate[..out_f], &up_scratch[..out_f]);
            return Ok(());
        }

        let num_blocks = in_f / 32;
        const STACK_CAP: usize = 512;
        let mut stack_buf = [ActQ8_0Block::default(); STACK_CAP];
        let mut heap_buf = Vec::new();
        let qx: &mut [ActQ8_0Block] = if num_blocks <= STACK_CAP {
            &mut stack_buf[..num_blocks]
        } else {
            heap_buf.resize(num_blocks, ActQ8_0Block::default());
            &mut heap_buf[..]
        };
        dispatcher.dispatch_quantize_act_q8_0_f32(input, qx)?;
        let qx_slice: &[ActQ8_0Block] = qx;
        let pack_g = w_gate.vnni_packed;
        let pack_u = w_up.vnni_packed;

        let use_parallel =
            executor.is_some_and(|e| e.num_workers() > 1) && 2 * out_f * in_f >= 131_072;

        if let (true, Some(exec)) = (use_parallel, executor) {
            let chunk = row_chunk(out_f, exec.num_workers(), pack_g || pack_u);
            let pqx = SendConstPtr(qx_slice.as_ptr());
            let pwg = SendConstPtr(w_gate.bytes.as_bytes().as_ptr());
            let pwu = SendConstPtr(w_up.bytes.as_bytes().as_ptr());
            let pog = SendMutPtr(out_gate.as_mut_ptr());
            let pou = SendMutPtr(up_scratch.as_mut_ptr());
            let fg = w_gate.format;
            let fu = w_up.format;
            let rbg = if pack_g {
                packed_row_stride(fg, w_gate.row_bytes)
            } else {
                w_gate.row_bytes
            };
            let rbu = if pack_u {
                packed_row_stride(fu, w_up.row_bytes)
            } else {
                w_up.row_bytes
            };
            let disp = dispatcher.clone();

            exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                let rows = o_end - o_start;
                // SAFETY: Disjoint row slices `[o_start..o_end)` across workers; joined before return.
                let qx_ref = unsafe { std::slice::from_raw_parts(pqx.get(), num_blocks) };
                let wg_chunk =
                    unsafe { std::slice::from_raw_parts(pwg.get().add(o_start * rbg), rows * rbg) };
                let wu_chunk =
                    unsafe { std::slice::from_raw_parts(pwu.get().add(o_start * rbu), rows * rbu) };
                let g_chunk =
                    unsafe { std::slice::from_raw_parts_mut(pog.get().add(o_start), rows) };
                let u_chunk =
                    unsafe { std::slice::from_raw_parts_mut(pou.get().add(o_start), rows) };
                matvec_weight_chunk_q8_0(fg, wg_chunk, qx_ref, g_chunk, &disp, pack_g)?;
                matvec_weight_chunk_q8_0(fu, wu_chunk, qx_ref, u_chunk, &disp, pack_u)?;
                crate::silu::silu_mul_inplace(g_chunk, u_chunk);
                Ok(())
            })
        } else {
            matvec_weight_chunk_q8_0(
                w_gate.format,
                w_gate.bytes.as_bytes(),
                qx_slice,
                out_gate,
                dispatcher,
                w_gate.vnni_packed,
            )?;
            matvec_weight_chunk_q8_0(
                w_up.format,
                w_up.bytes.as_bytes(),
                qx_slice,
                up_scratch,
                dispatcher,
                w_up.vnni_packed,
            )?;
            crate::silu::silu_mul_inplace(&mut out_gate[..out_f], &up_scratch[..out_f]);
            Ok(())
        }
    }

    #[inline]
    fn is_act_q8_0_format(fmt: WeightFormat) -> bool {
        matches!(
            fmt,
            WeightFormat::Q4_0
                | WeightFormat::Q8_0
                | WeightFormat::Q5_0
                | WeightFormat::Q5_1
                | WeightFormat::Q3K
                | WeightFormat::Q4K
                | WeightFormat::Q5K
                | WeightFormat::Q6K
        )
    }
}

/// Byte size of the VNNI packed layout for `format`, or `None` when the format/dimensions are
/// not packable. Mirrors the branch sizes in `into_vnni_packed`.
pub(crate) fn packed_matrix_bytes(
    format: WeightFormat,
    out_features: usize,
    in_features: usize,
) -> Option<usize> {
    if !out_features.is_multiple_of(16) {
        return None;
    }
    let groups = out_features / 16;
    match format {
        WeightFormat::Q4_0 if in_features.is_multiple_of(32) => {
            Some(groups * (in_features / 32) * 288)
        }
        WeightFormat::Q5_0 if in_features.is_multiple_of(32) => {
            Some(groups * (in_features / 32) * 352)
        }
        WeightFormat::Q5_1 if in_features.is_multiple_of(32) => {
            Some(groups * (in_features / 32) * 384)
        }
        WeightFormat::Q8_0 if in_features.is_multiple_of(32) => {
            Some(groups * (in_features / 32) * 544)
        }
        WeightFormat::Q3K if in_features.is_multiple_of(256) => {
            Some(groups * (in_features / 256) * 1824)
        }
        WeightFormat::Q4K if in_features.is_multiple_of(256) => {
            Some(groups * (in_features / 256) * 2368)
        }
        WeightFormat::Q5K if in_features.is_multiple_of(256) => {
            Some(groups * (in_features / 256) * 2880)
        }
        WeightFormat::Q6K if in_features.is_multiple_of(256) => {
            Some(groups * (in_features / 256) * 3360)
        }
        _ => None,
    }
}

/// Stable on-disk code for a packed weight format.
pub(crate) fn format_cache_code(format: WeightFormat) -> u8 {
    match format {
        WeightFormat::Q4_0 => 1,
        WeightFormat::Q5_0 => 2,
        WeightFormat::Q8_0 => 3,
        WeightFormat::Q4K => 4,
        WeightFormat::Q6K => 5,
        WeightFormat::F32 => 6,
        WeightFormat::F16 => 7,
        WeightFormat::BF16 => 8,
        WeightFormat::Q4_1 => 9,
        WeightFormat::Q5_1 => 10,
        WeightFormat::Q3K => 11,
        WeightFormat::Q5K => 12,
    }
}

/// Inverse of [`format_cache_code`].
pub(crate) fn format_from_cache_code(code: u8) -> Option<WeightFormat> {
    Some(match code {
        1 => WeightFormat::Q4_0,
        2 => WeightFormat::Q5_0,
        3 => WeightFormat::Q8_0,
        4 => WeightFormat::Q4K,
        5 => WeightFormat::Q6K,
        6 => WeightFormat::F32,
        7 => WeightFormat::F16,
        8 => WeightFormat::BF16,
        9 => WeightFormat::Q4_1,
        10 => WeightFormat::Q5_1,
        11 => WeightFormat::Q3K,
        12 => WeightFormat::Q5K,
        _ => return None,
    })
}

/// Byte stride between consecutive rows of a packed matrix. Q4_0/Q5_0/Q5_1/Q8_0 keep the unpacked
/// byte count; Q3_K/Q4_K/Q5_K grow by 64 bytes per 16-row group (1824 vs 1760, 2368 vs 2304,
/// 2880 vs 2816).
#[inline]
fn packed_row_stride(fmt: WeightFormat, row_bytes: usize) -> usize {
    match fmt {
        WeightFormat::Q3K if row_bytes.is_multiple_of(110) => (row_bytes / 110) * 114,
        WeightFormat::Q4K if row_bytes.is_multiple_of(144) => (row_bytes / 144) * 148,
        WeightFormat::Q5K if row_bytes.is_multiple_of(176) => (row_bytes / 176) * 180,
        _ => row_bytes,
    }
}

/// Splits `total_rows` across workers; packed rows-in-lanes weights group 16 rows per block, so
/// packed paths round chunk boundaries up to a multiple of 16.
#[inline]
fn row_chunk(total_rows: usize, num_workers: usize, vnni_packed: bool) -> usize {
    let base = total_rows.div_ceil(num_workers.max(1)).max(32);
    if vnni_packed {
        base.next_multiple_of(16)
    } else {
        base
    }
}

fn matvec_weight_chunk_q8_0(
    fmt: WeightFormat,
    w_chunk: &[u8],
    qx: &[ActQ8_0Block],
    out: &mut [f32],
    dispatcher: &SimdDispatcher,
    vnni_packed: bool,
) -> JxResult<()> {
    match fmt {
        WeightFormat::Q4_0 if vnni_packed => {
            dispatcher.dispatch_matvec_q4_0_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q5_0 if vnni_packed => {
            dispatcher.dispatch_matvec_q5_0_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q5_1 if vnni_packed => {
            dispatcher.dispatch_matvec_q5_1_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q8_0 if vnni_packed => {
            dispatcher.dispatch_matvec_q8_0_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q4K if vnni_packed => {
            dispatcher.dispatch_matvec_q4_k_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q5K if vnni_packed => {
            dispatcher.dispatch_matvec_q5_k_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q3K if vnni_packed => {
            dispatcher.dispatch_matvec_q3_k_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q6K if vnni_packed => {
            dispatcher.dispatch_matvec_q6_k_q8_0_vnni_packed(w_chunk, qx, out)
        }
        WeightFormat::Q4_0 => dispatcher.dispatch_matvec_q4_0_q8_0(w_chunk, qx, out),
        WeightFormat::Q8_0 => dispatcher.dispatch_matvec_q8_0_q8_0(w_chunk, qx, out),
        WeightFormat::Q5_0 => dispatcher.dispatch_matvec_q5_0_q8_0(w_chunk, qx, out),
        WeightFormat::Q5_1 => dispatcher.dispatch_matvec_q5_1_q8_0(w_chunk, qx, out),
        WeightFormat::Q3K => dispatcher.dispatch_matvec_q3_k_q8_0(w_chunk, qx, out),
        WeightFormat::Q4K => dispatcher.dispatch_matvec_q4_k_q8_0(w_chunk, qx, out),
        WeightFormat::Q5K => dispatcher.dispatch_matvec_q5_k_q8_0(w_chunk, qx, out),
        WeightFormat::Q6K => dispatcher.dispatch_matvec_q6_k_q8_0(w_chunk, qx, out),
        other => Err(JxError::Unsupported(format!(
            "ActQ8_0 integer GEMV is not defined for weight format {other}"
        ))),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn matmul_weight_chunk_q8_0(
    fmt: WeightFormat,
    w_chunk: &[u8],
    qx: &[ActQ8_0Block],
    out: &mut [f32],
    seq_len: usize,
    out_rows: usize,
    in_cols: usize,
    dispatcher: &SimdDispatcher,
    vnni_packed: bool,
) -> JxResult<()> {
    match fmt {
        WeightFormat::Q4_0 if vnni_packed => dispatcher
            .dispatch_matmul_q4_0_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q5_0 if vnni_packed => dispatcher
            .dispatch_matmul_q5_0_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q5_1 if vnni_packed => dispatcher
            .dispatch_matmul_q5_1_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q8_0 if vnni_packed => dispatcher
            .dispatch_matmul_q8_0_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q4K if vnni_packed => dispatcher
            .dispatch_matmul_q4_k_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q5K if vnni_packed => dispatcher
            .dispatch_matmul_q5_k_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q3K if vnni_packed => dispatcher
            .dispatch_matmul_q3_k_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q6K if vnni_packed => dispatcher
            .dispatch_matmul_q6_k_q8_0_vnni_packed(w_chunk, qx, out, seq_len, out_rows, in_cols),
        WeightFormat::Q4_0 => {
            dispatcher.dispatch_matmul_q4_0_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q8_0 => {
            dispatcher.dispatch_matmul_q8_0_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q5_0 => {
            dispatcher.dispatch_matmul_q5_0_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q5_1 => {
            dispatcher.dispatch_matmul_q5_1_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q3K => {
            dispatcher.dispatch_matmul_q3_k_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q4K => {
            dispatcher.dispatch_matmul_q4_k_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q5K => {
            dispatcher.dispatch_matmul_q5_k_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        WeightFormat::Q6K => {
            dispatcher.dispatch_matmul_q6_k_q8_0(w_chunk, qx, out, seq_len, out_rows, in_cols)
        }
        other => Err(JxError::Unsupported(format!(
            "ActQ8_0 batched integer GEMM is not defined for weight format {other}"
        ))),
    }
}

#[inline]
fn matvec_weight_chunk(
    fmt: WeightFormat,
    w_chunk: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    dispatcher: &SimdDispatcher,
) -> JxResult<()> {
    match fmt {
        WeightFormat::F32 => {
            if (w_chunk.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                // SAFETY: 4-byte aligned and `w_chunk.len() == out.len() * x.len() * 4`.
                let wf = unsafe {
                    std::slice::from_raw_parts(w_chunk.as_ptr() as *const f32, out.len() * x.len())
                };
                dispatcher.dispatch_matvec_f32(wf, x, out)
            } else {
                for (o, dst) in out.iter_mut().enumerate() {
                    let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                    *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
                }
                Ok(())
            }
        }
        WeightFormat::F16 => {
            if (w_chunk.as_ptr() as usize).is_multiple_of(2) {
                dispatcher.dispatch_matvec_f16_f32(w_chunk, x, out)
            } else {
                for (o, dst) in out.iter_mut().enumerate() {
                    let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                    *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
                }
                Ok(())
            }
        }
        WeightFormat::Q8_0 => dispatcher.dispatch_matvec_q8_0_f32(w_chunk, x, out),
        WeightFormat::Q4_0 => dispatcher.dispatch_matvec_q4_0_f32(w_chunk, x, out),
        WeightFormat::Q4_1 => dispatcher.dispatch_matvec_q4_1_f32(w_chunk, x, out),
        WeightFormat::Q5_0 => dispatcher.dispatch_matvec_q5_0_f32(w_chunk, x, out),
        WeightFormat::Q5_1 => dispatcher.dispatch_matvec_q5_1_f32(w_chunk, x, out),
        WeightFormat::Q3K => dispatcher.dispatch_matvec_q3_k_f32(w_chunk, x, out),
        WeightFormat::Q4K => dispatcher.dispatch_matvec_q4_k_f32(w_chunk, x, out),
        WeightFormat::Q5K => dispatcher.dispatch_matvec_q5_k_f32(w_chunk, x, out),
        WeightFormat::Q6K => dispatcher.dispatch_matvec_q6_k_f32(w_chunk, x, out),
        WeightFormat::BF16 => {
            for (o, dst) in out.iter_mut().enumerate() {
                let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
            }
            Ok(())
        }
    }
}

#[inline]
fn dot_weight_row(
    fmt: WeightFormat,
    w_row: &[u8],
    x: &[f32],
    dispatcher: &SimdDispatcher,
) -> JxResult<f32> {
    match fmt {
        WeightFormat::F32 => {
            if (w_row.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                // SAFETY: 4-byte aligned and `w_row.len() == x.len() * 4`.
                let wf =
                    unsafe { std::slice::from_raw_parts(w_row.as_ptr() as *const f32, x.len()) };
                dispatcher.dispatch_dot(x, wf)
            } else {
                let mut acc = 0.0f64;
                for (i, chunk) in w_row.chunks_exact(4).enumerate() {
                    let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    acc += (w as f64) * (x[i] as f64);
                }
                Ok(acc as f32)
            }
        }
        WeightFormat::F16 => {
            let mut acc = 0.0f64;
            for (i, chunk) in w_row.chunks_exact(2).enumerate() {
                let w = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                acc += (w as f64) * (x[i] as f64);
            }
            Ok(acc as f32)
        }
        WeightFormat::BF16 => {
            let mut acc = 0.0f64;
            for (i, chunk) in w_row.chunks_exact(2).enumerate() {
                let w = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                acc += (w as f64) * (x[i] as f64);
            }
            Ok(acc as f32)
        }
        WeightFormat::Q8_0 => dispatcher.dispatch_dot_q8_0_f32(w_row, x),
        WeightFormat::Q4_0 => dispatcher.dispatch_dot_q4_0_f32(w_row, x),
        WeightFormat::Q4_1 => Ok(dot_q4_1_f32(w_row, x)),
        WeightFormat::Q5_0 => {
            let mut single = [0.0f32; 1];
            dispatcher.dispatch_matvec_q5_0_f32(w_row, x, &mut single)?;
            Ok(single[0])
        }
        WeightFormat::Q5_1 => {
            let mut single = [0.0f32; 1];
            dispatcher.dispatch_matvec_q5_1_f32(w_row, x, &mut single)?;
            Ok(single[0])
        }
        WeightFormat::Q3K => {
            let mut single = [0.0f32; 1];
            dispatcher.dispatch_matvec_q3_k_f32(w_row, x, &mut single)?;
            Ok(single[0])
        }
        WeightFormat::Q4K => {
            let mut single = [0.0f32; 1];
            dispatcher.dispatch_matvec_q4_k_f32(w_row, x, &mut single)?;
            Ok(single[0])
        }
        WeightFormat::Q5K => {
            let mut single = [0.0f32; 1];
            dispatcher.dispatch_matvec_q5_k_f32(w_row, x, &mut single)?;
            Ok(single[0])
        }
        WeightFormat::Q6K => Ok(dot_q6_k_f32(w_row, x)),
    }
}

/// Dequantizes a single row of raw GGML tensor bytes into `dst`.
/// zmm dword lane -> output row inside a 16-row packed group (self-inverse).
const PACKED_LANE_ROW: [usize; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15];

/// Splits `groups` 16-row groups across host threads for large repacks. `out` grows by a fixed
/// number of bytes per group for every layout, so each thread gets a disjoint slice.
fn parallel_row_groups(
    total_bytes: usize,
    groups: usize,
    out: &mut [u8],
    f: impl Fn(&mut [u8], usize, usize) + Sync,
) {
    let threads = if total_bytes >= (1 << 20) {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
    } else {
        1
    };
    if threads <= 1 || groups < 2 {
        f(out, 0, groups);
        return;
    }
    let group_bytes = out.len() / groups;
    let per = groups.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut lo = 0usize;
        for part in out.chunks_mut(per * group_bytes) {
            let hi = (lo + per).min(groups);
            if lo >= hi {
                break;
            }
            let f_ref = &f;
            scope.spawn(move || f_ref(part, lo, hi));
            lo = hi;
        }
    });
}

#[inline]
fn pack_nibble_pair(lo: u8, hi: u8) -> (u8, u8) {
    ((lo & 0x0F) | ((hi & 0x0F) << 4), (lo >> 4) | (hi & 0xF0))
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q4_0 blocks into the packed layout.
fn repack_q4_0_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    bpr: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * bpr * 288;
        for b in 0..bpr {
            let block_off = b * 18;
            let dst_blk = &mut dst[group_dst + b * 288..group_dst + (b + 1) * 288];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let s = row_base + r * row_bytes + block_off;
                dst_blk[256 + lane * 2..256 + lane * 2 + 2].copy_from_slice(&src[s..s + 2]);
            }
            let chunks = &mut dst_blk[..256];
            for r in 0..16usize {
                let qs = &src[row_base + r * row_bytes + block_off + 2..][..16];
                for c in 0..4usize {
                    let (a, h) = pack_nibble_pair(qs[4 * c], qs[4 * c + 1]);
                    let (b2, h2) = pack_nibble_pair(qs[4 * c + 2], qs[4 * c + 3]);
                    chunks[c * 32 + r * 2] = a;
                    chunks[c * 32 + r * 2 + 1] = b2;
                    chunks[(c + 4) * 32 + r * 2] = h;
                    chunks[(c + 4) * 32 + r * 2 + 1] = h2;
                }
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q5_0 blocks into the packed layout.
fn repack_q5_0_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    bpr: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * bpr * 352;
        for b in 0..bpr {
            let block_off = b * 22;
            let dst_blk = &mut dst[group_dst + b * 352..group_dst + (b + 1) * 352];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let s = row_base + r * row_bytes + block_off;
                dst_blk[320 + lane * 2..320 + lane * 2 + 2].copy_from_slice(&src[s..s + 2]);
            }
            let chunks = &mut dst_blk[..256];
            for r in 0..16usize {
                let qs = &src[row_base + r * row_bytes + block_off + 6..][..16];
                for c in 0..4usize {
                    let (a, h) = pack_nibble_pair(qs[4 * c], qs[4 * c + 1]);
                    let (b2, h2) = pack_nibble_pair(qs[4 * c + 2], qs[4 * c + 3]);
                    chunks[c * 32 + r * 2] = a;
                    chunks[c * 32 + r * 2 + 1] = b2;
                    chunks[(c + 4) * 32 + r * 2] = h;
                    chunks[(c + 4) * 32 + r * 2 + 1] = h2;
                }
            }
            let mut masks = [0u64; 8];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let qh = &src[row_base + r * row_bytes + block_off + 2..][..4];
                for (c, mask) in masks.iter_mut().enumerate() {
                    for k in 0..4usize {
                        let w = c * 4 + k;
                        let bit = ((qh[w / 8] >> (w % 8)) & 1) as u64;
                        *mask |= bit << (4 * lane + k);
                    }
                }
            }
            for (c, mask) in masks.iter().enumerate() {
                dst_blk[256 + c * 8..256 + c * 8 + 8].copy_from_slice(&mask.to_le_bytes());
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q5_1 blocks into the packed layout.
fn repack_q5_1_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    bpr: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * bpr * 384;
        for b in 0..bpr {
            let block_off = b * 24;
            let dst_blk = &mut dst[group_dst + b * 384..group_dst + (b + 1) * 384];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let s = row_base + r * row_bytes + block_off;
                dst_blk[320 + lane * 2..320 + lane * 2 + 2].copy_from_slice(&src[s..s + 2]);
                dst_blk[352 + lane * 2..352 + lane * 2 + 2].copy_from_slice(&src[s + 2..s + 4]);
            }
            let chunks = &mut dst_blk[..256];
            for r in 0..16usize {
                let qs = &src[row_base + r * row_bytes + block_off + 8..][..16];
                for c in 0..4usize {
                    let (a, h) = pack_nibble_pair(qs[4 * c], qs[4 * c + 1]);
                    let (b2, h2) = pack_nibble_pair(qs[4 * c + 2], qs[4 * c + 3]);
                    chunks[c * 32 + r * 2] = a;
                    chunks[c * 32 + r * 2 + 1] = b2;
                    chunks[(c + 4) * 32 + r * 2] = h;
                    chunks[(c + 4) * 32 + r * 2 + 1] = h2;
                }
            }
            let mut masks = [0u64; 8];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let qh = &src[row_base + r * row_bytes + block_off + 4..][..4];
                for (c, mask) in masks.iter_mut().enumerate() {
                    for k in 0..4usize {
                        let w = c * 4 + k;
                        let bit = ((qh[w / 8] >> (w % 8)) & 1) as u64;
                        *mask |= bit << (4 * lane + k);
                    }
                }
            }
            for (c, mask) in masks.iter().enumerate() {
                dst_blk[256 + c * 8..256 + c * 8 + 8].copy_from_slice(&mask.to_le_bytes());
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q8_0 blocks into the packed layout.
fn repack_q8_0_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    bpr: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * bpr * 544;
        for b in 0..bpr {
            let block_off = b * 34;
            let dst_blk = &mut dst[group_dst + b * 544..group_dst + (b + 1) * 544];
            for r in 0..16usize {
                let s = row_base + r * row_bytes + block_off;
                dst_blk[512 + r * 2..512 + r * 2 + 2].copy_from_slice(&src[s..s + 2]);
            }
            let chunks = &mut dst_blk[..512];
            for r in 0..16usize {
                let qs = &src[row_base + r * row_bytes + block_off + 2..][..32];
                for c in 0..8usize {
                    for k in 0..4usize {
                        chunks[c * 64 + r * 4 + k] = qs[c * 4 + k] ^ 0x80;
                    }
                }
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q4_K super-blocks into the packed layout.
fn repack_q4_k_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    superblocks_per_row: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * superblocks_per_row * 2368;
        for sb in 0..superblocks_per_row {
            let sb_off = sb * 144;
            let dst_blk = &mut dst[group_dst + sb * 2368..group_dst + (sb + 1) * 2368];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let s = row_base + r * row_bytes + sb_off;
                dst_blk[2048 + lane * 2..2048 + lane * 2 + 2].copy_from_slice(&src[s..s + 2]);
                dst_blk[2080 + lane * 2..2080 + lane * 2 + 2].copy_from_slice(&src[s + 2..s + 4]);
                let scales = &src[s + 4..s + 16];
                for j in 0..8usize {
                    let (sc, mn) = q4_k_scale_min(j, scales);
                    dst_blk[2112 + j * 16 + lane] = sc;
                    dst_blk[2240 + j * 16 + lane] = mn;
                }
            }
            let chunks = &mut dst_blk[..2048];
            for r in 0..16usize {
                let s = row_base + r * row_bytes + sb_off;
                let qs = &src[s + 16..s + 144];
                for sub in 0..8usize {
                    let seg = &qs[(sub / 2) * 32..(sub / 2 + 1) * 32];
                    let odd = (sub & 1) == 1;
                    for c in 0..8usize {
                        let (b0, b1) = if odd {
                            (
                                (seg[4 * c] >> 4) | (seg[4 * c + 1] & 0xF0),
                                (seg[4 * c + 2] >> 4) | (seg[4 * c + 3] & 0xF0),
                            )
                        } else {
                            (
                                (seg[4 * c] & 0x0F) | ((seg[4 * c + 1] & 0x0F) << 4),
                                (seg[4 * c + 2] & 0x0F) | ((seg[4 * c + 3] & 0x0F) << 4),
                            )
                        };
                        let off = (sub * 8 + c) * 32 + r * 2;
                        chunks[off] = b0;
                        chunks[off + 1] = b1;
                    }
                }
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q6_K super-blocks into the packed layout.
fn repack_q6_k_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    superblocks_per_row: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * superblocks_per_row * 3360;
        for sb in 0..superblocks_per_row {
            let sb_off = sb * 210;
            let out = &mut dst[group_dst + sb * 3360..group_dst + (sb + 1) * 3360];
            for (lane, &r) in PACKED_LANE_ROW.iter().enumerate() {
                let rp = &src[row_base + r * row_bytes + sb_off..][..210];
                out[3328 + lane * 2..3328 + lane * 2 + 2].copy_from_slice(&rp[208..210]);
                for g in 0..8usize {
                    let n_half = g / 4;
                    let blk32 = g % 4;
                    let sc_base = 192 + n_half * 8 + blk32 * 2;
                    let gp = &mut out[g * 416..(g + 1) * 416];
                    gp[384 + lane] = rp[sc_base];
                    gp[400 + lane] = rp[sc_base + 1];
                    let qh = &rp[128 + n_half * 32..][..32];
                    let shift = blk32 * 2;
                    for c in 0..8usize {
                        let mut mask = 0u8;
                        for k in 0..4usize {
                            let l = c * 4 + k;
                            mask |= ((qh[l] >> shift) & 3) << (k * 2);
                        }
                        gp[256 + c * 16 + lane] = mask;
                    }
                }
            }
            for g in 0..8usize {
                let n_half = g / 4;
                let blk32 = g % 4;
                let ql_off = n_half * 64 + if (blk32 & 1) == 0 { 0 } else { 32 };
                let high = blk32 >= 2;
                let gp = &mut out[g * 416..(g + 1) * 416];
                for r in 0..16usize {
                    let ql = &src[row_base + r * row_bytes + sb_off + ql_off..][..32];
                    for c in 0..8usize {
                        let mut w = [0u8; 4];
                        for (k, slot) in w.iter_mut().enumerate() {
                            let b = ql[4 * c + k];
                            *slot = if high { b >> 4 } else { b & 0x0F };
                        }
                        gp[c * 32 + r * 2] = w[0] | (w[1] << 4);
                        gp[c * 32 + r * 2 + 1] = w[2] | (w[3] << 4);
                    }
                }
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q5_K super-blocks into the packed layout.
fn repack_q5_k_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    superblocks_per_row: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * superblocks_per_row * 2880;
        for sb in 0..superblocks_per_row {
            let sb_off = sb * 176;
            let out = &mut dst[group_dst + sb * 2880..group_dst + (sb + 1) * 2880];
            for lane in 0..16usize {
                let r = PACKED_LANE_ROW[lane];
                let rp = &src[row_base + r * row_bytes + sb_off..][..176];
                out[2560 + lane * 2..2560 + lane * 2 + 2].copy_from_slice(&rp[0..2]);
                out[2592 + lane * 2..2592 + lane * 2 + 2].copy_from_slice(&rp[2..4]);
                let scales = &rp[4..16];
                for j in 0..8usize {
                    let (sc, mn) = q4_k_scale_min(j, scales);
                    out[2624 + j * 16 + lane] = sc;
                    out[2752 + j * 16 + lane] = mn;
                }
            }
            for c in 0..8usize {
                for lane in 0..16usize {
                    let r = PACKED_LANE_ROW[lane];
                    let qh = &src[row_base + r * row_bytes + sb_off + 16..][..32];
                    out[2048 + c * 64 + lane * 4..2048 + c * 64 + lane * 4 + 4]
                        .copy_from_slice(&qh[c * 4..c * 4 + 4]);
                }
            }
            for sub in 0..8usize {
                let ql_off = 48 + (sub / 2) * 32;
                let high = (sub & 1) == 1;
                let out_sub = &mut out[sub * 256..(sub + 1) * 256];
                for r in 0..16usize {
                    let qs = &src[row_base + r * row_bytes + sb_off + ql_off..][..32];
                    for c in 0..8usize {
                        let mut w = [0u8; 4];
                        for (k, slot) in w.iter_mut().enumerate() {
                            let b = qs[4 * c + k];
                            *slot = if high { b >> 4 } else { b & 0x0F };
                        }
                        out_sub[c * 32 + r * 2] = w[0] | (w[1] << 4);
                        out_sub[c * 32 + r * 2 + 1] = w[2] | (w[3] << 4);
                    }
                }
            }
        }
    }
}

/// Repacks `rg_lo..rg_hi` 16-row groups of Q3_K super-blocks into the packed layout.
fn repack_q3_k_range(
    src: &[u8],
    dst: &mut [u8],
    row_bytes: usize,
    superblocks_per_row: usize,
    rg_lo: usize,
    rg_hi: usize,
) {
    for rg in rg_lo..rg_hi {
        let row_base = rg * 16 * row_bytes;
        let group_dst = (rg - rg_lo) * superblocks_per_row * 1824;
        for sb in 0..superblocks_per_row {
            let sb_off = sb * 110;
            let out = &mut dst[group_dst + sb * 1824..group_dst + (sb + 1) * 1824];
            for lane in 0..16usize {
                let r = PACKED_LANE_ROW[lane];
                let rp = &src[row_base + r * row_bytes + sb_off..][..110];
                out[1792 + lane * 2..1792 + lane * 2 + 2].copy_from_slice(&rp[108..110]);
                let sc = q3_k_decode_scales(&rp[96..108]);
                for s in 0..16usize {
                    out[1536 + s * 16 + lane] = sc[s] as u8;
                }
            }
            for nh in 0..2usize {
                for bhalf in 0..2usize {
                    for c in 0..4usize {
                        let qs_dst = nh * 512 + bhalf * 256 + c * 64;
                        let hm_dst = 1024 + bhalf * 256 + c * 64;
                        let qs_off = 32 + nh * 32 + bhalf * 16 + c * 4;
                        let hm_off = bhalf * 16 + c * 4;
                        for lane in 0..16usize {
                            let r = PACKED_LANE_ROW[lane];
                            let rp = &src[row_base + r * row_bytes + sb_off..][..110];
                            out[qs_dst + lane * 4..qs_dst + lane * 4 + 4]
                                .copy_from_slice(&rp[qs_off..qs_off + 4]);
                            out[hm_dst + lane * 4..hm_dst + lane * 4 + 4]
                                .copy_from_slice(&rp[hm_off..hm_off + 4]);
                        }
                    }
                }
            }
        }
    }
}

fn q3_k_decode_scales(scales: &[u8]) -> [i8; 16] {
    let mut aux = [
        u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]),
        u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]),
        u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]),
        0u32,
    ];
    let tmp = aux[2];
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut sc = [0i8; 16];
    for i in 0..4 {
        let bytes = aux[i].to_le_bytes();
        for j in 0..4 {
            sc[i * 4 + j] = (bytes[j] as i32 - 32) as i8;
        }
    }
    sc
}

#[inline]
fn q4_k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes one row of any VNNI-packed matrix format to FP32.
fn dequantize_row_vnni_packed(
    fmt: WeightFormat,
    raw: &[u8],
    row_idx: usize,
    in_features: usize,
    dst: &mut [f32],
) {
    let rg = row_idx / 16;
    let r = row_idx % 16;
    let lane = PACKED_LANE_ROW[r];
    match fmt {
        WeightFormat::Q4_0 => {
            let bpr = in_features / 32;
            for b in 0..bpr {
                let blk = &raw[(rg * bpr + b) * 288..(rg * bpr + b + 1) * 288];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[256 + lane * 2],
                    blk[256 + lane * 2 + 1],
                ]));
                for c in 0..8usize {
                    let p0 = blk[c * 32 + r * 2];
                    let p1 = blk[c * 32 + r * 2 + 1];
                    for (k, v) in [p0 & 0x0F, p0 >> 4, p1 & 0x0F, p1 >> 4].iter().enumerate() {
                        dst[b * 32 + c * 4 + k] = (*v as f32 - 8.0) * d;
                    }
                }
            }
        }
        WeightFormat::Q5_0 => {
            let bpr = in_features / 32;
            for b in 0..bpr {
                let blk = &raw[(rg * bpr + b) * 352..(rg * bpr + b + 1) * 352];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[320 + lane * 2],
                    blk[320 + lane * 2 + 1],
                ]));
                for c in 0..8usize {
                    let p0 = blk[c * 32 + r * 2];
                    let p1 = blk[c * 32 + r * 2 + 1];
                    let mask = u64::from_le_bytes(
                        blk[256 + c * 8..256 + c * 8 + 8]
                            .try_into()
                            .expect("8 bytes"),
                    );
                    for (k, v) in [p0 & 0x0F, p0 >> 4, p1 & 0x0F, p1 >> 4].iter().enumerate() {
                        let hi = ((mask >> (4 * lane + k)) & 1) as u32;
                        let q = *v as u32 + 16 * hi;
                        dst[b * 32 + c * 4 + k] = (q as f32 - 16.0) * d;
                    }
                }
            }
        }
        WeightFormat::Q5_1 => {
            let bpr = in_features / 32;
            for b in 0..bpr {
                let blk = &raw[(rg * bpr + b) * 384..(rg * bpr + b + 1) * 384];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[320 + lane * 2],
                    blk[320 + lane * 2 + 1],
                ]));
                let m = f16_to_f32(u16::from_le_bytes([
                    blk[352 + lane * 2],
                    blk[352 + lane * 2 + 1],
                ]));
                for c in 0..8usize {
                    let p0 = blk[c * 32 + r * 2];
                    let p1 = blk[c * 32 + r * 2 + 1];
                    let mask = u64::from_le_bytes(
                        blk[256 + c * 8..256 + c * 8 + 8]
                            .try_into()
                            .expect("8 bytes"),
                    );
                    for (k, v) in [p0 & 0x0F, p0 >> 4, p1 & 0x0F, p1 >> 4].iter().enumerate() {
                        let hi = ((mask >> (4 * lane + k)) & 1) as u32;
                        let q = *v as u32 + 16 * hi;
                        dst[b * 32 + c * 4 + k] = q as f32 * d + m;
                    }
                }
            }
        }
        WeightFormat::Q8_0 => {
            let bpr = in_features / 32;
            let _ = lane;
            for b in 0..bpr {
                let blk = &raw[(rg * bpr + b) * 544..(rg * bpr + b + 1) * 544];
                let d = f16_to_f32(u16::from_le_bytes([blk[512 + r * 2], blk[512 + r * 2 + 1]]));
                for c in 0..8usize {
                    for k in 0..4usize {
                        let v = (blk[c * 64 + r * 4 + k] ^ 0x80) as i8;
                        dst[b * 32 + c * 4 + k] = v as f32 * d;
                    }
                }
            }
        }
        WeightFormat::Q4K => {
            let sbpr = in_features / 256;
            for sb in 0..sbpr {
                let blk = &raw[(rg * sbpr + sb) * 2368..(rg * sbpr + sb + 1) * 2368];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[2048 + lane * 2],
                    blk[2048 + lane * 2 + 1],
                ]));
                let dmin = f16_to_f32(u16::from_le_bytes([
                    blk[2080 + lane * 2],
                    blk[2080 + lane * 2 + 1],
                ]));
                for sub in 0..8usize {
                    let sc = blk[2112 + sub * 16 + lane] as f32;
                    let mn = blk[2240 + sub * 16 + lane] as f32;
                    for c in 0..8usize {
                        let p0 = blk[(sub * 8 + c) * 32 + r * 2];
                        let p1 = blk[(sub * 8 + c) * 32 + r * 2 + 1];
                        for (k, v) in [p0 & 0x0F, p0 >> 4, p1 & 0x0F, p1 >> 4].iter().enumerate() {
                            dst[sb * 256 + sub * 32 + c * 4 + k] = d * sc * (*v as f32) - dmin * mn;
                        }
                    }
                }
            }
        }
        WeightFormat::Q5K => {
            let sbpr = in_features / 256;
            for sb in 0..sbpr {
                let blk = &raw[(rg * sbpr + sb) * 2880..(rg * sbpr + sb + 1) * 2880];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[2560 + lane * 2],
                    blk[2560 + lane * 2 + 1],
                ]));
                let dmin = f16_to_f32(u16::from_le_bytes([
                    blk[2592 + lane * 2],
                    blk[2592 + lane * 2 + 1],
                ]));
                for sub in 0..8usize {
                    let sc = blk[2624 + sub * 16 + lane] as f32;
                    let mn = blk[2752 + sub * 16 + lane] as f32;
                    for c in 0..8usize {
                        let p0 = blk[sub * 256 + c * 32 + r * 2];
                        let p1 = blk[sub * 256 + c * 32 + r * 2 + 1];
                        for (k, low) in [p0 & 0x0F, p0 >> 4, p1 & 0x0F, p1 >> 4].iter().enumerate()
                        {
                            let high = ((blk[2048 + c * 64 + lane * 4 + k] >> sub) & 1) as u32;
                            let q = (*low as u32) | (high << 4);
                            dst[sb * 256 + sub * 32 + c * 4 + k] = d * sc * q as f32 - dmin * mn;
                        }
                    }
                }
            }
        }
        WeightFormat::Q3K => {
            let sbpr = in_features / 256;
            for sb in 0..sbpr {
                let blk = &raw[(rg * sbpr + sb) * 1824..(rg * sbpr + sb + 1) * 1824];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[1792 + lane * 2],
                    blk[1792 + lane * 2 + 1],
                ]));
                for s in 0..16usize {
                    let nh = s / 8;
                    let j = (s % 8) / 2;
                    let bhalf = s & 1;
                    let sc = blk[1536 + s * 16 + lane] as i8 as f32;
                    for w in 0..16usize {
                        let c = w / 4;
                        let kbyte = w % 4;
                        let qb = blk[nh * 512 + bhalf * 256 + c * 64 + lane * 4 + kbyte];
                        let hb = blk[1024 + bhalf * 256 + c * 64 + lane * 4 + kbyte];
                        let q2 = ((qb >> (2 * j)) & 3) as i32;
                        let mbit = (nh * 4 + j) as u32;
                        let qv = q2 - if (hb & (1u8 << mbit)) != 0 { 0 } else { 4 };
                        dst[sb * 256 + s * 16 + w] = d * sc * qv as f32;
                    }
                }
            }
        }
        WeightFormat::Q6K => {
            let sbpr = in_features / 256;
            for sb in 0..sbpr {
                let blk = &raw[(rg * sbpr + sb) * 3360..(rg * sbpr + sb + 1) * 3360];
                let d = f16_to_f32(u16::from_le_bytes([
                    blk[3328 + lane * 2],
                    blk[3328 + lane * 2 + 1],
                ]));
                for g in 0..8usize {
                    let gp = &blk[g * 416..(g + 1) * 416];
                    for sub in 0..2usize {
                        let sc = gp[384 + sub * 16 + lane] as i8 as f32;
                        for idx in 0..16usize {
                            let l = sub * 16 + idx;
                            let c = l / 4;
                            let k = l % 4;
                            let p0 = gp[c * 32 + r * 2];
                            let p1 = gp[c * 32 + r * 2 + 1];
                            let low = match k {
                                0 => p0 & 0x0F,
                                1 => p0 >> 4,
                                2 => p1 & 0x0F,
                                _ => p1 >> 4,
                            };
                            let mask = gp[256 + c * 16 + lane];
                            let high2 = (mask >> (2 * k)) & 3;
                            let q = (low | (high2 << 4)) as i32 - 32;
                            dst[sb * 256 + g * 32 + l] = d * sc * q as f32;
                        }
                    }
                }
            }
        }
        _ => dst.fill(0.0),
    }
}

pub(crate) fn dequantize_row_bytes(fmt: WeightFormat, row: &[u8], dst: &mut [f32]) {
    match fmt {
        WeightFormat::F32 => {
            for (d, c) in dst.iter_mut().zip(row.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        WeightFormat::F16 => {
            for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                *d = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        WeightFormat::BF16 => {
            for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                *d = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        WeightFormat::Q8_0 => {
            for (b, blk) in row.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..32 {
                    out[i] = (blk[2 + i] as i8 as f32) * d;
                }
            }
        }
        WeightFormat::Q4_0 => {
            for (b, blk) in row.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..16 {
                    let byte = blk[2 + i];
                    let q0 = ((byte & 0x0f) as i32) - 8;
                    let q1 = ((byte >> 4) as i32) - 8;
                    out[i] = (q0 as f32) * d;
                    out[i + 16] = (q1 as f32) * d;
                }
            }
        }
        WeightFormat::Q4_1 => {
            for (b, blk) in row.chunks_exact(20).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..16 {
                    let byte = blk[4 + i];
                    out[i] = ((byte & 0x0f) as f32) * d + m;
                    out[i + 16] = ((byte >> 4) as f32) * d + m;
                }
            }
        }
        WeightFormat::Q5_0 => {
            for (b, blk) in row.chunks_exact(22).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..16 {
                    let byte = blk[6 + i];
                    let xh_0 = ((qh >> i) & 1) << 4;
                    let xh_1 = ((qh >> (i + 16)) & 1) << 4;
                    let q0 = (((byte & 0x0f) as u32 | xh_0) as i32) - 16;
                    let q1 = (((byte >> 4) as u32 | xh_1) as i32) - 16;
                    out[i] = (q0 as f32) * d;
                    out[i + 16] = (q1 as f32) * d;
                }
            }
        }
        WeightFormat::Q5_1 => {
            for (b, blk) in row.chunks_exact(24).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..16 {
                    let byte = blk[8 + i];
                    let xh_0 = ((qh >> i) & 1) << 4;
                    let xh_1 = ((qh >> (i + 16)) & 1) << 4;
                    let q0 = (byte & 0x0f) as u32 | xh_0;
                    let q1 = (byte >> 4) as u32 | xh_1;
                    out[i] = (q0 as f32) * d + m;
                    out[i + 16] = (q1 as f32) * d + m;
                }
            }
        }
        WeightFormat::Q3K => {
            for (b, blk) in row.chunks_exact(110).enumerate() {
                dequantize_block_q3_k(blk, &mut dst[b * QK_K..(b + 1) * QK_K]);
            }
        }
        WeightFormat::Q4K => {
            for (b, blk) in row.chunks_exact(144).enumerate() {
                dequantize_block_q4_k(blk, &mut dst[b * QK_K..(b + 1) * QK_K]);
            }
        }
        WeightFormat::Q5K => {
            for (b, blk) in row.chunks_exact(176).enumerate() {
                dequantize_block_q5_k(blk, &mut dst[b * QK_K..(b + 1) * QK_K]);
            }
        }
        WeightFormat::Q6K => {
            for (b, blk) in row.chunks_exact(210).enumerate() {
                dequantize_block_q6_k(blk, &mut dst[b * QK_K..(b + 1) * QK_K]);
            }
        }
    }
}

/// Standard GGML `block_q3_K` (110 bytes -> 256 weights) dequantization matching `llama.cpp`.
fn dequantize_block_q3_k(blk: &[u8], dst: &mut [f32]) {
    let hmask = &blk[0..32];
    let qs = &blk[32..96];
    let scales = &blk[96..108];
    let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

    let mut aux = [
        u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]),
        u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]),
        u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]),
        0u32,
    ];
    let tmp = aux[2];
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

    let mut sc = [0i8; 16];
    for i in 0..4 {
        let bytes = aux[i].to_le_bytes();
        for j in 0..4 {
            sc[i * 4 + j] = (bytes[j] as i32 - 32) as i8;
        }
    }

    let mut is = 0usize;
    let mut m = 1u8;
    let mut y_idx = 0usize;
    for nh in 0..2 {
        let q = &qs[nh * 32..(nh + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let dl0 = d_all * (sc[is] as f32);
            is += 1;
            for l in 0..16 {
                let qv = (((q[l] >> shift) & 3) as i32) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                dst[y_idx] = dl0 * (qv as f32);
                y_idx += 1;
            }
            let dl1 = d_all * (sc[is] as f32);
            is += 1;
            for l in 16..32 {
                let qv = (((q[l] >> shift) & 3) as i32) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                dst[y_idx] = dl1 * (qv as f32);
                y_idx += 1;
            }
            m = m.wrapping_shl(1);
        }
    }
}

/// Standard GGML `block_q4_K` (144 bytes -> 256 weights) dequantization matching `llama.cpp`.
fn dequantize_block_q4_k(blk: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qs = &blk[16..144];

    let get_scale_min = |j: usize| -> (u8, u8) {
        if j < 4 {
            (scales[j] & 63, scales[j + 4] & 63)
        } else {
            (
                (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
            )
        }
    };

    for c in 0..4 {
        let (sc1, m1) = get_scale_min(2 * c);
        let (sc2, m2) = get_scale_min(2 * c + 1);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);
        let qp = &qs[c * 32..(c + 1) * 32];
        let y = &mut dst[c * 64..(c + 1) * 64];
        for l in 0..32 {
            let byte = qp[l];
            y[l] = d1 * ((byte & 0x0f) as f32) - min1;
            y[l + 32] = d2 * ((byte >> 4) as f32) - min2;
        }
    }
}

/// Standard GGML `block_q5_K` (176 bytes -> 256 weights) dequantization matching `llama.cpp`.
fn dequantize_block_q5_k(blk: &[u8], dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];

    let get_scale_min = |j: usize| -> (u8, u8) {
        if j < 4 {
            (scales[j] & 63, scales[j + 4] & 63)
        } else {
            (
                (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
            )
        }
    };

    for c in 0..4 {
        let (sc1, m1) = get_scale_min(2 * c);
        let (sc2, m2) = get_scale_min(2 * c + 1);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);
        let qp = &qs[c * 32..(c + 1) * 32];
        let y = &mut dst[c * 64..(c + 1) * 64];
        let u1 = 1u8 << (2 * c);
        let u2 = 2u8 << (2 * c);
        for l in 0..32 {
            let byte = qp[l];
            let hb = qh[l];
            let q0 = (byte & 0x0f) + if (hb & u1) != 0 { 16 } else { 0 };
            let q1 = (byte >> 4) + if (hb & u2) != 0 { 16 } else { 0 };
            y[l] = d1 * (q0 as f32) - min1;
            y[l + 32] = d2 * (q1 as f32) - min2;
        }
    }
}

/// Standard GGML `block_q6_K` (210 bytes -> 256 weights) dequantization matching `llama.cpp`.
fn dequantize_block_q6_k(blk: &[u8], dst: &mut [f32]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let scales = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

    for n_half in 0..2 {
        let y_off = n_half * 128;
        let ql_off = n_half * 64;
        let qh_off = n_half * 32;
        let sc_off = n_half * 8;

        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l]) & 3) << 4)) as i32) - 32;
            let q2 =
                (((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32) - 32;
            let q4 =
                (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32) - 32;

            dst[y_off + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
            dst[y_off + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
            dst[y_off + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
            dst[y_off + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

fn dot_q4_1_f32(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f64;
    for (b, blk) in row.chunks_exact(20).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sum_qx = 0.0f32;
        let mut sum_x = 0.0f32;
        for i in 0..16 {
            let byte = blk[4 + i];
            let q0 = (byte & 0x0f) as f32;
            let q1 = (byte >> 4) as f32;
            let x0 = xb[i];
            let x1 = xb[i + 16];
            sum_qx += q0 * x0 + q1 * x1;
            sum_x += x0 + x1;
        }
        total += (sum_qx * d + sum_x * m) as f64;
    }
    total as f32
}

fn dot_q6_k_f32(row: &[u8], x: &[f32]) -> f32 {
    let mut tmp = [0.0f32; QK_K];
    let mut total = 0.0f64;
    for (b, blk) in row.chunks_exact(210).enumerate() {
        dequantize_block_q6_k(blk, &mut tmp);
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let mut part = 0.0f32;
        for i in 0..QK_K {
            part += tmp[i] * xb[i];
        }
        total += part as f64;
    }
    total as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_1_dequantize_and_dot_match_numerically() {
        // 2 blocks (64 weights): d = 0.5 (0x3800), m = -2.0 (0xC000)
        let mut row = Vec::with_capacity(40);
        for b in 0..2usize {
            row.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
            row.extend_from_slice(&0xC000u16.to_le_bytes()); // m = -2.0
            for i in 0..16usize {
                let lo = ((b * 3 + i) % 16) as u8;
                let hi = ((b * 5 + i + 2) % 16) as u8;
                row.push(lo | (hi << 4));
            }
        }
        let x: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let mut deq = vec![0.0f32; 64];
        dequantize_row_bytes(WeightFormat::Q4_1, &row, &mut deq);

        let expected: f32 = deq.iter().zip(&x).map(|(w, v)| w * v).sum();
        let actual = dot_q4_1_f32(&row, &x);
        assert!(
            (expected - actual).abs() < 1e-4,
            "Q4_1 dot ({actual}) != dequantized dot ({expected})"
        );
    }

    #[test]
    fn q5_0_and_q4_k_dequantize_match_simd_matvec() {
        let host = jxvgpu_core::detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 1);

        // Q5_0: 1 row x 2 blocks (64 weights)
        let mut q5_row = Vec::with_capacity(44);
        for b in 0..2usize {
            q5_row.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
            q5_row.extend_from_slice(&[0xA5, 0x5A, 0x3C, 0xC3]);
            for i in 0..16usize {
                q5_row
                    .push(((b * 7 + i * 3) & 0x0f) as u8 | ((((b * 5 + i + 1) & 0x0f) as u8) << 4));
            }
        }
        let x64: Vec<f32> = (0..64).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let mut deq64 = vec![0.0f32; 64];
        dequantize_row_bytes(WeightFormat::Q5_0, &q5_row, &mut deq64);
        let expected_q5: f32 = deq64.iter().zip(&x64).map(|(w, v)| w * v).sum();
        let mut out_q5 = [0.0f32; 1];
        disp.dispatch_matvec_q5_0_f32(&q5_row, &x64, &mut out_q5)
            .expect("q5_0 simd");
        assert!(
            (expected_q5 - out_q5[0]).abs() < 1e-3,
            "Q5_0 SIMD ({}) != dequantized ({expected_q5})",
            out_q5[0]
        );

        // Q4_K: 1 row x 1 superblock (256 weights)
        let mut q4k_row = Vec::with_capacity(144);
        q4k_row.extend_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
        q4k_row.extend_from_slice(&0x3000u16.to_le_bytes()); // dmin = 0.125
        for i in 0..12u8 {
            q4k_row.push(i.wrapping_mul(17).wrapping_add(5));
        }
        for i in 0..128u8 {
            q4k_row.push(i.wrapping_mul(13).wrapping_add(3));
        }
        let x256: Vec<f32> = (0..256).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let mut deq256 = vec![0.0f32; 256];
        dequantize_row_bytes(WeightFormat::Q4K, &q4k_row, &mut deq256);
        let expected_q4k: f32 = deq256.iter().zip(&x256).map(|(w, v)| w * v).sum();
        let mut out_q4k = [0.0f32; 1];
        disp.dispatch_matvec_q4_k_f32(&q4k_row, &x256, &mut out_q4k)
            .expect("q4_k simd");
        assert!(
            (expected_q4k - out_q4k[0]).abs() < 2e-3,
            "Q4_K SIMD ({}) != dequantized ({expected_q4k})",
            out_q4k[0]
        );
    }

    #[test]
    fn fused_triple_qkv_and_swiglu_match_sequential_bit_for_bit() {
        let host = jxvgpu_core::detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 4);
        let exec = jxvgpu_scheduler::ParallelExecutor::new(
            jxvgpu_scheduler::SchedulerConfig::for_workers(
                4,
                jxvgpu_scheduler::SchedulingPolicy::Balanced,
            ),
        );

        let in_f = 256usize;
        let q_f = 256usize;
        let kv_f = 64usize;
        let inter_f = 512usize;
        let make_w = |rows: usize, seed: usize| -> QuantizedWeightMatrix {
            let vals: Vec<f32> = (0..rows * in_f)
                .map(|i| (((i.wrapping_mul(29).wrapping_add(seed * 13)) % 97) as f32 - 48.0) * 0.01)
                .collect();
            QuantizedWeightMatrix::from_f32(rows, in_f, &vals, WeightFormat::Q4_0).expect("q4_0")
        };
        let x: Vec<f32> = (0..in_f).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();

        let wq = make_w(q_f, 1);
        let wk = make_w(kv_f, 2);
        let wv = make_w(kv_f, 3);
        let (mut q_ref, mut k_ref, mut v_ref) = (vec![0.0; q_f], vec![0.0; kv_f], vec![0.0; kv_f]);
        wq.linear_forward(&x, 1, &mut q_ref, &disp, Some(&exec))
            .unwrap();
        wk.linear_forward(&x, 1, &mut k_ref, &disp, Some(&exec))
            .unwrap();
        wv.linear_forward(&x, 1, &mut v_ref, &disp, Some(&exec))
            .unwrap();

        let (mut q_f_out, mut k_f_out, mut v_f_out) =
            (vec![0.0; q_f], vec![0.0; kv_f], vec![0.0; kv_f]);
        QuantizedWeightMatrix::linear_forward_triple_vec(
            &wq,
            &wk,
            &wv,
            &x,
            &mut q_f_out,
            &mut k_f_out,
            &mut v_f_out,
            &disp,
            Some(&exec),
        )
        .expect("fused triple");
        assert_eq!(q_ref, q_f_out);
        assert_eq!(k_ref, k_f_out);
        assert_eq!(v_ref, v_f_out);

        let wg = make_w(inter_f, 4);
        let wu = make_w(inter_f, 5);
        let mut g_ref = vec![0.0f32; inter_f];
        let mut u_ref = vec![0.0f32; inter_f];
        wg.linear_forward(&x, 1, &mut g_ref, &disp, Some(&exec))
            .unwrap();
        wu.linear_forward(&x, 1, &mut u_ref, &disp, Some(&exec))
            .unwrap();
        crate::silu::silu_mul_inplace(&mut g_ref, &u_ref);

        let mut g_fused = vec![0.0f32; inter_f];
        let mut u_scratch = vec![0.0f32; inter_f];
        QuantizedWeightMatrix::linear_forward_swiglu_vec(
            &wg,
            &wu,
            &x,
            &mut g_fused,
            &mut u_scratch,
            &disp,
            Some(&exec),
        )
        .expect("fused swiglu");
        assert_eq!(g_ref, g_fused);
    }

    #[test]
    fn q5_k_dequantize_matches_simd_matvec_matmul_and_act_q8_0() {
        let host = jxvgpu_core::detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 4);

        let mut blk = vec![0u8; 176];
        blk[0..2].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        for s in 0..12 {
            blk[4 + s] = (((s * 11 + 5) & 0x3F) | (((s + 1) & 3) << 6)) as u8;
        }
        for h in 0..32 {
            blk[16 + h] = ((h * 37 + 13) & 0xFF) as u8;
        }
        for q in 0..128 {
            blk[48 + q] = ((q * 19 + 7) & 0xFF) as u8;
        }

        let mut deq = vec![0.0f32; 256];
        dequantize_row_bytes(WeightFormat::Q5K, &blk, &mut deq);
        let x: Vec<f32> = (0..256).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

        let mut out_mv = [0.0f32; 1];
        disp.dispatch_matvec_q5_k_f32(&blk, &x, &mut out_mv)
            .expect("q5_k matvec");
        assert!(
            (expected - out_mv[0]).abs() < 2e-3,
            "Q5_K matvec ({}) != dequantized ({expected})",
            out_mv[0]
        );

        let mut out_mm = [0.0f32; 2];
        let mut x2 = Vec::with_capacity(512);
        x2.extend_from_slice(&x);
        x2.extend_from_slice(&x);
        disp.dispatch_matmul_q5_k_f32(&blk, &x2, &mut out_mm, 2, 1, 256)
            .expect("q5_k matmul");
        assert!((expected - out_mm[0]).abs() < 2e-3);
        assert!((expected - out_mm[1]).abs() < 2e-3);

        let mut qx = vec![ActQ8_0Block::default(); 8];
        disp.dispatch_quantize_act_q8_0_f32(&x, &mut qx)
            .expect("quantize act");
        let mut out_q8 = [0.0f32; 1];
        disp.dispatch_matvec_q5_k_q8_0(&blk, &qx, &mut out_q8)
            .expect("q5_k act_q8_0");
        assert!(
            (expected - out_q8[0]).abs() < 0.05 * expected.abs().max(1.0),
            "Q5_K ActQ8_0 ({}) diverged from FP32 ({expected})",
            out_q8[0]
        );
    }

    #[test]
    fn q3_k_dequantize_matches_simd_matvec_matmul_and_act_q8_0() {
        let host = jxvgpu_core::detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 4);

        let mut blk = vec![0u8; 110];
        for (h, slot) in blk[..32].iter_mut().enumerate() {
            *slot = ((h * 37 + 13) & 0xFF) as u8;
        }
        for q in 0..64 {
            blk[32 + q] = ((q * 19 + 7) & 0xFF) as u8;
        }
        for s in 0..12 {
            blk[96 + s] = ((s * 17 + 21) & 0xFF) as u8;
        }
        blk[108..110].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());

        let mut deq = vec![0.0f32; 256];
        dequantize_row_bytes(WeightFormat::Q3K, &blk, &mut deq);
        let x: Vec<f32> = (0..256).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

        let mut out_mv = [0.0f32; 1];
        disp.dispatch_matvec_q3_k_f32(&blk, &x, &mut out_mv)
            .expect("q3_k matvec");
        assert!(
            (expected - out_mv[0]).abs() < 2e-3,
            "Q3_K matvec ({}) != dequantized ({expected})",
            out_mv[0]
        );

        let mut out_mm = [0.0f32; 2];
        let mut x2 = Vec::with_capacity(512);
        x2.extend_from_slice(&x);
        x2.extend_from_slice(&x);
        disp.dispatch_matmul_q3_k_f32(&blk, &x2, &mut out_mm, 2, 1, 256)
            .expect("q3_k matmul");
        assert!((expected - out_mm[0]).abs() < 2e-3);
        assert!((expected - out_mm[1]).abs() < 2e-3);

        let mut qx = vec![ActQ8_0Block::default(); 8];
        disp.dispatch_quantize_act_q8_0_f32(&x, &mut qx)
            .expect("quantize act");
        let mut out_q8 = [0.0f32; 1];
        disp.dispatch_matvec_q3_k_q8_0(&blk, &qx, &mut out_q8)
            .expect("q3_k act_q8_0");
        assert!(
            (expected - out_q8[0]).abs() < 0.05 * expected.abs().max(1.0),
            "Q3_K ActQ8_0 ({}) diverged from FP32 ({expected})",
            out_q8[0]
        );

        let mut qx2 = vec![ActQ8_0Block::default(); 16];
        disp.dispatch_quantize_act_q8_0_f32(&x2, &mut qx2)
            .expect("quantize act batch");
        let mut out_mm_q8 = [0.0f32; 2];
        disp.dispatch_matmul_q3_k_q8_0(&blk, &qx2, &mut out_mm_q8, 2, 1, 256)
            .expect("q3_k matmul act_q8_0");
        assert!((out_q8[0] - out_mm_q8[0]).abs() < 2e-3);
        assert!((out_q8[0] - out_mm_q8[1]).abs() < 2e-3);
    }

    #[test]
    fn vnni_packed_q5_0_q8_0_q4_k_q6_k_match_plain_layout_and_dequantize() {
        let host = jxvgpu_core::detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        if !disp.supports_vnni_packed() {
            return;
        }
        let executor = ParallelExecutor::new(jxvgpu_scheduler::SchedulerConfig::for_workers(
            2,
            jxvgpu_scheduler::SchedulingPolicy::Balanced,
        ));
        // 32 output rows (two 16-row groups); 512 inputs = 16 blocks of 32 = 2 Q4_K super-blocks.
        let out_f = 32usize;
        let in_f = 512usize;
        let mk = |fmt: WeightFormat, raw: Vec<u8>, row_bytes: usize| QuantizedWeightMatrix {
            out_features: out_f,
            in_features: in_f,
            format: fmt,
            row_bytes,
            bytes: WeightBytes::Owned(Arc::new(raw)),
            vnni_packed: false,
            _mem_guard: None,
        };
        let x: Vec<f32> = (0..in_f)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let seq = 5usize;
        let xb: Vec<f32> = (0..seq * in_f)
            .map(|i| ((i * 7 % 89) as f32 - 44.0) * 0.01)
            .collect();

        // Deterministic raw Q5_0 / Q4_K matrices (from_f32 cannot quantize these formats).
        let bpr = in_f / 32;
        let mut q5 = Vec::with_capacity(out_f * bpr * 22);
        for r in 0..out_f {
            for b in 0..bpr {
                let seed = r * 97 + b * 13;
                q5.extend_from_slice(&f32_to_f16(0.01 + 0.002 * (r % 5) as f32).to_le_bytes());
                for j in 0..4 {
                    q5.push(((seed + j * 37) % 251) as u8);
                }
                for i in 0..16 {
                    q5.push(((seed + i * 29 + 7) % 256) as u8);
                }
            }
        }
        let sbpr = in_f / 256;
        let mut q6 = Vec::with_capacity(out_f * sbpr * 210);
        for r in 0..out_f {
            for b in 0..sbpr {
                let seed = r * 61 + b * 19;
                for i in 0..128 {
                    q6.push(((seed + i * 13 + 7) % 256) as u8);
                }
                for i in 0..64 {
                    q6.push(((seed + i * 29 + 3) % 256) as u8);
                }
                for j in 0..16 {
                    // Small signed scales in [-8, 7].
                    q6.push((((seed + j * 5) % 16) as i32 - 8) as i8 as u8);
                }
                q6.extend_from_slice(&f32_to_f16(0.004 + 0.001 * (r % 4) as f32).to_le_bytes());
            }
        }
        let mut q5k = Vec::with_capacity(out_f * sbpr * 176);
        for r in 0..out_f {
            for b in 0..sbpr {
                let seed = r * 71 + b * 23;
                q5k.extend_from_slice(&f32_to_f16(0.003 + 0.0005 * (r % 4) as f32).to_le_bytes());
                q5k.extend_from_slice(&f32_to_f16(0.002 + 0.0005 * (r % 3) as f32).to_le_bytes());
                for j in 0..12 {
                    q5k.push(((seed + j * 37 + 5) % 256) as u8);
                }
                for i in 0..32 {
                    q5k.push(((seed + i * 17 + 9) % 256) as u8);
                }
                for i in 0..128 {
                    q5k.push(((seed + i * 29 + 13) % 256) as u8);
                }
            }
        }
        let mut q5_1 = Vec::with_capacity(out_f * bpr * 24);
        for r in 0..out_f {
            for b in 0..bpr {
                let seed = r * 67 + b * 29;
                q5_1.extend_from_slice(&f32_to_f16(0.01 + 0.002 * (r % 5) as f32).to_le_bytes());
                q5_1.extend_from_slice(&f32_to_f16(-0.004 + 0.001 * (r % 3) as f32).to_le_bytes());
                q5_1.push(((seed) % 256) as u8);
                q5_1.push(((seed * 3 + 1) % 256) as u8);
                q5_1.push(((seed * 5 + 7) % 256) as u8);
                q5_1.push(((seed * 7 + 11) % 256) as u8);
                for i in 0..16 {
                    q5_1.push(((seed + i * 31 + 9) % 256) as u8);
                }
            }
        }
        let mut q3k = Vec::with_capacity(out_f * sbpr * 110);
        for r in 0..out_f {
            for b in 0..sbpr {
                let seed = r * 89 + b * 31;
                for i in 0..32 {
                    q3k.push(((seed + i * 17 + 3) % 256) as u8);
                }
                for i in 0..64 {
                    q3k.push(((seed + i * 29 + 11) % 256) as u8);
                }
                for j in 0..12 {
                    q3k.push(((seed + j * 43 + 7) % 256) as u8);
                }
                q3k.extend_from_slice(&f32_to_f16(0.004 + 0.0005 * (r % 4) as f32).to_le_bytes());
            }
        }
        let mut q4k = Vec::with_capacity(out_f * sbpr * 144);
        for r in 0..out_f {
            for b in 0..sbpr {
                let seed = r * 53 + b * 17;
                q4k.extend_from_slice(&f32_to_f16(0.005 + 0.001 * (r % 4) as f32).to_le_bytes());
                q4k.extend_from_slice(&f32_to_f16(0.01 + 0.002 * (r % 3) as f32).to_le_bytes());
                for j in 0..12 {
                    q4k.push(((seed + j * 41 + 3) % 256) as u8);
                }
                for i in 0..128 {
                    q4k.push(((seed + i * 23 + 11) % 256) as u8);
                }
            }
        }

        let q8_w: Vec<f32> = (0..out_f * in_f)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let q8_plain = QuantizedWeightMatrix::from_f32(out_f, in_f, &q8_w, WeightFormat::Q8_0)
            .expect("q8 plain");
        let cases: Vec<(WeightFormat, QuantizedWeightMatrix)> = vec![
            (WeightFormat::Q8_0, q8_plain),
            (WeightFormat::Q5_0, mk(WeightFormat::Q5_0, q5, bpr * 22)),
            (WeightFormat::Q5_1, mk(WeightFormat::Q5_1, q5_1, bpr * 24)),
            (WeightFormat::Q4K, mk(WeightFormat::Q4K, q4k, sbpr * 144)),
            (WeightFormat::Q5K, mk(WeightFormat::Q5K, q5k, sbpr * 176)),
            (WeightFormat::Q3K, mk(WeightFormat::Q3K, q3k, sbpr * 110)),
            (WeightFormat::Q6K, mk(WeightFormat::Q6K, q6, sbpr * 210)),
        ];
        for (fmt, plain) in cases {
            let packed = plain.clone().into_vnni_packed();
            assert!(packed.is_vnni_packed(), "{fmt:?} was not packed");
            if fmt == WeightFormat::Q4K {
                assert_eq!(packed.storage_bytes(), (out_f / 16) * (in_f / 256) * 2368);
            } else if fmt == WeightFormat::Q5K {
                assert_eq!(packed.storage_bytes(), (out_f / 16) * (in_f / 256) * 2880);
            } else if fmt == WeightFormat::Q3K {
                assert_eq!(packed.storage_bytes(), (out_f / 16) * (in_f / 256) * 1824);
            } else {
                assert_eq!(packed.storage_bytes(), plain.storage_bytes());
            }

            for r in 0..out_f {
                let mut a = vec![0.0f32; in_f];
                let mut b = vec![0.0f32; in_f];
                plain.dequantize_row_to_f32(r, &mut a).expect("plain row");
                packed.dequantize_row_to_f32(r, &mut b).expect("packed row");
                for (i, (pa, pb)) in a.iter().zip(&b).enumerate() {
                    assert!(
                        (pa - pb).abs() < 2e-3 * pa.abs().max(1.0),
                        "{fmt:?} row {r} idx {i}: plain={pa} packed={pb}"
                    );
                }
            }

            let mut out_plain = vec![0.0f32; out_f];
            let mut out_packed = vec![0.0f32; out_f];
            plain
                .linear_forward(&x, 1, &mut out_plain, &disp, Some(&executor))
                .expect("plain fwd");
            packed
                .linear_forward(&x, 1, &mut out_packed, &disp, Some(&executor))
                .expect("packed fwd");
            for (i, (p, q)) in out_plain.iter().zip(&out_packed).enumerate() {
                assert!(
                    (p - q).abs() < 2e-2 * p.abs().max(1.0),
                    "{fmt:?} decode idx {i}: plain={p} packed={q}"
                );
            }

            // Batch (prefill) path: compare against the packed single-token path for each token,
            // which shares the same integer activation quantization (the plain matrix on AVX-512
            // uses the FP32 prefill path, so it is not an exact reference for seq > 3).
            let mut ob_packed = vec![0.0f32; seq * out_f];
            packed
                .linear_forward(&xb, seq, &mut ob_packed, &disp, Some(&executor))
                .expect("packed batch");
            for j in 0..seq {
                let mut single = vec![0.0f32; out_f];
                packed
                    .linear_forward(
                        &xb[j * in_f..(j + 1) * in_f],
                        1,
                        &mut single,
                        &disp,
                        Some(&executor),
                    )
                    .expect("packed single");
                for (i, (b, s)) in ob_packed[j * out_f..(j + 1) * out_f]
                    .iter()
                    .zip(&single)
                    .enumerate()
                {
                    assert!(
                        (b - s).abs() < 1e-3 * s.abs().max(1.0),
                        "{fmt:?} batch token {j} idx {i}: batch={b} single={s}"
                    );
                }
            }
        }
    }

    #[test]
    fn vnni_packed_q4_0_matches_plain_layout_and_dequantizes() {
        let host = jxvgpu_core::detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        if !disp.supports_vnni_packed() {
            return;
        }
        // 32 output rows (two 16-row groups) x 64 inputs (two 32-weight blocks).
        let out_f = 32usize;
        let in_f = 64usize;
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let plain = QuantizedWeightMatrix::from_f32(out_f, in_f, &w, WeightFormat::Q4_0)
            .expect("plain q4_0");
        let packed = QuantizedWeightMatrix::from_f32(out_f, in_f, &w, WeightFormat::Q4_0)
            .expect("packed q4_0")
            .into_vnni_packed();
        assert!(packed.is_vnni_packed());
        assert_eq!(packed.storage_bytes(), plain.storage_bytes());

        // Dequantized rows must match the unpacked layout row for row.
        for r in 0..out_f {
            let mut a = vec![0.0f32; in_f];
            let mut b = vec![0.0f32; in_f];
            plain.dequantize_row_to_f32(r, &mut a).expect("plain row");
            packed.dequantize_row_to_f32(r, &mut b).expect("packed row");
            assert_eq!(a, b, "row {r} dequantization mismatch");
        }

        let executor = ParallelExecutor::new(jxvgpu_scheduler::SchedulerConfig::for_workers(
            2,
            jxvgpu_scheduler::SchedulingPolicy::Balanced,
        ));
        // Decode (seq_len == 1) path.
        let x: Vec<f32> = (0..in_f)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let mut out_plain = vec![0.0f32; out_f];
        let mut out_packed = vec![0.0f32; out_f];
        plain
            .linear_forward(&x, 1, &mut out_plain, &disp, Some(&executor))
            .expect("plain fwd");
        packed
            .linear_forward(&x, 1, &mut out_packed, &disp, Some(&executor))
            .expect("packed fwd");
        for (p, q) in out_plain.iter().zip(&out_packed) {
            assert!(
                (p - q).abs() < 5e-3,
                "decode mismatch: plain={p} packed={q}"
            );
        }

        // Batched prefill path (seq_len == 5 exercises the BS=4 + BS=1 fallback split).
        let seq = 5usize;
        let xb: Vec<f32> = (0..seq * in_f)
            .map(|i| ((i * 7 % 89) as f32 - 44.0) * 0.01)
            .collect();
        let mut ob_plain = vec![0.0f32; seq * out_f];
        let mut ob_packed = vec![0.0f32; seq * out_f];
        plain
            .linear_forward(&xb, seq, &mut ob_plain, &disp, Some(&executor))
            .expect("plain batch");
        packed
            .linear_forward(&xb, seq, &mut ob_packed, &disp, Some(&executor))
            .expect("packed batch");
        for (p, q) in ob_plain.iter().zip(&ob_packed) {
            assert!((p - q).abs() < 5e-2, "batch mismatch: plain={p} packed={q}");
        }
    }
}
