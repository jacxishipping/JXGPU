use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::SimdDispatcher;
use jxvgpu_scheduler::ParallelExecutor;
use jxvgpu_tensor::{f16_to_f32, f32_to_f16};

pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    Q8_0,
    Q4_0,
}

impl std::fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightFormat::F32 => f.write_str("FP32"),
            WeightFormat::Q8_0 => f.write_str("Q8_0"),
            WeightFormat::Q4_0 => f.write_str("Q4_0"),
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

#[derive(Debug, Clone)]
enum WeightStorage {
    F32(Vec<f32>),
    Q8_0(Vec<BlockQ8_0>),
    Q4_0(Vec<BlockQ4_0>),
}

/// Linear layer weight matrix `[out_features, in_features]` stored in `F32`, `Q8_0`, or `Q4_0`.
#[derive(Debug, Clone)]
pub struct QuantizedWeightMatrix {
    out_features: usize,
    in_features: usize,
    format: WeightFormat,
    storage: WeightStorage,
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
// SAFETY: Read-only input and weight buffers outlive `parallel_for`.
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    fn get(self) -> *const T {
        self.0
    }
}

impl QuantizedWeightMatrix {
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
                storage: WeightStorage::F32(weights.to_vec()),
            }),
            WeightFormat::Q8_0 => {
                if !in_features.is_multiple_of(QK8_0) {
                    return Err(JxError::InvalidArgument(format!(
                        "Q8_0 requires in_features ({in_features}) to be a multiple of {QK8_0}"
                    )));
                }
                let num_blocks = expected / QK8_0;
                let mut blocks = Vec::with_capacity(num_blocks);
                for b in 0..num_blocks {
                    let slice = &weights[b * QK8_0..(b + 1) * QK8_0];
                    let arr: &[f32; QK8_0] = slice.try_into().expect("exact block slice");
                    blocks.push(BlockQ8_0::quantize_block(arr));
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    storage: WeightStorage::Q8_0(blocks),
                })
            }
            WeightFormat::Q4_0 => {
                if !in_features.is_multiple_of(QK4_0) {
                    return Err(JxError::InvalidArgument(format!(
                        "Q4_0 requires in_features ({in_features}) to be a multiple of {QK4_0}"
                    )));
                }
                let num_blocks = expected / QK4_0;
                let mut blocks = Vec::with_capacity(num_blocks);
                for b in 0..num_blocks {
                    let slice = &weights[b * QK4_0..(b + 1) * QK4_0];
                    let arr: &[f32; QK4_0] = slice.try_into().expect("exact block slice");
                    blocks.push(BlockQ4_0::quantize_block(arr));
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    storage: WeightStorage::Q4_0(blocks),
                })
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
        match &self.storage {
            WeightStorage::F32(v) => v.len() * 4,
            WeightStorage::Q8_0(v) => v.len() * 34,
            WeightStorage::Q4_0(v) => v.len() * 18,
        }
    }

    pub fn fp32_equivalent_bytes(&self) -> usize {
        self.out_features * self.in_features * 4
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
        let use_parallel = executor.is_some_and(|e| e.num_workers() > 1)
            && seq_len * out_f * in_f >= 16_384;

        match &self.storage {
            WeightStorage::F32(w) => {
                if let (true, Some(exec)) = (use_parallel, executor) {
                    let chunk = out_f.div_ceil(exec.num_workers()).max(8);
                    let pin = SendConstPtr(input.as_ptr());
                    let pw = SendConstPtr(w.as_ptr());
                    let pout = SendMutPtr(out.as_mut_ptr());
                    let disp = dispatcher.clone();

                    exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                        for s in 0..seq_len {
                            // SAFETY: `input` is read-only; each worker writes disjoint `o in o_start..o_end`.
                            let x_row =
                                unsafe { std::slice::from_raw_parts(pin.get().add(s * in_f), in_f) };
                            for o in o_start..o_end {
                                let w_row = unsafe {
                                    std::slice::from_raw_parts(pw.get().add(o * in_f), in_f)
                                };
                                let dot = disp.dispatch_dot(x_row, w_row)?;
                                unsafe {
                                    *pout.get().add(s * out_f + o) = dot;
                                }
                            }
                        }
                        Ok(())
                    })
                } else {
                    for s in 0..seq_len {
                        let x_row = &input[s * in_f..(s + 1) * in_f];
                        let out_row = &mut out[s * out_f..(s + 1) * out_f];
                        for (o, dst) in out_row.iter_mut().enumerate() {
                            let w_row = &w[o * in_f..(o + 1) * in_f];
                            *dst = dispatcher.dispatch_dot(x_row, w_row)?;
                        }
                    }
                    Ok(())
                }
            }
            WeightStorage::Q8_0(blocks) => {
                let blocks_per_row = in_f / QK8_0;
                if let (true, Some(exec)) = (use_parallel, executor) {
                    let chunk = out_f.div_ceil(exec.num_workers()).max(8);
                    let pin = SendConstPtr(input.as_ptr());
                    let pb = SendConstPtr(blocks.as_ptr());
                    let pout = SendMutPtr(out.as_mut_ptr());

                    exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                        for s in 0..seq_len {
                            // SAFETY: `input` and `blocks` are read-only; output indices `o_start..o_end` are disjoint.
                            let x_row =
                                unsafe { std::slice::from_raw_parts(pin.get().add(s * in_f), in_f) };
                            for o in o_start..o_end {
                                let row_blocks = unsafe {
                                    std::slice::from_raw_parts(
                                        pb.get().add(o * blocks_per_row),
                                        blocks_per_row,
                                    )
                                };
                                let mut acc = 0.0f32;
                                for (bi, blk) in row_blocks.iter().enumerate() {
                                    let xb: &[f32; QK8_0] = x_row[bi * QK8_0..(bi + 1) * QK8_0]
                                        .try_into()
                                        .expect("block slice");
                                    acc += blk.dot_f32(xb);
                                }
                                unsafe {
                                    *pout.get().add(s * out_f + o) = acc;
                                }
                            }
                        }
                        Ok(())
                    })
                } else {
                    for s in 0..seq_len {
                        let x_row = &input[s * in_f..(s + 1) * in_f];
                        let out_row = &mut out[s * out_f..(s + 1) * out_f];
                        for (o, dst) in out_row.iter_mut().enumerate() {
                            let row_blocks = &blocks[o * blocks_per_row..(o + 1) * blocks_per_row];
                            let mut acc = 0.0f32;
                            for (bi, blk) in row_blocks.iter().enumerate() {
                                let xb: &[f32; QK8_0] = x_row[bi * QK8_0..(bi + 1) * QK8_0]
                                    .try_into()
                                    .expect("block slice");
                                acc += blk.dot_f32(xb);
                            }
                            *dst = acc;
                        }
                    }
                    Ok(())
                }
            }
            WeightStorage::Q4_0(blocks) => {
                let blocks_per_row = in_f / QK4_0;
                if let (true, Some(exec)) = (use_parallel, executor) {
                    let chunk = out_f.div_ceil(exec.num_workers()).max(8);
                    let pin = SendConstPtr(input.as_ptr());
                    let pb = SendConstPtr(blocks.as_ptr());
                    let pout = SendMutPtr(out.as_mut_ptr());

                    exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                        for s in 0..seq_len {
                            // SAFETY: `input` and `blocks` are read-only; output indices `o_start..o_end` are disjoint.
                            let x_row =
                                unsafe { std::slice::from_raw_parts(pin.get().add(s * in_f), in_f) };
                            for o in o_start..o_end {
                                let row_blocks = unsafe {
                                    std::slice::from_raw_parts(
                                        pb.get().add(o * blocks_per_row),
                                        blocks_per_row,
                                    )
                                };
                                let mut acc = 0.0f32;
                                for (bi, blk) in row_blocks.iter().enumerate() {
                                    let xb: &[f32; QK4_0] = x_row[bi * QK4_0..(bi + 1) * QK4_0]
                                        .try_into()
                                        .expect("block slice");
                                    acc += blk.dot_f32(xb);
                                }
                                unsafe {
                                    *pout.get().add(s * out_f + o) = acc;
                                }
                            }
                        }
                        Ok(())
                    })
                } else {
                    for s in 0..seq_len {
                        let x_row = &input[s * in_f..(s + 1) * in_f];
                        let out_row = &mut out[s * out_f..(s + 1) * out_f];
                        for (o, dst) in out_row.iter_mut().enumerate() {
                            let row_blocks = &blocks[o * blocks_per_row..(o + 1) * blocks_per_row];
                            let mut acc = 0.0f32;
                            for (bi, blk) in row_blocks.iter().enumerate() {
                                let xb: &[f32; QK4_0] = x_row[bi * QK4_0..(bi + 1) * QK4_0]
                                    .try_into()
                                    .expect("block slice");
                                acc += blk.dot_f32(xb);
                            }
                            *dst = acc;
                        }
                    }
                    Ok(())
                }
            }
        }
    }
}
