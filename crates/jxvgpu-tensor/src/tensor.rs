use jxvgpu_core::{JxError, JxResult};
use jxvgpu_memory::TensorStorage;

use crate::backend::TensorBackend;
use crate::dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, pack_i4_pair, unpack_i4_pair, DType,
};
use crate::layout::TensorLayout;
use crate::shape::Shape;

/// N-dimensional tensor backed by reference-counted virtual device memory (`TensorStorage`).
/// Supports zero-copy views (transpose, slice, broadcast, reshape) and multiple data types.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub(crate) storage: TensorStorage,
    pub(crate) layout: TensorLayout,
    pub(crate) dtype: DType,
    /// Per-tensor scale factor used by `DType::I8` and `DType::I4` (1.0 for float types).
    pub(crate) scale: f32,
    pub(crate) backend: TensorBackend,
}

impl Tensor {
    /// Allocates a zero-initialized contiguous `F32` tensor of `shape`.
    pub fn zeros(backend: &TensorBackend, shape: Shape, dtype: DType) -> JxResult<Self> {
        let numel = shape.numel();
        let bytes = dtype.storage_bytes_for(numel)?;
        let storage = TensorStorage::allocate(backend.memory(), bytes)?;
        storage.buffer().fill(0)?;
        Ok(Self {
            storage,
            layout: TensorLayout::contiguous(shape),
            dtype,
            scale: 1.0,
            backend: backend.clone(),
        })
    }

    /// Allocates a contiguous `F32` tensor filled with `value`.
    pub fn full_f32(backend: &TensorBackend, shape: Shape, value: f32) -> JxResult<Self> {
        let data = vec![value; shape.numel()];
        Self::from_f32(backend, shape, &data)
    }

    /// Creates a contiguous `F32` tensor from a host slice.
    pub fn from_f32(backend: &TensorBackend, shape: Shape, data: &[f32]) -> JxResult<Self> {
        if data.len() != shape.numel() {
            return Err(JxError::InvalidArgument(format!(
                "from_f32 data length ({}) does not match shape {} numel ({})",
                data.len(),
                shape,
                shape.numel()
            )));
        }
        let bytes = DType::F32.storage_bytes_for(data.len())?;
        let storage = TensorStorage::allocate(backend.memory(), bytes)?;
        storage.buffer().write_f32(data)?;
        Ok(Self {
            storage,
            layout: TensorLayout::contiguous(shape),
            dtype: DType::F32,
            scale: 1.0,
            backend: backend.clone(),
        })
    }

    /// Creates a contiguous `F16` tensor by converting `f32` values into IEEE 754 binary16 storage.
    pub fn from_f16_f32(backend: &TensorBackend, shape: Shape, data: &[f32]) -> JxResult<Self> {
        if data.len() != shape.numel() {
            return Err(JxError::InvalidArgument("from_f16_f32 length mismatch".into()));
        }
        let bytes = DType::F16.storage_bytes_for(data.len())?;
        let storage = TensorStorage::allocate(backend.memory(), bytes)?;
        {
            let mut guard = storage.buffer().map_mut()?;
            for (i, &val) in data.iter().enumerate() {
                let half = f32_to_f16(val).to_le_bytes();
                guard[i * 2..i * 2 + 2].copy_from_slice(&half);
            }
        }
        Ok(Self {
            storage,
            layout: TensorLayout::contiguous(shape),
            dtype: DType::F16,
            scale: 1.0,
            backend: backend.clone(),
        })
    }

    /// Creates a contiguous `BF16` tensor by converting `f32` values into bfloat16 storage.
    pub fn from_bf16_f32(backend: &TensorBackend, shape: Shape, data: &[f32]) -> JxResult<Self> {
        if data.len() != shape.numel() {
            return Err(JxError::InvalidArgument(
                "from_bf16_f32 length mismatch".into(),
            ));
        }
        let bytes = DType::BF16.storage_bytes_for(data.len())?;
        let storage = TensorStorage::allocate(backend.memory(), bytes)?;
        {
            let mut guard = storage.buffer().map_mut()?;
            for (i, &val) in data.iter().enumerate() {
                let bf = f32_to_bf16(val).to_le_bytes();
                guard[i * 2..i * 2 + 2].copy_from_slice(&bf);
            }
        }
        Ok(Self {
            storage,
            layout: TensorLayout::contiguous(shape),
            dtype: DType::BF16,
            scale: 1.0,
            backend: backend.clone(),
        })
    }

    /// Quantizes `f32` values into symmetric `DType::I8` storage (`[-127..=127]`).
    pub fn quantize_i8(backend: &TensorBackend, shape: Shape, data: &[f32]) -> JxResult<Self> {
        if data.len() != shape.numel() {
            return Err(JxError::InvalidArgument("quantize_i8 length mismatch".into()));
        }
        let q = jxvgpu_kernels::quantize_symmetric_i8(data)?;
        let bytes = DType::I8.storage_bytes_for(data.len())?;
        let storage = TensorStorage::allocate(backend.memory(), bytes)?;
        {
            let mut guard = storage.buffer().map_mut()?;
            for (i, &v) in q.data.iter().enumerate() {
                guard[i] = v as u8;
            }
        }
        Ok(Self {
            storage,
            layout: TensorLayout::contiguous(shape),
            dtype: DType::I8,
            scale: q.scale,
            backend: backend.clone(),
        })
    }

    /// Quantizes `f32` values into packed 4-bit symmetric `DType::I4` storage (`[-7..=7]`, 2 values/byte).
    pub fn quantize_i4(backend: &TensorBackend, shape: Shape, data: &[f32]) -> JxResult<Self> {
        if data.len() != shape.numel() {
            return Err(JxError::InvalidArgument("quantize_i4 length mismatch".into()));
        }
        let mut max_abs = 0.0f32;
        for &x in data {
            if !x.is_finite() {
                return Err(JxError::InvalidArgument(
                    "cannot quantize non-finite float to I4".into(),
                ));
            }
            max_abs = max_abs.max(x.abs());
        }
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
        let inv_scale = if max_abs > 0.0 { 7.0 / max_abs } else { 0.0 };

        let bytes = DType::I4.storage_bytes_for(data.len())?;
        let storage = TensorStorage::allocate(backend.memory(), bytes)?;
        {
            let mut guard = storage.buffer().map_mut()?;
            for pair_idx in 0..bytes {
                let i0 = pair_idx * 2;
                let i1 = i0 + 1;
                let q0 = (data[i0] * inv_scale).round().clamp(-7.0, 7.0) as i8;
                let q1 = if i1 < data.len() {
                    (data[i1] * inv_scale).round().clamp(-7.0, 7.0) as i8
                } else {
                    0
                };
                guard[pair_idx] = pack_i4_pair(q0, q1);
            }
        }
        Ok(Self {
            storage,
            layout: TensorLayout::contiguous(shape),
            dtype: DType::I4,
            scale,
            backend: backend.clone(),
        })
    }

    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    pub fn rank(&self) -> usize {
        self.layout.shape().rank()
    }

    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    pub fn backend(&self) -> &TensorBackend {
        &self.backend
    }

    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Returns a zero-copy reshaped view when the tensor is contiguous.
    pub fn reshape(&self, new_shape: Shape) -> JxResult<Self> {
        if new_shape.numel() != self.numel() {
            return Err(JxError::InvalidArgument(format!(
                "cannot reshape tensor of {} elements into {}",
                self.numel(),
                new_shape
            )));
        }
        if !self.is_contiguous() {
            return self.to_contiguous()?.reshape(new_shape);
        }
        Ok(Self {
            storage: self.storage.clone(),
            layout: TensorLayout::contiguous(new_shape),
            dtype: self.dtype,
            scale: self.scale,
            backend: self.backend.clone(),
        })
    }

    /// Returns a zero-copy transposed view swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> JxResult<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.transpose(dim0, dim1)?,
            dtype: self.dtype,
            scale: self.scale,
            backend: self.backend.clone(),
        })
    }

    /// Returns a zero-copy sub-tensor view sliced along `dim` in `[start..end)`.
    pub fn slice_dim(&self, dim: usize, start: usize, end: usize) -> JxResult<Self> {
        if self.dtype == DType::I4 {
            return Err(JxError::Unsupported(
                "sub-byte I4 tensor requires dequantization before strided slicing".into(),
            ));
        }
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.slice_dim(dim, start, end)?,
            dtype: self.dtype,
            scale: self.scale,
            backend: self.backend.clone(),
        })
    }

    /// Returns a zero-copy broadcasted view matching `target_shape` (stride 0 on expanded axes).
    pub fn broadcast_to(&self, target_shape: &Shape) -> JxResult<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.broadcast_to(target_shape)?,
            dtype: self.dtype,
            scale: self.scale,
            backend: self.backend.clone(),
        })
    }

    /// Materializes a contiguous `F32` tensor in row-major order.
    pub fn to_contiguous(&self) -> JxResult<Self> {
        if self.is_contiguous() && self.dtype == DType::F32 {
            return Ok(self.clone());
        }
        let values = self.to_f32_vec()?;
        Self::from_f32(&self.backend, self.shape().clone(), &values)
    }

    /// Reads the tensor (whether contiguous, transposed, sliced, or broadcasted, and across any supported `DType`)
    /// into a row-major `Vec<f32>`.
    pub fn to_f32_vec(&self) -> JxResult<Vec<f32>> {
        let numel = self.numel();
        let guard = self.storage.buffer().map()?;

        // Fast path for contiguous F32
        if self.dtype == DType::F32 && self.is_contiguous() {
            let byte_len = numel * 4;
            let mut out = vec![0.0f32; numel];
            // SAFETY: `out` has exact byte size `byte_len` and `guard` is >= 64B aligned.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
            dst.copy_from_slice(&guard[..byte_len]);
            return Ok(out);
        }

        let mut out = Vec::with_capacity(numel);
        for linear_idx in 0..numel {
            let elem_idx = self.layout.storage_index(linear_idx);
            let val = match self.dtype {
                DType::F32 => {
                    let b = elem_idx * 4;
                    f32::from_le_bytes([guard[b], guard[b + 1], guard[b + 2], guard[b + 3]])
                }
                DType::F16 => {
                    let b = elem_idx * 2;
                    f16_to_f32(u16::from_le_bytes([guard[b], guard[b + 1]]))
                }
                DType::BF16 => {
                    let b = elem_idx * 2;
                    bf16_to_f32(u16::from_le_bytes([guard[b], guard[b + 1]]))
                }
                DType::I8 => (guard[elem_idx] as i8 as f32) * self.scale,
                DType::I4 => {
                    let byte = guard[elem_idx / 2];
                    let (low, high) = unpack_i4_pair(byte);
                    let q = if elem_idx.is_multiple_of(2) { low } else { high };
                    (q as f32) * self.scale
                }
            };
            out.push(val);
        }
        Ok(out)
    }
}
