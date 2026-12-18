use std::cell::RefCell;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::softmax_f32;
use jxvgpu_tensor::{f16_to_f32, f32_to_f16};

use crate::model_memory::{ModelMemoryManager, TrackedKvBuffer};
use crate::quantized_matmul::{BlockQ8_0, QK8_0};

/// Precomputed Rotary Position Embedding (RoPE) cosine/sine lookup table (`[max_seq_len, rope_dim / 2]`),
/// avoiding `powf` and `sin_cos` inside token decode loops (JXV-M01).
#[derive(Debug, Clone)]
pub struct RopeTable {
    max_seq_len: usize,
    rope_dim: usize,
    neox_style: bool,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn precompute(max_seq_len: usize, rope_dim: usize, rope_theta: f32) -> JxResult<Self> {
        Self::precompute_with_freq_factors(max_seq_len, rope_dim, rope_theta, None)
    }

    /// Precomputes RoPE tables with optional per-pair `rope_freqs.weight` scaling factors
    /// (used by Llama-3.1/3.2 models, matching `llama.cpp`'s `theta_extrap / freq_factors[pair]`).
    pub fn precompute_with_freq_factors(
        max_seq_len: usize,
        rope_dim: usize,
        rope_theta: f32,
        freq_factors: Option<&[f32]>,
    ) -> JxResult<Self> {
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) {
            return Err(JxError::InvalidArgument(format!(
                "RoPE rope_dim ({rope_dim}) must be a positive even number"
            )));
        }
        let half = rope_dim / 2;
        if let Some(ff) = freq_factors {
            if ff.len() != half {
                return Err(JxError::InvalidArgument(format!(
                    "rope_freqs length ({}) != rope_dim/2 ({half})",
                    ff.len()
                )));
            }
        }
        let mut inv_freqs = Vec::with_capacity(half);
        for pair in 0..half {
            let freq_exp = (2 * pair) as f32 / (rope_dim as f32);
            let factor = freq_factors.map(|ff| ff[pair]).unwrap_or(1.0);
            if !factor.is_finite() || factor <= 0.0 {
                return Err(JxError::InvalidArgument(format!(
                    "invalid rope_freqs[{pair}] = {factor} (must be finite and > 0)"
                )));
            }
            inv_freqs.push(1.0f32 / (rope_theta.powf(freq_exp) * factor));
        }

        let mut cos = vec![0.0f32; max_seq_len * half];
        let mut sin = vec![0.0f32; max_seq_len * half];
        for pos in 0..max_seq_len {
            let p = pos as f32;
            let row = pos * half;
            for pair in 0..half {
                let (s, c) = (p * inv_freqs[pair]).sin_cos();
                cos[row + pair] = c;
                sin[row + pair] = s;
            }
        }
        Ok(Self {
            max_seq_len,
            rope_dim,
            neox_style: false,
            cos,
            sin,
        })
    }

    /// Configures NeoX half-split RoPE pairing `(i, i + rope_dim/2)` (used by Qwen2/Qwen2.5)
    /// vs LLaMA interleaved pairing `(2*i, 2*i + 1)`.
    pub fn with_neox_style(mut self, neox: bool) -> Self {
        self.neox_style = neox;
        self
    }

    /// Applies RoPE in-place to `tensor` of shape `[seq_len, num_heads, head_dim]` using precomputed tables.
    pub fn apply_inplace_f32(
        &self,
        tensor: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        start_pos: usize,
    ) -> JxResult<()> {
        if self.rope_dim > head_dim {
            return Err(JxError::InvalidArgument(format!(
                "RoPE rope_dim ({}) exceeds head_dim ({head_dim})",
                self.rope_dim
            )));
        }
        if start_pos + seq_len > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "RoPE position {} exceeds table max_seq_len {}",
                start_pos + seq_len,
                self.max_seq_len
            )));
        }
        if tensor.len() != seq_len * num_heads * head_dim {
            return Err(JxError::InvalidArgument("RoPE buffer size mismatch".into()));
        }

        let half = self.rope_dim / 2;
        for s in 0..seq_len {
            let table_row = (start_pos + s) * half;
            let cos_row = &self.cos[table_row..table_row + half];
            let sin_row = &self.sin[table_row..table_row + half];
            for h in 0..num_heads {
                let base = (s * num_heads + h) * head_dim;
                if self.neox_style {
                    for pair in 0..half {
                        let cos_a = cos_row[pair];
                        let sin_a = sin_row[pair];
                        let idx0 = base + pair;
                        let idx1 = base + pair + half;
                        let x0 = tensor[idx0];
                        let x1 = tensor[idx1];
                        tensor[idx0] = x0 * cos_a - x1 * sin_a;
                        tensor[idx1] = x0 * sin_a + x1 * cos_a;
                    }
                } else {
                    for pair in 0..half {
                        let cos_a = cos_row[pair];
                        let sin_a = sin_row[pair];
                        let idx0 = base + 2 * pair;
                        let idx1 = idx0 + 1;
                        let x0 = tensor[idx0];
                        let x1 = tensor[idx1];
                        tensor[idx0] = x0 * cos_a - x1 * sin_a;
                        tensor[idx1] = x0 * sin_a + x1 * cos_a;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Applies Rotary Position Embeddings (RoPE) in-place to `tensor` of shape `[seq_len, num_heads, head_dim]`.
pub fn apply_rope_inplace_f32(
    tensor: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    start_pos: usize,
    rope_theta: f32,
) -> JxResult<()> {
    if !head_dim.is_multiple_of(2) {
        return Err(JxError::InvalidArgument(format!(
            "RoPE head_dim ({head_dim}) must be even"
        )));
    }
    if tensor.len() != seq_len * num_heads * head_dim {
        return Err(JxError::InvalidArgument(
            "apply_rope_inplace_f32 buffer size mismatch".into(),
        ));
    }

    for s in 0..seq_len {
        let pos = (start_pos + s) as f32;
        for h in 0..num_heads {
            let base = (s * num_heads + h) * head_dim;
            for pair in 0..(head_dim / 2) {
                let freq_exp = (2 * pair) as f32 / (head_dim as f32);
                let inv_freq = 1.0f32 / rope_theta.powf(freq_exp);
                let angle = pos * inv_freq;
                let (sin_a, cos_a) = angle.sin_cos();

                let idx0 = base + 2 * pair;
                let idx1 = idx0 + 1;
                let x0 = tensor[idx0];
                let x1 = tensor[idx1];
                tensor[idx0] = x0 * cos_a - x1 * sin_a;
                tensor[idx1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
    Ok(())
}

/// Storage format for cached keys and values.
///
/// `F32` preserves the historical full-precision layout. `F16` stores IEEE-754 binary16 values
/// (2x smaller). `Q8_0` uses 32-element blocks with an f16 scale (`BlockQ8_0`, 34 bytes per 32
/// values, ~3.76x smaller for `head_dim = 64`) and dequantizes on the fly in attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvCacheFormat {
    #[default]
    F32,
    F16,
    Q8_0,
}

impl std::str::FromStr for KvCacheFormat {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            other => Err(format!(
                "invalid KV cache format '{other}' (expected f32, f16, or q8_0)"
            )),
        }
    }
}

impl std::fmt::Display for KvCacheFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        })
    }
}

/// Single-copy Key-Value Cache stored directly inside an aligned `DeviceBuffer` (zero double-allocation;
/// automatically frees its `VirtualMemoryEngine` and `ModelMemoryManager` bytes on drop — JXV-C06).
///
/// Layout: `[layer_0 K, layer_0 V, layer_1 K, layer_1 V, ...]`; each section holds
/// `[max_seq_len, num_kv_heads, head_dim]` values encoded in `format`.
#[derive(Debug)]
pub struct KvCache {
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    elems_per_layer: usize,
    blocks_per_head: usize,
    format: KvCacheFormat,
    current_seq_len: usize,
    storage: TrackedKvBuffer,
}

impl KvCache {
    pub fn allocate(
        memory_mgr: &ModelMemoryManager,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> JxResult<Self> {
        Self::allocate_with_format(
            memory_mgr,
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            KvCacheFormat::F32,
        )
    }

    pub fn allocate_with_format(
        memory_mgr: &ModelMemoryManager,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        format: KvCacheFormat,
    ) -> JxResult<Self> {
        let elems_per_layer = max_seq_len
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| JxError::InvalidArgument("KV cache size overflow".into()))?;
        let blocks_per_head = head_dim.div_ceil(QK8_0);
        let section_bytes = match format {
            KvCacheFormat::F32 => elems_per_layer.checked_mul(std::mem::size_of::<f32>()),
            KvCacheFormat::F16 => elems_per_layer.checked_mul(std::mem::size_of::<u16>()),
            KvCacheFormat::Q8_0 => max_seq_len
                .checked_mul(num_kv_heads)
                .and_then(|v| v.checked_mul(blocks_per_head))
                .and_then(|v| v.checked_mul(std::mem::size_of::<BlockQ8_0>())),
        };
        let total_bytes = section_bytes
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(num_layers))
            .ok_or_else(|| JxError::InvalidArgument("KV cache byte size overflow".into()))?;

        let storage = memory_mgr.allocate_kv_cache_buffer(total_bytes)?;

        Ok(Self {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            elems_per_layer,
            blocks_per_head,
            format,
            current_seq_len: 0,
            storage,
        })
    }

    pub fn format(&self) -> KvCacheFormat {
        self.format
    }

    pub fn current_seq_len(&self) -> usize {
        self.current_seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn allocated_bytes(&self) -> usize {
        self.storage.bytes()
    }

    pub fn reset(&mut self) {
        self.current_seq_len = 0;
    }

    /// Returns whether this cache matches the requested geometry for safe pool reuse (R7.4).
    pub fn matches_shape(
        &self,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> bool {
        self.num_layers == num_layers
            && self.max_seq_len == max_seq_len
            && self.num_kv_heads == num_kv_heads
            && self.head_dim == head_dim
    }

    pub fn matches_shape_with_format(
        &self,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        format: KvCacheFormat,
    ) -> bool {
        self.format == format && self.matches_shape(num_layers, max_seq_len, num_kv_heads, head_dim)
    }

    /// Evicts `drop_count` oldest tokens immediately after `sink_tokens` across all layers in-place
    /// inside the aligned `DeviceBuffer`, preserving attention sinks and newest context (R7.4).
    pub fn evict_oldest_keeping_sinks(
        &mut self,
        sink_tokens: usize,
        drop_count: usize,
    ) -> JxResult<usize> {
        if drop_count == 0 {
            return Ok(self.current_seq_len);
        }
        if sink_tokens >= self.current_seq_len {
            return Err(JxError::InvalidArgument(format!(
                "sink_tokens ({sink_tokens}) must be < current_seq_len ({})",
                self.current_seq_len
            )));
        }
        let max_droppable = self.current_seq_len - sink_tokens;
        let actual_drop = drop_count.min(max_droppable);
        let tail_tokens = self.current_seq_len - sink_tokens - actual_drop;
        let token_bytes = match self.format {
            KvCacheFormat::F32 => self.num_kv_heads * self.head_dim * std::mem::size_of::<f32>(),
            KvCacheFormat::F16 => self.num_kv_heads * self.head_dim * std::mem::size_of::<u16>(),
            KvCacheFormat::Q8_0 => {
                self.num_kv_heads * self.blocks_per_head * std::mem::size_of::<BlockQ8_0>()
            }
        };
        let section_bytes = self.storage.bytes() / (self.num_layers * 2);

        if tail_tokens > 0 {
            let mut guard = self.storage.buffer().map_mut()?;
            let total_bytes = self.storage.bytes();
            // SAFETY: `DeviceBuffer` holds exactly `total_bytes` initialized storage bytes.
            let buf = unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr(), total_bytes) };
            let dst_off = sink_tokens * token_bytes;
            let src_off = (sink_tokens + actual_drop) * token_bytes;
            let copy_bytes = tail_tokens * token_bytes;

            for layer in 0..self.num_layers {
                let layer_base = layer * 2 * section_bytes;
                // Shift K
                buf.copy_within(
                    layer_base + src_off..layer_base + src_off + copy_bytes,
                    layer_base + dst_off,
                );
                // Shift V
                let v_base = layer_base + section_bytes;
                buf.copy_within(
                    v_base + src_off..v_base + src_off + copy_bytes,
                    v_base + dst_off,
                );
            }
        }
        self.current_seq_len -= actual_drop;
        Ok(self.current_seq_len)
    }

    /// Writes `new_tokens` of `k` and `v` (`[new_tokens, num_kv_heads, head_dim]`) for `layer` at `start_pos`
    /// directly into the aligned `DeviceBuffer` with zero auxiliary heap copies.
    pub fn write_layer(
        &mut self,
        layer: usize,
        start_pos: usize,
        new_tokens: usize,
        k_new: &[f32],
        v_new: &[f32],
    ) -> JxResult<()> {
        if layer >= self.num_layers {
            return Err(JxError::InvalidArgument(
                "KV cache layer out of bounds".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(new_tokens)
            .ok_or_else(|| JxError::InvalidArgument("KV cache position overflow".into()))?;
        if end_pos > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "KV cache context length exceeded ({end_pos} > {})",
                self.max_seq_len
            )));
        }
        let stride = self.num_kv_heads * self.head_dim;
        if k_new.len() != new_tokens * stride || v_new.len() != new_tokens * stride {
            return Err(JxError::InvalidArgument(
                "KV cache write slice mismatch".into(),
            ));
        }

        let mut guard = self.storage.buffer().map_mut()?;
        match self.format {
            KvCacheFormat::F32 => {
                let layer_base = layer * 2 * self.elems_per_layer;
                let k_off = layer_base + start_pos * stride;
                let v_off = layer_base + self.elems_per_layer + start_pos * stride;
                let total_f32 = self.num_layers * 2 * self.elems_per_layer;
                // SAFETY: `DeviceBuffer` guarantees >= 64-byte alignment (satisfies `f32` align=4)
                // and exact byte capacity >= `total_f32 * 4`.
                let buf_f32 = unsafe {
                    std::slice::from_raw_parts_mut(guard.as_mut_ptr() as *mut f32, total_f32)
                };
                buf_f32[k_off..k_off + k_new.len()].copy_from_slice(k_new);
                buf_f32[v_off..v_off + v_new.len()].copy_from_slice(v_new);
            }
            KvCacheFormat::F16 => {
                let layer_base = layer * 2 * self.elems_per_layer;
                let k_off = layer_base + start_pos * stride;
                let v_off = layer_base + self.elems_per_layer + start_pos * stride;
                let total_u16 = self.num_layers * 2 * self.elems_per_layer;
                // SAFETY: `DeviceBuffer` is >= 64-byte aligned and holds `total_u16` u16 values.
                let buf_u16 = unsafe {
                    std::slice::from_raw_parts_mut(guard.as_mut_ptr() as *mut u16, total_u16)
                };
                quantize_f32_to_f16(k_new, &mut buf_u16[k_off..k_off + k_new.len()]);
                quantize_f32_to_f16(v_new, &mut buf_u16[v_off..v_off + v_new.len()]);
            }
            KvCacheFormat::Q8_0 => {
                let section_blocks = self.max_seq_len * self.num_kv_heads * self.blocks_per_head;
                let token_blocks = self.num_kv_heads * self.blocks_per_head;
                let layer_base = layer * 2 * section_blocks;
                let k_off = layer_base + start_pos * token_blocks;
                let v_off = layer_base + section_blocks + start_pos * token_blocks;
                let total_blocks = self.num_layers * 2 * section_blocks;
                // SAFETY: DeviceBuffer is 64-byte aligned and BlockQ8_0 has align 2; capacity
                // covers `total_blocks` blocks.
                let buf_blocks = unsafe {
                    std::slice::from_raw_parts_mut(
                        guard.as_mut_ptr() as *mut BlockQ8_0,
                        total_blocks,
                    )
                };
                quantize_kv_to_q8_0(
                    k_new,
                    self.num_kv_heads,
                    self.head_dim,
                    self.blocks_per_head,
                    &mut buf_blocks[k_off..k_off + new_tokens * token_blocks],
                );
                quantize_kv_to_q8_0(
                    v_new,
                    self.num_kv_heads,
                    self.head_dim,
                    self.blocks_per_head,
                    &mut buf_blocks[v_off..v_off + new_tokens * token_blocks],
                );
            }
        }

        if end_pos > self.current_seq_len {
            self.current_seq_len = end_pos;
        }
        Ok(())
    }

    /// Executes a read-only closure with direct zero-copy `&[f32]` views of `(k_hist, v_hist)`
    /// mapped from the underlying `DeviceBuffer`.
    pub fn with_layer_kv<R>(
        &self,
        layer: usize,
        total_seq_len: usize,
        f: impl FnOnce(&[f32], &[f32]) -> JxResult<R>,
    ) -> JxResult<R> {
        if layer >= self.num_layers {
            return Err(JxError::InvalidArgument(
                "KV cache layer out of bounds".into(),
            ));
        }
        if total_seq_len > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "KV cache read exceeds max_seq_len ({total_seq_len} > {})",
                self.max_seq_len
            )));
        }
        let len = total_seq_len * self.num_kv_heads * self.head_dim;
        let guard = self.storage.buffer().map()?;
        match self.format {
            KvCacheFormat::F32 => {
                let layer_base = layer * 2 * self.elems_per_layer;
                let k_start = layer_base;
                let v_start = layer_base + self.elems_per_layer;
                let total_f32 = self.num_layers * 2 * self.elems_per_layer;
                // SAFETY: `DeviceBuffer` is >= 64B aligned and holds `total_f32` floats.
                let buf_f32 =
                    unsafe { std::slice::from_raw_parts(guard.as_ptr() as *const f32, total_f32) };
                f(
                    &buf_f32[k_start..k_start + len],
                    &buf_f32[v_start..v_start + len],
                )
            }
            KvCacheFormat::F16 => {
                let layer_base = layer * 2 * self.elems_per_layer;
                let v_start = layer_base + self.elems_per_layer;
                let total_u16 = self.num_layers * 2 * self.elems_per_layer;
                // SAFETY: DeviceBuffer is >=64B aligned and holds `total_u16` u16 values.
                let buf_u16 =
                    unsafe { std::slice::from_raw_parts(guard.as_ptr() as *const u16, total_u16) };
                let k_src = &buf_u16[layer_base..layer_base + len];
                let v_src = &buf_u16[v_start..v_start + len];
                QUANTIZED_LAYER_SCRATCH.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    slot.0.resize(len, 0.0);
                    slot.1.resize(len, 0.0);
                    dequantize_f16_slice(k_src, &mut slot.0[..len]);
                    dequantize_f16_slice(v_src, &mut slot.1[..len]);
                    f(&slot.0[..len], &slot.1[..len])
                })
            }
            KvCacheFormat::Q8_0 => {
                let section_blocks = self.max_seq_len * self.num_kv_heads * self.blocks_per_head;
                let layer_base = layer * 2 * section_blocks;
                let v_start = layer_base + section_blocks;
                let total_blocks = self.num_layers * 2 * section_blocks;
                let blocks_len = total_seq_len * self.num_kv_heads * self.blocks_per_head;
                // SAFETY: DeviceBuffer is >=64B aligned and holds `total_blocks` blocks.
                let buf_blocks = unsafe {
                    std::slice::from_raw_parts(guard.as_ptr() as *const BlockQ8_0, total_blocks)
                };
                let k_src = &buf_blocks[layer_base..layer_base + blocks_len];
                let v_src = &buf_blocks[v_start..v_start + blocks_len];
                QUANTIZED_LAYER_SCRATCH.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    slot.0.resize(len, 0.0);
                    slot.1.resize(len, 0.0);
                    dequantize_q8_0_rows(
                        k_src,
                        total_seq_len,
                        self.num_kv_heads,
                        self.blocks_per_head,
                        self.head_dim,
                        &mut slot.0[..len],
                    );
                    dequantize_q8_0_rows(
                        v_src,
                        total_seq_len,
                        self.num_kv_heads,
                        self.blocks_per_head,
                        self.head_dim,
                        &mut slot.1[..len],
                    );
                    f(&slot.0[..len], &slot.1[..len])
                })
            }
        }
    }

    /// Format-aware causal GQA for `layer` over this cache.
    pub fn grouped_query_attention_f32(
        &self,
        layer: usize,
        q: &[f32],
        out: &mut [f32],
        q_seq_len: usize,
        start_pos: usize,
        num_q_heads: usize,
    ) -> JxResult<()> {
        self.attention_impl(layer, q, out, q_seq_len, start_pos, num_q_heads, None)
    }

    /// Format-aware causal GQA for `layer`, parallelizing across heads/positions when worthwhile.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_query_attention_f32_parallel(
        &self,
        layer: usize,
        q: &[f32],
        out: &mut [f32],
        q_seq_len: usize,
        start_pos: usize,
        num_q_heads: usize,
        executor: Option<&jxvgpu_scheduler::ParallelExecutor>,
    ) -> JxResult<()> {
        self.attention_impl(layer, q, out, q_seq_len, start_pos, num_q_heads, executor)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_impl(
        &self,
        layer: usize,
        q: &[f32],
        out: &mut [f32],
        q_seq_len: usize,
        start_pos: usize,
        num_q_heads: usize,
        executor: Option<&jxvgpu_scheduler::ParallelExecutor>,
    ) -> JxResult<()> {
        if layer >= self.num_layers {
            return Err(JxError::InvalidArgument(
                "KV cache layer out of bounds".into(),
            ));
        }
        let total_seq_len = start_pos
            .checked_add(q_seq_len)
            .ok_or_else(|| JxError::InvalidArgument("KV cache position overflow".into()))?;
        if total_seq_len > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "KV cache read exceeds max_seq_len ({total_seq_len} > {})",
                self.max_seq_len
            )));
        }
        let stride = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| JxError::InvalidArgument("KV cache stride overflow".into()))?;
        let kv_len = total_seq_len
            .checked_mul(stride)
            .ok_or_else(|| JxError::InvalidArgument("KV cache read size overflow".into()))?;

        let guard = self.storage.buffer().map()?;
        match self.format {
            KvCacheFormat::F32 => {
                let layer_base = layer * 2 * self.elems_per_layer;
                let v_start = layer_base + self.elems_per_layer;
                let total_f32 = self.num_layers * 2 * self.elems_per_layer;
                // SAFETY: DeviceBuffer is >=64B aligned and holds `total_f32` floats.
                let buf =
                    unsafe { std::slice::from_raw_parts(guard.as_ptr() as *const f32, total_f32) };
                grouped_query_attention_f32_parallel(
                    q,
                    &buf[layer_base..layer_base + kv_len],
                    &buf[v_start..v_start + kv_len],
                    out,
                    q_seq_len,
                    start_pos,
                    num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    executor,
                )
            }
            KvCacheFormat::F16 => {
                let layer_base = layer * 2 * self.elems_per_layer;
                let v_start = layer_base + self.elems_per_layer;
                let total_u16 = self.num_layers * 2 * self.elems_per_layer;
                // SAFETY: DeviceBuffer is >=64B aligned and holds `total_u16` u16 values.
                let buf =
                    unsafe { std::slice::from_raw_parts(guard.as_ptr() as *const u16, total_u16) };
                gqa_dispatch::<F16KvView>(
                    q,
                    F16KvView::new(&buf[layer_base..layer_base + kv_len]),
                    F16KvView::new(&buf[v_start..v_start + kv_len]),
                    out,
                    q_seq_len,
                    start_pos,
                    num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    executor,
                )
            }
            KvCacheFormat::Q8_0 => {
                let section_blocks = self.max_seq_len * self.num_kv_heads * self.blocks_per_head;
                let layer_base = layer * 2 * section_blocks;
                let v_start = layer_base + section_blocks;
                let total_blocks = self.num_layers * 2 * section_blocks;
                let blocks_len = total_seq_len * self.num_kv_heads * self.blocks_per_head;
                // SAFETY: DeviceBuffer is >=64B aligned and holds `total_blocks` blocks.
                let buf = unsafe {
                    std::slice::from_raw_parts(guard.as_ptr() as *const BlockQ8_0, total_blocks)
                };
                gqa_dispatch::<Q8KvView>(
                    q,
                    Q8KvView::new(
                        &buf[layer_base..layer_base + blocks_len],
                        self.blocks_per_head,
                    ),
                    Q8KvView::new(&buf[v_start..v_start + blocks_len], self.blocks_per_head),
                    out,
                    q_seq_len,
                    start_pos,
                    num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    executor,
                )
            }
        }
    }
}

/// Computes causal Grouped-Query Attention (GQA) over cached keys and values, automatically
/// parallelizing across query heads when `q_seq_len == 1` and long-context work exceeds the
/// thread-barrier crossover threshold (`valid_kv_len * num_q_heads * head_dim >= 131_072`).
#[allow(clippy::too_many_arguments)]
pub fn grouped_query_attention_f32_parallel(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    q_seq_len: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    executor: Option<&jxvgpu_scheduler::ParallelExecutor>,
) -> JxResult<()> {
    let work = (start_pos + q_seq_len)
        .saturating_mul(num_q_heads)
        .saturating_mul(head_dim);
    // Parallel over (query position, head) tasks. Prefill (many query positions) parallelizes at a
    // low threshold; single-query decode only pays the barrier when the context is long enough.
    let threshold = if q_seq_len > 1 { 32_768 } else { 131_072 };
    let use_parallel =
        num_q_heads >= 2 && work >= threshold && executor.is_some_and(|e| e.num_workers() > 1);

    if !use_parallel {
        return grouped_query_attention_f32(
            q,
            k_cache,
            v_cache,
            out,
            q_seq_len,
            start_pos,
            num_q_heads,
            num_kv_heads,
            head_dim,
        );
    }

    if num_kv_heads == 0 || head_dim == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(JxError::InvalidArgument(format!(
            "invalid GQA head geometry: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )));
    }
    let required_q = q_seq_len
        .checked_mul(num_q_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| JxError::InvalidArgument("GQA q size overflow".into()))?;
    let required_kv = (start_pos + q_seq_len)
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| JxError::InvalidArgument("GQA kv size overflow".into()))?;
    if q.len() < required_q
        || out.len() < required_q
        || k_cache.len() < required_kv
        || v_cache.len() < required_kv
    {
        return Err(JxError::InvalidArgument(
            "GQA buffer length smaller than required geometry".into(),
        ));
    }

    let exec = executor.expect("checked above");
    let gqa_group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let total_tasks = q_seq_len * num_q_heads;
    let chunk = total_tasks.div_ceil(exec.num_workers()).max(1);
    let max_kv_len = start_pos + q_seq_len;

    #[derive(Clone, Copy)]
    struct ConstPtr(*const f32);
    impl ConstPtr {
        #[inline(always)]
        fn get(self) -> *const f32 {
            self.0
        }
    }
    unsafe impl Send for ConstPtr {}
    unsafe impl Sync for ConstPtr {}
    #[derive(Clone, Copy)]
    struct MutPtr(*mut f32);
    impl MutPtr {
        #[inline(always)]
        fn get(self) -> *mut f32 {
            self.0
        }
    }
    unsafe impl Send for MutPtr {}
    unsafe impl Sync for MutPtr {}

    let pq = ConstPtr(q.as_ptr());
    let pk = ConstPtr(k_cache.as_ptr());
    let pv = ConstPtr(v_cache.as_ptr());
    let po = MutPtr(out.as_mut_ptr());
    let q_len = q.len();
    let k_len = k_cache.len();
    let v_len = v_cache.len();

    exec.parallel_for(total_tasks, chunk, move |t_start, t_end| {
        // SAFETY: Read-only Q/K/V and disjoint per-task output slices outlive `parallel_for`.
        let q_ref = unsafe { std::slice::from_raw_parts(pq.get(), q_len) };
        let k_ref = unsafe { std::slice::from_raw_parts(pk.get(), k_len) };
        let v_ref = unsafe { std::slice::from_raw_parts(pv.get(), v_len) };
        const STACK_SEQ: usize = 1024;
        let mut scores_stack = [0.0f32; STACK_SEQ];
        let mut scores_heap = Vec::new();
        let scores: &mut [f32] = if max_kv_len <= STACK_SEQ {
            &mut scores_stack[..max_kv_len]
        } else {
            scores_heap.resize(max_kv_len, 0.0f32);
            &mut scores_heap[..]
        };

        for task in t_start..t_end {
            let sq = task / num_q_heads;
            let qh = task % num_q_heads;
            let kvh = qh / gqa_group;
            let valid_kv_len = start_pos + sq + 1;
            let q_vec = &q_ref[task * head_dim..(task + 1) * head_dim];
            let out_vec =
                unsafe { std::slice::from_raw_parts_mut(po.get().add(task * head_dim), head_dim) };
            attention_head(
                q_vec,
                k_ref,
                v_ref,
                num_kv_heads,
                kvh,
                head_dim,
                valid_kv_len,
                &mut scores[..valid_kv_len],
                out_vec,
                scale,
            )?;
        }
        Ok(())
    })
}

/// Computes causal Grouped-Query Attention (GQA) over cached keys and values.
#[allow(clippy::too_many_arguments)]
pub fn grouped_query_attention_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    q_seq_len: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> JxResult<()> {
    let total_seq_len = start_pos + q_seq_len;
    let gqa_group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    const STACK_SEQ: usize = 1024;
    let mut scores_stack = [0.0f32; STACK_SEQ];
    let mut scores_heap = Vec::new();
    let scores: &mut [f32] = if total_seq_len <= STACK_SEQ {
        &mut scores_stack[..total_seq_len]
    } else {
        scores_heap.resize(total_seq_len, 0.0f32);
        &mut scores_heap[..]
    };

    for sq in 0..q_seq_len {
        let global_q_pos = start_pos + sq;
        let valid_kv_len = global_q_pos + 1; // causal mask: only attend to t_kv <= global_q_pos

        for qh in 0..num_q_heads {
            let kvh = qh / gqa_group;
            let q_base = (sq * num_q_heads + qh) * head_dim;
            let q_vec = &q[q_base..q_base + head_dim];

            let out_base = (sq * num_q_heads + qh) * head_dim;
            attention_head(
                q_vec,
                k_cache,
                v_cache,
                num_kv_heads,
                kvh,
                head_dim,
                valid_kv_len,
                scores,
                &mut out[out_base..out_base + head_dim],
                scale,
            )?;
        }
    }

    Ok(())
}

/// Policy governing KV-cache behavior when a sequence reaches `max_seq_len` (R7.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheEvictionPolicy {
    /// Strict context window enforcement: stop or return `ResourceLimitExceeded` at `max_seq_len`.
    ErrorOnFull,
    /// Evict oldest tokens after `sink_tokens` when context fills so long sessions stay bounded.
    SlidingWindow { sink_tokens: usize },
}

/// Reusable pool of pre-allocated aligned `KvCache` buffers eliminating repeated `DeviceBuffer`
/// allocations across slots in `ContinuousBatchScheduler` (R7.4).
#[derive(Debug)]
pub struct KvCachePool {
    max_cached: usize,
    cached: Vec<KvCache>,
    hits: u64,
    misses: u64,
}

impl KvCachePool {
    pub fn new(max_cached: usize) -> Self {
        Self {
            max_cached,
            cached: Vec::with_capacity(max_cached),
            hits: 0,
            misses: 0,
        }
    }

    pub fn acquire(
        &mut self,
        memory_mgr: &ModelMemoryManager,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> JxResult<KvCache> {
        self.acquire_with_format(
            memory_mgr,
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            KvCacheFormat::F32,
        )
    }

    pub fn acquire_with_format(
        &mut self,
        memory_mgr: &ModelMemoryManager,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        format: KvCacheFormat,
    ) -> JxResult<KvCache> {
        if let Some(pos) = self.cached.iter().position(|c| {
            c.matches_shape_with_format(num_layers, max_seq_len, num_kv_heads, head_dim, format)
        }) {
            let mut cache = self.cached.swap_remove(pos);
            cache.reset();
            self.hits += 1;
            return Ok(cache);
        }
        self.misses += 1;
        KvCache::allocate_with_format(
            memory_mgr,
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            format,
        )
    }

    pub fn release(&mut self, mut cache: KvCache) {
        cache.reset();
        if self.cached.len() < self.max_cached {
            self.cached.push(cache);
        }
        // Else dropped immediately, releasing DeviceBuffer & decrementing kv_cache_bytes.
    }

    pub fn trim(&mut self) {
        self.cached.clear();
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn cached_count(&self) -> usize {
        self.cached.len()
    }
}

/// Computes attention for one query head over the cached keys/values.
///
/// Both the parallel and sequential entry points route through here so their outputs stay
/// bit-identical, and the runtime-selected SIMD kernel sits behind the same geometry checks.
#[allow(clippy::too_many_arguments)]
fn attention_head(
    q_vec: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    valid_kv_len: usize,
    scores: &mut [f32],
    out_vec: &mut [f32],
    scale: f32,
) -> JxResult<()> {
    if valid_kv_len == 0 || head_dim == 0 {
        out_vec.fill(0.0);
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_attn::avx2_fma_available() {
            // SAFETY: AVX2+FMA was detected at runtime, and every buffer was sized by the shape
            // checks in the callers (`scores >= valid_kv_len`, `out_vec == head_dim`, and the
            // caches cover `(valid_kv_len - 1) * num_kv_heads + kvh` key/value rows).
            unsafe {
                x86_attn::head_attention_avx2(
                    q_vec.as_ptr(),
                    k_cache.as_ptr(),
                    v_cache.as_ptr(),
                    num_kv_heads,
                    kvh,
                    head_dim,
                    valid_kv_len,
                    scores.as_mut_ptr(),
                    out_vec.as_mut_ptr(),
                    scale,
                );
            }
            return Ok(());
        }
    }

    attention_head_scalar(
        q_vec,
        k_cache,
        v_cache,
        num_kv_heads,
        kvh,
        head_dim,
        valid_kv_len,
        scores,
        out_vec,
        scale,
    )
}

/// Portable attention for one query head (used when no runtime SIMD kernel applies).
#[allow(clippy::too_many_arguments)]
fn attention_head_scalar(
    q_vec: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    valid_kv_len: usize,
    scores: &mut [f32],
    out_vec: &mut [f32],
    scale: f32,
) -> JxResult<()> {
    for (tkv, score_slot) in scores.iter_mut().enumerate().take(valid_kv_len) {
        let k_base = (tkv * num_kv_heads + kvh) * head_dim;
        let k_vec = &k_cache[k_base..k_base + head_dim];
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let chunks = head_dim / 4;
        for c in 0..chunks {
            let i = c * 4;
            d0 += q_vec[i] * k_vec[i];
            d1 += q_vec[i + 1] * k_vec[i + 1];
            d2 += q_vec[i + 2] * k_vec[i + 2];
            d3 += q_vec[i + 3] * k_vec[i + 3];
        }
        let mut dot = (d0 + d1) + (d2 + d3);
        for i in (chunks * 4)..head_dim {
            dot += q_vec[i] * k_vec[i];
        }
        *score_slot = dot * scale;
    }

    const STACK_SEQ: usize = 1024;
    let mut probs_stack = [0.0f32; STACK_SEQ];
    let mut probs_heap = Vec::new();
    let probs: &mut [f32] = if valid_kv_len <= STACK_SEQ {
        &mut probs_stack[..valid_kv_len]
    } else {
        probs_heap.resize(valid_kv_len, 0.0f32);
        &mut probs_heap[..]
    };
    softmax_f32(&scores[..valid_kv_len], &mut probs[..valid_kv_len])?;

    out_vec.fill(0.0);
    for (tkv, &p) in probs.iter().enumerate().take(valid_kv_len) {
        let v_base = (tkv * num_kv_heads + kvh) * head_dim;
        let v_vec = &v_cache[v_base..v_base + head_dim];
        for (dst, &v) in out_vec.iter_mut().zip(v_vec.iter()) {
            *dst += p * v;
        }
    }
    Ok(())
}

thread_local! {
    static QUANTIZED_LAYER_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

fn quantize_f32_to_f16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86_attn::avx2_f16c_available() {
            // SAFETY: runtime detection guarantees AVX2+F16C; lengths are equal.
            unsafe { x86_attn::quantize_f16_avx2(src, dst) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16(s);
    }
}

fn dequantize_f16_slice(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86_attn::avx2_f16c_available() {
            // SAFETY: runtime detection guarantees AVX2+F16C; lengths are equal.
            unsafe { x86_attn::dequantize_f16_avx2(src, dst) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(s);
    }
}

fn quantize_q8_0_block(src: &[f32], dst: &mut BlockQ8_0) {
    debug_assert!(src.len() <= QK8_0);
    let count = src.len();
    let mut qs = [0i8; QK8_0];
    let mut amax = 0.0f32;
    for &x in src {
        if !x.is_finite() {
            // A non-finite value cannot be represented by int8 lanes; record a NaN scale so
            // dequantization stays non-finite instead of producing inf * 0 = NaN unpredictably.
            *dst = BlockQ8_0 {
                d_f16: f32_to_f16(f32::NAN),
                qs,
            };
            return;
        }
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        *dst = BlockQ8_0 {
            d_f16: f32_to_f16(0.0),
            qs,
        };
        return;
    }

    let mut d_f16 = f32_to_f16(amax / 127.0);
    let mut dequant_scale = f16_to_f32(d_f16);
    if !dequant_scale.is_finite() {
        d_f16 = f32_to_f16(65504.0);
        dequant_scale = f16_to_f32(d_f16);
    }
    let inv = if dequant_scale != 0.0 && dequant_scale.is_finite() {
        1.0 / dequant_scale
    } else {
        0.0
    };

    #[cfg(target_arch = "x86_64")]
    {
        if count == QK8_0 && x86_attn::avx2_available() {
            // SAFETY: AVX2 detected; `src` has 32 floats and `qs` has 32 bytes.
            unsafe {
                x86_attn::quantize_q8_0_block_avx2(src.as_ptr(), inv, qs.as_mut_ptr());
            }
            *dst = BlockQ8_0 { d_f16, qs };
            return;
        }
    }
    for (i, &x) in src.iter().enumerate() {
        qs[i] = (x * inv).round().clamp(-127.0, 127.0) as i8;
    }
    *dst = BlockQ8_0 { d_f16, qs };
}

fn quantize_kv_to_q8_0(
    src: &[f32],
    num_kv_heads: usize,
    head_dim: usize,
    blocks_per_head: usize,
    dst: &mut [BlockQ8_0],
) {
    let stride = num_kv_heads * head_dim;
    if stride == 0 {
        return;
    }
    let rows = src.len() / stride;
    debug_assert_eq!(rows * num_kv_heads * blocks_per_head, dst.len());
    for row in 0..rows {
        for h in 0..num_kv_heads {
            let head_src = &src[((row * num_kv_heads + h) * head_dim)..][..head_dim];
            let head_dst =
                &mut dst[((row * num_kv_heads + h) * blocks_per_head)..][..blocks_per_head];
            for (b, block_dst) in head_dst.iter_mut().enumerate() {
                let start = b * QK8_0;
                let count = (head_dim - start).min(QK8_0);
                quantize_q8_0_block(&head_src[start..start + count], block_dst);
            }
        }
    }
}

fn dequantize_q8_0_rows(
    blocks: &[BlockQ8_0],
    total_seq_len: usize,
    num_kv_heads: usize,
    blocks_per_head: usize,
    head_dim: usize,
    dst: &mut [f32],
) {
    let stride = num_kv_heads * head_dim;
    for token in 0..total_seq_len {
        for h in 0..num_kv_heads {
            let head_dst = &mut dst[(token * stride + h * head_dim)..][..head_dim];
            let row = (token * num_kv_heads + h) * blocks_per_head;
            for (b, blk) in blocks[row..row + blocks_per_head].iter().enumerate() {
                let start = b * QK8_0;
                let count = (head_dim - start).min(QK8_0);
                let scale = f16_to_f32(blk.d_f16);
                if scale == 0.0 {
                    head_dst[start..start + count].fill(0.0);
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if x86_attn::avx2_available() {
                        // SAFETY: AVX2 detected; `count <= 32` and dst has `count` floats.
                        unsafe {
                            x86_attn::dequantize_q8_0_block_avx2(
                                blk.qs.as_ptr(),
                                scale,
                                head_dst.as_mut_ptr().add(start),
                                count,
                            )
                        };
                        continue;
                    }
                }
                for (j, &q) in blk.qs[..count].iter().enumerate() {
                    head_dst[start + j] = scale * (q as f32);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_head_f16(
    q_vec: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    num_kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    valid_kv_len: usize,
    scores: &mut [f32],
    out_vec: &mut [f32],
    scale: f32,
) -> JxResult<()> {
    if valid_kv_len == 0 || head_dim == 0 {
        out_vec.fill(0.0);
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_attn::avx2_f16c_available() {
            // SAFETY: AVX2+FMA+F16C detected and buffers were shape-validated by callers.
            unsafe {
                x86_attn::head_attention_f16_avx2(
                    q_vec.as_ptr(),
                    k_cache.as_ptr(),
                    v_cache.as_ptr(),
                    num_kv_heads,
                    kvh,
                    head_dim,
                    valid_kv_len,
                    scores.as_mut_ptr(),
                    out_vec.as_mut_ptr(),
                    scale,
                );
            }
            return Ok(());
        }
    }
    attention_head_f16_scalar(
        q_vec,
        k_cache,
        v_cache,
        num_kv_heads,
        kvh,
        head_dim,
        valid_kv_len,
        scores,
        out_vec,
        scale,
    )
}

#[allow(clippy::too_many_arguments)]
fn attention_head_f16_scalar(
    q_vec: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    num_kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    valid_kv_len: usize,
    scores: &mut [f32],
    out_vec: &mut [f32],
    scale: f32,
) -> JxResult<()> {
    for (tkv, score_slot) in scores.iter_mut().enumerate().take(valid_kv_len) {
        let k_base = (tkv * num_kv_heads + kvh) * head_dim;
        let k_vec = &k_cache[k_base..k_base + head_dim];
        let mut dot = 0.0f32;
        for (qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
            dot += qv * f16_to_f32(kv);
        }
        *score_slot = dot * scale;
    }

    const STACK_SEQ: usize = 1024;
    let mut probs_stack = [0.0f32; STACK_SEQ];
    let mut probs_heap = Vec::new();
    let probs: &mut [f32] = if valid_kv_len <= STACK_SEQ {
        &mut probs_stack[..valid_kv_len]
    } else {
        probs_heap.resize(valid_kv_len, 0.0f32);
        &mut probs_heap[..]
    };
    softmax_f32(&scores[..valid_kv_len], &mut probs[..valid_kv_len])?;

    out_vec.fill(0.0);
    for (tkv, &p) in probs.iter().enumerate().take(valid_kv_len) {
        let v_base = (tkv * num_kv_heads + kvh) * head_dim;
        let v_vec = &v_cache[v_base..v_base + head_dim];
        for (dst, &v) in out_vec.iter_mut().zip(v_vec.iter()) {
            *dst += p * f16_to_f32(v);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_head_q8_0(
    q_vec: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    blocks_per_head: usize,
    num_kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    valid_kv_len: usize,
    scores: &mut [f32],
    out_vec: &mut [f32],
    scale: f32,
) -> JxResult<()> {
    if valid_kv_len == 0 || head_dim == 0 {
        out_vec.fill(0.0);
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86_attn::avx2_fma_f16c_available() {
            // SAFETY: AVX2+FMA+F16C detected and buffers were shape-validated by callers.
            unsafe {
                x86_attn::head_attention_q8_avx2(
                    q_vec.as_ptr(),
                    k_cache.as_ptr(),
                    v_cache.as_ptr(),
                    blocks_per_head,
                    num_kv_heads,
                    kvh,
                    head_dim,
                    valid_kv_len,
                    scores.as_mut_ptr(),
                    out_vec.as_mut_ptr(),
                    scale,
                );
            }
            return Ok(());
        }
    }
    attention_head_q8_0_scalar(
        q_vec,
        k_cache,
        v_cache,
        blocks_per_head,
        num_kv_heads,
        kvh,
        head_dim,
        valid_kv_len,
        scores,
        out_vec,
        scale,
    )
}

#[allow(clippy::too_many_arguments)]
fn attention_head_q8_0_scalar(
    q_vec: &[f32],
    k_cache: &[BlockQ8_0],
    v_cache: &[BlockQ8_0],
    blocks_per_head: usize,
    num_kv_heads: usize,
    kvh: usize,
    head_dim: usize,
    valid_kv_len: usize,
    scores: &mut [f32],
    out_vec: &mut [f32],
    scale: f32,
) -> JxResult<()> {
    for (tkv, score_slot) in scores.iter_mut().enumerate().take(valid_kv_len) {
        let row = (tkv * num_kv_heads + kvh) * blocks_per_head;
        let mut dot = 0.0f32;
        for (b, blk) in k_cache[row..row + blocks_per_head].iter().enumerate() {
            let start = b * QK8_0;
            let count = (head_dim - start).min(QK8_0);
            let mut block_dot = 0.0f32;
            for (j, &q) in blk.qs[..count].iter().enumerate() {
                block_dot += q_vec[start + j] * (q as f32);
            }
            dot += f16_to_f32(blk.d_f16) * block_dot;
        }
        *score_slot = dot * scale;
    }

    const STACK_SEQ: usize = 1024;
    let mut probs_stack = [0.0f32; STACK_SEQ];
    let mut probs_heap = Vec::new();
    let probs: &mut [f32] = if valid_kv_len <= STACK_SEQ {
        &mut probs_stack[..valid_kv_len]
    } else {
        probs_heap.resize(valid_kv_len, 0.0f32);
        &mut probs_heap[..]
    };
    softmax_f32(&scores[..valid_kv_len], &mut probs[..valid_kv_len])?;

    out_vec.fill(0.0);
    for (tkv, &p) in probs.iter().enumerate().take(valid_kv_len) {
        let row = (tkv * num_kv_heads + kvh) * blocks_per_head;
        for (b, blk) in v_cache[row..row + blocks_per_head].iter().enumerate() {
            let start = b * QK8_0;
            let count = (head_dim - start).min(QK8_0);
            let w = p * f16_to_f32(blk.d_f16);
            for (j, &q) in blk.qs[..count].iter().enumerate() {
                out_vec[start + j] += w * (q as f32);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct F16KvView {
    ptr: *const u16,
    len: usize,
}

impl F16KvView {
    fn new(slice: &[u16]) -> Self {
        Self {
            ptr: slice.as_ptr(),
            len: slice.len(),
        }
    }
}

// SAFETY: views only expose immutable cache storage that outlives parallel_for.
unsafe impl Send for F16KvView {}
unsafe impl Sync for F16KvView {}

#[derive(Clone, Copy)]
struct Q8KvView {
    ptr: *const BlockQ8_0,
    len: usize,
    blocks_per_head: usize,
}

impl Q8KvView {
    fn new(slice: &[BlockQ8_0], blocks_per_head: usize) -> Self {
        Self {
            ptr: slice.as_ptr(),
            len: slice.len(),
            blocks_per_head,
        }
    }
}

// SAFETY: views only expose immutable cache storage that outlives parallel_for.
unsafe impl Send for Q8KvView {}
unsafe impl Sync for Q8KvView {}

trait KvStorageView: Copy + Send + Sync + 'static {
    fn buf_len(&self) -> usize;
    fn required_len(&self, total_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn head_attention(
        q_vec: &[f32],
        k_cache: Self,
        v_cache: Self,
        num_kv_heads: usize,
        kvh: usize,
        head_dim: usize,
        valid_kv_len: usize,
        scores: &mut [f32],
        out_vec: &mut [f32],
        scale: f32,
    ) -> JxResult<()>;
}

impl KvStorageView for F16KvView {
    fn buf_len(&self) -> usize {
        self.len
    }

    fn required_len(&self, total_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> usize {
        total_seq_len
            .saturating_mul(num_kv_heads)
            .saturating_mul(head_dim)
    }

    #[allow(clippy::too_many_arguments)]
    fn head_attention(
        q_vec: &[f32],
        k_cache: Self,
        v_cache: Self,
        num_kv_heads: usize,
        kvh: usize,
        head_dim: usize,
        valid_kv_len: usize,
        scores: &mut [f32],
        out_vec: &mut [f32],
        scale: f32,
    ) -> JxResult<()> {
        // SAFETY: slices were validated to cover the geometry and outlive the call.
        let k_slice = unsafe { std::slice::from_raw_parts(k_cache.ptr, k_cache.len) };
        // SAFETY: same as above for the value cache view.
        let v_slice = unsafe { std::slice::from_raw_parts(v_cache.ptr, v_cache.len) };
        attention_head_f16(
            q_vec,
            k_slice,
            v_slice,
            num_kv_heads,
            kvh,
            head_dim,
            valid_kv_len,
            scores,
            out_vec,
            scale,
        )
    }
}

impl KvStorageView for Q8KvView {
    fn buf_len(&self) -> usize {
        self.len
    }

    fn required_len(&self, total_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> usize {
        let _ = head_dim;
        total_seq_len
            .saturating_mul(num_kv_heads)
            .saturating_mul(self.blocks_per_head)
    }

    #[allow(clippy::too_many_arguments)]
    fn head_attention(
        q_vec: &[f32],
        k_cache: Self,
        v_cache: Self,
        num_kv_heads: usize,
        kvh: usize,
        head_dim: usize,
        valid_kv_len: usize,
        scores: &mut [f32],
        out_vec: &mut [f32],
        scale: f32,
    ) -> JxResult<()> {
        // SAFETY: slices were validated to cover the geometry and outlive the call.
        let k_slice = unsafe { std::slice::from_raw_parts(k_cache.ptr, k_cache.len) };
        // SAFETY: same as above for the value cache view.
        let v_slice = unsafe { std::slice::from_raw_parts(v_cache.ptr, v_cache.len) };
        attention_head_q8_0(
            q_vec,
            k_slice,
            v_slice,
            k_cache.blocks_per_head,
            num_kv_heads,
            kvh,
            head_dim,
            valid_kv_len,
            scores,
            out_vec,
            scale,
        )
    }
}

#[derive(Clone, Copy)]
struct GqaConstPtr(*const f32);
impl GqaConstPtr {
    #[inline(always)]
    fn get(self) -> *const f32 {
        self.0
    }
}
// SAFETY: the pointed-to query buffer is immutable and lives for the parallel_for call.
unsafe impl Send for GqaConstPtr {}
unsafe impl Sync for GqaConstPtr {}

#[derive(Clone, Copy)]
struct GqaMutPtr(*mut f32);
impl GqaMutPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: tasks write disjoint output slices and the buffer lives for the parallel_for call.
unsafe impl Send for GqaMutPtr {}
unsafe impl Sync for GqaMutPtr {}

#[allow(clippy::too_many_arguments)]
fn gqa_dispatch<V: KvStorageView>(
    q: &[f32],
    k_cache: V,
    v_cache: V,
    out: &mut [f32],
    q_seq_len: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    executor: Option<&jxvgpu_scheduler::ParallelExecutor>,
) -> JxResult<()> {
    let work = start_pos
        .saturating_add(q_seq_len)
        .saturating_mul(num_q_heads)
        .saturating_mul(head_dim);
    let threshold = if q_seq_len > 1 { 32_768 } else { 131_072 };
    let use_parallel =
        num_q_heads >= 2 && work >= threshold && executor.is_some_and(|e| e.num_workers() > 1);

    if !use_parallel {
        return gqa_dispatch_sequential(
            q,
            k_cache,
            v_cache,
            out,
            q_seq_len,
            start_pos,
            num_q_heads,
            num_kv_heads,
            head_dim,
        );
    }

    if num_kv_heads == 0 || head_dim == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(JxError::InvalidArgument(format!(
            "invalid GQA head geometry: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )));
    }
    let required_q = q_seq_len
        .checked_mul(num_q_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| JxError::InvalidArgument("GQA q size overflow".into()))?;
    let total_seq_len = start_pos
        .checked_add(q_seq_len)
        .ok_or_else(|| JxError::InvalidArgument("GQA position overflow".into()))?;
    let required_kv = k_cache.required_len(total_seq_len, num_kv_heads, head_dim);
    if q.len() < required_q
        || out.len() < required_q
        || k_cache.buf_len() < required_kv
        || v_cache.buf_len() < required_kv
    {
        return Err(JxError::InvalidArgument(
            "GQA buffer length smaller than required geometry".into(),
        ));
    }

    let exec = executor.expect("checked above");
    let gqa_group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let total_tasks = q_seq_len * num_q_heads;
    let chunk = total_tasks.div_ceil(exec.num_workers()).max(1);
    let max_kv_len = total_seq_len;
    let pq = GqaConstPtr(q.as_ptr());
    let po = GqaMutPtr(out.as_mut_ptr());
    let q_len = q.len();

    exec.parallel_for(total_tasks, chunk, move |t_start, t_end| {
        // SAFETY: immutable query and disjoint per-task outputs outlive parallel_for.
        let q_ref = unsafe { std::slice::from_raw_parts(pq.get(), q_len) };
        const STACK_SEQ: usize = 1024;
        let mut scores_stack = [0.0f32; STACK_SEQ];
        let mut scores_heap = Vec::new();
        let scores: &mut [f32] = if max_kv_len <= STACK_SEQ {
            &mut scores_stack[..max_kv_len]
        } else {
            scores_heap.resize(max_kv_len, 0.0f32);
            &mut scores_heap[..]
        };

        for task in t_start..t_end {
            let sq = task / num_q_heads;
            let qh = task % num_q_heads;
            let kvh = qh / gqa_group;
            let valid_kv_len = start_pos + sq + 1;
            let q_vec = &q_ref[task * head_dim..(task + 1) * head_dim];
            // SAFETY: each task owns `out[task*head_dim..(task+1)*head_dim]`.
            let out_vec =
                unsafe { std::slice::from_raw_parts_mut(po.get().add(task * head_dim), head_dim) };
            V::head_attention(
                q_vec,
                k_cache,
                v_cache,
                num_kv_heads,
                kvh,
                head_dim,
                valid_kv_len,
                &mut scores[..valid_kv_len],
                out_vec,
                scale,
            )?;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn gqa_dispatch_sequential<V: KvStorageView>(
    q: &[f32],
    k_cache: V,
    v_cache: V,
    out: &mut [f32],
    q_seq_len: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> JxResult<()> {
    if num_kv_heads == 0 || head_dim == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(JxError::InvalidArgument(format!(
            "invalid GQA head geometry: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )));
    }
    let required_q = q_seq_len
        .checked_mul(num_q_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| JxError::InvalidArgument("GQA q size overflow".into()))?;
    let total_seq_len = start_pos
        .checked_add(q_seq_len)
        .ok_or_else(|| JxError::InvalidArgument("GQA position overflow".into()))?;
    let required_kv = k_cache.required_len(total_seq_len, num_kv_heads, head_dim);
    if q.len() < required_q
        || out.len() < required_q
        || k_cache.buf_len() < required_kv
        || v_cache.buf_len() < required_kv
    {
        return Err(JxError::InvalidArgument(
            "GQA buffer length smaller than required geometry".into(),
        ));
    }

    let gqa_group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    const STACK_SEQ: usize = 1024;
    let mut scores_stack = [0.0f32; STACK_SEQ];
    let mut scores_heap = Vec::new();
    let scores: &mut [f32] = if total_seq_len <= STACK_SEQ {
        &mut scores_stack[..total_seq_len]
    } else {
        scores_heap.resize(total_seq_len, 0.0f32);
        &mut scores_heap[..]
    };

    for sq in 0..q_seq_len {
        let global_q_pos = start_pos + sq;
        let valid_kv_len = global_q_pos + 1;
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_group;
            let q_base = (sq * num_q_heads + qh) * head_dim;
            let q_vec = &q[q_base..q_base + head_dim];
            let out_base = (sq * num_q_heads + qh) * head_dim;
            V::head_attention(
                q_vec,
                k_cache,
                v_cache,
                num_kv_heads,
                kvh,
                head_dim,
                valid_kv_len,
                &mut scores[..valid_kv_len],
                &mut out[out_base..out_base + head_dim],
                scale,
            )?;
        }
    }
    Ok(())
}

/// Fused single-head decode attention (QK^T -> softmax -> PV) for x86_64 with AVX2 + FMA.
#[cfg(target_arch = "x86_64")]
mod x86_attn {
    use std::arch::x86_64::*;

    #[inline]
    pub(super) fn avx2_fma_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    #[inline]
    pub(super) fn avx2_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[inline]
    pub(super) fn avx2_fma_f16c_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }

    #[inline]
    pub(super) fn avx2_f16c_available() -> bool {
        avx2_fma_f16c_available()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce_add(v: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), v);
        lanes.iter().sum()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce_max(v: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), v);
        lanes.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }

    /// Cephes-style vectorised `exp` (relative error ~1e-7, comparable to `f32::exp`).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp_ps(x: __m256) -> __m256 {
        let x = _mm256_min_ps(x, _mm256_set1_ps(88.37626));
        let x = _mm256_max_ps(x, _mm256_set1_ps(-88.37626));
        let fx = _mm256_floor_ps(_mm256_fmadd_ps(
            x,
            _mm256_set1_ps(std::f32::consts::LOG2_E),
            _mm256_set1_ps(0.5),
        ));
        let mut t = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.6933594), x);
        t = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-0.00021219444), t);
        let mut y = _mm256_set1_ps(0.00019875693);
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.0013981999));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.008333452));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.041665796));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.16666654));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(0.5));
        y = _mm256_fmadd_ps(y, _mm256_mul_ps(t, t), t);
        y = _mm256_add_ps(y, _mm256_set1_ps(1.0));
        let e = _mm256_max_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(-127));
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(e, _mm256_set1_epi32(127)),
            23,
        ));
        _mm256_mul_ps(y, pow2)
    }

    /// Attention for one head: scores, softmax and the value accumulation in three contiguous
    /// passes so K and V are each streamed once per head.
    ///
    /// # Safety
    ///
    /// Requires AVX2 + FMA on the calling CPU. `q` must hold `head_dim` floats, `scores` at least
    /// `valid_kv_len`, `out` at least `head_dim`, and both caches must cover
    /// `(valid_kv_len - 1) * num_kv_heads + kvh + 1` rows of `head_dim` floats.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn head_attention_avx2(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        num_kv_heads: usize,
        kvh: usize,
        head_dim: usize,
        valid_kv_len: usize,
        scores: *mut f32,
        out: *mut f32,
        scale: f32,
    ) {
        // 1. Scaled QK^T.
        for t in 0..valid_kv_len {
            let k = k_cache.add((t * num_kv_heads + kvh) * head_dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= head_dim {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), _mm256_loadu_ps(k.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q.add(i + 8)),
                    _mm256_loadu_ps(k.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q.add(i + 16)),
                    _mm256_loadu_ps(k.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q.add(i + 24)),
                    _mm256_loadu_ps(k.add(i + 24)),
                    a3,
                );
                i += 32;
            }
            while i + 8 <= head_dim {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), _mm256_loadu_ps(k.add(i)), a0);
                i += 8;
            }
            let mut dot = reduce_add(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            while i < head_dim {
                dot += *q.add(i) * *k.add(i);
                i += 1;
            }
            *scores.add(t) = dot * scale;
        }

        // 2. Softmax: row max, then exponentials written back over `scores`.
        let mut mvec = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 8 <= valid_kv_len {
            mvec = _mm256_max_ps(mvec, _mm256_loadu_ps(scores.add(i)));
            i += 8;
        }
        let mut m = reduce_max(mvec);
        while i < valid_kv_len {
            m = m.max(*scores.add(i));
            i += 1;
        }

        let mv = _mm256_set1_ps(m);
        let mut svec = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= valid_kv_len {
            let e = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(scores.add(i)), mv));
            _mm256_storeu_ps(scores.add(i), e);
            svec = _mm256_add_ps(svec, e);
            i += 8;
        }
        let mut sum = reduce_add(svec);
        while i < valid_kv_len {
            let e = (*scores.add(i) - m).exp();
            *scores.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv = 1.0f32 / sum;

        // 3. out = sum_t exp_t * V_t, normalised at the end so V is touched once per head.
        let inv_v = _mm256_set1_ps(inv);
        let mut c = 0usize;
        while c + 32 <= head_dim {
            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            let mut o2 = _mm256_setzero_ps();
            let mut o3 = _mm256_setzero_ps();
            for t in 0..valid_kv_len {
                let p = _mm256_set1_ps(*scores.add(t));
                let v = v_cache.add((t * num_kv_heads + kvh) * head_dim + c);
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), o0);
                o1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v.add(8)), o1);
                o2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v.add(16)), o2);
                o3 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v.add(24)), o3);
            }
            _mm256_storeu_ps(out.add(c), _mm256_mul_ps(o0, inv_v));
            _mm256_storeu_ps(out.add(c + 8), _mm256_mul_ps(o1, inv_v));
            _mm256_storeu_ps(out.add(c + 16), _mm256_mul_ps(o2, inv_v));
            _mm256_storeu_ps(out.add(c + 24), _mm256_mul_ps(o3, inv_v));
            c += 32;
        }
        while c + 8 <= head_dim {
            let mut o0 = _mm256_setzero_ps();
            for t in 0..valid_kv_len {
                let p = _mm256_set1_ps(*scores.add(t));
                let v = v_cache.add((t * num_kv_heads + kvh) * head_dim + c);
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), o0);
            }
            _mm256_storeu_ps(out.add(c), _mm256_mul_ps(o0, inv_v));
            c += 8;
        }
        while c < head_dim {
            let mut acc = 0.0f32;
            for t in 0..valid_kv_len {
                acc += *scores.add(t) * *v_cache.add((t * num_kv_heads + kvh) * head_dim + c);
            }
            *out.add(c) = acc * inv;
            c += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn softmax_normalize_avx2(scores: *mut f32, valid_kv_len: usize) -> f32 {
        let mut mvec = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 8 <= valid_kv_len {
            mvec = _mm256_max_ps(mvec, _mm256_loadu_ps(scores.add(i)));
            i += 8;
        }
        let mut m = reduce_max(mvec);
        while i < valid_kv_len {
            m = m.max(*scores.add(i));
            i += 1;
        }

        let mv = _mm256_set1_ps(m);
        let mut svec = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= valid_kv_len {
            let e = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(scores.add(i)), mv));
            _mm256_storeu_ps(scores.add(i), e);
            svec = _mm256_add_ps(svec, e);
            i += 8;
        }
        let mut sum = reduce_add(svec);
        while i < valid_kv_len {
            let e = (*scores.add(i) - m).exp();
            *scores.add(i) = e;
            sum += e;
            i += 1;
        }
        1.0f32 / sum
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn quantize_f16_avx2(src: &[f32], dst: &mut [u16]) {
        let n = src.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            let h = _mm256_cvtps_ph::<0>(v);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = super::f32_to_f16(*src.get_unchecked(i));
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn dequantize_f16_avx2(src: &[u16], dst: &mut [f32]) {
        let n = src.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let v = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = super::f16_to_f32(*src.get_unchecked(i));
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_q8_0_block_avx2(src: *const f32, inv: f32, qs: *mut i8) {
        let inv_v = _mm256_set1_ps(inv);
        let min_v = _mm256_set1_ps(-127.0);
        let max_v = _mm256_set1_ps(127.0);
        let mut c = 0usize;
        while c < 32 {
            let v = _mm256_loadu_ps(src.add(c));
            let scaled = _mm256_mul_ps(v, inv_v);
            let clamped = _mm256_min_ps(_mm256_max_ps(scaled, min_v), max_v);
            let iv = _mm256_cvtps_epi32(clamped);
            let lo = _mm256_castsi256_si128(iv);
            let hi = _mm256_extracti128_si256::<1>(iv);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(qs.add(c) as *mut __m128i, p8);
            c += 8;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dequantize_q8_0_block_avx2(
        qs: *const i8,
        scale: f32,
        dst: *mut f32,
        count: usize,
    ) {
        let scale_v = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= count {
            let bytes = _mm_loadl_epi64(qs.add(i) as *const __m128i);
            let ints = _mm256_cvtepi8_epi32(bytes);
            let vals = _mm256_cvtepi32_ps(ints);
            _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(vals, scale_v));
            i += 8;
        }
        while i < count {
            *dst.add(i) = scale * (*qs.add(i) as f32);
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn half_bits_to_f32(bits: u16) -> f32 {
        let hv = _mm_cvtsi32_si128(bits as i32);
        _mm_cvtss_f32(_mm_cvtph_ps(hv))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn load_q8_8_as_f32(p: *const i8) -> __m256 {
        let bytes = _mm_loadl_epi64(p as *const __m128i);
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes))
    }

    /// F16 cache attention for one head, dequantizing each f16 row into registers on the fly.
    ///
    /// # Safety
    ///
    /// Requires AVX2 + FMA + F16C. `q` holds `head_dim` floats, `scores` at least `valid_kv_len`,
    /// `out` at least `head_dim`, and both caches cover the same geometry as the f32 kernel.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn head_attention_f16_avx2(
        q: *const f32,
        k_cache: *const u16,
        v_cache: *const u16,
        num_kv_heads: usize,
        kvh: usize,
        head_dim: usize,
        valid_kv_len: usize,
        scores: *mut f32,
        out: *mut f32,
        scale: f32,
    ) {
        for t in 0..valid_kv_len {
            let k = k_cache.add((t * num_kv_heads + kvh) * head_dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= head_dim {
                let k0 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
                let k1 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 8) as *const __m128i));
                let k2 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 16) as *const __m128i));
                let k3 = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i + 24) as *const __m128i));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), k0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 8)), k1, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 16)), k2, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 24)), k3, a3);
                i += 32;
            }
            while i + 8 <= head_dim {
                let kv = _mm256_cvtph_ps(_mm_loadu_si128(k.add(i) as *const __m128i));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), kv, a0);
                i += 8;
            }
            let mut dot = reduce_add(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            while i < head_dim {
                dot += *q.add(i) * super::f16_to_f32(*k.add(i));
                i += 1;
            }
            *scores.add(t) = dot * scale;
        }

        let inv = softmax_normalize_avx2(scores, valid_kv_len);
        let inv_v = _mm256_set1_ps(inv);
        let mut c = 0usize;
        while c + 32 <= head_dim {
            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            let mut o2 = _mm256_setzero_ps();
            let mut o3 = _mm256_setzero_ps();
            for t in 0..valid_kv_len {
                let p = _mm256_set1_ps(*scores.add(t));
                let v = v_cache.add((t * num_kv_heads + kvh) * head_dim + c);
                o0 = _mm256_fmadd_ps(p, _mm256_cvtph_ps(_mm_loadu_si128(v as *const __m128i)), o0);
                o1 = _mm256_fmadd_ps(
                    p,
                    _mm256_cvtph_ps(_mm_loadu_si128(v.add(8) as *const __m128i)),
                    o1,
                );
                o2 = _mm256_fmadd_ps(
                    p,
                    _mm256_cvtph_ps(_mm_loadu_si128(v.add(16) as *const __m128i)),
                    o2,
                );
                o3 = _mm256_fmadd_ps(
                    p,
                    _mm256_cvtph_ps(_mm_loadu_si128(v.add(24) as *const __m128i)),
                    o3,
                );
            }
            _mm256_storeu_ps(out.add(c), _mm256_mul_ps(o0, inv_v));
            _mm256_storeu_ps(out.add(c + 8), _mm256_mul_ps(o1, inv_v));
            _mm256_storeu_ps(out.add(c + 16), _mm256_mul_ps(o2, inv_v));
            _mm256_storeu_ps(out.add(c + 24), _mm256_mul_ps(o3, inv_v));
            c += 32;
        }
        while c + 8 <= head_dim {
            let mut o0 = _mm256_setzero_ps();
            for t in 0..valid_kv_len {
                let p = _mm256_set1_ps(*scores.add(t));
                let v = v_cache.add((t * num_kv_heads + kvh) * head_dim + c);
                o0 = _mm256_fmadd_ps(p, _mm256_cvtph_ps(_mm_loadu_si128(v as *const __m128i)), o0);
            }
            _mm256_storeu_ps(out.add(c), _mm256_mul_ps(o0, inv_v));
            c += 8;
        }
        while c < head_dim {
            let mut acc = 0.0f32;
            for t in 0..valid_kv_len {
                acc += *scores.add(t)
                    * super::f16_to_f32(*v_cache.add((t * num_kv_heads + kvh) * head_dim + c));
            }
            *out.add(c) = acc * inv;
            c += 1;
        }
    }

    /// Q8_0 (BlockQ8_0) cache attention for one head, dequantizing blocks into registers on read.
    ///
    /// # Safety
    ///
    /// Requires AVX2 + FMA + F16C. Pointer/buffer geometry must match `attention_head_q8_0`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn head_attention_q8_avx2(
        q: *const f32,
        k_cache: *const super::BlockQ8_0,
        v_cache: *const super::BlockQ8_0,
        blocks_per_head: usize,
        num_kv_heads: usize,
        kvh: usize,
        head_dim: usize,
        valid_kv_len: usize,
        scores: *mut f32,
        out: *mut f32,
        scale: f32,
    ) {
        for t in 0..valid_kv_len {
            let row = (t * num_kv_heads + kvh) * blocks_per_head;
            let mut dot = 0.0f32;
            for b in 0..blocks_per_head {
                let blk = k_cache.add(row + b);
                let d = half_bits_to_f32((*blk).d_f16);
                let qs = (*blk).qs.as_ptr();
                let q_off = b * super::QK8_0;
                let count = (head_dim - q_off).min(super::QK8_0);
                let block_dot = if count == super::QK8_0 {
                    let p0 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(q.add(q_off)),
                        load_q8_8_as_f32(qs),
                        _mm256_setzero_ps(),
                    );
                    let p1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(q.add(q_off + 8)),
                        load_q8_8_as_f32(qs.add(8)),
                        _mm256_setzero_ps(),
                    );
                    let p2 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(q.add(q_off + 16)),
                        load_q8_8_as_f32(qs.add(16)),
                        _mm256_setzero_ps(),
                    );
                    let p3 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(q.add(q_off + 24)),
                        load_q8_8_as_f32(qs.add(24)),
                        _mm256_setzero_ps(),
                    );
                    reduce_add(_mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)))
                } else {
                    let mut acc = _mm256_setzero_ps();
                    let mut j = 0usize;
                    while j + 8 <= count {
                        acc = _mm256_fmadd_ps(
                            _mm256_loadu_ps(q.add(q_off + j)),
                            load_q8_8_as_f32(qs.add(j)),
                            acc,
                        );
                        j += 8;
                    }
                    let mut sum = reduce_add(acc);
                    while j < count {
                        sum += *q.add(q_off + j) * (*qs.add(j) as f32);
                        j += 1;
                    }
                    sum
                };
                dot += d * block_dot;
            }
            *scores.add(t) = dot * scale;
        }

        let inv = softmax_normalize_avx2(scores, valid_kv_len);
        let inv_v = _mm256_set1_ps(inv);
        let mut c = 0usize;
        while c + 32 <= head_dim {
            let block_idx = c / super::QK8_0;
            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            let mut o2 = _mm256_setzero_ps();
            let mut o3 = _mm256_setzero_ps();
            for t in 0..valid_kv_len {
                let p = *scores.add(t);
                let blk = v_cache.add((t * num_kv_heads + kvh) * blocks_per_head + block_idx);
                let d = half_bits_to_f32((*blk).d_f16);
                let w = _mm256_set1_ps(p * d);
                let qs = (*blk).qs.as_ptr();
                o0 = _mm256_fmadd_ps(w, load_q8_8_as_f32(qs), o0);
                o1 = _mm256_fmadd_ps(w, load_q8_8_as_f32(qs.add(8)), o1);
                o2 = _mm256_fmadd_ps(w, load_q8_8_as_f32(qs.add(16)), o2);
                o3 = _mm256_fmadd_ps(w, load_q8_8_as_f32(qs.add(24)), o3);
            }
            _mm256_storeu_ps(out.add(c), _mm256_mul_ps(o0, inv_v));
            _mm256_storeu_ps(out.add(c + 8), _mm256_mul_ps(o1, inv_v));
            _mm256_storeu_ps(out.add(c + 16), _mm256_mul_ps(o2, inv_v));
            _mm256_storeu_ps(out.add(c + 24), _mm256_mul_ps(o3, inv_v));
            c += 32;
        }
        if c < head_dim {
            let block_idx = c / super::QK8_0;
            let mut off = 0usize;
            while c + 8 <= head_dim {
                let mut o = _mm256_setzero_ps();
                for t in 0..valid_kv_len {
                    let p = *scores.add(t);
                    let blk = v_cache.add((t * num_kv_heads + kvh) * blocks_per_head + block_idx);
                    let d = half_bits_to_f32((*blk).d_f16);
                    let w = _mm256_set1_ps(p * d);
                    o = _mm256_fmadd_ps(w, load_q8_8_as_f32((*blk).qs.as_ptr().add(off)), o);
                }
                _mm256_storeu_ps(out.add(c), _mm256_mul_ps(o, inv_v));
                c += 8;
                off += 8;
            }
            while c < head_dim {
                let mut acc = 0.0f32;
                for t in 0..valid_kv_len {
                    let p = *scores.add(t);
                    let blk = v_cache.add((t * num_kv_heads + kvh) * blocks_per_head + block_idx);
                    let d = half_bits_to_f32((*blk).d_f16);
                    acc += p * d * (*(*blk).qs.as_ptr().add(off) as f32);
                }
                *out.add(c) = acc * inv;
                c += 1;
                off += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_kernels::SimdDispatcher;
    use jxvgpu_memory::{MemoryPolicy, VirtualMemoryEngine};
    use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};

    use crate::quantized_matmul::WeightFormat;
    use crate::transformer::{InferenceScratch, TransformerConfig, TransformerModel};

    fn memory_manager(name: &str, budget: u64) -> ModelMemoryManager {
        ModelMemoryManager::new(VirtualMemoryEngine::new(
            name,
            MemoryPolicy::with_budget(budget),
        ))
    }

    fn pseudo(seed: usize, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let raw = ((i * 37 + seed * 101 + 13) % 211) as f32 - 105.0;
                raw * scale / 105.0
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn kv_cache_formats_reduce_memory_and_account() {
        let mm = memory_manager("KV-MEM", 16 * 1024 * 1024);
        let (layers, max_seq, kv_heads, head_dim) = (2usize, 128usize, 2usize, 64usize);
        let f32_cache = KvCache::allocate(&mm, layers, max_seq, kv_heads, head_dim)
            .expect("f32 default allocation");
        assert_eq!(f32_cache.format(), KvCacheFormat::F32);
        let f16_cache = KvCache::allocate_with_format(
            &mm,
            layers,
            max_seq,
            kv_heads,
            head_dim,
            KvCacheFormat::F16,
        )
        .expect("f16 allocation");
        let q8_cache = KvCache::allocate_with_format(
            &mm,
            layers,
            max_seq,
            kv_heads,
            head_dim,
            KvCacheFormat::Q8_0,
        )
        .expect("q8 allocation");

        let f32_bytes = f32_cache.allocated_bytes();
        let f16_bytes = f16_cache.allocated_bytes();
        let q8_bytes = q8_cache.allocated_bytes();
        assert_eq!(f16_bytes * 2, f32_bytes, "f16 must halve KV storage");
        assert!(
            q8_bytes * 2 <= f32_bytes,
            "q8 must reduce KV storage by at least 2x: {q8_bytes} vs {f32_bytes}"
        );
        assert_eq!(
            q8_bytes,
            layers * 2 * max_seq * kv_heads * head_dim.div_ceil(QK8_0) * 34
        );
        assert_eq!(
            mm.breakdown().kv_cache_bytes,
            (f32_bytes + f16_bytes + q8_bytes) as u64
        );
        drop((f32_cache, f16_cache, q8_cache));
        assert_eq!(mm.breakdown().kv_cache_bytes, 0);

        let mut pool = KvCachePool::new(2);
        let cached = pool
            .acquire_with_format(
                &mm,
                layers,
                max_seq,
                kv_heads,
                head_dim,
                KvCacheFormat::Q8_0,
            )
            .expect("pool miss q8");
        assert_eq!(cached.format(), KvCacheFormat::Q8_0);
        assert_eq!(cached.allocated_bytes(), q8_bytes);
        pool.release(cached);
        let reused = pool
            .acquire_with_format(
                &mm,
                layers,
                max_seq,
                kv_heads,
                head_dim,
                KvCacheFormat::Q8_0,
            )
            .expect("pool hit q8");
        assert_eq!(pool.hits(), 1);
        assert_eq!(reused.format(), KvCacheFormat::Q8_0);
        pool.release(reused);
        let f32_default = pool
            .acquire(&mm, layers, max_seq, kv_heads, head_dim)
            .expect("pool default f32");
        assert_eq!(f32_default.format(), KvCacheFormat::F32);
        assert_eq!(pool.misses(), 2, "different format must not reuse a cache");
        pool.trim();
        drop(f32_default);
        assert_eq!(mm.breakdown().kv_cache_bytes, 0);
    }

    #[test]
    fn quantized_kv_attention_matches_f32_reference() {
        let executor =
            ParallelExecutor::new(SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced));
        for &(kv_heads, q_heads, head_dim, seq) in
            &[(4usize, 32usize, 64usize, 64usize), (2, 2, 40, 12)]
        {
            let mm = memory_manager("KV-PARITY", 64 * 1024 * 1024);
            let stride = kv_heads * head_dim;
            let k = pseudo(11 + head_dim, seq * stride, 1.0);
            let v = pseudo(23 + head_dim, seq * stride, 1.0);
            let q_decode = pseudo(31 + head_dim, q_heads * head_dim, 1.0);
            let prefill_len = 4usize;
            let q_prefill = pseudo(47 + head_dim, prefill_len * q_heads * head_dim, 1.0);
            let start_prefill = seq - prefill_len;

            let mut f32_cache = KvCache::allocate(&mm, 2, seq, kv_heads, head_dim).expect("f32");
            f32_cache.write_layer(0, 0, seq, &k, &v).expect("write f32");
            let mut ref_decode = vec![0.0f32; q_heads * head_dim];
            f32_cache
                .with_layer_kv(0, seq, |k_hist, v_hist| {
                    grouped_query_attention_f32(
                        &q_decode,
                        k_hist,
                        v_hist,
                        &mut ref_decode,
                        1,
                        seq - 1,
                        q_heads,
                        kv_heads,
                        head_dim,
                    )
                })
                .expect("ref decode");
            let mut ref_prefill = vec![0.0f32; prefill_len * q_heads * head_dim];
            f32_cache
                .with_layer_kv(0, seq, |k_hist, v_hist| {
                    grouped_query_attention_f32(
                        &q_prefill,
                        k_hist,
                        v_hist,
                        &mut ref_prefill,
                        prefill_len,
                        start_prefill,
                        q_heads,
                        kv_heads,
                        head_dim,
                    )
                })
                .expect("ref prefill");

            for &(format, tol) in &[
                (KvCacheFormat::F16, 2.0e-3f32),
                (KvCacheFormat::Q8_0, 1.5e-2f32),
            ] {
                let mut cache =
                    KvCache::allocate_with_format(&mm, 2, seq, kv_heads, head_dim, format)
                        .expect("quantized");
                cache.write_layer(0, 0, seq, &k, &v).expect("write q");

                let mut out_decode = vec![0.0f32; q_heads * head_dim];
                cache
                    .grouped_query_attention_f32(0, &q_decode, &mut out_decode, 1, seq - 1, q_heads)
                    .expect("decode quantized");
                let mut out_decode_par = vec![0.0f32; q_heads * head_dim];
                cache
                    .grouped_query_attention_f32_parallel(
                        0,
                        &q_decode,
                        &mut out_decode_par,
                        1,
                        seq - 1,
                        q_heads,
                        Some(&executor),
                    )
                    .expect("decode quantized parallel");
                assert_eq!(
                    out_decode, out_decode_par,
                    "parallel decode must match sequential for {format:?}"
                );

                let decode_diff = max_abs_diff(&ref_decode, &out_decode);
                assert!(
                    decode_diff <= tol,
                    "{format:?} decode max abs diff {decode_diff} > {tol} (kvh={kv_heads}, hd={head_dim})"
                );

                let mut out_prefill = vec![0.0f32; prefill_len * q_heads * head_dim];
                cache
                    .grouped_query_attention_f32(
                        0,
                        &q_prefill,
                        &mut out_prefill,
                        prefill_len,
                        start_prefill,
                        q_heads,
                    )
                    .expect("prefill quantized");
                let mut out_prefill_par = vec![0.0f32; prefill_len * q_heads * head_dim];
                cache
                    .grouped_query_attention_f32_parallel(
                        0,
                        &q_prefill,
                        &mut out_prefill_par,
                        prefill_len,
                        start_prefill,
                        q_heads,
                        Some(&executor),
                    )
                    .expect("prefill quantized parallel");
                assert_eq!(
                    out_prefill, out_prefill_par,
                    "parallel prefill must match sequential for {format:?}"
                );
                let prefill_diff = max_abs_diff(&ref_prefill, &out_prefill);
                assert!(
                    prefill_diff <= tol,
                    "{format:?} prefill max abs diff {prefill_diff} > {tol} (kvh={kv_heads}, hd={head_dim})"
                );
            }
        }
    }

    #[test]
    fn quantized_kv_eviction_reset_and_edge_values() {
        for &(format, tol) in &[
            (KvCacheFormat::F16, 1.0e-3f32),
            (KvCacheFormat::Q8_0, 5.0e-2f32),
        ] {
            let mm = memory_manager("KV-EVICT", 16 * 1024 * 1024);
            let (kv_heads, head_dim) = (2usize, 64usize);
            let stride = kv_heads * head_dim;
            let mut cache = KvCache::allocate_with_format(&mm, 2, 16, kv_heads, head_dim, format)
                .expect("alloc");
            for layer in 0..2 {
                let base = if layer == 0 { 1.0f32 } else { 100.0f32 };
                for pos in 0..6usize {
                    let k = vec![base + pos as f32; stride];
                    let v = vec![base + 10.0 + pos as f32; stride];
                    cache.write_layer(layer, pos, 1, &k, &v).expect("write");
                }
            }
            assert_eq!(cache.current_seq_len(), 6);
            assert_eq!(cache.evict_oldest_keeping_sinks(1, 2).expect("evict"), 4);
            let expected = [1.0f32, 4.0, 5.0, 6.0];
            for layer in 0..2 {
                let base = if layer == 0 { 1.0f32 } else { 100.0f32 };
                cache
                    .with_layer_kv(layer, 4, |k_hist, v_hist| {
                        for (slot, &exp) in expected.iter().enumerate() {
                            let got_k = k_hist[slot * stride];
                            let got_v = v_hist[slot * stride];
                            assert!(
                                (got_k - (base + exp - 1.0)).abs() <= tol,
                                "{format:?} layer {layer} slot {slot} k={got_k}"
                            );
                            assert!(
                                (got_v - (base + 10.0 + exp - 1.0)).abs() <= tol,
                                "{format:?} layer {layer} slot {slot} v={got_v}"
                            );
                        }
                        Ok(())
                    })
                    .expect("read evicted");
            }

            cache.reset();
            assert_eq!(cache.current_seq_len(), 0);
            let zero = vec![0.0f32; stride];
            cache
                .write_layer(0, 0, 1, &zero, &zero)
                .expect("zero write");
            let q = pseudo(5, 2 * head_dim, 1.0);
            let mut out = vec![1.0f32; 2 * head_dim];
            cache
                .grouped_query_attention_f32(0, &q, &mut out, 1, 0, 2)
                .expect("zero attention");
            assert!(
                out.iter().all(|&x| x == 0.0),
                "{format:?} zero KV must produce zero output"
            );

            // Non-finite values must not panic and must stay visibly non-finite in quantized storage.
            let nan_row = vec![f32::NAN; stride];
            cache
                .write_layer(0, 1, 1, &nan_row, &nan_row)
                .expect("nan write");
            out.fill(1.0);
            assert!(cache
                .grouped_query_attention_f32(0, &q, &mut out, 1, 1, 2)
                .is_ok());
            assert!(
                out.iter().any(|x| !x.is_finite()),
                "{format:?} non-finite KV should stay non-finite"
            );
        }
    }

    #[test]
    fn transformer_model_selects_kv_cache_format() {
        let host = detect_cpu_capabilities().expect("host capabilities");
        let cfg = TransformerConfig {
            vocab_size: 16,
            hidden_dim: 256,
            intermediate_dim: 512,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let mut bytes_by_format = Vec::new();
        for format in [KvCacheFormat::F32, KvCacheFormat::F16, KvCacheFormat::Q8_0] {
            let mm = Arc::new(memory_manager("KV-MODEL-FMT", 16 * 1024 * 1024));
            let disp = SimdDispatcher::new(&host, None, 1);
            let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
                1,
                SchedulingPolicy::Balanced,
            )));
            let model = TransformerModel::new_deterministic(
                cfg.clone(),
                WeightFormat::F32,
                Arc::clone(&mm),
                disp,
                exec,
            )
            .expect("deterministic model")
            .with_kv_cache_format(format);
            assert_eq!(model.kv_cache_format(), format);
            let cache = model.allocate_kv_cache().expect("allocate model kv");
            assert_eq!(cache.format(), format);
            bytes_by_format.push(cache.allocated_bytes());
        }
        assert_eq!(bytes_by_format[0], bytes_by_format[1] * 2);
        assert!(bytes_by_format[0] >= bytes_by_format[2] * 2);
    }

    #[test]
    #[ignore = "requires a GGUF model and long-context decode; run with --ignored --nocapture"]
    fn quantized_kv_decode_benchmark_2k() {
        let model_path = std::env::var("JXV_KV_BENCH_MODEL")
            .unwrap_or_else(|_| "/tmp/models/tinyllama-q4_0.gguf".to_string());
        if !std::path::Path::new(&model_path).exists() {
            eprintln!("skipping KV benchmark: model not found at {model_path}");
            return;
        }
        let host = detect_cpu_capabilities().expect("host capabilities");
        let threads = 2usize;
        let executor = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            threads,
            SchedulingPolicy::Balanced,
        )));
        let dispatcher = SimdDispatcher::new(&host, None, threads);
        let mm = Arc::new(ModelMemoryManager::new(VirtualMemoryEngine::new(
            "KV-BENCH",
            MemoryPolicy::with_budget(4 * 1024 * 1024 * 1024),
        )));
        let model = TransformerModel::from_gguf_file(
            &model_path,
            None,
            Arc::clone(&mm),
            dispatcher,
            executor,
        )
        .expect("load GGUF model");
        let cfg = model.config();
        let max_seq = cfg.max_seq_len;
        let tokens_per_round = 4usize;
        let rounds = 4usize;
        let decode_tokens = tokens_per_round * rounds;
        assert!(max_seq > decode_tokens + 32, "model context too short");
        let prompt_len = max_seq - decode_tokens;
        let vocab = cfg.vocab_size;
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| ((i * 13 + 7) % (vocab - 1) + 1) as u32)
            .collect();
        let step_tokens: Vec<u32> = (0..decode_tokens)
            .map(|i| ((i * 17 + 3) % (vocab - 1) + 1) as u32)
            .collect();

        let mut scratch = InferenceScratch::new();
        let mut logits = vec![0.0f32; vocab];
        let mut probe_logits: Option<Vec<f32>> = None;
        let mut reference_probe: Option<Vec<f32>> = None;
        let mut results: Vec<(KvCacheFormat, usize, Vec<f64>, f32)> = Vec::new();

        for format in [KvCacheFormat::F32, KvCacheFormat::F16, KvCacheFormat::Q8_0] {
            let mut cache = KvCache::allocate_with_format(
                &mm,
                cfg.num_layers,
                max_seq,
                cfg.num_kv_heads,
                cfg.head_dim(),
                format,
            )
            .expect("allocate kv");
            let kv_bytes = cache.allocated_bytes();

            let t_prefill = std::time::Instant::now();
            model
                .forward_tokens_into_logits(&prompt, 0, &mut cache, &mut scratch, &mut logits)
                .expect("prefill");
            let prefill_s = t_prefill.elapsed().as_secs_f64();

            let mut round_tps = Vec::with_capacity(rounds);
            let mut tok_idx = 0usize;
            for round in 0..rounds {
                let t0 = std::time::Instant::now();
                for _ in 0..tokens_per_round {
                    let pos = cache.current_seq_len();
                    let tok = step_tokens[tok_idx];
                    model
                        .forward_tokens_into_logits(
                            &[tok],
                            pos,
                            &mut cache,
                            &mut scratch,
                            &mut logits,
                        )
                        .expect("decode step");
                    if round == 0 && tok_idx == 0 {
                        probe_logits = Some(logits.clone());
                    }
                    tok_idx += 1;
                }
                let elapsed = t0.elapsed().as_secs_f64();
                round_tps.push(tokens_per_round as f64 / elapsed.max(1e-9));
            }
            let probe = probe_logits.take().expect("probe logits");
            let probe_diff = if let Some(reference) = &reference_probe {
                max_abs_diff(reference, &probe)
            } else {
                reference_probe = Some(probe);
                0.0
            };
            eprintln!(
                "{format:?}: kv_bytes={kv_bytes} prefill_tps={:.1} rounds_tps={round_tps:?} probe_max_abs_diff={probe_diff}",
                prompt_len as f64 / prefill_s.max(1e-9)
            );
            results.push((format, kv_bytes, round_tps, probe_diff));
        }

        let f32_bytes = results[0].1;
        let f16_bytes = results[1].1;
        let q8_bytes = results[2].1;
        assert!(
            f32_bytes >= 2 * f16_bytes,
            "f16 KV reduction < 2x: {f16_bytes} vs {f32_bytes}"
        );
        assert!(
            f32_bytes >= 2 * q8_bytes,
            "Q8_0 KV reduction < 2x: {q8_bytes} vs {f32_bytes}"
        );
        let mut medians = Vec::new();
        for (format, kv_bytes, mut tps, probe_diff) in results {
            tps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = if tps.len().is_multiple_of(2) {
                (tps[tps.len() / 2 - 1] + tps[tps.len() / 2]) / 2.0
            } else {
                tps[tps.len() / 2]
            };
            let reduction = f32_bytes as f64 / kv_bytes as f64;
            eprintln!(
                "KV benchmark {format:?}: bytes={kv_bytes} reduction={reduction:.2}x median_decode_tps={median:.2} probe_diff={probe_diff:.5}"
            );
            medians.push(median);
        }
        eprintln!(
            "KV benchmark speedup vs F32: F16={:.2}x Q8_0={:.2}x",
            medians[1] / medians[0],
            medians[2] / medians[0]
        );
    }

    #[test]
    fn rope_table_freq_factors_scale_and_validate() {
        let base = RopeTable::precompute(8, 4, 10_000.0).expect("base rope");
        let ones =
            RopeTable::precompute_with_freq_factors(8, 4, 10_000.0, Some(&[1.0, 1.0])).expect("1s");
        assert_eq!(base.cos, ones.cos);
        assert_eq!(base.sin, ones.sin);

        let scaled = RopeTable::precompute_with_freq_factors(8, 4, 500_000.0, Some(&[1.0, 8.0]))
            .expect("scaled rope");
        let mut t_base = vec![1.0f32, 0.5, -0.25, 0.75];
        let mut t_scaled = t_base.clone();
        base.apply_inplace_f32(&mut t_base, 1, 1, 4, 5)
            .expect("apply base");
        scaled
            .apply_inplace_f32(&mut t_scaled, 1, 1, 4, 5)
            .expect("apply scaled");
        assert_ne!(t_base, t_scaled);

        // Reject invalid length and non-positive/non-finite factors
        assert!(RopeTable::precompute_with_freq_factors(8, 4, 10_000.0, Some(&[1.0])).is_err());
        assert!(
            RopeTable::precompute_with_freq_factors(8, 4, 10_000.0, Some(&[1.0, 0.0])).is_err()
        );
        assert!(
            RopeTable::precompute_with_freq_factors(8, 4, 10_000.0, Some(&[f32::NAN, 1.0]))
                .is_err()
        );
    }

    #[test]
    fn parallel_gqa_matches_sequential_bit_for_bit() {
        let executor = jxvgpu_scheduler::ParallelExecutor::new(
            jxvgpu_scheduler::SchedulerConfig::for_workers(
                4,
                jxvgpu_scheduler::SchedulingPolicy::Balanced,
            ),
        );
        let num_q_heads = 32;
        let num_kv_heads = 4;
        let head_dim = 64;

        // Test both stack-scratch path (valid_kv_len = 128 <= 1024) and heap-scratch path (1050 > 1024).
        for &valid_kv_len in &[128usize, 1050usize] {
            let start_pos = valid_kv_len - 1;
            let q: Vec<f32> = (0..num_q_heads * head_dim)
                .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.02)
                .collect();
            let k_cache: Vec<f32> = (0..valid_kv_len * num_kv_heads * head_dim)
                .map(|i| (((i * 17 + 13) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let v_cache: Vec<f32> = (0..valid_kv_len * num_kv_heads * head_dim)
                .map(|i| (((i * 23 + 3) % 89) as f32 - 44.0) * 0.02)
                .collect();

            let mut out_seq = vec![0.0f32; num_q_heads * head_dim];
            let mut out_par = vec![0.0f32; num_q_heads * head_dim];

            grouped_query_attention_f32(
                &q,
                &k_cache,
                &v_cache,
                &mut out_seq,
                1,
                start_pos,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )
            .expect("seq GQA");
            grouped_query_attention_f32_parallel(
                &q,
                &k_cache,
                &v_cache,
                &mut out_par,
                1,
                start_pos,
                num_q_heads,
                num_kv_heads,
                head_dim,
                Some(&executor),
            )
            .expect("par GQA");

            assert_eq!(
                out_seq.len(),
                out_par.len(),
                "output lengths differ for valid_kv_len={valid_kv_len}"
            );
            for (i, (&s, &p)) in out_seq.iter().zip(out_par.iter()).enumerate() {
                assert_eq!(
                    s.to_bits(),
                    p.to_bits(),
                    "parallel GQA diverged at idx {i} for valid_kv_len={valid_kv_len}: seq={s}, par={p}"
                );
            }
        }

        // Verify bounds check prevents unsafe out-of-bounds access on short output slice
        let q = vec![0.0f32; num_q_heads * head_dim];
        let k = vec![0.0f32; 128 * num_kv_heads * head_dim];
        let v = vec![0.0f32; 128 * num_kv_heads * head_dim];
        let mut short_out = vec![0.0f32; 16];
        assert!(grouped_query_attention_f32_parallel(
            &q,
            &k,
            &v,
            &mut short_out,
            1,
            127,
            num_q_heads,
            num_kv_heads,
            head_dim,
            Some(&executor),
        )
        .is_err());
    }
}
