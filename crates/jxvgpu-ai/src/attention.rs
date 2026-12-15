use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::softmax_f32;

use crate::model_memory::{ModelMemoryManager, TrackedKvBuffer};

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

/// Single-copy Key-Value Cache stored directly inside an aligned `DeviceBuffer` (zero double-allocation;
/// automatically frees its `VirtualMemoryEngine` and `ModelMemoryManager` bytes on drop — JXV-C06).
///
/// Layout in buffer (f32 elements):
/// `[layer_0 K (elems_per_layer), layer_0 V (elems_per_layer), layer_1 K, layer_1 V, ...]`
#[derive(Debug)]
pub struct KvCache {
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    elems_per_layer: usize,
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
        let elems_per_layer = max_seq_len
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| JxError::InvalidArgument("KV cache size overflow".into()))?;
        let total_bytes = num_layers
            .checked_mul(elems_per_layer)
            .and_then(|v| v.checked_mul(2 * std::mem::size_of::<f32>()))
            .ok_or_else(|| JxError::InvalidArgument("KV cache byte size overflow".into()))?;

        let storage = memory_mgr.allocate_kv_cache_buffer(total_bytes)?;

        Ok(Self {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            elems_per_layer,
            current_seq_len: 0,
            storage,
        })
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
        let stride = self.num_kv_heads * self.head_dim;
        let total_f32 = self.num_layers * 2 * self.elems_per_layer;

        if tail_tokens > 0 {
            let mut guard = self.storage.buffer().map_mut()?;
            // SAFETY: `DeviceBuffer` guarantees >= 64-byte alignment and capacity >= `total_f32 * 4`.
            let buf_f32 = unsafe {
                std::slice::from_raw_parts_mut(guard.as_mut_ptr() as *mut f32, total_f32)
            };
            let dst_off = sink_tokens * stride;
            let src_off = (sink_tokens + actual_drop) * stride;
            let copy_elems = tail_tokens * stride;

            for layer in 0..self.num_layers {
                let layer_base = layer * 2 * self.elems_per_layer;
                // Shift K
                buf_f32.copy_within(
                    layer_base + src_off..layer_base + src_off + copy_elems,
                    layer_base + dst_off,
                );
                // Shift V
                let v_base = layer_base + self.elems_per_layer;
                buf_f32.copy_within(
                    v_base + src_off..v_base + src_off + copy_elems,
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

        let layer_base = layer * 2 * self.elems_per_layer;
        let k_off = layer_base + start_pos * stride;
        let v_off = layer_base + self.elems_per_layer + start_pos * stride;
        let total_f32 = self.num_layers * 2 * self.elems_per_layer;

        let mut guard = self.storage.buffer().map_mut()?;
        // SAFETY: `DeviceBuffer` guarantees >= 64-byte alignment (satisfies `f32` align=4)
        // and exact byte capacity >= `total_f32 * 4`.
        let buf_f32 =
            unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr() as *mut f32, total_f32) };
        buf_f32[k_off..k_off + k_new.len()].copy_from_slice(k_new);
        buf_f32[v_off..v_off + v_new.len()].copy_from_slice(v_new);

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
        let layer_base = layer * 2 * self.elems_per_layer;
        let k_start = layer_base;
        let v_start = layer_base + self.elems_per_layer;
        let total_f32 = self.num_layers * 2 * self.elems_per_layer;

        let guard = self.storage.buffer().map()?;
        // SAFETY: `DeviceBuffer` is >= 64B aligned and holds `total_f32` floats.
        let buf_f32 =
            unsafe { std::slice::from_raw_parts(guard.as_ptr() as *const f32, total_f32) };
        f(
            &buf_f32[k_start..k_start + len],
            &buf_f32[v_start..v_start + len],
        )
    }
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

    let mut scores = vec![0.0f32; total_seq_len];
    let mut probs = vec![0.0f32; total_seq_len];

    for sq in 0..q_seq_len {
        let global_q_pos = start_pos + sq;
        let valid_kv_len = global_q_pos + 1; // causal mask: only attend to t_kv <= global_q_pos

        for qh in 0..num_q_heads {
            let kvh = qh / gqa_group;
            let q_base = (sq * num_q_heads + qh) * head_dim;
            let q_vec = &q[q_base..q_base + head_dim];

            for (tkv, score_slot) in scores.iter_mut().enumerate().take(valid_kv_len) {
                let k_base = (tkv * num_kv_heads + kvh) * head_dim;
                let k_vec = &k_cache[k_base..k_base + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                *score_slot = dot * scale;
            }

            softmax_f32(&scores[..valid_kv_len], &mut probs[..valid_kv_len])?;

            let out_base = (sq * num_q_heads + qh) * head_dim;
            let out_vec = &mut out[out_base..out_base + head_dim];
            out_vec.fill(0.0);

            for (tkv, &p) in probs.iter().enumerate().take(valid_kv_len) {
                let v_base = (tkv * num_kv_heads + kvh) * head_dim;
                let v_vec = &v_cache[v_base..v_base + head_dim];
                for d in 0..head_dim {
                    out_vec[d] += p * v_vec[d];
                }
            }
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
        if let Some(pos) = self
            .cached
            .iter()
            .position(|c| c.matches_shape(num_layers, max_seq_len, num_kv_heads, head_dim))
        {
            let mut cache = self.cached.swap_remove(pos);
            cache.reset();
            self.hits += 1;
            return Ok(cache);
        }
        self.misses += 1;
        KvCache::allocate(memory_mgr, num_layers, max_seq_len, num_kv_heads, head_dim)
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
