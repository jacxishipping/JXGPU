use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::softmax_f32;
use jxvgpu_memory::DeviceBuffer;

use crate::model_memory::ModelMemoryManager;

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

/// Pre-allocated Key-Value Cache backed by virtual device `DeviceBuffer`s for incremental decoding.
#[derive(Debug)]
pub struct KvCache {
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    current_seq_len: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    _device_reservation: DeviceBuffer,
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

        let reservation = memory_mgr.allocate_kv_cache_buffer(total_bytes)?;
        let k_cache = vec![vec![0.0f32; elems_per_layer]; num_layers];
        let v_cache = vec![vec![0.0f32; elems_per_layer]; num_layers];

        Ok(Self {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            current_seq_len: 0,
            k_cache,
            v_cache,
            _device_reservation: reservation,
        })
    }

    pub fn current_seq_len(&self) -> usize {
        self.current_seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn reset(&mut self) {
        self.current_seq_len = 0;
    }

    /// Writes `new_tokens` of `k` and `v` (`[new_tokens, num_kv_heads, head_dim]`) for `layer` at `start_pos`.
    pub fn write_layer(
        &mut self,
        layer: usize,
        start_pos: usize,
        new_tokens: usize,
        k_new: &[f32],
        v_new: &[f32],
    ) -> JxResult<()> {
        if layer >= self.num_layers {
            return Err(JxError::InvalidArgument("KV cache layer out of bounds".into()));
        }
        let end_pos = start_pos + new_tokens;
        if end_pos > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "KV cache context length exceeded ({end_pos} > {})",
                self.max_seq_len
            )));
        }
        let stride = self.num_kv_heads * self.head_dim;
        if k_new.len() != new_tokens * stride || v_new.len() != new_tokens * stride {
            return Err(JxError::InvalidArgument("KV cache write slice mismatch".into()));
        }

        let dst_start = start_pos * stride;
        let dst_end = end_pos * stride;
        self.k_cache[layer][dst_start..dst_end].copy_from_slice(k_new);
        self.v_cache[layer][dst_start..dst_end].copy_from_slice(v_new);
        if end_pos > self.current_seq_len {
            self.current_seq_len = end_pos;
        }
        Ok(())
    }

    pub fn layer_kv(&self, layer: usize, total_seq_len: usize) -> (&[f32], &[f32]) {
        let len = total_seq_len * self.num_kv_heads * self.head_dim;
        (&self.k_cache[layer][..len], &self.v_cache[layer][..len])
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
