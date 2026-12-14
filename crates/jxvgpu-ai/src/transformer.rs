use std::sync::Arc;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::{rms_norm_f32, SimdDispatcher};
use jxvgpu_scheduler::ParallelExecutor;

use crate::attention::{apply_rope_inplace_f32, grouped_query_attention_f32, KvCache};
use crate::model_memory::ModelMemoryManager;
use crate::quantized_matmul::{QuantizedWeightMatrix, WeightFormat};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl TransformerConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_q_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim()
    }

    pub fn validate(&self) -> JxResult<()> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.num_layers == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
        {
            return Err(JxError::InvalidArgument(
                "TransformerConfig dimensions must be > 0".into(),
            ));
        }
        if !self.hidden_dim.is_multiple_of(self.num_q_heads)
            || !self.num_q_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(JxError::InvalidArgument(
                "TransformerConfig head divisibility violated".into(),
            ));
        }
        if !(self.hidden_dim / self.num_q_heads).is_multiple_of(2) {
            return Err(JxError::InvalidArgument(
                "TransformerConfig head_dim must be even for RoPE".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: QuantizedWeightMatrix,
    pub wk: QuantizedWeightMatrix,
    pub wv: QuantizedWeightMatrix,
    pub wo: QuantizedWeightMatrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantizedWeightMatrix,
    pub w_up: QuantizedWeightMatrix,
    pub w_down: QuantizedWeightMatrix,
}

/// Complete LLaMA-style decoder-only Transformer model supporting `FP32`, `Q8_0`, and `Q4_0` weights.
#[derive(Debug)]
pub struct TransformerModel {
    config: TransformerConfig,
    weight_format: WeightFormat,
    token_embeddings: Vec<f32>,
    layers: Vec<TransformerLayerWeights>,
    final_norm: Vec<f32>,
    lm_head: QuantizedWeightMatrix,
    memory_mgr: Arc<ModelMemoryManager>,
    dispatcher: SimdDispatcher,
    executor: Arc<ParallelExecutor>,
}

impl TransformerModel {
    /// Builds a deterministic transformer model in the requested `WeightFormat` (`F32`, `Q8_0`, or `Q4_0`),
    /// registering its exact weight memory footprint in `memory_mgr`.
    pub fn new_deterministic(
        config: TransformerConfig,
        weight_format: WeightFormat,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
    ) -> JxResult<Self> {
        config.validate()?;
        let h = config.hidden_dim;
        let kv = config.kv_dim();
        let inter = config.intermediate_dim;
        let vocab = config.vocab_size;

        let gen_weights = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| {
                    let v = ((i.wrapping_mul(31).wrapping_add(seed * 17)) % 97) as f32 - 48.0;
                    v * 0.005
                })
                .collect()
        };

        let token_embeddings = gen_weights(vocab, h, 1);
        memory_mgr.allocate_weight_buffer(token_embeddings.len() * 4, token_embeddings.len() * 4)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let wq = QuantizedWeightMatrix::from_f32(h, h, &gen_weights(h, h, l * 10 + 2), weight_format)?;
            let wk = QuantizedWeightMatrix::from_f32(kv, h, &gen_weights(kv, h, l * 10 + 3), weight_format)?;
            let wv = QuantizedWeightMatrix::from_f32(kv, h, &gen_weights(kv, h, l * 10 + 4), weight_format)?;
            let wo = QuantizedWeightMatrix::from_f32(h, h, &gen_weights(h, h, l * 10 + 5), weight_format)?;
            let w_gate = QuantizedWeightMatrix::from_f32(inter, h, &gen_weights(inter, h, l * 10 + 6), weight_format)?;
            let w_up = QuantizedWeightMatrix::from_f32(inter, h, &gen_weights(inter, h, l * 10 + 7), weight_format)?;
            let w_down = QuantizedWeightMatrix::from_f32(h, inter, &gen_weights(h, inter, l * 10 + 8), weight_format)?;

            for mat in [&wq, &wk, &wv, &wo, &w_gate, &w_up, &w_down] {
                memory_mgr.allocate_weight_buffer(mat.storage_bytes(), mat.fp32_equivalent_bytes())?;
            }

            layers.push(TransformerLayerWeights {
                attn_norm: vec![1.0f32; h],
                wq,
                wk,
                wv,
                wo,
                ffn_norm: vec![1.0f32; h],
                w_gate,
                w_up,
                w_down,
            });
        }

        let lm_head = QuantizedWeightMatrix::from_f32(
            vocab,
            h,
            &gen_weights(vocab, h, 999),
            weight_format,
        )?;
        memory_mgr.allocate_weight_buffer(lm_head.storage_bytes(), lm_head.fp32_equivalent_bytes())?;

        Ok(Self {
            config: config.clone(),
            weight_format,
            token_embeddings,
            layers,
            final_norm: vec![1.0f32; h],
            lm_head,
            memory_mgr,
            dispatcher,
            executor,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn weight_format(&self) -> WeightFormat {
        self.weight_format
    }

    pub fn memory_manager(&self) -> &Arc<ModelMemoryManager> {
        &self.memory_mgr
    }

    pub fn allocate_kv_cache(&self) -> JxResult<KvCache> {
        KvCache::allocate(
            &self.memory_mgr,
            self.config.num_layers,
            self.config.max_seq_len,
            self.config.num_kv_heads,
            self.config.head_dim(),
        )
    }

    /// Executes a forward pass for `tokens` starting at sequence position `start_pos`,
    /// updating `kv_cache` and returning the output logits `[vocab_size]` for the last token.
    pub fn forward_tokens(&self, tokens: &[u32], start_pos: usize, kv_cache: &mut KvCache) -> JxResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "forward_tokens requires at least 1 token".into(),
            ));
        }
        let seq_len = tokens.len();
        let h = self.config.hidden_dim;
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_dim;
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        // 1. Embedding lookup `[seq_len, hidden_dim]`
        let mut hidden = vec![0.0f32; seq_len * h];
        for (s, &tok) in tokens.iter().enumerate() {
            let idx = tok as usize;
            if idx >= self.config.vocab_size {
                return Err(JxError::InvalidArgument(format!(
                    "token id {idx} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            hidden[s * h..(s + 1) * h]
                .copy_from_slice(&self.token_embeddings[idx * h..(idx + 1) * h]);
        }

        let mut normed = vec![0.0f32; seq_len * h];
        let mut q = vec![0.0f32; seq_len * h];
        let mut k = vec![0.0f32; seq_len * kv_dim];
        let mut v = vec![0.0f32; seq_len * kv_dim];
        let mut attn_out = vec![0.0f32; seq_len * h];
        let mut proj_out = vec![0.0f32; seq_len * h];
        let mut gate_buf = vec![0.0f32; seq_len * inter];
        let mut up_buf = vec![0.0f32; seq_len * inter];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-attention RMSNorm
            for s in 0..seq_len {
                rms_norm_f32(
                    &hidden[s * h..(s + 1) * h],
                    &layer.attn_norm,
                    &mut normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            // Q, K, V projections
            layer.wq.linear_forward(
                &normed,
                seq_len,
                &mut q,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            layer.wk.linear_forward(
                &normed,
                seq_len,
                &mut k,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            layer.wv.linear_forward(
                &normed,
                seq_len,
                &mut v,
                &self.dispatcher,
                Some(&self.executor),
            )?;

            // Rotary Position Embeddings on Q and K
            apply_rope_inplace_f32(
                &mut q,
                seq_len,
                self.config.num_q_heads,
                head_dim,
                start_pos,
                self.config.rope_theta,
            )?;
            apply_rope_inplace_f32(
                &mut k,
                seq_len,
                self.config.num_kv_heads,
                head_dim,
                start_pos,
                self.config.rope_theta,
            )?;

            // Append K, V to KV cache and compute causal GQA
            kv_cache.write_layer(layer_idx, start_pos, seq_len, &k, &v)?;
            let total_seq = start_pos + seq_len;
            let (k_hist, v_hist) = kv_cache.layer_kv(layer_idx, total_seq);
            grouped_query_attention_f32(
                &q,
                k_hist,
                v_hist,
                &mut attn_out,
                seq_len,
                start_pos,
                self.config.num_q_heads,
                self.config.num_kv_heads,
                head_dim,
            )?;

            // Output projection + residual connection
            layer.wo.linear_forward(
                &attn_out,
                seq_len,
                &mut proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                hidden[i] += proj_out[i];
            }

            // Post-attention RMSNorm
            for s in 0..seq_len {
                rms_norm_f32(
                    &hidden[s * h..(s + 1) * h],
                    &layer.ffn_norm,
                    &mut normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            // SwiGLU FFN: silu(gate(x)) * up(x) -> down
            layer.w_gate.linear_forward(
                &normed,
                seq_len,
                &mut gate_buf,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            layer.w_up.linear_forward(
                &normed,
                seq_len,
                &mut up_buf,
                &self.dispatcher,
                Some(&self.executor),
            )?;

            for i in 0..(seq_len * inter) {
                let g = gate_buf[i];
                let silu = g / (1.0 + (-g).exp());
                gate_buf[i] = silu * up_buf[i];
            }

            layer.w_down.linear_forward(
                &gate_buf,
                seq_len,
                &mut proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                hidden[i] += proj_out[i];
            }
        }

        // Final RMSNorm on last token & LM head logits
        let last_hidden = &hidden[(seq_len - 1) * h..seq_len * h];
        let mut final_normed = vec![0.0f32; h];
        rms_norm_f32(last_hidden, &self.final_norm, &mut final_normed, eps)?;

        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.lm_head.linear_forward(
            &final_normed,
            1,
            &mut logits,
            &self.dispatcher,
            Some(&self.executor),
        )?;
        Ok(logits)
    }
}
