use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::SimdDispatcher;
use jxvgpu_scheduler::ParallelExecutor;

use crate::attention::{KvCache, KvCacheFormat, RopeTable};
use crate::gguf::{GgufFile, ValidatedModelSpec};
use crate::model_memory::{ModelMemoryManager, WeightMemoryGuard};
use crate::packed_cache::PackedCache;
use crate::quantized_matmul::{dequantize_row_bytes, QuantizedWeightMatrix, WeightFormat};
use crate::tokenizer::GgufTokenizer;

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
            || self.max_seq_len == 0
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

/// Reusable activation scratch buffers eliminating per-token heap allocations during decoding (JXV-M02).
#[derive(Debug, Default)]
pub struct InferenceScratch {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    final_normed: Vec<f32>,
    logits_batch: Vec<f32>,
}

impl InferenceScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, seq_len: usize, h: usize, kv_dim: usize, inter: usize) {
        let sh = seq_len * h;
        let skv = seq_len * kv_dim;
        let si = seq_len * inter;
        self.hidden.resize(sh, 0.0);
        self.normed.resize(sh, 0.0);
        self.q.resize(sh, 0.0);
        self.k.resize(skv, 0.0);
        self.v.resize(skv, 0.0);
        self.attn_out.resize(sh, 0.0);
        self.proj_out.resize(sh, 0.0);
        self.gate_buf.resize(si, 0.0);
        self.up_buf.resize(si, 0.0);
        self.final_normed.resize(sh, 0.0);
    }
}

#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: QuantizedWeightMatrix,
    pub wk: QuantizedWeightMatrix,
    pub wv: QuantizedWeightMatrix,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub wo: QuantizedWeightMatrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantizedWeightMatrix,
    pub w_up: QuantizedWeightMatrix,
    pub w_down: QuantizedWeightMatrix,
}

/// Complete LLaMA/Mistral-style decoder-only Transformer model supporting real pretrained GGUF
/// models (`mmap` zero-copy `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q6_K`), precomputed RoPE,
/// single-copy `DeviceBuffer` KV cache, and RAII memory tracking.
#[derive(Debug)]
pub struct TransformerModel {
    config: TransformerConfig,
    weight_format: WeightFormat,
    token_embeddings: QuantizedWeightMatrix,
    layers: Vec<TransformerLayerWeights>,
    final_norm: Vec<f32>,
    lm_head: QuantizedWeightMatrix,
    rope_table: RopeTable,
    tokenizer: Option<GgufTokenizer>,
    spec: Option<ValidatedModelSpec>,
    _norm_mem_guard: Option<WeightMemoryGuard>,
    memory_mgr: Arc<ModelMemoryManager>,
    kv_cache_format: KvCacheFormat,
    dispatcher: SimdDispatcher,
    executor: Arc<ParallelExecutor>,
}

impl TransformerModel {
    /// Opens a real pretrained `.gguf` file on disk via read-only OS `mmap`, validates all metadata
    /// and tensor shapes, loads the embedded tokenizer (if present), and constructs a ready-to-run
    /// `TransformerModel` with zero full-file weight copies (JXV-C03, JXV-C04, JXV-C06).
    pub fn from_gguf_file(
        path: impl AsRef<Path>,
        max_seq_len_override: Option<usize>,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
    ) -> JxResult<Self> {
        let path = path.as_ref();
        let gguf = GgufFile::open(path)?;
        let mut cache = if dispatcher.supports_vnni_packed() {
            PackedCache::open(path)
        } else {
            None
        };
        Self::from_gguf_impl(
            &gguf,
            max_seq_len_override,
            memory_mgr,
            dispatcher,
            executor,
            cache.as_mut(),
        )
    }

    /// Constructs a real `TransformerModel` from a parsed `GgufFile`, mapping every pretrained
    /// tensor directly from the GGUF backing region and validating every shape and dtype.
    pub fn from_gguf(
        gguf: &GgufFile,
        max_seq_len_override: Option<usize>,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
    ) -> JxResult<Self> {
        Self::from_gguf_impl(
            gguf,
            max_seq_len_override,
            memory_mgr,
            dispatcher,
            executor,
            None,
        )
    }

    fn from_gguf_impl(
        gguf: &GgufFile,
        max_seq_len_override: Option<usize>,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
        mut packed_cache: Option<&mut PackedCache>,
    ) -> JxResult<Self> {
        let spec = gguf.validate_for_inference()?;
        gguf.validate_transformer_tensors(&spec)?;

        let effective_max_seq = max_seq_len_override
            .map(|o| o.clamp(1, spec.max_seq_len))
            .unwrap_or(spec.max_seq_len.min(4096));

        let config = TransformerConfig {
            vocab_size: spec.vocab_size,
            hidden_dim: spec.hidden_dim,
            intermediate_dim: spec.intermediate_dim,
            num_layers: spec.num_layers,
            num_q_heads: spec.num_q_heads,
            num_kv_heads: spec.num_kv_heads,
            max_seq_len: effective_max_seq,
            rms_norm_eps: spec.rms_norm_eps,
            rope_theta: spec.rope_theta,
        };
        config.validate()?;

        let h = config.hidden_dim;
        let kv = config.kv_dim();
        let inter = config.intermediate_dim;
        let vocab = config.vocab_size;

        // R7.6 early memory budget pre-check: estimate total weight + norm footprint before mapping layers.
        let mut estimated_weight_bytes = ((config.num_layers * 2 + 1) * h * 4) as u64;
        if let Some(t) = gguf.tensors.get("token_embd.weight") {
            estimated_weight_bytes = estimated_weight_bytes.saturating_add(t.size_bytes as u64);
        }
        if !spec.tied_embeddings {
            if let Some(t) = gguf.tensors.get("output.weight") {
                estimated_weight_bytes = estimated_weight_bytes.saturating_add(t.size_bytes as u64);
            }
        }
        for l in 0..config.num_layers {
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                if let Some(t) = gguf.tensors.get(&format!("blk.{l}.{suffix}")) {
                    estimated_weight_bytes =
                        estimated_weight_bytes.saturating_add(t.size_bytes as u64);
                }
            }
        }
        memory_mgr.check_budget(estimated_weight_bytes)?;

        let repack_vnni = dispatcher.supports_vnni_packed();
        let load_mat = |name: &str, out_f: usize, in_f: usize| -> JxResult<QuantizedWeightMatrix> {
            let (info, region) = gguf.tensor_region(name)?;
            let fmt = WeightFormat::from_ggml_type(info.ggml_type);
            let fp32_equiv = out_f * in_f * 4;
            let guard = memory_mgr.track_weight_region(region.len(), fp32_equiv)?;
            QuantizedWeightMatrix::from_gguf_region(out_f, in_f, fmt, region, Some(guard))
        };
        // Packed layouts are only faster when a matrix participates in matmuls; dequantize-only
        // embedding tables stay in their original layout unless they are also the LM head.
        // Matrices served from the on-disk packed cache are mapped directly and skip both the
        // repack and the fresh-buffer page-fault cost; exceptions result in a normal load.
        let mut load_packed =
            |name: &str, out_f: usize, in_f: usize| -> JxResult<QuantizedWeightMatrix> {
                let (info, region) = gguf.tensor_region(name)?;
                let fmt = WeightFormat::from_ggml_type(info.ggml_type);
                let fp32_equiv = out_f * in_f * 4;
                if repack_vnni {
                    if let Some(cache) = packed_cache.as_deref() {
                        if let Some(mapped) = cache.lookup(name, out_f, in_f, fmt) {
                            let guard = memory_mgr.track_weight_region(mapped.len(), fp32_equiv)?;
                            return QuantizedWeightMatrix::from_vnni_packed_region(
                                out_f,
                                in_f,
                                fmt,
                                mapped,
                                Some(guard),
                            );
                        }
                    }
                }
                let guard = memory_mgr.track_weight_region(region.len(), fp32_equiv)?;
                let matrix =
                    QuantizedWeightMatrix::from_gguf_region(out_f, in_f, fmt, region, Some(guard))?;
                if !repack_vnni {
                    return Ok(matrix);
                }
                let packed = matrix.into_vnni_packed();
                if packed.is_vnni_packed() {
                    if let (Some(cache), Some(bytes)) =
                        (packed_cache.as_deref_mut(), packed.packed_bytes())
                    {
                        cache.record(name, out_f, in_f, fmt, bytes);
                    }
                }
                Ok(packed)
            };

        let load_vec = |name: &str, len: usize| -> JxResult<Vec<f32>> {
            let (info, raw) = gguf.tensor_bytes(name)?;
            let fmt = WeightFormat::from_ggml_type(info.ggml_type);
            let mut out = vec![0.0f32; len];
            dequantize_row_bytes(fmt, raw, &mut out);
            Ok(out)
        };
        let load_norm = |name: &str| -> JxResult<Vec<f32>> { load_vec(name, h) };
        let load_opt_bias = |name: &str, len: usize| -> JxResult<Option<Vec<f32>>> {
            if gguf.tensors.contains_key(name) {
                Ok(Some(load_vec(name, len)?))
            } else {
                Ok(None)
            }
        };

        let tied = spec.tied_embeddings;
        let token_embeddings = {
            if tied {
                load_packed("token_embd.weight", vocab, h)?
            } else {
                load_mat("token_embd.weight", vocab, h)?
            }
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        let mut primary_weight_format = token_embeddings.format();
        let mut extra_bias_bytes = 0usize;
        for l in 0..config.num_layers {
            let wq = load_packed(&format!("blk.{l}.attn_q.weight"), h, h)?;
            if l == 0 {
                primary_weight_format = wq.format();
            }
            let wk = load_packed(&format!("blk.{l}.attn_k.weight"), kv, h)?;
            let wv = load_packed(&format!("blk.{l}.attn_v.weight"), kv, h)?;
            let bq = load_opt_bias(&format!("blk.{l}.attn_q.bias"), h)?;
            let bk = load_opt_bias(&format!("blk.{l}.attn_k.bias"), kv)?;
            let bv = load_opt_bias(&format!("blk.{l}.attn_v.bias"), kv)?;
            extra_bias_bytes += bq.as_ref().map_or(0, |v| v.len() * 4)
                + bk.as_ref().map_or(0, |v| v.len() * 4)
                + bv.as_ref().map_or(0, |v| v.len() * 4);
            let wo = load_packed(&format!("blk.{l}.attn_output.weight"), h, h)?;
            let w_gate = load_packed(&format!("blk.{l}.ffn_gate.weight"), inter, h)?;
            let w_up = load_packed(&format!("blk.{l}.ffn_up.weight"), inter, h)?;
            let w_down = load_packed(&format!("blk.{l}.ffn_down.weight"), h, inter)?;

            layers.push(TransformerLayerWeights {
                attn_norm: load_norm(&format!("blk.{l}.attn_norm.weight"))?,
                wq,
                wk,
                wv,
                bq,
                bk,
                bv,
                wo,
                ffn_norm: load_norm(&format!("blk.{l}.ffn_norm.weight"))?,
                w_gate,
                w_up,
                w_down,
            });
        }

        let final_norm = load_norm("output_norm.weight")?;
        let lm_head = if tied {
            token_embeddings.clone()
        } else {
            load_packed("output.weight", vocab, h)?
        };
        if let Some(cache) = packed_cache {
            cache.finish();
        }

        let norm_bytes = (config.num_layers * 2 + 1) * h * 4 + extra_bias_bytes;
        let norm_guard = memory_mgr.track_weight_region(norm_bytes, norm_bytes)?;
        let rope_freqs: Option<Vec<f32>> = if gguf.tensors.contains_key("rope_freqs.weight") {
            let (info, raw) = gguf.tensor_bytes("rope_freqs.weight")?;
            let fmt = WeightFormat::from_ggml_type(info.ggml_type);
            let mut factors = vec![0.0f32; spec.rope_dim / 2];
            dequantize_row_bytes(fmt, raw, &mut factors);
            Some(factors)
        } else {
            None
        };
        let rope_table = RopeTable::precompute_with_freq_factors(
            config.max_seq_len,
            spec.rope_dim,
            config.rope_theta,
            rope_freqs.as_deref(),
        )?
        .with_neox_style(spec.rope_neox);
        let tokenizer = GgufTokenizer::from_gguf(gguf).ok();

        Ok(Self {
            config,
            weight_format: primary_weight_format,
            token_embeddings,
            layers,
            final_norm,
            lm_head,
            rope_table,
            tokenizer,
            spec: Some(spec),
            _norm_mem_guard: Some(norm_guard),
            memory_mgr,
            kv_cache_format: KvCacheFormat::F32,
            dispatcher,
            executor,
        })
    }

    /// Builds a deterministic synthetic transformer model in the requested `WeightFormat`.
    /// Reserved exclusively for unit tests and controlled microbenchmarks (never real-model validation).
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

        let build_tracked = |rows: usize,
                             cols: usize,
                             seed: usize,
                             fmt: WeightFormat|
         -> JxResult<QuantizedWeightMatrix> {
            let mat =
                QuantizedWeightMatrix::from_f32(rows, cols, &gen_weights(rows, cols, seed), fmt)?;
            let guard =
                memory_mgr.track_weight_region(mat.storage_bytes(), mat.fp32_equivalent_bytes())?;
            Ok(mat.with_memory_guard(guard))
        };

        let emb_fmt = if h.is_multiple_of(weight_format.block_elements()) {
            weight_format
        } else {
            WeightFormat::F32
        };
        let token_embeddings = build_tracked(vocab, h, 1, emb_fmt)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            layers.push(TransformerLayerWeights {
                attn_norm: vec![1.0f32; h],
                wq: build_tracked(h, h, l * 10 + 2, weight_format)?,
                wk: build_tracked(kv, h, l * 10 + 3, weight_format)?,
                wv: build_tracked(kv, h, l * 10 + 4, weight_format)?,
                bq: None,
                bk: None,
                bv: None,
                wo: build_tracked(h, h, l * 10 + 5, weight_format)?,
                ffn_norm: vec![1.0f32; h],
                w_gate: build_tracked(inter, h, l * 10 + 6, weight_format)?,
                w_up: build_tracked(inter, h, l * 10 + 7, weight_format)?,
                w_down: build_tracked(h, inter, l * 10 + 8, weight_format)?,
            });
        }

        let lm_head = build_tracked(vocab, h, 999, weight_format)?;
        let norm_bytes = (config.num_layers * 2 + 1) * h * 4;
        let norm_guard = memory_mgr.track_weight_region(norm_bytes, norm_bytes)?;
        let rope_table =
            RopeTable::precompute(config.max_seq_len, config.head_dim(), config.rope_theta)?;

        Ok(Self {
            config,
            weight_format,
            token_embeddings,
            layers,
            final_norm: vec![1.0f32; h],
            lm_head,
            rope_table,
            tokenizer: None,
            spec: None,
            _norm_mem_guard: Some(norm_guard),
            memory_mgr,
            kv_cache_format: KvCacheFormat::F32,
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

    pub fn tokenizer(&self) -> Option<&GgufTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn gguf_spec(&self) -> Option<&ValidatedModelSpec> {
        self.spec.as_ref()
    }

    pub fn memory_manager(&self) -> &Arc<ModelMemoryManager> {
        &self.memory_mgr
    }

    pub fn kv_cache_format(&self) -> KvCacheFormat {
        self.kv_cache_format
    }

    /// Selects the storage format used by subsequent `allocate_kv_cache` calls.
    pub fn with_kv_cache_format(mut self, format: KvCacheFormat) -> Self {
        self.kv_cache_format = format;
        self
    }

    pub fn allocate_kv_cache(&self) -> JxResult<KvCache> {
        KvCache::allocate_with_format(
            &self.memory_mgr,
            self.config.num_layers,
            self.config.max_seq_len,
            self.config.num_kv_heads,
            self.config.head_dim(),
            self.kv_cache_format,
        )
    }

    /// Executes a forward pass for `tokens` starting at `start_pos`, allocating a one-shot scratch buffer.
    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
    ) -> JxResult<Vec<f32>> {
        let mut scratch = InferenceScratch::new();
        self.forward_tokens_with_scratch(tokens, start_pos, kv_cache, &mut scratch)
    }

    /// Executes a forward pass reusing `scratch` buffers and returning an owned logits vector.
    pub fn forward_tokens_with_scratch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
        scratch: &mut InferenceScratch,
    ) -> JxResult<Vec<f32>> {
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.forward_tokens_into_logits(tokens, start_pos, kv_cache, scratch, &mut logits)?;
        Ok(logits)
    }

    /// Executes a forward pass writing the final vocabulary logits directly into `logits_out`
    /// (`logits_out.len() == vocab_size`), eliminating per-token `Vec<f32>` heap allocations
    /// and OS page faults on large-vocabulary models (`128K–152K` vocab).
    pub fn forward_tokens_into_logits(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
        scratch: &mut InferenceScratch,
        logits_out: &mut [f32],
    ) -> JxResult<()> {
        if tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "forward_tokens requires at least 1 token".into(),
            ));
        }
        if logits_out.len() != self.config.vocab_size {
            return Err(JxError::InvalidArgument(format!(
                "logits_out length ({}) != vocab_size ({})",
                logits_out.len(),
                self.config.vocab_size
            )));
        }
        let seq_len = tokens.len();
        if start_pos + seq_len > self.config.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "sequence length {} exceeds model max_seq_len {}",
                start_pos + seq_len,
                self.config.max_seq_len
            )));
        }

        let h = self.config.hidden_dim;
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_dim;
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        scratch.prepare(seq_len, h, kv_dim, inter);

        // 1. Embedding lookup `[seq_len, hidden_dim]` (supports F32, F16, BF16, Q8_0, Q4_0, Q6_K)
        for (s, &tok) in tokens.iter().enumerate() {
            let idx = tok as usize;
            if idx >= self.config.vocab_size {
                return Err(JxError::InvalidArgument(format!(
                    "token id {idx} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            self.token_embeddings
                .dequantize_row_to_f32(idx, &mut scratch.hidden[s * h..(s + 1) * h])?;
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-attention SIMD RMSNorm
            for s in 0..seq_len {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[s * h..(s + 1) * h],
                    &layer.attn_norm,
                    &mut scratch.normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            // Q, K, V projections (fused into 1 quantization + 1 barrier on single-token decode)
            if seq_len == 1 {
                QuantizedWeightMatrix::linear_forward_triple_vec(
                    &layer.wq,
                    &layer.wk,
                    &layer.wv,
                    &scratch.normed,
                    &mut scratch.q,
                    &mut scratch.k,
                    &mut scratch.v,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            } else {
                layer.wq.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.q,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.wk.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.k,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.wv.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.v,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            }
            if let Some(bq) = &layer.bq {
                for s in 0..seq_len {
                    let row = &mut scratch.q[s * h..(s + 1) * h];
                    for (dst, &b) in row.iter_mut().zip(bq.iter()) {
                        *dst += b;
                    }
                }
            }
            if let Some(bk) = &layer.bk {
                for s in 0..seq_len {
                    let row = &mut scratch.k[s * kv_dim..(s + 1) * kv_dim];
                    for (dst, &b) in row.iter_mut().zip(bk.iter()) {
                        *dst += b;
                    }
                }
            }
            if let Some(bv) = &layer.bv {
                for s in 0..seq_len {
                    let row = &mut scratch.v[s * kv_dim..(s + 1) * kv_dim];
                    for (dst, &b) in row.iter_mut().zip(bv.iter()) {
                        *dst += b;
                    }
                }
            }

            // Precomputed Rotary Position Embeddings on Q and K
            self.rope_table.apply_inplace_f32(
                &mut scratch.q,
                seq_len,
                self.config.num_q_heads,
                head_dim,
                start_pos,
            )?;
            self.rope_table.apply_inplace_f32(
                &mut scratch.k,
                seq_len,
                self.config.num_kv_heads,
                head_dim,
                start_pos,
            )?;

            // Append K, V to single-copy DeviceBuffer KV cache and compute causal GQA
            kv_cache.write_layer(layer_idx, start_pos, seq_len, &scratch.k, &scratch.v)?;
            kv_cache.grouped_query_attention_f32_parallel(
                layer_idx,
                &scratch.q,
                &mut scratch.attn_out,
                seq_len,
                start_pos,
                self.config.num_q_heads,
                Some(&self.executor),
            )?;

            // Output projection + residual connection
            layer.wo.linear_forward(
                &scratch.attn_out,
                seq_len,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }

            // Post-attention SIMD RMSNorm
            for s in 0..seq_len {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[s * h..(s + 1) * h],
                    &layer.ffn_norm,
                    &mut scratch.normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            // SwiGLU FFN: silu(gate(x)) * up(x) -> down (fused into 1 barrier on single-token decode)
            if seq_len == 1 {
                QuantizedWeightMatrix::linear_forward_swiglu_vec(
                    &layer.w_gate,
                    &layer.w_up,
                    &scratch.normed,
                    &mut scratch.gate_buf,
                    &mut scratch.up_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            } else {
                layer.w_gate.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.gate_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.w_up.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.up_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;

                crate::silu::silu_mul_inplace(
                    &mut scratch.gate_buf[..seq_len * inter],
                    &scratch.up_buf[..seq_len * inter],
                );
            }

            layer.w_down.linear_forward(
                &scratch.gate_buf,
                seq_len,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }
        }

        // Final SIMD RMSNorm on last token & LM head logits
        let last_hidden = &scratch.hidden[(seq_len - 1) * h..seq_len * h];
        self.dispatcher.dispatch_rms_norm(
            last_hidden,
            &self.final_norm,
            &mut scratch.final_normed[..h],
            eps,
        )?;

        self.lm_head.linear_forward(
            &scratch.final_normed[..h],
            1,
            logits_out,
            &self.dispatcher,
            Some(&self.executor),
        )?;
        Ok(())
    }

    /// Runs a multi-token forward pass and writes per-position logits (`[seq_len, vocab_size]`)
    /// into `logits_out`. Used by greedy speculative verification, which needs the prediction of
    /// every position in the batch rather than only the final one.
    ///
    /// Mirrors `forward_tokens_into_logits` layer-for-layer, with the final norm and LM head
    /// applied to all positions as a batched projection.
    pub fn forward_tokens_all_logits(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
        scratch: &mut InferenceScratch,
        logits_out: &mut [f32],
    ) -> JxResult<()> {
        if tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "forward_tokens_all_logits requires at least 1 token".into(),
            ));
        }
        let seq_len = tokens.len();
        let vocab = self.config.vocab_size;
        if logits_out.len() != seq_len * vocab {
            return Err(JxError::InvalidArgument(format!(
                "logits_out length ({}) != seq_len * vocab_size ({})",
                logits_out.len(),
                seq_len * vocab
            )));
        }
        if start_pos + seq_len > self.config.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "sequence length {} exceeds model max_seq_len {}",
                start_pos + seq_len,
                self.config.max_seq_len
            )));
        }

        let h = self.config.hidden_dim;
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_dim;
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        scratch.prepare(seq_len, h, kv_dim, inter);

        for (s, &tok) in tokens.iter().enumerate() {
            let idx = tok as usize;
            if idx >= vocab {
                return Err(JxError::InvalidArgument(format!(
                    "token id {idx} exceeds vocab_size {vocab}"
                )));
            }
            self.token_embeddings
                .dequantize_row_to_f32(idx, &mut scratch.hidden[s * h..(s + 1) * h])?;
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            for s in 0..seq_len {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[s * h..(s + 1) * h],
                    &layer.attn_norm,
                    &mut scratch.normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            if seq_len == 1 {
                QuantizedWeightMatrix::linear_forward_triple_vec(
                    &layer.wq,
                    &layer.wk,
                    &layer.wv,
                    &scratch.normed,
                    &mut scratch.q,
                    &mut scratch.k,
                    &mut scratch.v,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            } else {
                layer.wq.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.q,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.wk.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.k,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.wv.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.v,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            }
            if let Some(bq) = &layer.bq {
                for s in 0..seq_len {
                    let row = &mut scratch.q[s * h..(s + 1) * h];
                    for (dst, &b) in row.iter_mut().zip(bq.iter()) {
                        *dst += b;
                    }
                }
            }
            if let Some(bk) = &layer.bk {
                for s in 0..seq_len {
                    let row = &mut scratch.k[s * kv_dim..(s + 1) * kv_dim];
                    for (dst, &b) in row.iter_mut().zip(bk.iter()) {
                        *dst += b;
                    }
                }
            }
            if let Some(bv) = &layer.bv {
                for s in 0..seq_len {
                    let row = &mut scratch.v[s * kv_dim..(s + 1) * kv_dim];
                    for (dst, &b) in row.iter_mut().zip(bv.iter()) {
                        *dst += b;
                    }
                }
            }

            self.rope_table.apply_inplace_f32(
                &mut scratch.q,
                seq_len,
                self.config.num_q_heads,
                head_dim,
                start_pos,
            )?;
            self.rope_table.apply_inplace_f32(
                &mut scratch.k,
                seq_len,
                self.config.num_kv_heads,
                head_dim,
                start_pos,
            )?;

            kv_cache.write_layer(layer_idx, start_pos, seq_len, &scratch.k, &scratch.v)?;
            let total_seq = start_pos + seq_len;
            kv_cache.with_layer_kv(layer_idx, total_seq, |k_hist, v_hist| {
                crate::attention::grouped_query_attention_f32_parallel(
                    &scratch.q,
                    k_hist,
                    v_hist,
                    &mut scratch.attn_out,
                    seq_len,
                    start_pos,
                    self.config.num_q_heads,
                    self.config.num_kv_heads,
                    head_dim,
                    Some(&self.executor),
                )
            })?;

            layer.wo.linear_forward(
                &scratch.attn_out,
                seq_len,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }

            for s in 0..seq_len {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[s * h..(s + 1) * h],
                    &layer.ffn_norm,
                    &mut scratch.normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            if seq_len == 1 {
                QuantizedWeightMatrix::linear_forward_swiglu_vec(
                    &layer.w_gate,
                    &layer.w_up,
                    &scratch.normed,
                    &mut scratch.gate_buf,
                    &mut scratch.up_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            } else {
                layer.w_gate.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.gate_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.w_up.linear_forward(
                    &scratch.normed,
                    seq_len,
                    &mut scratch.up_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;

                crate::silu::silu_mul_inplace(
                    &mut scratch.gate_buf[..seq_len * inter],
                    &scratch.up_buf[..seq_len * inter],
                );
            }

            layer.w_down.linear_forward(
                &scratch.gate_buf,
                seq_len,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }
        }

        for s in 0..seq_len {
            self.dispatcher.dispatch_rms_norm(
                &scratch.hidden[s * h..(s + 1) * h],
                &self.final_norm,
                &mut scratch.final_normed[s * h..(s + 1) * h],
                eps,
            )?;
        }
        self.lm_head.linear_forward(
            &scratch.final_normed[..seq_len * h],
            seq_len,
            logits_out,
            &self.dispatcher,
            Some(&self.executor),
        )?;
        Ok(())
    }

    /// Genuine batched transformer decode step executing `B` independent sequences simultaneously
    /// (`batch_tokens.len() == B`, independent `positions[b]` and isolated `kv_caches[b]`) (R7.3).
    ///
    /// All linear projections (`wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`, `lm_head`)
    /// execute as batched `[B, in_dim] * W^T` matrix operations with L1-tiled weight reuse across
    /// all `B` sequences, while RoPE and causal GQA run against each sequence's isolated KV cache.
    pub fn forward_batch_step(
        &self,
        batch_tokens: &[u32],
        positions: &[usize],
        kv_caches: &mut [&mut KvCache],
        scratch: &mut InferenceScratch,
    ) -> JxResult<Vec<Vec<f32>>> {
        let bsz = batch_tokens.len();
        if bsz == 0 {
            return Err(JxError::InvalidArgument(
                "forward_batch_step requires at least 1 sequence".into(),
            ));
        }
        if positions.len() != bsz || kv_caches.len() != bsz {
            return Err(JxError::InvalidArgument(format!(
                "forward_batch_step length mismatch: tokens={bsz}, positions={}, kv_caches={}",
                positions.len(),
                kv_caches.len()
            )));
        }
        for (b, (&tok, &pos)) in batch_tokens.iter().zip(positions.iter()).enumerate() {
            if (tok as usize) >= self.config.vocab_size {
                return Err(JxError::InvalidArgument(format!(
                    "batch[{b}] token id {tok} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            if pos >= self.config.max_seq_len {
                return Err(JxError::ResourceLimitExceeded(format!(
                    "batch[{b}] position {pos} exceeds max_seq_len {}",
                    self.config.max_seq_len
                )));
            }
        }

        let h = self.config.hidden_dim;
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_dim;
        let head_dim = self.config.head_dim();
        let vocab = self.config.vocab_size;
        let eps = self.config.rms_norm_eps;

        scratch.prepare(bsz, h, kv_dim, inter);
        scratch.logits_batch.resize(bsz * vocab, 0.0);

        // 1. Batched embedding lookup -> [B, H]
        for (b, &tok) in batch_tokens.iter().enumerate() {
            self.token_embeddings
                .dequantize_row_to_f32(tok as usize, &mut scratch.hidden[b * h..(b + 1) * h])?;
        }

        // 2. Batched transformer layers
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            for b in 0..bsz {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    &mut scratch.normed[b * h..(b + 1) * h],
                    eps,
                )?;
            }

            // Genuine batched Q/K/V linear projections (fused single-barrier fast path at B=1)
            if bsz == 1 {
                QuantizedWeightMatrix::linear_forward_triple_vec(
                    &layer.wq,
                    &layer.wk,
                    &layer.wv,
                    &scratch.normed,
                    &mut scratch.q,
                    &mut scratch.k,
                    &mut scratch.v,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            } else {
                layer.wq.linear_forward(
                    &scratch.normed,
                    bsz,
                    &mut scratch.q,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.wk.linear_forward(
                    &scratch.normed,
                    bsz,
                    &mut scratch.k,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.wv.linear_forward(
                    &scratch.normed,
                    bsz,
                    &mut scratch.v,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            }
            if let Some(bq) = &layer.bq {
                for b in 0..bsz {
                    let row = &mut scratch.q[b * h..(b + 1) * h];
                    for (dst, &bias) in row.iter_mut().zip(bq.iter()) {
                        *dst += bias;
                    }
                }
            }
            if let Some(bk) = &layer.bk {
                for b in 0..bsz {
                    let row = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
                    for (dst, &bias) in row.iter_mut().zip(bk.iter()) {
                        *dst += bias;
                    }
                }
            }
            if let Some(bv) = &layer.bv {
                for b in 0..bsz {
                    let row = &mut scratch.v[b * kv_dim..(b + 1) * kv_dim];
                    for (dst, &bias) in row.iter_mut().zip(bv.iter()) {
                        *dst += bias;
                    }
                }
            }

            // Independent per-sequence RoPE, isolated KV-cache write, and causal GQA
            for (b, (&pos, kv_cache)) in positions.iter().zip(kv_caches.iter_mut()).enumerate() {
                let q_b = &mut scratch.q[b * h..(b + 1) * h];
                let k_b = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
                let v_b = &scratch.v[b * kv_dim..(b + 1) * kv_dim];
                let attn_b = &mut scratch.attn_out[b * h..(b + 1) * h];

                self.rope_table.apply_inplace_f32(
                    q_b,
                    1,
                    self.config.num_q_heads,
                    head_dim,
                    pos,
                )?;
                self.rope_table.apply_inplace_f32(
                    k_b,
                    1,
                    self.config.num_kv_heads,
                    head_dim,
                    pos,
                )?;

                kv_cache.write_layer(layer_idx, pos, 1, k_b, v_b)?;
                kv_cache.grouped_query_attention_f32(
                    layer_idx,
                    q_b,
                    attn_b,
                    1,
                    pos,
                    self.config.num_q_heads,
                )?;
            }

            // Batched output projection + residual add
            layer.wo.linear_forward(
                &scratch.attn_out,
                bsz,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(bsz * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }

            // Post-attention RMSNorm across B sequences
            for b in 0..bsz {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[b * h..(b + 1) * h],
                    &layer.ffn_norm,
                    &mut scratch.normed[b * h..(b + 1) * h],
                    eps,
                )?;
            }

            // Genuine batched SwiGLU FFN across B sequences (fused single-barrier fast path at B=1)
            if bsz == 1 {
                QuantizedWeightMatrix::linear_forward_swiglu_vec(
                    &layer.w_gate,
                    &layer.w_up,
                    &scratch.normed,
                    &mut scratch.gate_buf,
                    &mut scratch.up_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
            } else {
                layer.w_gate.linear_forward(
                    &scratch.normed,
                    bsz,
                    &mut scratch.gate_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                layer.w_up.linear_forward(
                    &scratch.normed,
                    bsz,
                    &mut scratch.up_buf,
                    &self.dispatcher,
                    Some(&self.executor),
                )?;
                for i in 0..(bsz * inter) {
                    let g = scratch.gate_buf[i];
                    let silu = g / (1.0 + (-g).exp());
                    scratch.gate_buf[i] = silu * scratch.up_buf[i];
                }
            }
            layer.w_down.linear_forward(
                &scratch.gate_buf,
                bsz,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(bsz * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }
        }

        // 3. Batched final RMSNorm + batched LM head projection -> [B, vocab_size]
        for b in 0..bsz {
            self.dispatcher.dispatch_rms_norm(
                &scratch.hidden[b * h..(b + 1) * h],
                &self.final_norm,
                &mut scratch.final_normed[b * h..(b + 1) * h],
                eps,
            )?;
        }
        self.lm_head.linear_forward(
            &scratch.final_normed[..bsz * h],
            bsz,
            &mut scratch.logits_batch[..bsz * vocab],
            &self.dispatcher,
            Some(&self.executor),
        )?;

        let mut out = Vec::with_capacity(bsz);
        for b in 0..bsz {
            out.push(scratch.logits_batch[b * vocab..(b + 1) * vocab].to_vec());
        }
        Ok(out)
    }
}
