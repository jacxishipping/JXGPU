use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::attention::KvCache;
use crate::model_memory::ModelMemoryBreakdown;
use crate::transformer::TransformerModel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub eos_token_id: Option<u32>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 16,
            temperature: 0.0, // Greedy deterministic decoding by default
            eos_token_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub prefill_latency_us: f64,
    pub decode_latency_us: f64,
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens_per_sec: f64,
    pub memory_breakdown: ModelMemoryBreakdown,
}

/// High-level CPU LLM Inference Engine supporting prompt prefill and KV-cached token generation.
pub struct InferenceEngine {
    model: Arc<TransformerModel>,
}

impl InferenceEngine {
    pub fn new(model: Arc<TransformerModel>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &Arc<TransformerModel> {
        &self.model
    }

    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        gen_cfg: &GenerationConfig,
    ) -> JxResult<GenerationResult> {
        if prompt_tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "prompt_tokens cannot be empty".into(),
            ));
        }

        let mut kv_cache = self.model.allocate_kv_cache()?;

        // 1. Prompt prefill phase
        let t_prefill = Instant::now();
        let mut logits = self.model.forward_tokens(prompt_tokens, 0, &mut kv_cache)?;
        let prefill_us = t_prefill.elapsed().as_secs_f64() * 1e6;

        let mut generated = Vec::with_capacity(gen_cfg.max_new_tokens);
        let mut next_tok = sample_token(&logits, gen_cfg.temperature);
        generated.push(next_tok);

        // 2. Autoregressive KV-cached decode phase
        let t_decode = Instant::now();
        for _step in 1..gen_cfg.max_new_tokens {
            if gen_cfg.eos_token_id == Some(next_tok) {
                break;
            }
            let pos = kv_cache.current_seq_len();
            logits = self.model.forward_tokens(&[next_tok], pos, &mut kv_cache)?;
            next_tok = sample_token(&logits, gen_cfg.temperature);
            generated.push(next_tok);
        }
        let decode_us = t_decode.elapsed().as_secs_f64() * 1e6;

        let prefill_tps = (prompt_tokens.len() as f64) / (prefill_us * 1e-6).max(1e-9);
        let decode_steps = generated.len().saturating_sub(1).max(1);
        let decode_tps = if generated.len() > 1 {
            (decode_steps as f64) / (decode_us * 1e-6).max(1e-9)
        } else {
            prefill_tps
        };

        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            prefill_latency_us: prefill_us,
            decode_latency_us: decode_us,
            prefill_tokens_per_sec: prefill_tps,
            decode_tokens_per_sec: decode_tps,
            memory_breakdown: self.model.memory_manager().breakdown(),
        })
    }
}

fn sample_token(logits: &[f32], temperature: f32) -> u32 {
    let _ = temperature;
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx as u32
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub request_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub eos_token_id: Option<u32>,
}

struct ActiveSequence {
    request: InferenceRequest,
    kv_cache: KvCache,
    generated: Vec<u32>,
    last_token: u32,
}

/// Continuous batching scheduler managing multiple concurrent LLM sequences across slots.
pub struct ContinuousBatchScheduler {
    model: Arc<TransformerModel>,
    max_batch_size: usize,
    waiting: VecDeque<InferenceRequest>,
    active: Vec<ActiveSequence>,
}

impl ContinuousBatchScheduler {
    pub fn new(model: Arc<TransformerModel>, max_batch_size: usize) -> Self {
        Self {
            model,
            max_batch_size: max_batch_size.max(1),
            waiting: VecDeque::new(),
            active: Vec::new(),
        }
    }

    pub fn enqueue(&mut self, request: InferenceRequest) {
        self.waiting.push_back(request);
    }

    /// Runs all queued and active sequences to completion via continuous slot refilling.
    pub fn run_until_empty(&mut self) -> JxResult<Vec<(u64, Vec<u32>)>> {
        let mut completed = Vec::new();

        while !self.waiting.is_empty() || !self.active.is_empty() {
            // Admit waiting sequences into free batch slots (Prefill)
            while self.active.len() < self.max_batch_size {
                let Some(req) = self.waiting.pop_front() else {
                    break;
                };
                let mut kv_cache = self.model.allocate_kv_cache()?;
                let logits = self
                    .model
                    .forward_tokens(&req.prompt_tokens, 0, &mut kv_cache)?;
                let first_tok = sample_token(&logits, 0.0);
                let mut generated = Vec::with_capacity(req.max_new_tokens);
                generated.push(first_tok);

                if generated.len() >= req.max_new_tokens || req.eos_token_id == Some(first_tok) {
                    completed.push((req.request_id, generated));
                } else {
                    self.active.push(ActiveSequence {
                        request: req,
                        kv_cache,
                        generated,
                        last_token: first_tok,
                    });
                }
            }

            // Step all active sequences by 1 decode token and retire finished ones
            let mut still_active = Vec::with_capacity(self.active.len());
            for mut seq in self.active.drain(..) {
                let pos = seq.kv_cache.current_seq_len();
                let logits = self
                    .model
                    .forward_tokens(&[seq.last_token], pos, &mut seq.kv_cache)?;
                let tok = sample_token(&logits, 0.0);
                seq.generated.push(tok);
                seq.last_token = tok;

                if seq.generated.len() >= seq.request.max_new_tokens
                    || seq.request.eos_token_id == Some(tok)
                {
                    completed.push((seq.request.request_id, seq.generated));
                } else {
                    still_active.push(seq);
                }
            }
            self.active = still_active;
        }

        completed.sort_by_key(|(id, _)| *id);
        Ok(completed)
    }
}

/// Optional decoupled adapter for JXAI / ClideOS / BridgeAI integration.
pub struct JxAiBackendAdapter {
    engine: InferenceEngine,
}

impl JxAiBackendAdapter {
    pub fn new(engine: InferenceEngine) -> Self {
        Self { engine }
    }

    pub fn provider_name(&self) -> &'static str {
        "JX-VGPU-CPU-AI-Backend"
    }

    pub fn infer_tokens(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
    ) -> JxResult<GenerationResult> {
        self.engine.generate(
            prompt_tokens,
            &GenerationConfig {
                max_new_tokens,
                temperature: 0.0,
                eos_token_id: None,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{build_synthetic_gguf_v3, GgmlType, GgufFile, GgufMetadataValue};
    use crate::model_memory::ModelMemoryManager;
    use crate::quantized_matmul::WeightFormat;
    use crate::transformer::TransformerConfig;
    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_kernels::SimdDispatcher;
    use jxvgpu_memory::{MemoryPolicy, VirtualMemoryEngine};
    use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};

    #[test]
    fn gguf_v3_parse_and_validate_works() {
        let meta = [
            (
                "general.architecture",
                GgufMetadataValue::String("llama".to_string()),
            ),
            ("llama.vocab_size", GgufMetadataValue::UInt32(64)),
            ("llama.embedding_length", GgufMetadataValue::UInt32(32)),
            ("llama.feed_forward_length", GgufMetadataValue::UInt32(64)),
            ("llama.block_count", GgufMetadataValue::UInt32(2)),
            ("llama.attention.head_count", GgufMetadataValue::UInt32(4)),
            (
                "llama.attention.head_count_kv",
                GgufMetadataValue::UInt32(2),
            ),
        ];
        let dummy_weight = vec![0u8; 32 * 4];
        let tensors = [(
            "token_embd.weight",
            vec![32u64, 1],
            GgmlType::F32,
            dummy_weight,
        )];
        let raw = build_synthetic_gguf_v3(&meta, &tensors);
        let parsed = GgufFile::from_bytes(raw).expect("parse GGUF v3");
        let spec = parsed.validate_for_inference().expect("validate GGUF");
        assert_eq!(spec.architecture, "llama");
        assert_eq!(spec.vocab_size, 64);
        assert_eq!(spec.num_q_heads, 4);
        assert_eq!(spec.num_kv_heads, 2);
    }

    #[test]
    fn transformer_inference_fp32_q8_q4_and_continuous_batching() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 4);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            4,
            SchedulingPolicy::Balanced,
        )));

        let cfg = TransformerConfig {
            vocab_size: 64,
            hidden_dim: 32,
            intermediate_dim: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };

        for fmt in [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_0] {
            let mem = VirtualMemoryEngine::new(
                "JX-VGPU-CPU-0",
                MemoryPolicy::with_budget(64 * 1024 * 1024),
            );
            let mem_mgr = Arc::new(ModelMemoryManager::new(mem));
            let model = Arc::new(
                TransformerModel::new_deterministic(
                    cfg.clone(),
                    fmt,
                    Arc::clone(&mem_mgr),
                    disp.clone(),
                    Arc::clone(&exec),
                )
                .expect("build model"),
            );

            let adapter = JxAiBackendAdapter::new(InferenceEngine::new(Arc::clone(&model)));
            let res = adapter
                .infer_tokens(&[1, 5, 9, 12], 4)
                .expect("infer tokens");
            assert_eq!(res.generated_tokens.len(), 4);
            assert!(res.prefill_tokens_per_sec > 0.0);
            if fmt != WeightFormat::F32 {
                assert!(res.memory_breakdown.compression_ratio > 3.0);
            }

            // Continuous batching across 3 requests with max_batch_size = 2
            let mut batch_sched = ContinuousBatchScheduler::new(model, 2);
            batch_sched.enqueue(InferenceRequest {
                request_id: 1,
                prompt_tokens: vec![2, 4],
                max_new_tokens: 3,
                eos_token_id: None,
            });
            batch_sched.enqueue(InferenceRequest {
                request_id: 2,
                prompt_tokens: vec![1, 5, 9, 12],
                max_new_tokens: 4,
                eos_token_id: None,
            });
            batch_sched.enqueue(InferenceRequest {
                request_id: 3,
                prompt_tokens: vec![7],
                max_new_tokens: 2,
                eos_token_id: None,
            });

            let outputs = batch_sched.run_until_empty().expect("continuous batch");
            assert_eq!(outputs.len(), 3);
            assert_eq!(outputs[1].1, res.generated_tokens);
        }
    }
}
