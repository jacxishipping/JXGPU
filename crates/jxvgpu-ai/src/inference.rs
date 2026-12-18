use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::attention::{KvCache, KvCachePool};
use crate::model_memory::ModelMemoryBreakdown;
use crate::transformer::{InferenceScratch, TransformerModel};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    /// `<= 0.0` selects deterministic greedy argmax; `> 0.0` scales logits by `1 / temperature`.
    pub temperature: f32,
    /// Keeps only the top-`k` highest-logit tokens before nucleus sampling (`0` disables top-k).
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]` (`>= 1.0` disables top-p).
    pub top_p: f32,
    /// Repetition penalty (`1.0` disables; `> 1.0` penalizes recently seen tokens).
    pub repetition_penalty: f32,
    /// Window size of recent tokens considered by `repetition_penalty`.
    pub repetition_last_n: usize,
    /// Deterministic PRNG seed for reproducible non-greedy sampling.
    pub seed: u64,
    pub eos_token_id: Option<u32>,
    /// When true, stops generation upon encountering `eos_token_id` (excluding EOS from output text).
    pub stop_on_eos: bool,
    /// Maximum draft tokens proposed per decode step by greedy prompt-lookup speculative decoding
    /// (`0` disables speculation). Only used when `temperature == 0.0`.
    #[serde(default)]
    pub speculative_draft_tokens: usize,
}

impl GenerationConfig {
    /// Strictly validates sampling and generation parameters before execution (R6.2).
    /// Rejects non-finite (`NaN`/`Inf`), out-of-range, and invalid EOS configurations.
    pub fn validate(&self, vocab_size: Option<usize>) -> JxResult<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(JxError::InvalidArgument(format!(
                "invalid temperature ({}): must be finite and >= 0.0 (0.0 selects greedy decoding)",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(JxError::InvalidArgument(format!(
                "invalid top_p ({}): must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(JxError::InvalidArgument(format!(
                "invalid repetition_penalty ({}): must be finite and > 0.0",
                self.repetition_penalty
            )));
        }
        if let (Some(eos), Some(vocab)) = (self.eos_token_id, vocab_size) {
            if (eos as usize) >= vocab {
                return Err(JxError::InvalidArgument(format!(
                    "eos_token_id ({eos}) is out of range for vocab_size ({vocab})"
                )));
            }
        }
        Ok(())
    }
}

/// Validates a model output logit vector prior to sampling (R6.2).
/// Rejects empty slices, vocabulary size mismatches, `NaN`, `+Inf`, and all-`-Inf` vectors.
/// Finite logits mixed with `-Inf` (explicit token masking) are accepted.
pub fn validate_logits(logits: &[f32], expected_vocab_size: Option<usize>) -> JxResult<()> {
    if logits.is_empty() {
        return Err(JxError::InvalidArgument(
            "cannot sample from empty logits slice".into(),
        ));
    }
    if let Some(expected) = expected_vocab_size {
        if logits.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "logits length ({}) does not match model vocab_size ({expected})",
                logits.len()
            )));
        }
    }

    let mut has_finite = false;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(JxError::InvalidArgument(format!(
                "logits contain NaN at token index {idx}"
            )));
        }
        if v == f32::INFINITY {
            return Err(JxError::InvalidArgument(format!(
                "logits contain +Inf at token index {idx}"
            )));
        }
        if v.is_finite() {
            has_finite = true;
        }
    }

    if !has_finite {
        return Err(JxError::InvalidArgument(
            "logits contain no finite values (all -Inf)".into(),
        ));
    }
    Ok(())
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.0, // Greedy deterministic decoding by default
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.0,
            repetition_last_n: 64,
            seed: 42,
            eos_token_id: None,
            stop_on_eos: true,
            speculative_draft_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub stopped_on_eos: bool,
    pub prefill_latency_us: f64,
    pub decode_latency_us: f64,
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens_per_sec: f64,
    pub memory_breakdown: ModelMemoryBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextGenerationResult {
    pub prompt: String,
    pub generated_text: String,
    pub raw: GenerationResult,
}

/// Incremental token event emitted during streaming autoregressive decoding (Section 7 & 8).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamToken {
    pub token_id: u32,
    pub text_delta: String,
    pub step_index: usize,
}

/// Deterministic SplitMix64-backed token sampler implementing greedy argmax,
/// repetition penalty, temperature scaling, top-k truncation, and top-p (nucleus) sampling (JXV-C05).
#[derive(Debug, Clone)]
pub struct Sampler {
    state: u64,
}

/// Index of the largest finite logit (deterministic first-wins on ties).
fn greedy_argmax(logits: &[f32]) -> JxResult<u32> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(idx);
        }
    }
    best_idx
        .map(|i| i as u32)
        .ok_or_else(|| JxError::InvalidArgument("no finite logit available".into()))
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in [0.0, 1.0) using upper 24 bits of entropy.
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Samples the next token ID from `logits` given `cfg` and recent token `history`.
    pub fn sample(
        &mut self,
        logits: &[f32],
        history: &[u32],
        cfg: &GenerationConfig,
    ) -> JxResult<u32> {
        cfg.validate(Some(logits.len()))?;
        validate_logits(logits, None)?;

        let use_rep_penalty = (cfg.repetition_penalty - 1.0).abs() > f32::EPSILON
            && cfg.repetition_last_n > 0
            && !history.is_empty();

        // Greedy fast path: argmax directly over the logits with no full-vocabulary copy whenever
        // no repetition penalty has to rewrite entries.
        if cfg.temperature == 0.0 && !use_rep_penalty {
            return greedy_argmax(logits);
        }

        let mut adjusted_storage = Vec::new();
        if use_rep_penalty {
            adjusted_storage = logits.to_vec();
            // 1. Apply repetition penalty over the last `repetition_last_n` tokens (CTRL / llama.cpp rule).
            let start = history.len().saturating_sub(cfg.repetition_last_n);
            let penalty = cfg.repetition_penalty;
            // Deduplicate small recent window so a repeated token isn't penalized multiple times per step.
            let mut seen = Vec::with_capacity(history.len() - start);
            for &tok in &history[start..] {
                if !seen.contains(&tok) {
                    seen.push(tok);
                    if let Some(slot) = adjusted_storage.get_mut(tok as usize) {
                        if slot.is_finite() {
                            if *slot > 0.0 {
                                *slot /= penalty;
                            } else {
                                *slot *= penalty;
                            }
                        }
                    }
                }
            }
        }
        let adjusted: &[f32] = if use_rep_penalty {
            &adjusted_storage
        } else {
            logits
        };

        // 2. Greedy argmax when temperature == 0.0 (validated non-negative above)
        if cfg.temperature == 0.0 {
            return greedy_argmax(adjusted);
        }

        // 3. Temperature scaling + candidate list (exclude masked `-Inf` tokens from probability mass)
        let inv_temp = 1.0f32 / cfg.temperature;
        let mut candidates: Vec<(usize, f32)> = adjusted
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if v.is_finite() {
                    let scaled = v * inv_temp;
                    if scaled.is_finite() {
                        Some((i, scaled))
                    } else if scaled.is_sign_positive() {
                        Some((i, f32::MAX))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();

        if candidates.is_empty() {
            return Err(JxError::InvalidArgument(
                "no finite candidates remaining after temperature scaling".into(),
            ));
        }

        // Sort descending by scaled logit (deterministic tie-break by lower token ID)
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 4. Top-k truncation
        if cfg.top_k > 0 && cfg.top_k < candidates.len() {
            candidates.truncate(cfg.top_k);
        }

        // 5. Numerically stable softmax over remaining candidates
        let max_logit = candidates[0].1;
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut sum = 0.0f64;
        for (idx, logit) in candidates {
            let p = (logit - max_logit).exp();
            if p.is_finite() {
                probs.push((idx, p));
                sum += p as f64;
            }
        }
        if !sum.is_finite() || sum <= 0.0 || probs.is_empty() {
            return Err(JxError::InvalidArgument(
                "softmax produced a non-finite or zero probability distribution".into(),
            ));
        }
        let inv_sum = (1.0 / sum) as f32;
        for (_, p) in &mut probs {
            *p *= inv_sum;
        }

        // 6. Top-p (nucleus) truncation — always keep at least 1 token
        if cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let renorm: f64 = probs.iter().map(|(_, p)| *p as f64).sum();
            if !renorm.is_finite() || renorm <= 0.0 {
                return Err(JxError::InvalidArgument(
                    "top-p renormalization produced invalid distribution".into(),
                ));
            }
            let inv_renorm = (1.0 / renorm) as f32;
            for (_, p) in &mut probs {
                *p *= inv_renorm;
            }
        }

        // 7. Categorical draw using deterministic PRNG
        let r = self.next_f32_unit();
        let mut cdf = 0.0f32;
        for &(idx, p) in &probs {
            cdf += p;
            if r < cdf {
                return Ok(idx as u32);
            }
        }
        Ok(probs.last().map(|(i, _)| *i as u32).unwrap_or(0))
    }
}

/// High-level CPU LLM Inference Engine supporting prompt prefill, KV-cached autoregressive decoding,
/// real GGUF text tokenization, and configurable sampling.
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

    /// Runs end-to-end text prompt inference using the model's embedded GGUF tokenizer.
    pub fn generate_text(
        &self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
    ) -> JxResult<TextGenerationResult> {
        self.generate_text_streaming(prompt, gen_cfg, None, |_| true)
    }

    /// Runs end-to-end streaming text inference, invoking `on_token` after every decoded token
    /// with incremental UTF-8 text deltas and supporting cooperative cancellation via `cancel_flag`
    /// or returning `false` from `on_token`.
    pub fn generate_text_streaming<F>(
        &self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> JxResult<TextGenerationResult>
    where
        F: FnMut(&StreamToken) -> bool,
    {
        if prompt.is_empty() {
            return Err(JxError::InvalidArgument(
                "text prompt cannot be empty".into(),
            ));
        }
        let tokenizer = self.model.tokenizer().ok_or_else(|| {
            JxError::Unsupported(
                "model has no embedded GGUF tokenizer; use generate() with token IDs or load a real GGUF model"
                    .into(),
            )
        })?;
        let prompt_tokens = tokenizer.encode(prompt, None);
        if prompt_tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "prompt tokenized to zero tokens".into(),
            ));
        }
        let mut effective_cfg = gen_cfg.clone();
        if effective_cfg.eos_token_id.is_none() {
            effective_cfg.eos_token_id = tokenizer.eos_token_id();
        }

        let mut emitted_tokens: Vec<u32> = Vec::new();
        let mut emitted_text = String::new();
        let raw = self.generate_streaming(
            &prompt_tokens,
            &effective_cfg,
            cancel_flag,
            |tok_id, step_index| {
                emitted_tokens.push(tok_id);
                let full_now = tokenizer.decode(&emitted_tokens, true);
                let delta = full_now
                    .strip_prefix(&emitted_text)
                    .map(str::to_string)
                    .unwrap_or_else(|| tokenizer.decode(&[tok_id], true));
                emitted_text = full_now;
                on_token(&StreamToken {
                    token_id: tok_id,
                    text_delta: delta,
                    step_index,
                })
            },
        )?;
        let generated_text = tokenizer.decode(&raw.generated_tokens, true);
        Ok(TextGenerationResult {
            prompt: prompt.to_string(),
            generated_text,
            raw,
        })
    }

    /// Runs token-level prompt prefill + KV-cached autoregressive decoding.
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        gen_cfg: &GenerationConfig,
    ) -> JxResult<GenerationResult> {
        self.generate_streaming(prompt_tokens, gen_cfg, None, |_, _| true)
    }

    /// Runs token-level prompt prefill + KV-cached autoregressive decoding with streaming callback
    /// `on_token(token_id, step_index) -> continue` and cooperative `cancel_flag`.
    pub fn generate_streaming<F>(
        &self,
        prompt_tokens: &[u32],
        gen_cfg: &GenerationConfig,
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> JxResult<GenerationResult>
    where
        F: FnMut(u32, usize) -> bool,
    {
        let vocab_size = self.model.config().vocab_size;
        let max_ctx = self.model.config().max_seq_len;
        gen_cfg.validate(Some(vocab_size))?;

        if cancel_flag.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(JxError::Cancelled);
        }

        if prompt_tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "prompt_tokens cannot be empty".into(),
            ));
        }
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(JxError::InvalidArgument(format!(
                    "prompt token[{pos}] ({tok}) is out of range for vocab_size ({vocab_size})"
                )));
            }
        }
        if prompt_tokens.len() > max_ctx {
            return Err(JxError::ResourceLimitExceeded(format!(
                "prompt length ({}) exceeds model context length ({max_ctx})",
                prompt_tokens.len()
            )));
        }

        let mut kv_cache = self.model.allocate_kv_cache()?;
        let mut scratch = InferenceScratch::new();
        let mut logits = vec![0.0f32; vocab_size];
        let mut sampler = Sampler::new(gen_cfg.seed);
        let mut history = prompt_tokens.to_vec();

        // 1. Prompt prefill phase
        let t_prefill = Instant::now();
        self.model.forward_tokens_into_logits(
            prompt_tokens,
            0,
            &mut kv_cache,
            &mut scratch,
            &mut logits,
        )?;
        let prefill_us = t_prefill.elapsed().as_secs_f64() * 1e6;
        validate_logits(&logits, Some(vocab_size))?;

        let mut generated = Vec::with_capacity(gen_cfg.max_new_tokens);
        let mut stopped_on_eos = false;
        let mut stopped_by_callback = false;

        if gen_cfg.max_new_tokens == 0 {
            let prefill_tps = (prompt_tokens.len() as f64) / (prefill_us * 1e-6).max(1e-9);
            return Ok(GenerationResult {
                prompt_tokens: prompt_tokens.to_vec(),
                generated_tokens: generated,
                stopped_on_eos: false,
                prefill_latency_us: prefill_us,
                decode_latency_us: 0.0,
                prefill_tokens_per_sec: prefill_tps,
                decode_tokens_per_sec: 0.0,
                memory_breakdown: self.model.memory_manager().breakdown(),
            });
        }

        if cancel_flag.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(JxError::Cancelled);
        }

        let mut next_tok = sampler.sample(&logits, &history, gen_cfg)?;
        if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(next_tok) {
            stopped_on_eos = true;
        } else {
            generated.push(next_tok);
            history.push(next_tok);
            if !on_token(next_tok, 0) {
                stopped_by_callback = true;
            }
        }

        // 2. Autoregressive KV-cached decode phase
        let t_decode = Instant::now();
        let mut decode_steps = 0usize;
        if !stopped_on_eos && !stopped_by_callback {
            let use_speculation =
                gen_cfg.temperature == 0.0 && gen_cfg.speculative_draft_tokens > 0;
            if use_speculation {
                let max_draft_cfg = gen_cfg.speculative_draft_tokens;
                // Logical KV position; the cache may hold stale slots past this position after a
                // rejected draft batch, but the next forward overwrites them before causal
                // attention can read them.
                let mut pos = kv_cache.current_seq_len();
                let mut all_logits = vec![0.0f32; (max_draft_cfg + 1) * vocab_size];
                let mut draft = Vec::with_capacity(max_draft_cfg);
                let mut batch_tokens = Vec::with_capacity(max_draft_cfg + 1);
                let mut zero_accept_streak = 0usize;
                let mut cooldown_steps = 0usize;
                while generated.len() < gen_cfg.max_new_tokens {
                    if cancel_flag.is_some_and(|c| c.load(Ordering::Acquire)) {
                        return Err(JxError::Cancelled);
                    }
                    if pos >= max_ctx {
                        break;
                    }
                    let remaining_ctx = max_ctx - pos;
                    let remaining_new = gen_cfg.max_new_tokens - generated.len();
                    let max_m = max_draft_cfg
                        .min(remaining_ctx.saturating_sub(1))
                        .min(remaining_new.saturating_sub(1));
                    if cooldown_steps > 0 {
                        cooldown_steps -= 1;
                        draft.clear();
                    } else if max_m > 0 {
                        crate::speculative::prompt_lookup_draft_into(
                            &history,
                            max_m,
                            crate::speculative::PROMPT_LOOKUP_MIN_MATCH,
                            &mut draft,
                        );
                    } else {
                        draft.clear();
                    }
                    let m = draft.len();
                    if m == 0 {
                        self.model.forward_tokens_into_logits(
                            &[next_tok],
                            pos,
                            &mut kv_cache,
                            &mut scratch,
                            &mut logits,
                        )?;
                        decode_steps += 1;
                        pos += 1;
                        next_tok = sampler.sample(&logits, &history, gen_cfg)?;
                        if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(next_tok) {
                            stopped_on_eos = true;
                            break;
                        }
                        generated.push(next_tok);
                        history.push(next_tok);
                        let step_idx = generated.len() - 1;
                        if !on_token(next_tok, step_idx) {
                            break;
                        }
                        continue;
                    }

                    batch_tokens.clear();
                    batch_tokens.push(next_tok);
                    batch_tokens.extend_from_slice(&draft);
                    let logits_len = (m + 1) * vocab_size;
                    self.model.forward_tokens_all_logits(
                        &batch_tokens,
                        pos,
                        &mut kv_cache,
                        &mut scratch,
                        &mut all_logits[..logits_len],
                    )?;

                    let mut accepted = 0usize;
                    let mut stop_batch = false;
                    let mut new_next = next_tok;
                    for i in 0..=m {
                        let logits_i = &all_logits[i * vocab_size..(i + 1) * vocab_size];
                        validate_logits(logits_i, Some(vocab_size))?;
                        let cand = sampler.sample(logits_i, &history, gen_cfg)?;
                        if i < m && cand == draft[i] {
                            accepted += 1;
                            if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(cand) {
                                stopped_on_eos = true;
                                stop_batch = true;
                                break;
                            }
                            if generated.len() >= gen_cfg.max_new_tokens {
                                stop_batch = true;
                                break;
                            }
                            generated.push(cand);
                            history.push(cand);
                            let step_idx = generated.len() - 1;
                            if !on_token(cand, step_idx) {
                                stop_batch = true;
                                break;
                            }
                        } else {
                            new_next = cand;
                            if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(cand) {
                                stopped_on_eos = true;
                            } else if generated.len() < gen_cfg.max_new_tokens {
                                generated.push(cand);
                                history.push(cand);
                                let step_idx = generated.len() - 1;
                                if !on_token(cand, step_idx) {
                                    stop_batch = true;
                                }
                            }
                            break;
                        }
                    }
                    next_tok = new_next;
                    pos += 1 + accepted;
                    decode_steps += 1 + accepted;
                    if accepted == 0 {
                        zero_accept_streak += 1;
                        if zero_accept_streak >= 2 {
                            zero_accept_streak = 0;
                            cooldown_steps = 16;
                        }
                    } else {
                        zero_accept_streak = 0;
                    }
                    if stop_batch || stopped_on_eos {
                        break;
                    }
                }
            } else {
                for step in 1..gen_cfg.max_new_tokens {
                    if cancel_flag.is_some_and(|c| c.load(Ordering::Acquire)) {
                        return Err(JxError::Cancelled);
                    }
                    let pos = kv_cache.current_seq_len();
                    if pos >= max_ctx {
                        break;
                    }
                    self.model.forward_tokens_into_logits(
                        &[next_tok],
                        pos,
                        &mut kv_cache,
                        &mut scratch,
                        &mut logits,
                    )?;
                    decode_steps += 1;
                    next_tok = sampler.sample(&logits, &history, gen_cfg)?;
                    if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(next_tok) {
                        stopped_on_eos = true;
                        break;
                    }
                    generated.push(next_tok);
                    history.push(next_tok);
                    if !on_token(next_tok, step) {
                        break;
                    }
                }
            }
        }
        let decode_us = t_decode.elapsed().as_secs_f64() * 1e6;

        let prefill_tps = (prompt_tokens.len() as f64) / (prefill_us * 1e-6).max(1e-9);
        let decode_tps = if decode_steps > 0 {
            (decode_steps as f64) / (decode_us * 1e-6).max(1e-9)
        } else {
            0.0
        };

        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            stopped_on_eos,
            prefill_latency_us: prefill_us,
            decode_latency_us: decode_us,
            prefill_tokens_per_sec: prefill_tps,
            decode_tokens_per_sec: decode_tps,
            memory_breakdown: self.model.memory_manager().breakdown(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub request_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub eos_token_id: Option<u32>,
    pub generation_config: Option<GenerationConfig>,
}

/// Completed sequence output tuple `(request_id, generated_tokens)` from batched inference.
pub type BatchSequenceOutput = (u64, Vec<u32>);

/// Measured batch execution telemetry returned by `ContinuousBatchScheduler::run_until_empty_with_metrics` (R7.3).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchExecutionMetrics {
    pub completed_requests: usize,
    pub cancelled_requests: usize,
    pub total_prefill_tokens: usize,
    pub total_decode_tokens: usize,
    pub batched_decode_steps: usize,
    pub mean_active_batch_size: f64,
    pub kv_cache_pool_hits: u64,
    pub kv_cache_pool_misses: u64,
    pub elapsed_ms: f64,
    pub aggregate_decode_tok_per_sec: f64,
}

struct ActiveSequence {
    request_id: u64,
    cfg: GenerationConfig,
    kv_cache: KvCache,
    sampler: Sampler,
    history: Vec<u32>,
    generated: Vec<u32>,
    last_token: u32,
}

/// Genuine continuous batching scheduler managing multiple concurrent LLM sequences across
/// reusable `KvCachePool` slots, executing active sequences together via `forward_batch_step`
/// with cancellation, backpressure, fairness, and graceful shutdown (R7.3, R7.4).
pub struct ContinuousBatchScheduler {
    model: Arc<TransformerModel>,
    max_batch_size: usize,
    max_waiting_queue: Option<usize>,
    waiting: VecDeque<InferenceRequest>,
    active: Vec<ActiveSequence>,
    kv_pool: KvCachePool,
    batch_scratch: InferenceScratch,
    cancelled_count: usize,
    shutting_down: bool,
}

impl ContinuousBatchScheduler {
    pub fn new(model: Arc<TransformerModel>, max_batch_size: usize) -> Self {
        let cap = max_batch_size.max(1);
        Self {
            model,
            max_batch_size: cap,
            max_waiting_queue: None,
            waiting: VecDeque::new(),
            active: Vec::new(),
            kv_pool: KvCachePool::new(cap),
            batch_scratch: InferenceScratch::new(),
            cancelled_count: 0,
            shutting_down: false,
        }
    }

    /// Validated constructor rejecting `max_batch_size == 0` with a structured error (R6.2).
    pub fn try_new(model: Arc<TransformerModel>, max_batch_size: usize) -> JxResult<Self> {
        if max_batch_size == 0 {
            return Err(JxError::InvalidArgument(
                "ContinuousBatchScheduler max_batch_size must be >= 1".into(),
            ));
        }
        Ok(Self::new(model, max_batch_size))
    }

    /// Configures waiting-queue backpressure limit (`ResourceLimitExceeded` when full) (R7.3).
    pub fn with_max_waiting_queue(mut self, max_waiting: usize) -> Self {
        self.max_waiting_queue = Some(max_waiting);
        self
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    pub fn enqueue(&mut self, request: InferenceRequest) {
        if !self.shutting_down {
            self.waiting.push_back(request);
        }
    }

    /// Validates `request` against backpressure, shutdown state, model vocab, context limits,
    /// and `GenerationConfig` before queueing it into the batch scheduler (R6.2, R7.3).
    pub fn try_enqueue(&mut self, request: InferenceRequest) -> JxResult<()> {
        if self.shutting_down {
            return Err(JxError::Cancelled);
        }
        if let Some(limit) = self.max_waiting_queue {
            if self.waiting.len() >= limit {
                return Err(JxError::ResourceLimitExceeded(format!(
                    "batch waiting queue full ({}/{limit})",
                    self.waiting.len()
                )));
            }
        }
        let vocab_size = self.model.config().vocab_size;
        let max_ctx = self.model.config().max_seq_len;
        if request.prompt_tokens.is_empty() {
            return Err(JxError::InvalidArgument(format!(
                "request {} has empty prompt_tokens",
                request.request_id
            )));
        }
        if request.prompt_tokens.len() > max_ctx {
            return Err(JxError::ResourceLimitExceeded(format!(
                "request {} prompt length ({}) exceeds max_seq_len ({max_ctx})",
                request.request_id,
                request.prompt_tokens.len()
            )));
        }
        for (pos, &tok) in request.prompt_tokens.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(JxError::InvalidArgument(format!(
                    "request {} prompt token[{pos}] ({tok}) out of range for vocab_size ({vocab_size})",
                    request.request_id
                )));
            }
        }
        let mut cfg = request.generation_config.clone().unwrap_or_default();
        cfg.max_new_tokens = request.max_new_tokens;
        if request.eos_token_id.is_some() {
            cfg.eos_token_id = request.eos_token_id;
        }
        cfg.validate(Some(vocab_size))?;
        self.waiting.push_back(request);
        Ok(())
    }

    /// Cancels a queued or active request by ID, immediately releasing its KV cache back to the pool.
    pub fn cancel_request(&mut self, request_id: u64) -> bool {
        if let Some(pos) = self.waiting.iter().position(|r| r.request_id == request_id) {
            self.waiting.remove(pos);
            self.cancelled_count += 1;
            return true;
        }
        if let Some(pos) = self.active.iter().position(|s| s.request_id == request_id) {
            let seq = self.active.swap_remove(pos);
            self.kv_pool.release(seq.kv_cache);
            self.cancelled_count += 1;
            return true;
        }
        false
    }

    /// Gracefully shuts down the scheduler, cancelling remaining requests and freeing all pooled KV caches.
    pub fn shutdown(&mut self) {
        self.shutting_down = true;
        self.cancelled_count += self.waiting.len() + self.active.len();
        self.waiting.clear();
        for seq in self.active.drain(..) {
            drop(seq.kv_cache);
        }
        self.kv_pool.trim();
    }

    /// Runs all queued and active sequences to completion via genuine batched execution and
    /// continuous slot refilling, returning sorted `(request_id, generated_tokens)`.
    pub fn run_until_empty(&mut self) -> JxResult<Vec<BatchSequenceOutput>> {
        let (outputs, _) = self.run_until_empty_with_metrics()?;
        Ok(outputs)
    }

    /// Runs all queued and active sequences to completion, returning both outputs and measured
    /// batch execution & KV-cache pooling telemetry (R7.3, R7.4).
    pub fn run_until_empty_with_metrics(
        &mut self,
    ) -> JxResult<(Vec<BatchSequenceOutput>, BatchExecutionMetrics)> {
        let t_start = Instant::now();
        let mut completed = Vec::new();
        let cfg_model = self.model.config().clone();
        let max_ctx = cfg_model.max_seq_len;
        let vocab_size = cfg_model.vocab_size;

        let mut total_prefill_tokens = 0usize;
        let mut total_decode_tokens = 0usize;
        let mut batched_decode_steps = 0usize;
        let mut sum_active_batch_sizes = 0usize;

        while !self.shutting_down && (!self.waiting.is_empty() || !self.active.is_empty()) {
            // 1. Admit waiting sequences into free batch slots (Prefill) with KvCachePool reuse
            while self.active.len() < self.max_batch_size {
                let Some(req) = self.waiting.pop_front() else {
                    break;
                };
                if req.prompt_tokens.is_empty() {
                    return Err(JxError::InvalidArgument(format!(
                        "request {} has empty prompt_tokens",
                        req.request_id
                    )));
                }
                if req.prompt_tokens.len() > max_ctx {
                    return Err(JxError::ResourceLimitExceeded(format!(
                        "request {} prompt length ({}) exceeds max_seq_len ({max_ctx})",
                        req.request_id,
                        req.prompt_tokens.len()
                    )));
                }
                for (pos, &tok) in req.prompt_tokens.iter().enumerate() {
                    if (tok as usize) >= vocab_size {
                        return Err(JxError::InvalidArgument(format!(
                            "request {} prompt token[{pos}] ({tok}) out of range for vocab_size ({vocab_size})",
                            req.request_id
                        )));
                    }
                }

                let mut cfg = req.generation_config.unwrap_or_default();
                cfg.max_new_tokens = req.max_new_tokens;
                if req.eos_token_id.is_some() {
                    cfg.eos_token_id = req.eos_token_id;
                }
                cfg.validate(Some(vocab_size))?;

                if cfg.max_new_tokens == 0 {
                    completed.push((req.request_id, Vec::new()));
                    continue;
                }

                let mut kv_cache = self.kv_pool.acquire(
                    self.model.memory_manager(),
                    cfg_model.num_layers,
                    cfg_model.max_seq_len,
                    cfg_model.num_kv_heads,
                    cfg_model.head_dim(),
                )?;
                let mut sampler = Sampler::new(cfg.seed);
                let mut history = req.prompt_tokens.clone();
                total_prefill_tokens += req.prompt_tokens.len();

                let logits = self.model.forward_tokens_with_scratch(
                    &req.prompt_tokens,
                    0,
                    &mut kv_cache,
                    &mut self.batch_scratch,
                )?;
                validate_logits(&logits, Some(vocab_size))?;
                let first_tok = sampler.sample(&logits, &history, &cfg)?;
                let mut generated = Vec::with_capacity(cfg.max_new_tokens);

                let hit_eos = cfg.stop_on_eos && cfg.eos_token_id == Some(first_tok);
                if !hit_eos {
                    generated.push(first_tok);
                    history.push(first_tok);
                }

                if hit_eos || generated.len() >= cfg.max_new_tokens {
                    self.kv_pool.release(kv_cache);
                    completed.push((req.request_id, generated));
                } else {
                    self.active.push(ActiveSequence {
                        request_id: req.request_id,
                        cfg,
                        kv_cache,
                        sampler,
                        history,
                        generated,
                        last_token: first_tok,
                    });
                }
            }

            if self.active.is_empty() {
                continue;
            }

            // 2. Retire any sequences already at max_ctx before launching batched decode
            let mut ready_for_step = Vec::with_capacity(self.active.len());
            for seq in self.active.drain(..) {
                if seq.kv_cache.current_seq_len() >= max_ctx {
                    self.kv_pool.release(seq.kv_cache);
                    completed.push((seq.request_id, seq.generated));
                } else {
                    ready_for_step.push(seq);
                }
            }
            if ready_for_step.is_empty() {
                continue;
            }

            // 3. Genuine batched decode step across ALL active sequences simultaneously (R7.3)
            let batch_tokens: Vec<u32> = ready_for_step.iter().map(|s| s.last_token).collect();
            let positions: Vec<usize> = ready_for_step
                .iter()
                .map(|s| s.kv_cache.current_seq_len())
                .collect();
            let logits_batch = {
                let mut kv_refs: Vec<&mut KvCache> =
                    ready_for_step.iter_mut().map(|s| &mut s.kv_cache).collect();
                self.model.forward_batch_step(
                    &batch_tokens,
                    &positions,
                    &mut kv_refs,
                    &mut self.batch_scratch,
                )?
            };

            batched_decode_steps += 1;
            sum_active_batch_sizes += ready_for_step.len();
            total_decode_tokens += ready_for_step.len();

            // 4. Independent per-sequence sampling, EOS checks, and dynamic slot retirement
            let mut still_active = Vec::with_capacity(ready_for_step.len());
            for (mut seq, logits) in ready_for_step.into_iter().zip(logits_batch) {
                validate_logits(&logits, Some(vocab_size))?;
                let tok = seq.sampler.sample(&logits, &seq.history, &seq.cfg)?;
                let hit_eos = seq.cfg.stop_on_eos && seq.cfg.eos_token_id == Some(tok);
                if !hit_eos {
                    seq.generated.push(tok);
                    seq.history.push(tok);
                    seq.last_token = tok;
                }

                if hit_eos || seq.generated.len() >= seq.cfg.max_new_tokens {
                    self.kv_pool.release(seq.kv_cache);
                    completed.push((seq.request_id, seq.generated));
                } else {
                    still_active.push(seq);
                }
            }
            self.active = still_active;
        }

        // Release pooled KV caches when scheduler drains so host RAM is reclaimed cleanly.
        self.kv_pool.trim();

        let elapsed_secs = t_start.elapsed().as_secs_f64();
        let metrics = BatchExecutionMetrics {
            completed_requests: completed.len(),
            cancelled_requests: self.cancelled_count,
            total_prefill_tokens,
            total_decode_tokens,
            batched_decode_steps,
            mean_active_batch_size: if batched_decode_steps > 0 {
                (sum_active_batch_sizes as f64) / (batched_decode_steps as f64)
            } else {
                0.0
            },
            kv_cache_pool_hits: self.kv_pool.hits(),
            kv_cache_pool_misses: self.kv_pool.misses(),
            elapsed_ms: elapsed_secs * 1e3,
            aggregate_decode_tok_per_sec: if elapsed_secs > 0.0 {
                (total_decode_tokens as f64) / elapsed_secs
            } else {
                0.0
            },
        };

        completed.sort_by_key(|(id, _)| *id);
        Ok((completed, metrics))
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
                ..GenerationConfig::default()
            },
        )
    }

    pub fn infer_text(
        &self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
    ) -> JxResult<TextGenerationResult> {
        self.engine.generate_text(prompt, gen_cfg)
    }

    pub fn infer_text_streaming<F>(
        &self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> JxResult<TextGenerationResult>
    where
        F: FnMut(&StreamToken) -> bool,
    {
        self.engine
            .generate_text_streaming(prompt, gen_cfg, cancel_flag, on_token)
    }

    pub fn memory_breakdown(&self) -> ModelMemoryBreakdown {
        self.engine.model().memory_manager().breakdown()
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
    fn sampler_supports_greedy_temperature_top_k_top_p_and_repetition_penalty() {
        let logits = vec![0.1f32, 2.0, 5.0, 4.8, 0.2];

        // 1. Greedy picks index 2
        let mut s = Sampler::new(123);
        let greedy = GenerationConfig {
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        assert_eq!(s.sample(&logits, &[], &greedy).unwrap(), 2);

        // 2. Repetition penalty strongly penalizes token 2 so token 3 wins greedy
        let rep = GenerationConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            repetition_last_n: 8,
            ..GenerationConfig::default()
        };
        assert_eq!(s.sample(&logits, &[2], &rep).unwrap(), 3);

        // 3. Temperature + top_k = 2 + deterministic seed always selects within {2, 3} and is reproducible
        let sto = GenerationConfig {
            temperature: 0.8,
            top_k: 2,
            top_p: 0.95,
            seed: 999,
            ..GenerationConfig::default()
        };
        let mut s1 = Sampler::new(sto.seed);
        let mut s2 = Sampler::new(sto.seed);
        for _ in 0..20 {
            let a = s1.sample(&logits, &[], &sto).unwrap();
            let b = s2.sample(&logits, &[], &sto).unwrap();
            assert_eq!(a, b);
            assert!(a == 2 || a == 3, "top_k=2 must restrict to top-2 tokens");
        }
    }

    #[test]
    fn gguf_v3_end_to_end_model_loading_tokenizer_and_raii_memory_reclaim() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            2,
            SchedulingPolicy::Balanced,
        )));

        let h = 32usize;
        let inter = 64usize;
        let vocab = 8usize;
        let kv = 16usize;

        let tokens: Vec<GgufMetadataValue> = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}hello",
            "\u{2581}world",
            "!",
            "a",
            "b",
        ]
        .into_iter()
        .map(|s| GgufMetadataValue::String(s.to_string()))
        .collect();
        let scores: Vec<GgufMetadataValue> = vec![GgufMetadataValue::Float32(0.0); vocab];

        let meta = [
            (
                "general.architecture",
                GgufMetadataValue::String("llama".to_string()),
            ),
            (
                "llama.embedding_length",
                GgufMetadataValue::UInt32(h as u32),
            ),
            (
                "llama.feed_forward_length",
                GgufMetadataValue::UInt32(inter as u32),
            ),
            ("llama.block_count", GgufMetadataValue::UInt32(1)),
            ("llama.attention.head_count", GgufMetadataValue::UInt32(4)),
            (
                "llama.attention.head_count_kv",
                GgufMetadataValue::UInt32(2),
            ),
            ("llama.context_length", GgufMetadataValue::UInt32(64)),
            (
                "tokenizer.ggml.model",
                GgufMetadataValue::String("llama".into()),
            ),
            ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
            ("tokenizer.ggml.scores", GgufMetadataValue::Array(scores)),
            ("tokenizer.ggml.bos_token_id", GgufMetadataValue::UInt32(1)),
            ("tokenizer.ggml.eos_token_id", GgufMetadataValue::UInt32(2)),
        ];

        let f32_bytes = |n: usize, seed: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = (((i % 13) as f32 - 6.0) * 0.01) + seed;
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let ones = |n: usize| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            b
        };

        let tensors = [
            (
                "token_embd.weight",
                vec![h as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(h * vocab, 0.01),
            ),
            (
                "blk.0.attn_norm.weight",
                vec![h as u64],
                GgmlType::F32,
                ones(h),
            ),
            (
                "blk.0.attn_q.weight",
                vec![h as u64, h as u64],
                GgmlType::F32,
                f32_bytes(h * h, 0.0),
            ),
            (
                "blk.0.attn_k.weight",
                vec![h as u64, kv as u64],
                GgmlType::F32,
                f32_bytes(h * kv, 0.0),
            ),
            (
                "blk.0.attn_v.weight",
                vec![h as u64, kv as u64],
                GgmlType::F32,
                f32_bytes(h * kv, 0.0),
            ),
            (
                "blk.0.attn_output.weight",
                vec![h as u64, h as u64],
                GgmlType::F32,
                f32_bytes(h * h, 0.0),
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![h as u64],
                GgmlType::F32,
                ones(h),
            ),
            (
                "blk.0.ffn_gate.weight",
                vec![h as u64, inter as u64],
                GgmlType::F32,
                f32_bytes(h * inter, 0.0),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![h as u64, inter as u64],
                GgmlType::F32,
                f32_bytes(h * inter, 0.0),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![inter as u64, h as u64],
                GgmlType::F32,
                f32_bytes(inter * h, 0.0),
            ),
            ("output_norm.weight", vec![h as u64], GgmlType::F32, ones(h)),
            // Intentionally omit `output.weight` to also exercise tied embeddings!
        ];

        let raw = build_synthetic_gguf_v3(&meta, &tensors);
        let parsed = GgufFile::from_bytes(raw).expect("parse GGUF v3");

        let mem =
            VirtualMemoryEngine::new("JX-VGPU-CPU-0", MemoryPolicy::with_budget(64 * 1024 * 1024));
        let mem_mgr = Arc::new(ModelMemoryManager::new(mem));

        {
            let model = Arc::new(
                TransformerModel::from_gguf(&parsed, Some(32), Arc::clone(&mem_mgr), disp, exec)
                    .expect("load real GGUF transformer"),
            );
            assert!(model.gguf_spec().unwrap().tied_embeddings);
            assert!(mem_mgr.breakdown().weight_bytes > 0);

            let engine = InferenceEngine::new(model);
            let txt = engine
                .generate_text(
                    "!",
                    &GenerationConfig {
                        max_new_tokens: 3,
                        temperature: 0.0,
                        stop_on_eos: false,
                        ..GenerationConfig::default()
                    },
                )
                .expect("generate_text");
            assert_eq!(txt.raw.generated_tokens.len(), 3);

            // max_new_tokens == 0 must return 0 tokens (JXV-C05)
            let zero = engine
                .generate(
                    &[1],
                    &GenerationConfig {
                        max_new_tokens: 0,
                        ..GenerationConfig::default()
                    },
                )
                .expect("zero tokens");
            assert!(zero.generated_tokens.is_empty());

            // Prompt exceeding max_seq_len must fail upfront (JXV-C05)
            let too_long = vec![1u32; 40];
            assert!(engine
                .generate(&too_long, &GenerationConfig::default())
                .is_err());

            // KV cache was dropped at end of generate() -> kv_cache_bytes MUST be 0 (JXV-C06)
            assert_eq!(mem_mgr.breakdown().kv_cache_bytes, 0);
        }

        // Dropping model MUST reclaim all weight_bytes back to 0 (JXV-C06)!
        let after = mem_mgr.breakdown();
        assert_eq!(after.weight_bytes, 0);
        assert_eq!(after.kv_cache_bytes, 0);
        assert_eq!(after.total_model_bytes, 0);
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
                generation_config: None,
            });
            batch_sched.enqueue(InferenceRequest {
                request_id: 2,
                prompt_tokens: vec![1, 5, 9, 12],
                max_new_tokens: 4,
                eos_token_id: None,
                generation_config: None,
            });
            batch_sched.enqueue(InferenceRequest {
                request_id: 3,
                prompt_tokens: vec![7],
                max_new_tokens: 2,
                eos_token_id: None,
                generation_config: None,
            });

            let outputs = batch_sched.run_until_empty().expect("continuous batch");
            assert_eq!(outputs.len(), 3);
            assert_eq!(outputs[1].1, res.generated_tokens);
        }
    }

    #[test]
    fn r6_2_rejects_invalid_generation_configs_and_non_finite_logits() {
        let valid_logits = vec![0.1f32, 1.5, -0.3, 2.2];

        // Invalid temperatures
        for bad_temp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01] {
            let cfg = GenerationConfig {
                temperature: bad_temp,
                ..GenerationConfig::default()
            };
            assert!(
                matches!(cfg.validate(Some(4)), Err(JxError::InvalidArgument(_))),
                "temperature {bad_temp} must be rejected"
            );
            assert!(matches!(
                Sampler::new(1).sample(&valid_logits, &[], &cfg),
                Err(JxError::InvalidArgument(_))
            ));
        }

        // Invalid top_p
        for bad_top_p in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5, 0.0, 1.01] {
            let cfg = GenerationConfig {
                top_p: bad_top_p,
                ..GenerationConfig::default()
            };
            assert!(
                matches!(cfg.validate(Some(4)), Err(JxError::InvalidArgument(_))),
                "top_p {bad_top_p} must be rejected"
            );
        }

        // Invalid repetition_penalty
        for bad_rep in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
            let cfg = GenerationConfig {
                repetition_penalty: bad_rep,
                ..GenerationConfig::default()
            };
            assert!(
                matches!(cfg.validate(Some(4)), Err(JxError::InvalidArgument(_))),
                "repetition_penalty {bad_rep} must be rejected"
            );
        }

        // Out-of-range EOS token ID
        let bad_eos = GenerationConfig {
            eos_token_id: Some(4),
            ..GenerationConfig::default()
        };
        assert!(matches!(
            bad_eos.validate(Some(4)),
            Err(JxError::InvalidArgument(_))
        ));

        // Logit numerical edge cases (empty, NaN, +Inf, all -Inf, mismatched vocab)
        let greedy = GenerationConfig {
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let stochastic = GenerationConfig {
            temperature: 0.7,
            top_k: 4,
            top_p: 0.9,
            ..GenerationConfig::default()
        };
        let bad_logit_cases: &[Vec<f32>] = &[
            vec![],
            vec![0.1, f32::NAN, 0.5],
            vec![0.1, f32::INFINITY, 0.5],
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
        ];
        for bad in bad_logit_cases {
            assert!(matches!(
                Sampler::new(7).sample(bad, &[], &greedy),
                Err(JxError::InvalidArgument(_))
            ));
            assert!(matches!(
                Sampler::new(7).sample(bad, &[], &stochastic),
                Err(JxError::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            validate_logits(&valid_logits, Some(8)),
            Err(JxError::InvalidArgument(_))
        ));

        // Mixed finite + `-Inf` logit masking MUST be valid and never pick masked tokens
        let masked = vec![f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 1.5];
        let mut s = Sampler::new(42);
        assert_eq!(s.sample(&masked, &[], &greedy).unwrap(), 3);
        for _ in 0..32 {
            let tok = s.sample(&masked, &[], &stochastic).unwrap();
            assert!(tok == 1 || tok == 3, "masked -Inf token {tok} was sampled");
        }
    }

    #[test]
    fn r6_2_handles_zero_max_tokens_empty_prompts_and_invalid_batch_size() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, Some(jxvgpu_core::SimdTier::Scalar), 1);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            1,
            SchedulingPolicy::Balanced,
        )));
        let cfg = TransformerConfig {
            vocab_size: 16,
            hidden_dim: 32,
            intermediate_dim: 64,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let mem = VirtualMemoryEngine::new("R6-2-DEV", MemoryPolicy::with_budget(32 * 1024 * 1024));
        let mm = Arc::new(ModelMemoryManager::new(mem));
        let model = Arc::new(
            TransformerModel::new_deterministic(cfg, WeightFormat::F32, mm, disp, exec)
                .expect("model"),
        );
        let engine = InferenceEngine::new(Arc::clone(&model));

        // Empty prompt tokens rejected
        assert!(matches!(
            engine.generate(&[], &GenerationConfig::default()),
            Err(JxError::InvalidArgument(_))
        ));
        // Empty text prompt rejected
        assert!(matches!(
            engine.generate_text("", &GenerationConfig::default()),
            Err(JxError::InvalidArgument(_))
        ));
        // Out-of-range prompt token rejected
        assert!(matches!(
            engine.generate(&[16], &GenerationConfig::default()),
            Err(JxError::InvalidArgument(_))
        ));
        // Zero max_new_tokens produces 0 tokens without error
        let zero_res = engine
            .generate(
                &[1, 2, 3],
                &GenerationConfig {
                    max_new_tokens: 0,
                    ..GenerationConfig::default()
                },
            )
            .expect("max_new_tokens=0 must succeed");
        assert!(zero_res.generated_tokens.is_empty());
        assert!(!zero_res.stopped_on_eos);

        // ContinuousBatchScheduler::try_new rejects 0 batch size
        assert!(matches!(
            ContinuousBatchScheduler::try_new(Arc::clone(&model), 0),
            Err(JxError::InvalidArgument(_))
        ));

        let mut sched = ContinuousBatchScheduler::try_new(model, 2).expect("batch=2");
        // try_enqueue rejects invalid config and invalid prompt token ID
        assert!(matches!(
            sched.try_enqueue(InferenceRequest {
                request_id: 1,
                prompt_tokens: vec![1, 2],
                max_new_tokens: 2,
                eos_token_id: None,
                generation_config: Some(GenerationConfig {
                    temperature: f32::NAN,
                    ..GenerationConfig::default()
                }),
            }),
            Err(JxError::InvalidArgument(_))
        ));
        assert!(matches!(
            sched.try_enqueue(InferenceRequest {
                request_id: 2,
                prompt_tokens: vec![99],
                max_new_tokens: 2,
                eos_token_id: None,
                generation_config: None,
            }),
            Err(JxError::InvalidArgument(_))
        ));
        // Valid max_new_tokens == 0 request yields 0 tokens
        sched
            .try_enqueue(InferenceRequest {
                request_id: 3,
                prompt_tokens: vec![1, 2],
                max_new_tokens: 0,
                eos_token_id: None,
                generation_config: None,
            })
            .expect("enqueue zero-token request");
        let out = sched.run_until_empty().expect("run");
        assert_eq!(out, vec![(3, vec![])]);
    }

    #[test]
    fn r7_3_r7_4_genuine_batched_decode_parity_kv_pool_cancellation_and_eviction() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            2,
            SchedulingPolicy::Balanced,
        )));
        let cfg = TransformerConfig {
            vocab_size: 32,
            hidden_dim: 64,
            intermediate_dim: 128,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let mem = VirtualMemoryEngine::new("R7-BATCH", MemoryPolicy::with_budget(64 * 1024 * 1024));
        let mm = Arc::new(ModelMemoryManager::new(mem));
        let model = Arc::new(
            TransformerModel::new_deterministic(
                cfg,
                WeightFormat::Q4_0,
                Arc::clone(&mm),
                disp,
                exec,
            )
            .expect("q4_0 model"),
        );
        let engine = InferenceEngine::new(Arc::clone(&model));

        // Reference single-sequence greedy outputs for 6 variable-length prompts
        let prompts: Vec<(u64, Vec<u32>, usize)> = vec![
            (1, vec![1, 2], 5),
            (2, vec![3, 4, 5, 6], 4),
            (3, vec![7], 6),
            (4, vec![8, 9, 10], 3),
            (5, vec![11, 12, 13, 14, 15], 5),
            (6, vec![16, 17], 4),
        ];
        let mut expected_map = Vec::new();
        for (id, p, max_tok) in &prompts {
            let res = engine
                .generate(
                    p,
                    &GenerationConfig {
                        max_new_tokens: *max_tok,
                        temperature: 0.0,
                        ..GenerationConfig::default()
                    },
                )
                .expect("ref generate");
            expected_map.push((*id, res.generated_tokens));
        }

        // Run all 6 through genuine batched ContinuousBatchScheduler (max_batch_size = 4)
        // with backpressure limit = 7, plus enqueue + cancel a 7th request.
        let mut sched = ContinuousBatchScheduler::try_new(Arc::clone(&model), 4)
            .expect("sched")
            .with_max_waiting_queue(7);
        for (id, p, max_tok) in &prompts {
            sched
                .try_enqueue(InferenceRequest {
                    request_id: *id,
                    prompt_tokens: p.clone(),
                    max_new_tokens: *max_tok,
                    eos_token_id: None,
                    generation_config: Some(GenerationConfig {
                        max_new_tokens: *max_tok,
                        temperature: 0.0,
                        ..GenerationConfig::default()
                    }),
                })
                .expect("enqueue");
        }
        // Enqueue 7th request (hits queue cap 7)
        sched
            .try_enqueue(InferenceRequest {
                request_id: 99,
                prompt_tokens: vec![1, 2],
                max_new_tokens: 4,
                eos_token_id: None,
                generation_config: None,
            })
            .expect("enqueue 7th");
        // 8th request must hit waiting-queue backpressure
        assert!(matches!(
            sched.try_enqueue(InferenceRequest {
                request_id: 100,
                prompt_tokens: vec![1],
                max_new_tokens: 2,
                eos_token_id: None,
                generation_config: None,
            }),
            Err(JxError::ResourceLimitExceeded(_))
        ));
        // Cancel request 99 cleanly
        assert!(sched.cancel_request(99));

        let (batched_out, metrics) = sched.run_until_empty_with_metrics().expect("batched run");
        assert_eq!(batched_out, expected_map);
        assert_eq!(metrics.completed_requests, 6);
        assert_eq!(metrics.cancelled_requests, 1);
        assert!(
            metrics.mean_active_batch_size > 1.5,
            "expected genuine multi-sequence batching, got mean batch {:.2}",
            metrics.mean_active_batch_size
        );
        assert!(
            metrics.kv_cache_pool_hits >= 2,
            "expected KvCachePool reuse hits for dynamic slot refill, got {}",
            metrics.kv_cache_pool_hits
        );
        // After drain, all KV cache memory must be reclaimed to 0
        assert_eq!(mm.breakdown().kv_cache_bytes, 0);

        // Verify KV cache sliding-window eviction preserves sink token + newest tokens
        let mut kv = model.allocate_kv_cache().expect("alloc kv");
        let stride = model.config().kv_dim();
        for pos in 0..6usize {
            let k = vec![(pos as f32) + 1.0; stride];
            let v = vec![(pos as f32) + 10.0; stride];
            kv.write_layer(0, pos, 1, &k, &v).unwrap();
        }
        assert_eq!(kv.current_seq_len(), 6);
        let new_len = kv.evict_oldest_keeping_sinks(1, 2).expect("evict");
        assert_eq!(new_len, 4);
        kv.with_layer_kv(0, 4, |k_hist, _| {
            // Slot 0 = sink (1.0), Slot 1 = former pos 3 (4.0), Slot 2 = former pos 4 (5.0), Slot 3 = former pos 5 (6.0)
            assert!((k_hist[0] - 1.0).abs() < 1e-6);
            assert!((k_hist[stride] - 4.0).abs() < 1e-6);
            assert!((k_hist[2 * stride] - 5.0).abs() < 1e-6);
            assert!((k_hist[3 * stride] - 6.0).abs() < 1e-6);
            Ok(())
        })
        .unwrap();
        drop(kv);
        assert_eq!(mm.breakdown().kv_cache_bytes, 0);
    }

    #[test]
    fn streaming_generation_supports_callback_stop_and_external_cancellation() {
        let host = detect_cpu_capabilities().expect("host");
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            2,
            SchedulingPolicy::Balanced,
        )));
        let disp = SimdDispatcher::new(&host, None, 2);
        let mem = VirtualMemoryEngine::new(
            "JX-TEST-STREAM",
            MemoryPolicy::with_budget(64 * 1024 * 1024),
        );
        let mm = Arc::new(ModelMemoryManager::new(mem));
        let cfg = TransformerConfig {
            vocab_size: 16,
            hidden_dim: 32,
            intermediate_dim: 64,
            num_layers: 1,
            num_q_heads: 2,
            num_kv_heads: 2,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let model = Arc::new(
            TransformerModel::new_deterministic(cfg, WeightFormat::F32, mm, disp, exec)
                .expect("model"),
        );
        let engine = InferenceEngine::new(model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationConfig::default()
        };

        // 1. Streaming callback receives exact tokens matching generate()
        let full = engine.generate(&[1, 2], &gen_cfg).expect("full");
        let mut streamed = Vec::new();
        let stream_res = engine
            .generate_streaming(&[1, 2], &gen_cfg, None, |tok, _step| {
                streamed.push(tok);
                true
            })
            .expect("stream");
        assert_eq!(streamed, full.generated_tokens);
        assert_eq!(stream_res.generated_tokens, full.generated_tokens);

        // 2. Callback returning false halts generation early cleanly
        let mut stopped = Vec::new();
        let early = engine
            .generate_streaming(&[1, 2], &gen_cfg, None, |tok, step| {
                stopped.push(tok);
                step < 2
            })
            .expect("early stop");
        assert_eq!(stopped.len(), 3);
        assert_eq!(early.generated_tokens, &full.generated_tokens[..3]);

        // 3. External AtomicBool cancellation returns JxError::Cancelled
        let cancel = AtomicBool::new(true);
        let err = engine
            .generate_streaming(&[1, 2], &gen_cfg, Some(&cancel), |_, _| true)
            .unwrap_err();
        assert!(matches!(err, JxError::Cancelled));
    }

    fn synthetic_q4_engine(vocab: usize, max_seq_len: usize) -> InferenceEngine {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            2,
            SchedulingPolicy::Balanced,
        )));
        let cfg = TransformerConfig {
            vocab_size: vocab,
            hidden_dim: 64,
            intermediate_dim: 128,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let mem =
            VirtualMemoryEngine::new("SPEC-TEST", MemoryPolicy::with_budget(64 * 1024 * 1024));
        let mm = Arc::new(ModelMemoryManager::new(mem));
        let model = Arc::new(
            TransformerModel::new_deterministic(cfg, WeightFormat::Q4_0, mm, disp, exec)
                .expect("q4_0 model"),
        );
        InferenceEngine::new(model)
    }

    #[test]
    fn speculative_greedy_matches_reference_greedy_output() {
        let engine = synthetic_q4_engine(64, 128);
        let prompt: Vec<u32> = vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 1, 2, 3];
        let reference_cfg = GenerationConfig {
            max_new_tokens: 24,
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let reference = engine
            .generate(&prompt, &reference_cfg)
            .expect("reference greedy");

        for draft_tokens in [1usize, 4, 8] {
            let spec_cfg = GenerationConfig {
                max_new_tokens: 24,
                temperature: 0.0,
                speculative_draft_tokens: draft_tokens,
                ..GenerationConfig::default()
            };
            let spec = engine.generate(&prompt, &spec_cfg).expect("spec greedy");
            assert_eq!(
                spec.generated_tokens, reference.generated_tokens,
                "speculative greedy mismatch for draft_tokens={draft_tokens}"
            );
        }

        // Repetition-penalized greedy (still deterministic) must also stay exact.
        let rep_ref_cfg = GenerationConfig {
            max_new_tokens: 16,
            temperature: 0.0,
            repetition_penalty: 1.3,
            repetition_last_n: 8,
            ..GenerationConfig::default()
        };
        let rep_ref = engine.generate(&prompt, &rep_ref_cfg).expect("rep ref");
        let rep_spec_cfg = GenerationConfig {
            speculative_draft_tokens: 4,
            ..rep_ref_cfg.clone()
        };
        let rep_spec = engine.generate(&prompt, &rep_spec_cfg).expect("rep spec");
        assert_eq!(rep_spec.generated_tokens, rep_ref.generated_tokens);

        // Sampling (temperature > 0) ignores speculation and stays bit-for-bit reproducible.
        let sample_cfg = GenerationConfig {
            max_new_tokens: 16,
            temperature: 0.8,
            top_k: 8,
            seed: 77,
            ..GenerationConfig::default()
        };
        let sample_ref = engine.generate(&prompt, &sample_cfg).expect("sample ref");
        let sample_spec = engine
            .generate(
                &prompt,
                &GenerationConfig {
                    speculative_draft_tokens: 4,
                    ..sample_cfg.clone()
                },
            )
            .expect("sample spec");
        assert_eq!(sample_spec.generated_tokens, sample_ref.generated_tokens);

        // Streaming callback early stop under speculation must match reference.
        let mut ref_stopped = Vec::new();
        let ref_early = engine
            .generate_streaming(
                &prompt,
                &GenerationConfig {
                    max_new_tokens: 24,
                    temperature: 0.0,
                    ..GenerationConfig::default()
                },
                None,
                |tok, step| {
                    ref_stopped.push((tok, step));
                    step < 5
                },
            )
            .expect("ref early");
        let mut spec_stopped = Vec::new();
        let spec_early = engine
            .generate_streaming(
                &prompt,
                &GenerationConfig {
                    max_new_tokens: 24,
                    temperature: 0.0,
                    speculative_draft_tokens: 4,
                    ..GenerationConfig::default()
                },
                None,
                |tok, step| {
                    spec_stopped.push((tok, step));
                    step < 5
                },
            )
            .expect("spec early");
        assert_eq!(spec_early.generated_tokens, ref_early.generated_tokens);
        assert_eq!(spec_stopped, ref_stopped);

        // EOS stopping and single-token limits under speculation match reference.
        let eos_tok = reference.generated_tokens[2];
        let eos_ref = engine
            .generate(
                &prompt,
                &GenerationConfig {
                    max_new_tokens: 24,
                    temperature: 0.0,
                    eos_token_id: Some(eos_tok),
                    stop_on_eos: true,
                    ..GenerationConfig::default()
                },
            )
            .expect("eos ref");
        let eos_spec = engine
            .generate(
                &prompt,
                &GenerationConfig {
                    max_new_tokens: 24,
                    temperature: 0.0,
                    eos_token_id: Some(eos_tok),
                    stop_on_eos: true,
                    speculative_draft_tokens: 4,
                    ..GenerationConfig::default()
                },
            )
            .expect("eos spec");
        assert_eq!(eos_spec.generated_tokens, eos_ref.generated_tokens);
        assert_eq!(eos_spec.stopped_on_eos, eos_ref.stopped_on_eos);

        let one_ref = engine
            .generate(
                &prompt,
                &GenerationConfig {
                    max_new_tokens: 1,
                    temperature: 0.0,
                    ..GenerationConfig::default()
                },
            )
            .expect("one ref");
        let one_spec = engine
            .generate(
                &prompt,
                &GenerationConfig {
                    max_new_tokens: 1,
                    temperature: 0.0,
                    speculative_draft_tokens: 4,
                    ..GenerationConfig::default()
                },
            )
            .expect("one spec");
        assert_eq!(one_spec.generated_tokens, one_ref.generated_tokens);
    }

    #[test]
    fn forward_tokens_all_logits_matches_per_position_and_rollback_is_clean() {
        let engine = synthetic_q4_engine(64, 64);
        let model = engine.model();
        let prompt = [1u32, 2, 3];
        let batch = [4u32, 5, 6, 7];
        let vocab = model.config().vocab_size;

        // Reference: one cache per prefix with single-token decode forwards.
        let mut batch_kv = model.allocate_kv_cache().expect("kv");
        let mut scratch = InferenceScratch::new();
        let mut prefill_logits = vec![0.0f32; vocab];
        model
            .forward_tokens_into_logits(
                &prompt,
                0,
                &mut batch_kv,
                &mut scratch,
                &mut prefill_logits,
            )
            .expect("prefill");
        let mut batch_logits = vec![0.0f32; batch.len() * vocab];
        model
            .forward_tokens_all_logits(
                &batch,
                prompt.len(),
                &mut batch_kv,
                &mut scratch,
                &mut batch_logits,
            )
            .expect("all logits");

        for i in 0..batch.len() {
            let mut ref_kv = model.allocate_kv_cache().expect("kv ref");
            let mut ref_scratch = InferenceScratch::new();
            let mut tmp = vec![0.0f32; vocab];
            model
                .forward_tokens_into_logits(&prompt, 0, &mut ref_kv, &mut ref_scratch, &mut tmp)
                .expect("ref prefill");
            for (j, &tok) in batch.iter().enumerate().take(i + 1) {
                model
                    .forward_tokens_into_logits(
                        &[tok],
                        prompt.len() + j,
                        &mut ref_kv,
                        &mut ref_scratch,
                        &mut tmp,
                    )
                    .expect("ref single token");
            }
            let got = &batch_logits[i * vocab..(i + 1) * vocab];
            let max_diff = got
                .iter()
                .zip(tmp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.1,
                "position {i} logits diverged: max_diff={max_diff}"
            );
            assert_eq!(
                greedy_argmax(got).unwrap(),
                greedy_argmax(&tmp).unwrap(),
                "position {i} argmax diverged"
            );
        }

        // Simulate rejection of batch[1..]: keep only prompt + batch[0] and overwrite stale slots.
        let mut overwrite = vec![0.0f32; 2 * vocab];
        model
            .forward_tokens_all_logits(
                &[8, 9],
                prompt.len() + 1,
                &mut batch_kv,
                &mut scratch,
                &mut overwrite,
            )
            .expect("overwrite after reject");

        // Reference cache for prompt + [4, 8] then single-token 9.
        let mut ref_kv = model.allocate_kv_cache().expect("kv ref2");
        let mut ref_scratch = InferenceScratch::new();
        let mut tmp = vec![0.0f32; vocab];
        model
            .forward_tokens_into_logits(&prompt, 0, &mut ref_kv, &mut ref_scratch, &mut tmp)
            .expect("ref2 prefill");
        model
            .forward_tokens_into_logits(
                &[batch[0]],
                prompt.len(),
                &mut ref_kv,
                &mut ref_scratch,
                &mut tmp,
            )
            .expect("ref2 accepted");
        model
            .forward_tokens_into_logits(
                &[8],
                prompt.len() + 1,
                &mut ref_kv,
                &mut ref_scratch,
                &mut tmp,
            )
            .expect("ref2 overwrite token");
        model
            .forward_tokens_into_logits(
                &[9],
                prompt.len() + 2,
                &mut ref_kv,
                &mut ref_scratch,
                &mut tmp,
            )
            .expect("ref2 final token");
        let got = &overwrite[vocab..2 * vocab];
        let max_diff = got
            .iter()
            .zip(tmp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.1,
            "post-rollback logits diverged: max_diff={max_diff}"
        );
        assert_eq!(greedy_argmax(got).unwrap(), greedy_argmax(&tmp).unwrap());
    }
}
