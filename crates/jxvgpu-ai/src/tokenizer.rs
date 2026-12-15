use std::collections::HashMap;

use jxvgpu_core::{JxError, JxResult};

use crate::gguf::{GgufFile, GgufMetadataValue};

/// Tokenizer algorithm parsed from `tokenizer.ggml.model` in a GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// SentencePiece BPE (`llama`, TinyLlama, Mistral, Stories).
    SentencePiece,
    /// Byte-level BPE (`gpt2`, SmolLM, Llama-3, Qwen2).
    ByteLevelBpe,
}

/// Supported chat prompt template families for multi-turn conversation formatting (R7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateFormat {
    /// ChatML (`<|im_start|>role\ncontent<|im_end|>\n`, used by Qwen2/SmolLM/OpenHermes).
    ChatMl,
    /// LLaMA-2 / Mistral `[INST] ... [/INST]` template.
    Llama2Inst,
    /// LLaMA-3 `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>` template.
    Llama3,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Real GGUF vocabulary & tokenizer supporting both SentencePiece (`llama`) and GPT-2 Byte-Level BPE (`gpt2`),
/// embedded special/control token splitting, UTF-8 byte fallback, and chat template formatting.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    kind: TokenizerKind,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    chat_template: Option<String>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    unk_token_id: u32,
    add_bos_token: bool,
    add_space_prefix: bool,
    use_llama3_pre: bool,
    bpe_max_digits: usize,
    byte_tokens: [Option<u32>; 256],
}

impl GgufTokenizer {
    /// Loads vocabulary, scores/merges, and special token IDs directly from a parsed `GgufFile`.
    pub fn from_gguf(gguf: &GgufFile) -> JxResult<Self> {
        let raw_tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_array)
            .ok_or_else(|| {
                JxError::InvalidArgument(
                    "GGUF file missing required 'tokenizer.ggml.tokens' metadata".into(),
                )
            })?;

        if raw_tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "GGUF tokenizer vocabulary is empty".into(),
            ));
        }

        let mut tokens = Vec::with_capacity(raw_tokens.len());
        let mut token_to_id = HashMap::with_capacity(raw_tokens.len());
        let mut byte_tokens = [None; 256];

        for (idx, val) in raw_tokens.iter().enumerate() {
            let tok = val.as_str().ok_or_else(|| {
                JxError::InvalidArgument(format!("tokenizer.ggml.tokens[{idx}] is not a string"))
            })?;
            let id = idx as u32;
            tokens.push(tok.to_string());
            token_to_id.entry(tok.to_string()).or_insert(id);

            // Detect SentencePiece byte fallback tokens `<0x00>` .. `<0xFF>`.
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_tokens[b as usize] = Some(id);
                }
            }
        }

        let scores: Vec<f32> = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(GgufMetadataValue::as_array)
            .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0f32; tokens.len()]);

        let token_types: Vec<i32> = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufMetadataValue::as_array)
            .map(|arr| arr.iter().map(|v| v.as_i32().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1i32; tokens.len()]);

        let mut bpe_ranks = HashMap::new();
        if let Some(merges) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufMetadataValue::as_array)
        {
            for (rank, entry) in merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let model_name = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(GgufMetadataValue::as_str)
            .unwrap_or("llama");

        let kind = if model_name == "gpt2" || (!bpe_ranks.is_empty() && model_name != "llama") {
            TokenizerKind::ByteLevelBpe
        } else {
            TokenizerKind::SentencePiece
        };

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetadataValue::as_u32)
            .filter(|&id| (id as usize) < tokens.len());
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetadataValue::as_u32)
            .filter(|&id| (id as usize) < tokens.len());
        let unk_token_id = gguf
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(GgufMetadataValue::as_u32)
            .filter(|&id| (id as usize) < tokens.len())
            .unwrap_or(0);

        let pre_name = gguf
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(GgufMetadataValue::as_str)
            .unwrap_or("");
        let use_llama3_pre = matches!(pre_name, "llama-bpe" | "llama3" | "llama-v3" | "qwen2");
        let bpe_max_digits = if pre_name == "qwen2" { 1 } else { 3 };

        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufMetadataValue::as_bool)
            .unwrap_or(
                bos_token_id.is_some()
                    && (kind == TokenizerKind::SentencePiece
                        || matches!(pre_name, "llama-bpe" | "llama3" | "llama-v3")),
            );
        let add_space_prefix = gguf
            .metadata
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(GgufMetadataValue::as_bool)
            .unwrap_or(kind == TokenizerKind::SentencePiece);

        let chat_template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(GgufMetadataValue::as_str)
            .map(str::to_string);

        // Collect control / user-defined special tokens sorted longest-first for greedy literal splitting (R7.2).
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (idx, piece) in tokens.iter().enumerate() {
            if piece.is_empty() {
                continue;
            }
            let id = idx as u32;
            let tt = token_types.get(idx).copied().unwrap_or(1);
            let is_ctrl =
                tt == 3 || tt == 4 || bos_token_id == Some(id) || eos_token_id == Some(id);
            if is_ctrl {
                special_tokens.push((piece.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            kind,
            tokens,
            scores,
            token_types,
            token_to_id,
            bpe_ranks,
            special_tokens,
            chat_template,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
            use_llama3_pre,
            bpe_max_digits,
            byte_tokens,
        })
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Infers the most likely chat template format from vocabulary control tokens and `tokenizer.chat_template`.
    pub fn detect_chat_format(&self) -> ChatTemplateFormat {
        if self.token_to_id.contains_key("<|start_header_id|>")
            || self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("<|start_header_id|>"))
        {
            ChatTemplateFormat::Llama3
        } else if self.token_to_id.contains_key("<|im_start|>")
            || self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("<|im_start|>"))
        {
            ChatTemplateFormat::ChatMl
        } else {
            ChatTemplateFormat::Llama2Inst
        }
    }

    /// Formats multi-turn `messages` into a chat prompt string using `format`.
    pub fn format_chat_prompt(
        &self,
        messages: &[ChatMessage],
        format: ChatTemplateFormat,
        add_generation_prompt: bool,
    ) -> String {
        let mut out = String::new();
        match format {
            ChatTemplateFormat::ChatMl => {
                for msg in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(&msg.role);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
                if add_generation_prompt {
                    out.push_str("<|im_start|>assistant\n");
                }
            }
            ChatTemplateFormat::Llama3 => {
                for msg in messages {
                    out.push_str("<|start_header_id|>");
                    out.push_str(&msg.role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(msg.content.trim());
                    out.push_str("<|eot_id|>");
                }
                if add_generation_prompt {
                    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            }
            ChatTemplateFormat::Llama2Inst => {
                let mut pending_system: Option<&str> = None;
                for msg in messages {
                    match msg.role.as_str() {
                        "system" => pending_system = Some(msg.content.as_str()),
                        "user" => {
                            out.push_str("[INST] ");
                            if let Some(sys) = pending_system.take() {
                                out.push_str("<<SYS>>\n");
                                out.push_str(sys);
                                out.push_str("\n<</SYS>>\n\n");
                            }
                            out.push_str(&msg.content);
                            out.push_str(" [/INST]");
                        }
                        "assistant" => {
                            out.push(' ');
                            out.push_str(&msg.content);
                            out.push_str(" </s>");
                        }
                        _ => {
                            out.push_str(&msg.content);
                        }
                    }
                }
                if add_generation_prompt && !out.ends_with("[/INST]") {
                    out.push(' ');
                }
            }
        }
        out
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn add_bos_default(&self) -> bool {
        self.add_bos_token
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        let tt = self.token_types.get(id as usize).copied().unwrap_or(1);
        tt == 3 // GGML_TOKEN_TYPE_CONTROL
            || self.bos_token_id == Some(id)
            || self.eos_token_id == Some(id)
    }

    /// Encodes UTF-8 text into model token IDs using the GGUF's native vocabulary, special token
    /// splitting, and merge rules.
    pub fn encode(&self, text: &str, add_bos: Option<bool>) -> Vec<u32> {
        self.encode_with_options(text, add_bos, true)
    }

    /// Encodes UTF-8 text with explicit control over BOS insertion and special-token parsing (R7.2).
    pub fn encode_with_options(
        &self,
        text: &str,
        add_bos: Option<bool>,
        parse_special: bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let should_bos = add_bos.unwrap_or(self.add_bos_token);
        if should_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        if !parse_special || self.special_tokens.is_empty() {
            self.encode_plain_segment(text, true, &mut out);
            return out;
        }

        // Split around literal control/special tokens (longest match first).
        let mut cursor = 0usize;
        let mut plain_start = 0usize;
        let mut is_first_segment = true;
        while cursor < text.len() {
            let tail = &text[cursor..];
            let matched = self
                .special_tokens
                .iter()
                .find(|(tok, _)| tail.starts_with(tok.as_str()));

            if let Some((tok_str, tok_id)) = matched {
                if cursor > plain_start {
                    self.encode_plain_segment(
                        &text[plain_start..cursor],
                        is_first_segment,
                        &mut out,
                    );
                }
                out.push(*tok_id);
                cursor += tok_str.len();
                plain_start = cursor;
                is_first_segment = false;
            } else {
                let ch_len = tail.chars().next().map(char::len_utf8).unwrap_or(1);
                cursor += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_plain_segment(&text[plain_start..], is_first_segment, &mut out);
        }
        out
    }

    fn encode_plain_segment(&self, text: &str, allow_space_prefix: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            TokenizerKind::SentencePiece => {
                self.encode_sentencepiece(text, allow_space_prefix, out)
            }
            TokenizerKind::ByteLevelBpe => self.encode_byte_level_bpe(text, out),
        }
    }

    fn encode_sentencepiece(&self, text: &str, allow_space_prefix: bool, out: &mut Vec<u32>) {
        let mut normalized = String::with_capacity(text.len() + 4);
        if allow_space_prefix && self.add_space_prefix && !text.starts_with(' ') {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        // Initial segmentation into known single-char tokens or byte fallback tokens.
        let mut seq: Vec<u32> = Vec::with_capacity(normalized.len());
        let mut buf = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(s) {
                seq.push(id);
            } else {
                let mut pushed_byte = false;
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_tokens[b as usize] {
                        seq.push(bid);
                        pushed_byte = true;
                    }
                }
                if !pushed_byte {
                    seq.push(self.unk_token_id);
                }
            }
        }

        // Greedy highest-score adjacent pair merging (SentencePiece BPE).
        let mut merged_buf = String::new();
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx: Option<usize> = None;
            let mut best_id: u32 = 0;

            for i in 0..seq.len().saturating_sub(1) {
                merged_buf.clear();
                merged_buf.push_str(&self.tokens[seq[i] as usize]);
                merged_buf.push_str(&self.tokens[seq[i + 1] as usize]);
                if let Some(&cand_id) = self.token_to_id.get(&merged_buf) {
                    let score = self.scores.get(cand_id as usize).copied().unwrap_or(0.0);
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                        best_id = cand_id;
                    }
                }
            }

            if let Some(idx) = best_idx {
                seq[idx] = best_id;
                seq.remove(idx + 1);
            } else {
                break;
            }
        }

        out.extend(seq);
    }

    fn encode_byte_level_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Split using model-family-specific BPE pre-tokenization (Llama-3 / cl100k_base vs GPT-2)
        // so contractions, 3-digit numbers, punctuation, and whitespace match reference tokenizers.
        let chunks = if self.use_llama3_pre {
            split_llama3_bpe_chunks(text, self.bpe_max_digits)
        } else {
            split_bpe_chunks(text)
        };
        let b2u = gpt2_bytes_to_unicode();

        for chunk in chunks {
            let mut syms: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| b2u[b as usize].to_string())
                .collect();

            while syms.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx: Option<usize> = None;
                for i in 0..(syms.len() - 1) {
                    if let Some(&rank) = self.bpe_ranks.get(&(syms[i].clone(), syms[i + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                if let Some(idx) = best_idx {
                    let merged = format!("{}{}", syms[idx], syms[idx + 1]);
                    syms[idx] = merged;
                    syms.remove(idx + 1);
                } else {
                    break;
                }
            }

            for sym in syms {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    out.push(self.unk_token_id);
                }
            }
        }
    }

    /// Decodes a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        match self.kind {
            TokenizerKind::SentencePiece => {
                self.decode_sentencepiece(token_ids, skip_special_tokens)
            }
            TokenizerKind::ByteLevelBpe => {
                self.decode_byte_level_bpe(token_ids, skip_special_tokens)
            }
        }
    }

    /// Decodes a single token ID into display text (useful for streaming output).
    pub fn decode_token(&self, token_id: u32, skip_special_tokens: bool) -> String {
        self.decode(&[token_id], skip_special_tokens)
    }

    fn decode_sentencepiece(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if skip_special_tokens && self.is_special_token(id) {
                continue;
            }
            let Some(piece) = self.tokens.get(id as usize) else {
                continue;
            };
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_byte_level_bpe(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let u2b = gpt2_unicode_to_bytes();
        let mut raw_bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if skip_special_tokens && self.is_special_token(id) {
                continue;
            }
            let Some(piece) = self.tokens.get(id as usize) else {
                continue;
            };
            for ch in piece.chars() {
                if let Some(&b) = u2b.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

fn split_bpe_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
        } else if i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

/// Exact zero-dependency implementation of the Llama-3 / tiktoken `cl100k_base` BPE pre-tokenizer:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_llama3_bpe_chunks(text: &str, max_digits: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut i = 0usize;
    let len = text.len();

    let peek_char = |pos: usize| -> Option<(char, usize)> {
        text[pos..].chars().next().map(|c| (c, pos + c.len_utf8()))
    };

    while i < len {
        let rest = &text[i..];

        // 1. Case-insensitive English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if rest.starts_with('\'') {
            let b = rest.as_bytes();
            let matched = if b.len() >= 3 {
                let c1 = b[1].to_ascii_lowercase();
                let c2 = b[2].to_ascii_lowercase();
                matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l'))
            } else {
                false
            };
            if matched {
                chunks.push(&text[i..i + 3]);
                i += 3;
                continue;
            }
            if b.len() >= 2 {
                let c1 = b[1].to_ascii_lowercase();
                if matches!(c1, b's' | b't' | b'm' | b'd') {
                    chunks.push(&text[i..i + 2]);
                    i += 2;
                    continue;
                }
            }
        }

        let (ch0, next0) = peek_char(i).unwrap();

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if ch0.is_alphabetic() {
            let mut end = next0;
            while let Some((c, n)) = peek_char(end) {
                if c.is_alphabetic() {
                    end = n;
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }
        if ch0 != '\r' && ch0 != '\n' && !ch0.is_numeric() {
            if let Some((ch1, next1)) = peek_char(next0) {
                if ch1.is_alphabetic() {
                    let mut end = next1;
                    while let Some((c, n)) = peek_char(end) {
                        if c.is_alphabetic() {
                            end = n;
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // 3. \p{N}{1,max_digits} (3 for Llama-3, 1 for Qwen2)
        if ch0.is_numeric() {
            let mut end = next0;
            let mut digits = 1usize;
            while digits < max_digits {
                if let Some((c, n)) = peek_char(end) {
                    if c.is_numeric() {
                        end = n;
                        digits += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let punct_start = if ch0 == ' ' {
            if let Some((ch1, _)) = peek_char(next0) {
                if !ch1.is_whitespace() && !ch1.is_alphabetic() && !ch1.is_numeric() {
                    Some(next0)
                } else {
                    None
                }
            } else {
                None
            }
        } else if !ch0.is_whitespace() {
            Some(i)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            let mut end = ps;
            while let Some((c, n)) = peek_char(end) {
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    end = n;
                } else {
                    break;
                }
            }
            while let Some((c, n)) = peek_char(end) {
                if c == '\r' || c == '\n' {
                    end = n;
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5, 6, 7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut end = next0;
        let mut last_nl_end: Option<usize> = if ch0 == '\r' || ch0 == '\n' {
            Some(next0)
        } else {
            None
        };
        while let Some((c, n)) = peek_char(end) {
            if c.is_whitespace() {
                end = n;
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(end);
                }
            } else {
                break;
            }
        }
        if let Some(nl_end) = last_nl_end {
            chunks.push(&text[i..nl_end]);
            i = nl_end;
        } else if end < len {
            // \s+(?!\S): leave the last whitespace char for the following token if run length > 1
            let last_ws = text[i..end].chars().next_back().unwrap();
            let split_at = end - last_ws.len_utf8();
            if split_at > i {
                chunks.push(&text[i..split_at]);
                i = split_at;
            } else {
                chunks.push(&text[i..end]);
                i = end;
            }
        } else {
            chunks.push(&text[i..end]);
            i = end;
        }
    }
    chunks
}

fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut direct = [false; 256];
    for b in 33u8..=126 {
        direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        direct[b as usize] = true;
    }

    let mut extra = 0u32;
    for b in 0..256usize {
        if direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

fn gpt2_unicode_to_bytes() -> HashMap<char, u8> {
    let b2u = gpt2_bytes_to_unicode();
    let mut map = HashMap::with_capacity(256);
    for (b, &ch) in b2u.iter().enumerate() {
        map.insert(ch, b as u8);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{build_synthetic_gguf_v3, GgufFile};

    #[test]
    fn sentencepiece_encode_and_decode_roundtrips() {
        let tokens = vec![
            GgufMetadataValue::String("<unk>".into()),
            GgufMetadataValue::String("<s>".into()),
            GgufMetadataValue::String("</s>".into()),
            GgufMetadataValue::String("\u{2581}".into()),
            GgufMetadataValue::String("h".into()),
            GgufMetadataValue::String("i".into()),
            GgufMetadataValue::String("\u{2581}hi".into()),
            GgufMetadataValue::String("\u{2581}h".into()),
            GgufMetadataValue::String("!".into()),
        ];
        let scores = vec![
            GgufMetadataValue::Float32(0.0),
            GgufMetadataValue::Float32(0.0),
            GgufMetadataValue::Float32(0.0),
            GgufMetadataValue::Float32(-1.0),
            GgufMetadataValue::Float32(-1.0),
            GgufMetadataValue::Float32(-1.0),
            GgufMetadataValue::Float32(5.0),
            GgufMetadataValue::Float32(2.0),
            GgufMetadataValue::Float32(0.0),
        ];
        let raw = build_synthetic_gguf_v3(
            &[
                (
                    "tokenizer.ggml.model",
                    GgufMetadataValue::String("llama".into()),
                ),
                ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
                ("tokenizer.ggml.scores", GgufMetadataValue::Array(scores)),
                ("tokenizer.ggml.bos_token_id", GgufMetadataValue::UInt32(1)),
                ("tokenizer.ggml.eos_token_id", GgufMetadataValue::UInt32(2)),
            ],
            &[],
        );
        let gguf = GgufFile::from_bytes(raw).expect("gguf");
        let tok = GgufTokenizer::from_gguf(&gguf).expect("tokenizer");
        assert_eq!(tok.kind(), TokenizerKind::SentencePiece);

        let ids = tok.encode("hi!", Some(true));
        assert_eq!(ids, vec![1, 6, 8]); // <s>, ▁hi, !
        let decoded = tok.decode(&ids, true);
        assert_eq!(decoded, " hi!");
    }

    #[test]
    fn gpt2_bpe_encode_and_decode_roundtrips() {
        let tokens = vec![
            GgufMetadataValue::String("<unk>".into()),
            GgufMetadataValue::String("h".into()),
            GgufMetadataValue::String("i".into()),
            GgufMetadataValue::String("hi".into()),
            GgufMetadataValue::String("\u{0120}".into()), // GPT-2 space
            GgufMetadataValue::String("\u{0120}hi".into()),
        ];
        let merges = vec![
            GgufMetadataValue::String("h i".into()),
            GgufMetadataValue::String("\u{0120} hi".into()),
        ];
        let raw = build_synthetic_gguf_v3(
            &[
                (
                    "tokenizer.ggml.model",
                    GgufMetadataValue::String("gpt2".into()),
                ),
                ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
                ("tokenizer.ggml.merges", GgufMetadataValue::Array(merges)),
            ],
            &[],
        );
        let gguf = GgufFile::from_bytes(raw).expect("gguf");
        let tok = GgufTokenizer::from_gguf(&gguf).expect("tokenizer");
        assert_eq!(tok.kind(), TokenizerKind::ByteLevelBpe);

        let ids = tok.encode("hi hi", Some(false));
        assert_eq!(ids, vec![3, 5]);
        assert_eq!(tok.decode(&ids, true), "hi hi");
    }

    #[test]
    fn r7_2_special_tokens_unicode_multilingual_whitespace_and_chat_templates() {
        // 1. SentencePiece UTF-8 byte fallback + special tokens (LLaMA/Mistral style)
        let mut sp_tokens = vec![
            GgufMetadataValue::String("<unk>".into()),
            GgufMetadataValue::String("<s>".into()),
            GgufMetadataValue::String("</s>".into()),
            GgufMetadataValue::String("\u{2581}".into()),
            GgufMetadataValue::String("a".into()),
        ];
        let mut sp_types = vec![
            GgufMetadataValue::Int32(2),
            GgufMetadataValue::Int32(3),
            GgufMetadataValue::Int32(3),
            GgufMetadataValue::Int32(1),
            GgufMetadataValue::Int32(1),
        ];
        // Add full 256 byte fallback tokens `<0x00>`..`<0xFF>` so arbitrary multilingual UTF-8 roundtrips!
        for b in 0..=255u8 {
            sp_tokens.push(GgufMetadataValue::String(format!("<0x{b:02X}>")));
            sp_types.push(GgufMetadataValue::Int32(6));
        }
        let sp_raw = build_synthetic_gguf_v3(
            &[
                (
                    "tokenizer.ggml.model",
                    GgufMetadataValue::String("llama".into()),
                ),
                ("tokenizer.ggml.tokens", GgufMetadataValue::Array(sp_tokens)),
                (
                    "tokenizer.ggml.token_type",
                    GgufMetadataValue::Array(sp_types),
                ),
                ("tokenizer.ggml.bos_token_id", GgufMetadataValue::UInt32(1)),
                ("tokenizer.ggml.eos_token_id", GgufMetadataValue::UInt32(2)),
            ],
            &[],
        );
        let sp = GgufTokenizer::from_gguf(&GgufFile::from_bytes(sp_raw).unwrap()).unwrap();
        let multi = "a café 日本語 🚀</s>";
        let sp_ids = sp.encode(multi, Some(true));
        assert_eq!(sp_ids.first().copied(), Some(1)); // BOS
        assert_eq!(sp_ids.last().copied(), Some(2)); // literal </s> parsed as control token ID 2
        assert_eq!(sp.decode(&sp_ids, true), " a café 日本語 🚀");
        assert_eq!(sp.decode(&sp_ids, false), "<s> a café 日本語 🚀</s>");

        // 2. Byte-Level BPE (Qwen2/ChatML style) special token parsing & chat template
        let b2u = gpt2_bytes_to_unicode();
        let mut bpe_tokens: Vec<GgufMetadataValue> = (0..256usize)
            .map(|b| GgufMetadataValue::String(b2u[b].to_string()))
            .collect();
        let mut bpe_types: Vec<GgufMetadataValue> = vec![GgufMetadataValue::Int32(1); 256];
        let im_start_id = bpe_tokens.len() as u32;
        bpe_tokens.push(GgufMetadataValue::String("<|im_start|>".into()));
        bpe_types.push(GgufMetadataValue::Int32(3));
        let im_end_id = bpe_tokens.len() as u32;
        bpe_tokens.push(GgufMetadataValue::String("<|im_end|>".into()));
        bpe_types.push(GgufMetadataValue::Int32(3));

        let bpe_raw = build_synthetic_gguf_v3(
            &[
                (
                    "tokenizer.ggml.model",
                    GgufMetadataValue::String("gpt2".into()),
                ),
                (
                    "tokenizer.ggml.tokens",
                    GgufMetadataValue::Array(bpe_tokens),
                ),
                (
                    "tokenizer.ggml.token_type",
                    GgufMetadataValue::Array(bpe_types),
                ),
                (
                    "tokenizer.ggml.eos_token_id",
                    GgufMetadataValue::UInt32(im_end_id),
                ),
            ],
            &[],
        );
        let bpe = GgufTokenizer::from_gguf(&GgufFile::from_bytes(bpe_raw).unwrap()).unwrap();
        assert_eq!(bpe.detect_chat_format(), ChatTemplateFormat::ChatMl);

        let prompt = bpe.format_chat_prompt(
            &[ChatMessage::new("user", "Bonjour, 世界!")],
            ChatTemplateFormat::ChatMl,
            true,
        );
        let chat_ids = bpe.encode(&prompt, Some(false));
        assert_eq!(chat_ids[0], im_start_id);
        assert!(chat_ids.contains(&im_end_id));
        // Decoded without special tokens preserves multilingual UTF-8 & whitespace faithfully
        let decoded = bpe.decode(&chat_ids, true);
        assert!(decoded.contains("Bonjour, 世界!"));
        assert!(decoded.contains("assistant\n"));

        // Verify Llama-3 / cl100k_base BPE pre-tokenizer rules (contractions, 3-digit numbers, whitespace)
        assert_eq!(
            split_llama3_bpe_chunks("Hello, world! 2026 is great.", 3),
            vec!["Hello", ",", " world", "!", " ", "202", "6", " is", " great", "."]
        );
        assert_eq!(
            split_llama3_bpe_chunks("Hello, world! 2026 is great.", 1),
            vec!["Hello", ",", " world", "!", " ", "2", "0", "2", "6", " is", " great", "."]
        );
        assert_eq!(
            split_llama3_bpe_chunks("She didn't know why it wasn't working.", 3),
            vec!["She", " didn", "'t", " know", " why", " it", " wasn", "'t", " working", "."]
        );
        assert_eq!(
            split_llama3_bpe_chunks("They'll say we've done 123456 tests.", 3),
            vec!["They", "'ll", " say", " we", "'ve", " done", " ", "123", "456", " tests", "."]
        );
    }
}
