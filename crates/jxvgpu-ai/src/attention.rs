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
            let out_vec = unsafe {
                std::slice::from_raw_parts_mut(po.get().add(task * head_dim), head_dim)
            };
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

/// Fused single-head decode attention (QK^T -> softmax -> PV) for x86_64 with AVX2 + FMA.
#[cfg(target_arch = "x86_64")]
mod x86_attn {
    use std::arch::x86_64::*;

    #[inline]
    pub(super) fn avx2_fma_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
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
        let x = _mm256_min_ps(x, _mm256_set1_ps(88.376_262_664_794));
        let x = _mm256_max_ps(x, _mm256_set1_ps(-88.376_262_664_794));
        let fx = _mm256_floor_ps(_mm256_fmadd_ps(
            x,
            _mm256_set1_ps(1.442_695_040_888_963_4),
            _mm256_set1_ps(0.5),
        ));
        let mut t = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_375), x);
        t = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), t);
        let mut y = _mm256_set1_ps(1.987_569_2e-4);
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(1.398_199_9e-3));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(8.333_452e-3));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(4.166_579_6e-2));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(1.666_665_4e-1));
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(5.000_000_1e-1));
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
            let mut dot = reduce_add(_mm256_add_ps(
                _mm256_add_ps(a0, a1),
                _mm256_add_ps(a2, a3),
            ));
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
