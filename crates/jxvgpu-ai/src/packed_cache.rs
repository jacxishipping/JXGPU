//! On-disk cache for AVX-512 VNNI packed weight matrices.
//!
//! Load-time repack allocates a fresh ~600 MB anonymous buffer for TinyLlama-1.1B and touches
//! every page; on slow-page-fault hosts that dominates model load (~0.5 s vs ~0.2 s unpacked).
//! This cache stores the packed matrices once and maps them back read-only on later loads, so
//! subsequent loads avoid both the repack compute and the page-fault cost.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use crate::gguf::{GgufBacking, MmapFile, SharedByteRegion};
use crate::quantized_matmul::{
    format_cache_code, format_from_cache_code, packed_matrix_bytes, WeightFormat,
};

const CACHE_LAYOUT_VERSION: u32 = 1;
const FOOTER_MAGIC: &[u8; 8] = b"JXVPKEND";
const FOOTER_SIZE: usize = 8 + 4 + 4 + 8 + 8 + 4 + 4 + 8 + 8 + 8;
const DATA_ALIGN: u64 = 64;
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelStamp {
    len: u64,
    mtime_sec: u64,
    mtime_nsec: u32,
}

impl ModelStamp {
    fn of(path: &Path) -> Option<Self> {
        let meta = fs::metadata(path).ok()?;
        let modified = meta.modified().ok()?;
        let since = modified.duration_since(UNIX_EPOCH).ok()?;
        Some(Self {
            len: meta.len(),
            mtime_sec: since.as_secs(),
            mtime_nsec: since.subsec_nanos(),
        })
    }
}

#[derive(Debug, Clone)]
struct CacheEntry {
    offset: u64,
    len: u64,
    format_code: u8,
    out_features: u32,
    in_features: u32,
}

struct CacheReader {
    backing: Arc<GgufBacking>,
    entries: HashMap<String, CacheEntry>,
}

struct CacheWriter {
    file: File,
    tmp_path: PathBuf,
    cache_path: PathBuf,
    stamp: ModelStamp,
    entries: Vec<(String, CacheEntry)>,
    pos: u64,
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.tmp_path);
    }
}

/// Per-model packed-weight cache handle. `reader` holds an existing valid cache; `writer` is
/// created lazily on the first packed matrix and atomically published by [`PackedCache::finish`].
pub(crate) struct PackedCache {
    cache_path: PathBuf,
    stamp: ModelStamp,
    reader: Option<CacheReader>,
    writer: Option<CacheWriter>,
    dir: PathBuf,
}

impl PackedCache {
    /// Opens the cache for `model_path`, returning `None` when caching is disabled or no cache
    /// directory can be determined. A missing or invalid cache file is simply treated as absent.
    pub(crate) fn open(model_path: &Path) -> Option<Self> {
        let dir = default_cache_dir()?;
        let stamp = ModelStamp::of(model_path)?;
        let key = cache_key(model_path, &stamp);
        let cache_path = dir.join(format!("{key:016x}.jxpack"));
        let reader = CacheReader::open(&cache_path, stamp);
        Some(Self {
            cache_path,
            stamp,
            reader,
            writer: None,
            dir,
        })
    }

    /// Returns a mapped packed matrix region when `name`, shape and format match a valid cache entry.
    pub(crate) fn lookup(
        &self,
        name: &str,
        out_features: usize,
        in_features: usize,
        format: WeightFormat,
    ) -> Option<SharedByteRegion> {
        let reader = self.reader.as_ref()?;
        let entry = reader.entries.get(name)?;
        if entry.format_code != format_cache_code(format)
            || usize::try_from(entry.out_features).ok()? != out_features
            || usize::try_from(entry.in_features).ok()? != in_features
        {
            return None;
        }
        let expected = packed_matrix_bytes(format, out_features, in_features)?;
        if usize::try_from(entry.len).ok()? != expected {
            return None;
        }
        SharedByteRegion::new(
            Arc::clone(&reader.backing),
            usize::try_from(entry.offset).ok()?,
            usize::try_from(entry.len).ok()?,
        )
        .ok()
    }

    /// Appends a freshly packed matrix to the in-progress cache file.
    pub(crate) fn record(
        &mut self,
        name: &str,
        out_features: usize,
        in_features: usize,
        format: WeightFormat,
        bytes: &[u8],
    ) {
        if self.reader.is_some() {
            return;
        }
        if let Err(err) = self.record_inner(name, out_features, in_features, format, bytes) {
            if std::env::var_os("JX_DEBUG_PACKED_CACHE").is_some() {
                eprintln!("[packed-cache] write failed: {err}");
            }
            self.writer = None;
        }
    }

    fn record_inner(
        &mut self,
        name: &str,
        out_features: usize,
        in_features: usize,
        format: WeightFormat,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        let writer = match self.writer.as_mut() {
            Some(w) => w,
            None => {
                fs::create_dir_all(&self.dir)?;
                let unique = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
                let tmp_path = self
                    .cache_path
                    .with_extension(format!("tmp{}-{unique}", std::process::id()));
                let file = File::create(&tmp_path)?;
                self.writer = Some(CacheWriter {
                    file,
                    tmp_path,
                    cache_path: self.cache_path.clone(),
                    stamp: self.stamp,
                    entries: Vec::new(),
                    pos: 0,
                });
                self.writer.as_mut().expect("writer initialized")
            }
        };
        let align = DATA_ALIGN;
        let pad = (align - (writer.pos % align)) % align;
        if pad > 0 {
            writer.file.write_all(&vec![0u8; pad as usize])?;
            writer.pos += pad;
        }
        let offset = writer.pos;
        writer.file.write_all(bytes)?;
        writer.pos += bytes.len() as u64;
        writer.entries.push((
            name.to_string(),
            CacheEntry {
                offset,
                len: bytes.len() as u64,
                format_code: format_cache_code(format),
                out_features: u32::try_from(out_features).unwrap_or(u32::MAX),
                in_features: u32::try_from(in_features).unwrap_or(u32::MAX),
            },
        ));
        Ok(())
    }

    /// Writes the manifest footer and atomically renames the temporary cache into place.
    pub(crate) fn finish(&mut self) {
        let Some(writer) = self.writer.as_mut() else {
            return;
        };
        if let Err(err) = finish_writer(writer) {
            if std::env::var_os("JX_DEBUG_PACKED_CACHE").is_some() {
                eprintln!("[packed-cache] finish failed: {err}");
            }
        }
        self.writer = None;
    }
}

fn finish_writer(writer: &mut CacheWriter) -> std::io::Result<()> {
    if writer.entries.is_empty() {
        return Ok(());
    }
    let pad = (DATA_ALIGN - (writer.pos % DATA_ALIGN)) % DATA_ALIGN;
    if pad > 0 {
        writer.file.write_all(&vec![0u8; pad as usize])?;
        writer.pos += pad;
    }
    let manifest_offset = writer.pos;
    let mut manifest = Vec::new();
    manifest.extend_from_slice(&(writer.entries.len() as u32).to_le_bytes());
    for (name, entry) in &writer.entries {
        manifest.extend_from_slice(&(name.len() as u32).to_le_bytes());
        manifest.extend_from_slice(name.as_bytes());
        manifest.extend_from_slice(&entry.offset.to_le_bytes());
        manifest.extend_from_slice(&entry.len.to_le_bytes());
        manifest.push(entry.format_code);
        manifest.extend_from_slice(&[0u8; 3]);
        manifest.extend_from_slice(&entry.out_features.to_le_bytes());
        manifest.extend_from_slice(&entry.in_features.to_le_bytes());
    }
    writer.file.write_all(&manifest)?;
    writer.pos += manifest.len() as u64;
    let mut footer = Vec::with_capacity(FOOTER_SIZE);
    footer.extend_from_slice(FOOTER_MAGIC);
    footer.extend_from_slice(&1u32.to_le_bytes()); // format version
    footer.extend_from_slice(&CACHE_LAYOUT_VERSION.to_le_bytes());
    footer.extend_from_slice(&writer.stamp.len.to_le_bytes());
    footer.extend_from_slice(&writer.stamp.mtime_sec.to_le_bytes());
    footer.extend_from_slice(&writer.stamp.mtime_nsec.to_le_bytes());
    footer.extend_from_slice(&(writer.entries.len() as u32).to_le_bytes());
    footer.extend_from_slice(&manifest_offset.to_le_bytes());
    footer.extend_from_slice(&(manifest.len() as u64).to_le_bytes());
    footer.extend_from_slice(&(writer.pos + FOOTER_SIZE as u64).to_le_bytes());
    debug_assert_eq!(footer.len(), FOOTER_SIZE);
    writer.file.write_all(&footer)?;
    writer.file.flush()?;
    fs::rename(&writer.tmp_path, &writer.cache_path)?;
    Ok(())
}

impl CacheReader {
    fn open(cache_path: &Path, stamp: ModelStamp) -> Option<Self> {
        let mmap = MmapFile::open_readonly(cache_path).ok()?;
        let bytes = mmap.as_bytes();
        if bytes.len() < FOOTER_SIZE {
            return None;
        }
        let footer = &bytes[bytes.len() - FOOTER_SIZE..];
        if &footer[0..8] != FOOTER_MAGIC {
            return None;
        }
        let mut cursor = 8usize;
        let format_version = read_u32(footer, &mut cursor)?;
        let layout_version = read_u32(footer, &mut cursor)?;
        let model_len = read_u64(footer, &mut cursor)?;
        let mtime_sec = read_u64(footer, &mut cursor)?;
        let mtime_nsec = read_u32(footer, &mut cursor)?;
        let entry_count = read_u32(footer, &mut cursor)?;
        let manifest_offset = read_u64(footer, &mut cursor)?;
        let manifest_len = read_u64(footer, &mut cursor)?;
        let total_len = read_u64(footer, &mut cursor)?;
        if format_version != 1
            || layout_version != CACHE_LAYOUT_VERSION
            || model_len != stamp.len
            || mtime_sec != stamp.mtime_sec
            || mtime_nsec != stamp.mtime_nsec
            || total_len != bytes.len() as u64
            || entry_count == 0
            || entry_count > 100_000
        {
            return None;
        }
        let m_start = usize::try_from(manifest_offset).ok()?;
        let m_end = m_start.checked_add(usize::try_from(manifest_len).ok()?)?;
        if m_end > bytes.len() - FOOTER_SIZE {
            return None;
        }
        let manifest = &bytes[m_start..m_end];
        let mut c = 0usize;
        let count = read_u32(manifest, &mut c)?;
        if count != entry_count {
            return None;
        }
        let mut entries = HashMap::with_capacity(count as usize);
        for _ in 0..count {
            let name_len = read_u32(manifest, &mut c)? as usize;
            if name_len == 0 || name_len > 4096 || c + name_len > manifest.len() {
                return None;
            }
            let name = std::str::from_utf8(&manifest[c..c + name_len])
                .ok()?
                .to_string();
            c += name_len;
            let offset = read_u64(manifest, &mut c)?;
            let len = read_u64(manifest, &mut c)?;
            let format_code = *manifest.get(c)?;
            c += 1;
            if c.checked_add(3)? > manifest.len() {
                return None;
            }
            c += 3;
            let out_features = read_u32(manifest, &mut c)?;
            let in_features = read_u32(manifest, &mut c)?;
            format_from_cache_code(format_code)?;
            let end = offset.checked_add(len)?;
            if len == 0 || end > manifest_offset {
                return None;
            }
            entries.insert(
                name,
                CacheEntry {
                    offset,
                    len,
                    format_code,
                    out_features,
                    in_features,
                },
            );
        }
        Some(Self {
            backing: Arc::new(GgufBacking::Mapped(mmap)),
            entries,
        })
    }
}

fn read_u32(buf: &[u8], cursor: &mut usize) -> Option<u32> {
    let end = cursor.checked_add(4)?;
    let arr: [u8; 4] = buf.get(*cursor..end)?.try_into().ok()?;
    *cursor = end;
    Some(u32::from_le_bytes(arr))
}

fn read_u64(buf: &[u8], cursor: &mut usize) -> Option<u64> {
    let end = cursor.checked_add(8)?;
    let arr: [u8; 8] = buf.get(*cursor..end)?.try_into().ok()?;
    *cursor = end;
    Some(u64::from_le_bytes(arr))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn cache_key(model_path: &Path, stamp: &ModelStamp) -> u64 {
    let mut key_material = Vec::new();
    key_material.extend_from_slice(model_path.as_os_str().to_string_lossy().as_bytes());
    key_material.extend_from_slice(&stamp.len.to_le_bytes());
    key_material.extend_from_slice(&stamp.mtime_sec.to_le_bytes());
    key_material.extend_from_slice(&stamp.mtime_nsec.to_le_bytes());
    key_material.extend_from_slice(&CACHE_LAYOUT_VERSION.to_le_bytes());
    fnv1a64(&key_material)
}

fn default_cache_dir() -> Option<PathBuf> {
    if let Some(flag) = std::env::var_os("JXVGPU_DISABLE_PACKED_CACHE") {
        if flag != "0" && !flag.is_empty() {
            return None;
        }
    }
    if let Some(dir) = std::env::var_os("JXVGPU_PACKED_CACHE_DIR") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return Some(PathBuf::from(xdg).join("jxvgpu").join("packed"));
            }
        }
        if let Some(home) = std::env::var_os("HOME") {
            if !home.is_empty() {
                return Some(
                    PathBuf::from(home)
                        .join(".cache")
                        .join("jxvgpu")
                        .join("packed"),
                );
            }
        }
        None
    }
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(|v| PathBuf::from(v).join("jxvgpu").join("packed"))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{build_synthetic_gguf_v3, GgmlType, GgufMetadataValue};
    use crate::inference::{GenerationConfig, InferenceEngine};
    use crate::model_memory::ModelMemoryManager;
    use crate::transformer::TransformerModel;
    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_kernels::SimdDispatcher;
    use jxvgpu_memory::{MemoryPolicy, VirtualMemoryEngine};
    use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};
    use jxvgpu_tensor::f32_to_f16;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(tag: &str) -> TempDir {
        let nanos = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "jxvgpu-packed-cache-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        TempDir(dir)
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct EnvGuard {
        prev: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }
    impl EnvGuard {
        fn set_cache_dir(dir: &Path) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("JXVGPU_PACKED_CACHE_DIR");
            std::env::set_var("JXVGPU_PACKED_CACHE_DIR", dir);
            Self { prev, _lock: lock }
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var("JXVGPU_PACKED_CACHE_DIR", v),
                None => std::env::remove_var("JXVGPU_PACKED_CACHE_DIR"),
            }
        }
    }

    #[test]
    fn packed_cache_roundtrip_maps_packed_bytes() {
        let root = temp_dir("roundtrip");
        let model = root.0.join("model.bin");
        fs::write(&model, vec![7u8; 4096]).expect("write fake model");
        let cache_dir = root.0.join("cache");
        let _env = EnvGuard::set_cache_dir(&cache_dir);

        let len_a = packed_matrix_bytes(WeightFormat::Q4_0, 32, 64).expect("packable");
        let payload_a: Vec<u8> = (0..len_a).map(|i| (i % 251) as u8).collect();
        let len_b = packed_matrix_bytes(WeightFormat::Q6K, 16, 256).expect("packable");
        let payload_b: Vec<u8> = (0..len_b).map(|i| ((i * 7) % 241) as u8).collect();

        {
            let mut cache = PackedCache::open(&model).expect("open cache");
            assert!(cache
                .lookup("blk.0.attn_q.weight", 32, 64, WeightFormat::Q4_0)
                .is_none());
            cache.record(
                "blk.0.attn_q.weight",
                32,
                64,
                WeightFormat::Q4_0,
                &payload_a,
            );
            cache.record(
                "blk.0.ffn_down.weight",
                16,
                256,
                WeightFormat::Q6K,
                &payload_b,
            );
            cache.finish();
        }

        let cache = PackedCache::open(&model).expect("reopen cache");
        let region_a = cache
            .lookup("blk.0.attn_q.weight", 32, 64, WeightFormat::Q4_0)
            .expect("cache hit A");
        assert_eq!(region_a.as_bytes(), payload_a.as_slice());
        let region_b = cache
            .lookup("blk.0.ffn_down.weight", 16, 256, WeightFormat::Q6K)
            .expect("cache hit B");
        assert_eq!(region_b.as_bytes(), payload_b.as_slice());
        // Shape and format mismatches must not hit.
        assert!(cache
            .lookup("blk.0.attn_q.weight", 32, 32, WeightFormat::Q4_0)
            .is_none());
        assert!(cache
            .lookup("blk.0.attn_q.weight", 32, 64, WeightFormat::Q8_0)
            .is_none());
        assert!(cache
            .lookup("blk.0.attn_k.weight", 16, 64, WeightFormat::Q4_0)
            .is_none());
    }

    fn q4_0_payload(in_features: usize, out_features: usize, seed: u8) -> Vec<u8> {
        let blocks = out_features * (in_features / 32);
        let d = f32_to_f16(0.002).to_le_bytes();
        let mut out = Vec::with_capacity(blocks * 18);
        for b in 0..blocks {
            out.extend_from_slice(&d);
            for i in 0..16 {
                let lo = (i as u8).wrapping_mul(3).wrapping_add(seed) & 0x0f;
                let hi = (((i as u8).wrapping_mul(5).wrapping_add(seed * 3)) & 0x0f) << 4;
                out.push(lo | hi);
            }
            let _ = b;
        }
        out
    }

    #[test]
    fn transformer_file_load_uses_packed_cache_and_matches_output() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        if !disp.supports_vnni_packed() {
            return;
        }
        let root = temp_dir("e2e");
        let cache_dir = root.0.join("cache");
        let _env = EnvGuard::set_cache_dir(&cache_dir);

        let h = 32usize;
        let inter = 64usize;
        let vocab = 16usize;
        let kv = 16usize;

        let tokens: Vec<GgufMetadataValue> = (0..vocab)
            .map(|i| GgufMetadataValue::String(format!("t{i}")))
            .collect();
        let scores: Vec<GgufMetadataValue> = vec![GgufMetadataValue::Float32(0.0); vocab];
        let meta = [
            (
                "general.architecture",
                GgufMetadataValue::String("llama".into()),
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
                "llama.attention.layer_norm_rms_epsilon",
                GgufMetadataValue::Float32(1e-5),
            ),
            ("llama.rope.freq_base", GgufMetadataValue::Float32(10_000.0)),
            (
                "tokenizer.ggml.model",
                GgufMetadataValue::String("llama".into()),
            ),
            ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
            ("tokenizer.ggml.scores", GgufMetadataValue::Array(scores)),
            ("tokenizer.ggml.bos_token_id", GgufMetadataValue::UInt32(1)),
            ("tokenizer.ggml.eos_token_id", GgufMetadataValue::UInt32(2)),
        ];

        let ones = |n: usize| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            b
        };
        let f32_small = |n: usize| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = ((i % 7) as f32 - 3.0) * 0.001;
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };

        let tensors = vec![
            (
                "token_embd.weight",
                vec![h as u64, vocab as u64],
                GgmlType::F32,
                f32_small(h * vocab),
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
                GgmlType::Q4_0,
                q4_0_payload(h, h, 1),
            ),
            (
                "blk.0.attn_k.weight",
                vec![h as u64, kv as u64],
                GgmlType::Q4_0,
                q4_0_payload(h, kv, 2),
            ),
            (
                "blk.0.attn_v.weight",
                vec![h as u64, kv as u64],
                GgmlType::Q4_0,
                q4_0_payload(h, kv, 3),
            ),
            (
                "blk.0.attn_output.weight",
                vec![h as u64, h as u64],
                GgmlType::Q4_0,
                q4_0_payload(h, h, 4),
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
                GgmlType::Q4_0,
                q4_0_payload(h, inter, 5),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![h as u64, inter as u64],
                GgmlType::Q4_0,
                q4_0_payload(h, inter, 6),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![inter as u64, h as u64],
                GgmlType::Q4_0,
                q4_0_payload(inter, h, 7),
            ),
            ("output_norm.weight", vec![h as u64], GgmlType::F32, ones(h)),
            (
                "output.weight",
                vec![h as u64, vocab as u64],
                GgmlType::Q4_0,
                q4_0_payload(h, vocab, 8),
            ),
        ];
        let raw = build_synthetic_gguf_v3(&meta, &tensors);
        let model_path = root.0.join("tiny-cache-test.gguf");
        fs::write(&model_path, raw).expect("write model");

        let make_exec = || {
            Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
                2,
                SchedulingPolicy::Balanced,
            )))
        };
        let make_mem = || {
            Arc::new(ModelMemoryManager::new(VirtualMemoryEngine::new(
                "JX-CACHE",
                MemoryPolicy::with_budget(64 * 1024 * 1024),
            )))
        };
        let cfg = || GenerationConfig {
            max_new_tokens: 4,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationConfig::default()
        };

        let model1 = Arc::new(
            TransformerModel::from_gguf_file(
                &model_path,
                Some(32),
                make_mem(),
                disp.clone(),
                make_exec(),
            )
            .expect("cold load"),
        );
        let out1 = InferenceEngine::new(model1)
            .generate(&[1, 2], &cfg())
            .expect("cold generate");

        let cache_files: Vec<PathBuf> = fs::read_dir(&cache_dir)
            .expect("cache dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|e| e == "jxpack").unwrap_or(false))
            .collect();
        assert_eq!(cache_files.len(), 1, "cold load must write one cache file");
        let mtime_before = fs::metadata(&cache_files[0])
            .expect("cache metadata")
            .modified()
            .expect("mtime");

        let model2 = Arc::new(
            TransformerModel::from_gguf_file(&model_path, Some(32), make_mem(), disp, make_exec())
                .expect("cached load"),
        );
        let out2 = InferenceEngine::new(model2)
            .generate(&[1, 2], &cfg())
            .expect("cached generate");
        assert_eq!(
            out1.generated_tokens, out2.generated_tokens,
            "cached packed weights must produce identical greedy tokens"
        );
        let mtime_after = fs::metadata(&cache_files[0])
            .expect("cache metadata")
            .modified()
            .expect("mtime");
        assert_eq!(
            mtime_before, mtime_after,
            "warm load must map the existing cache instead of rewriting it"
        );
    }
}
