use std::collections::BTreeMap;

use jxvgpu_core::{JxError, JxResult};

use crate::gguf::types::{
    GgmlType, GgufMetadataValue, GgufTensorInfo, ValidatedModelSpec, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
};

/// Parsed and validated GGUF v2/v3 model container.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub metadata: BTreeMap<String, GgufMetadataValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    pub data_section_offset: usize,
    raw_bytes: Vec<u8>,
}

impl GgufFile {
    /// Parses a GGUF v2 or v3 binary image from memory, validating header, metadata, tensor descriptors,
    /// and bounds within the data section.
    pub fn from_bytes(raw_bytes: Vec<u8>) -> JxResult<Self> {
        let mut cursor = Cursor::new(&raw_bytes);

        let magic = cursor.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(JxError::InvalidArgument(format!(
                "invalid GGUF magic 0x{magic:08X} (expected 0x{GGUF_MAGIC:08X} 'GGUF')"
            )));
        }

        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(JxError::Unsupported(format!(
                "unsupported GGUF version {version} (only v2 and v3 are supported)"
            )));
        }

        let tensor_count = cursor.read_u64()? as usize;
        let kv_count = cursor.read_u64()? as usize;

        if tensor_count > 100_000 || kv_count > 100_000 {
            return Err(JxError::InvalidArgument(
                "GGUF header counts exceed safety limits".into(),
            ));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let val = cursor.read_metadata_value()?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        if !alignment.is_power_of_two() || alignment == 0 {
            return Err(JxError::InvalidArgument(format!(
                "invalid GGUF general.alignment ({alignment})"
            )));
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(JxError::InvalidArgument(format!(
                    "GGUF tensor '{name}' has invalid rank {n_dims}"
                )));
            }
            let mut dimensions = Vec::with_capacity(n_dims);
            let mut numel = 1usize;
            for _ in 0..n_dims {
                let d = cursor.read_u64()?;
                if d == 0 {
                    return Err(JxError::InvalidArgument(format!(
                        "GGUF tensor '{name}' has zero dimension"
                    )));
                }
                numel = numel
                    .checked_mul(d as usize)
                    .ok_or_else(|| JxError::InvalidArgument("GGUF tensor numel overflow".into()))?;
                dimensions.push(d);
            }
            let ggml_type = GgmlType::from_u32(cursor.read_u32()?)?;
            let offset = cursor.read_u64()?;
            let size_bytes = ggml_type.byte_size_for_elements(numel)?;

            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dimensions,
                    ggml_type,
                    offset,
                    size_bytes,
                },
            );
        }

        let data_section_offset = align_up(cursor.pos, alignment);
        for info in tensors.values() {
            let start = data_section_offset
                .checked_add(info.offset as usize)
                .ok_or_else(|| JxError::InvalidArgument("GGUF tensor offset overflow".into()))?;
            let end = start
                .checked_add(info.size_bytes)
                .ok_or_else(|| JxError::InvalidArgument("GGUF tensor end overflow".into()))?;
            if end > raw_bytes.len() {
                return Err(JxError::InvalidArgument(format!(
                    "GGUF tensor '{}' data ({start}..{end}) exceeds file size ({})",
                    info.name,
                    raw_bytes.len()
                )));
            }
        }

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            data_section_offset,
            raw_bytes,
        })
    }

    /// Returns the raw byte slice for tensor `name`.
    pub fn tensor_bytes(&self, name: &str) -> JxResult<(&GgufTensorInfo, &[u8])> {
        let info = self.tensors.get(name).ok_or_else(|| {
            JxError::InvalidArgument(format!("GGUF tensor '{name}' not found in file"))
        })?;
        let start = self.data_section_offset + (info.offset as usize);
        let end = start + info.size_bytes;
        Ok((info, &self.raw_bytes[start..end]))
    }

    /// Explicitly validates whether this GGUF model's architecture, hyperparameters, and tensor types
    /// are supported by JX-VGPU's transformer runtime.
    pub fn validate_for_inference(&self) -> JxResult<ValidatedModelSpec> {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(GgufMetadataValue::as_str)
            .ok_or_else(|| {
                JxError::InvalidArgument("missing required GGUF key 'general.architecture'".into())
            })?;

        if arch != "llama" && arch != "jxvgpu_llama" {
            return Err(JxError::Unsupported(format!(
                "GGUF architecture '{arch}' is not supported (supported: 'llama', 'jxvgpu_llama')"
            )));
        }

        let get_u32 = |suffix: &str| -> JxResult<usize> {
            let key = format!("{arch}.{suffix}");
            self.metadata
                .get(&key)
                .and_then(GgufMetadataValue::as_u32)
                .map(|v| v as usize)
                .ok_or_else(|| JxError::InvalidArgument(format!("missing GGUF key '{key}'")))
        };

        let vocab_size = get_u32("vocab_size")?;
        let hidden_dim = get_u32("embedding_length")?;
        let intermediate_dim = get_u32("feed_forward_length")?;
        let num_layers = get_u32("block_count")?;
        let num_q_heads = get_u32("attention.head_count")?;
        let num_kv_heads = self
            .metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(num_q_heads);
        let max_seq_len = self
            .metadata
            .get(&format!("{arch}.context_length"))
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(512);
        let rms_norm_eps = self
            .metadata
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufMetadataValue::as_f32)
            .unwrap_or(1e-5);
        let rope_theta = self
            .metadata
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(GgufMetadataValue::as_f32)
            .unwrap_or(10_000.0);

        if num_q_heads == 0
            || num_kv_heads == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
            || !hidden_dim.is_multiple_of(num_q_heads)
        {
            return Err(JxError::InvalidArgument(format!(
                "invalid head configuration: hidden_dim={hidden_dim}, q_heads={num_q_heads}, kv_heads={num_kv_heads}"
            )));
        }

        Ok(ValidatedModelSpec {
            architecture: arch.to_string(),
            vocab_size,
            hidden_dim,
            intermediate_dim,
            num_layers,
            num_q_heads,
            num_kv_heads,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            tensor_count: self.tensors.len(),
        })
    }
}

fn align_up(offset: usize, alignment: usize) -> usize {
    (offset + alignment - 1) & !(alignment - 1)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, len: usize) -> JxResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| JxError::InvalidArgument("GGUF read cursor overflow".into()))?;
        if end > self.bytes.len() {
            return Err(JxError::InvalidArgument(
                "unexpected EOF while parsing GGUF".into(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> JxResult<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> JxResult<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> JxResult<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> JxResult<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> JxResult<String> {
        let len = self.read_u64()? as usize;
        if len > 1_048_576 {
            return Err(JxError::InvalidArgument("GGUF string exceeds 1 MiB".into()));
        }
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|e| JxError::InvalidArgument(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_metadata_value(&mut self) -> JxResult<GgufMetadataValue> {
        let vtype = self.read_u32()?;
        self.read_typed_value(vtype)
    }

    fn read_typed_value(&mut self, vtype: u32) -> JxResult<GgufMetadataValue> {
        match vtype {
            0 => Ok(GgufMetadataValue::UInt8(self.read_u8()?)),
            1 => Ok(GgufMetadataValue::Int8(self.read_u8()? as i8)),
            2 => Ok(GgufMetadataValue::UInt16(self.read_u16()?)),
            3 => Ok(GgufMetadataValue::Int16(self.read_u16()? as i16)),
            4 => Ok(GgufMetadataValue::UInt32(self.read_u32()?)),
            5 => Ok(GgufMetadataValue::Int32(self.read_u32()? as i32)),
            6 => Ok(GgufMetadataValue::Float32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufMetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufMetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                if len > 1_000_000 {
                    return Err(JxError::InvalidArgument("GGUF array too large".into()));
                }
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_typed_value(elem_type)?);
                }
                Ok(GgufMetadataValue::Array(items))
            }
            10 => Ok(GgufMetadataValue::UInt64(self.read_u64()?)),
            11 => Ok(GgufMetadataValue::Int64(self.read_u64()? as i64)),
            12 => Ok(GgufMetadataValue::Float64(f64::from_bits(
                self.read_u64()?,
            ))),
            other => Err(JxError::InvalidArgument(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

/// Builds a valid, spec-compliant GGUF v3 binary image in memory for testing and benchmarking.
pub fn build_synthetic_gguf_v3(
    metadata: &[(&str, GgufMetadataValue)],
    tensors: &[(&str, Vec<u64>, GgmlType, Vec<u8>)],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    for (k, v) in metadata {
        write_str(&mut out, k);
        match v {
            GgufMetadataValue::UInt32(n) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
            GgufMetadataValue::Float32(f) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
            GgufMetadataValue::String(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                write_str(&mut out, s);
            }
            _ => panic!("synthetic builder supports UInt32, Float32, String"),
        }
    }

    let mut running_offset = 0usize;
    for (name, dims, gtype, payload) in tensors {
        write_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*gtype as u32).to_le_bytes());
        running_offset = align_up(running_offset, GGUF_DEFAULT_ALIGNMENT);
        out.extend_from_slice(&(running_offset as u64).to_le_bytes());
        running_offset += payload.len();
    }

    while !out.len().is_multiple_of(GGUF_DEFAULT_ALIGNMENT) {
        out.push(0);
    }

    let data_base = out.len();
    for (_name, _dims, _gtype, payload) in tensors {
        while !(out.len() - data_base).is_multiple_of(GGUF_DEFAULT_ALIGNMENT) {
            out.push(0);
        }
        out.extend_from_slice(payload);
    }

    out
}
