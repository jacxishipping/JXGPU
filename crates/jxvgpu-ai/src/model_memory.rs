use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_memory::{DeviceBuffer, VirtualMemoryEngine};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelMemoryBreakdown {
    pub weight_bytes: u64,
    pub unquantized_equivalent_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_bytes: u64,
    pub total_model_bytes: u64,
    pub budget_bytes: u64,
    pub compression_ratio: f64,
}

/// Manages virtual device memory budgets across model weights, KV caches, and activation buffers.
#[derive(Debug)]
pub struct ModelMemoryManager {
    memory: VirtualMemoryEngine,
    weight_bytes: AtomicU64,
    unquantized_equivalent_bytes: AtomicU64,
    kv_cache_bytes: AtomicU64,
    activation_bytes: AtomicU64,
}

impl ModelMemoryManager {
    pub fn new(memory: VirtualMemoryEngine) -> Self {
        Self {
            memory,
            weight_bytes: AtomicU64::new(0),
            unquantized_equivalent_bytes: AtomicU64::new(0),
            kv_cache_bytes: AtomicU64::new(0),
            activation_bytes: AtomicU64::new(0),
        }
    }

    pub fn memory_engine(&self) -> &VirtualMemoryEngine {
        &self.memory
    }

    pub fn allocate_weight_buffer(
        &self,
        actual_bytes: usize,
        fp32_equivalent_bytes: usize,
    ) -> JxResult<DeviceBuffer> {
        let buf = self.memory.allocate(actual_bytes.max(64))?;
        self.weight_bytes
            .fetch_add(actual_bytes as u64, Ordering::Relaxed);
        self.unquantized_equivalent_bytes
            .fetch_add(fp32_equivalent_bytes as u64, Ordering::Relaxed);
        Ok(buf)
    }

    pub fn allocate_kv_cache_buffer(&self, bytes: usize) -> JxResult<DeviceBuffer> {
        if bytes == 0 {
            return Err(JxError::InvalidArgument(
                "KV cache allocation bytes must be > 0".into(),
            ));
        }
        let buf = self.memory.allocate(bytes)?;
        self.kv_cache_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(buf)
    }

    pub fn allocate_activation_buffer(&self, bytes: usize) -> JxResult<DeviceBuffer> {
        let buf = self.memory.allocate(bytes.max(64))?;
        self.activation_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(buf)
    }

    pub fn breakdown(&self) -> ModelMemoryBreakdown {
        let w = self.weight_bytes.load(Ordering::Relaxed);
        let u = self.unquantized_equivalent_bytes.load(Ordering::Relaxed);
        let kv = self.kv_cache_bytes.load(Ordering::Relaxed);
        let act = self.activation_bytes.load(Ordering::Relaxed);
        let total = w + kv + act;
        let ratio = if w > 0 && u >= w {
            (u as f64) / (w as f64)
        } else {
            1.0
        };

        ModelMemoryBreakdown {
            weight_bytes: w,
            unquantized_equivalent_bytes: u,
            kv_cache_bytes: kv,
            activation_bytes: act,
            total_model_bytes: total,
            budget_bytes: self.memory.policy().budget_bytes,
            compression_ratio: ratio,
        }
    }
}
