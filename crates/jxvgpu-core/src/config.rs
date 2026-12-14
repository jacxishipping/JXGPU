use serde::{Deserialize, Serialize};

use crate::cpu::capabilities::CpuCapabilities;
use crate::error::{JxError, JxResult};

/// Default fraction of currently available host RAM that JX-VGPU may allocate across all virtual devices.
pub const DEFAULT_RAM_BUDGET_FRACTION: f64 = 0.75;
/// Hard ceiling preventing virtual devices from reserving 100% of host RAM.
pub const MAX_ALLOWED_RAM_BUDGET_FRACTION: f64 = 0.85;
/// Minimum valid memory budget for a virtual device (16 MiB).
pub const MIN_DEVICE_MEMORY_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceResourceLimits {
    /// Maximum CPU worker threads assigned to a virtual device.
    pub max_threads: usize,
    /// Maximum virtual device memory budget (backed by host System RAM), in bytes.
    pub memory_budget_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeConfig {
    /// Maximum fraction of available host RAM that all virtual devices combined may reserve.
    pub max_host_ram_fraction: f64,
    /// Explicit global host RAM budget ceiling in bytes (if set, clamped to safe host fraction).
    pub max_global_memory_bytes: Option<u64>,
    /// Maximum total worker threads across all virtual devices (defaults to logical_cores).
    pub max_total_threads: Option<usize>,
    /// Whether oversubscribing total virtual device threads past logical_cores is permitted.
    /// Defaults to false to prevent uncontrolled CPU contention.
    pub allow_thread_oversubscription: bool,
    /// Maximum number of virtual devices allowed simultaneously.
    pub max_virtual_devices: usize,
    /// Default device creation enabled on runtime startup.
    pub auto_create_default_device: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_host_ram_fraction: DEFAULT_RAM_BUDGET_FRACTION,
            max_global_memory_bytes: None,
            max_total_threads: None,
            allow_thread_oversubscription: false,
            max_virtual_devices: 16,
            auto_create_default_device: true,
        }
    }
}

impl RuntimeConfig {
    /// Validates configuration invariants against detected host hardware.
    pub fn validate(&self, host: &CpuCapabilities) -> JxResult<()> {
        if !self.max_host_ram_fraction.is_finite()
            || self.max_host_ram_fraction <= 0.0
            || self.max_host_ram_fraction > MAX_ALLOWED_RAM_BUDGET_FRACTION
        {
            return Err(JxError::Config(format!(
                "max_host_ram_fraction ({}) must be in (0.0, {}] to avoid exhausting host RAM",
                self.max_host_ram_fraction, MAX_ALLOWED_RAM_BUDGET_FRACTION
            )));
        }

        if self.max_virtual_devices == 0 {
            return Err(JxError::Config(
                "max_virtual_devices must be at least 1".to_string(),
            ));
        }

        if let Some(threads) = self.max_total_threads {
            if threads == 0 {
                return Err(JxError::Config(
                    "max_total_threads must be at least 1".to_string(),
                ));
            }
            if !self.allow_thread_oversubscription && threads > host.logical_cores {
                return Err(JxError::Config(format!(
                    "max_total_threads ({threads}) exceeds detected logical_cores ({}) while allow_thread_oversubscription is false",
                    host.logical_cores
                )));
            }
        }

        if let Some(mem) = self.max_global_memory_bytes {
            if mem < MIN_DEVICE_MEMORY_BYTES {
                return Err(JxError::Config(format!(
                    "max_global_memory_bytes ({mem}) must be at least {MIN_DEVICE_MEMORY_BYTES} bytes"
                )));
            }
            let hard_cap = self.safe_host_ram_ceiling_bytes(host);
            if mem > hard_cap {
                return Err(JxError::Config(format!(
                    "max_global_memory_bytes ({mem}) exceeds safe host RAM cap ({hard_cap} bytes, {:.0}% of available RAM)",
                    MAX_ALLOWED_RAM_BUDGET_FRACTION * 100.0
                )));
            }
        }

        Ok(())
    }

    /// Computes the effective global host RAM budget ceiling for all virtual devices.
    pub fn effective_global_memory_budget_bytes(&self, host: &CpuCapabilities) -> u64 {
        let base_ram = host.memory.available_ram.max(MIN_DEVICE_MEMORY_BYTES);
        let fraction_cap = ((base_ram as f64) * self.max_host_ram_fraction) as u64;
        let hard_cap = self.safe_host_ram_ceiling_bytes(host);
        let desired = self.max_global_memory_bytes.unwrap_or(fraction_cap);
        desired.min(hard_cap).max(MIN_DEVICE_MEMORY_BYTES.min(base_ram))
    }

    /// Computes the effective global worker thread budget across all virtual devices.
    pub fn effective_global_thread_budget(&self, host: &CpuCapabilities) -> usize {
        self.max_total_threads.unwrap_or(host.logical_cores).max(1)
    }

    fn safe_host_ram_ceiling_bytes(&self, host: &CpuCapabilities) -> u64 {
        let available = host.memory.available_ram;
        if available == 0 {
            return MIN_DEVICE_MEMORY_BYTES;
        }
        ((available as f64) * MAX_ALLOWED_RAM_BUDGET_FRACTION) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::detection::detect_cpu_capabilities;

    #[test]
    fn rejects_unsafe_ram_fraction_and_oversubscription() {
        let host = detect_cpu_capabilities().expect("host detection");

        let bad_ram = RuntimeConfig {
            max_host_ram_fraction: 0.99,
            ..RuntimeConfig::default()
        };
        assert!(matches!(bad_ram.validate(&host), Err(JxError::Config(_))));

        let bad_threads = RuntimeConfig {
            max_total_threads: Some(host.logical_cores + 1),
            allow_thread_oversubscription: false,
            ..RuntimeConfig::default()
        };
        assert!(matches!(bad_threads.validate(&host), Err(JxError::Config(_))));

        let ok_default = RuntimeConfig::default();
        assert!(ok_default.validate(&host).is_ok());
    }
}
