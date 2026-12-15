pub mod c_abi;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub use jxvgpu_ai::{
    BatchExecutionMetrics, ContinuousBatchScheduler, GenerationConfig, GenerationResult,
    InferenceEngine, InferenceRequest, ModelMemoryBreakdown, ModelMemoryManager, StreamToken,
    TextGenerationResult, TransformerModel, ValidatedModelSpec,
};
use jxvgpu_core::{CpuCapabilities, JxError, JxResult, RuntimeConfig, SimdTier};
use jxvgpu_device::{DeviceCapabilities, DeviceConfig};
use jxvgpu_kernels::{DispatchReceipt, KernelEngine};
use jxvgpu_memory::{DeviceBuffer, MemorySnapshot, VirtualMemoryEngine};
use jxvgpu_monitor::{KernelMetricsSnapshot, KernelTelemetryCounters};
use jxvgpu_runtime::JxVgpuRuntime;
use jxvgpu_scheduler::{CommandQueue, ParallelExecutor, TaskReceipt};
use jxvgpu_tensor::TensorBackend;

pub const SDK_API_VERSION_MAJOR: u32 = 0;
pub const SDK_API_VERSION_MINOR: u32 = 2;
pub const SDK_API_VERSION_PATCH: u32 = 0;

static SHARED_RUNTIME: OnceLock<Mutex<JxVgpuRuntime>> = OnceLock::new();

fn shared_runtime() -> JxResult<&'static Mutex<JxVgpuRuntime>> {
    if let Some(rt) = SHARED_RUNTIME.get() {
        return Ok(rt);
    }
    let rt_cfg = RuntimeConfig {
        auto_create_default_device: false,
        ..RuntimeConfig::default()
    };
    let runtime = JxVgpuRuntime::initialize(rt_cfg)?;
    let _ = SHARED_RUNTIME.set(Mutex::new(runtime));
    SHARED_RUNTIME
        .get()
        .ok_or_else(|| JxError::Device("failed to initialize shared JX-VGPU runtime".into()))
}

struct DeviceLease {
    device_id: String,
    runtime: &'static Mutex<JxVgpuRuntime>,
}

impl Drop for DeviceLease {
    fn drop(&mut self) {
        if let Ok(mut rt) = self.runtime.lock() {
            let _ = rt.destroy_device(&self.device_id);
        }
    }
}

/// Stable, zero-coupling compute backend trait for external applications (such as JXAI or ClideOS)
/// to integrate JX-VGPU without introducing runtime dependencies on those products.
pub trait ComputeBackendProvider: Send + Sync {
    fn provider_name(&self) -> &'static str;
    fn is_physical_gpu(&self) -> bool;
    fn active_simd_tier(&self) -> SimdTier;
    fn vec_add_f32(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt>;
    fn vec_mul_f32(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt>;
    fn dot_f32(&self, a: &[f32], b: &[f32]) -> JxResult<(f32, DispatchReceipt)>;
    fn relu_f32(&self, input: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt>;
    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> JxResult<DispatchReceipt>;
}

/// Public versioned compute kernel operations executable via a `VirtualCommandQueue`.
#[derive(Debug, Clone)]
pub enum ComputeKernel {
    VectorAddF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    VectorMulF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    DotProductF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    MatMulF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        c: DeviceBuffer,
        m: usize,
        k: usize,
        n: usize,
    },
    ReluF32 {
        input: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
}

/// Top-level public SDK facade matching the documented JX-VGPU developer API:
///
/// ```no_run
/// use jxvgpu_api::{ComputeKernel, JxVgpu};
/// use jxvgpu_device::DeviceConfig;
///
/// let device = JxVgpu::create_device(DeviceConfig::cpu())?;
/// let a = device.allocate(1024 * 4)?;
/// let b = device.allocate(1024 * 4)?;
/// let out = device.allocate(1024 * 4)?;
/// let queue = device.create_command_queue()?;
/// queue.execute(ComputeKernel::VectorAddF32 { a, b, out, elements: 1024 })?;
/// queue.synchronize()?;
/// # Ok::<(), jxvgpu_core::JxError>(())
/// ```
pub struct JxVgpu;

impl JxVgpu {
    /// Returns the semantic version `(major, minor, patch)` of the public JX-VGPU SDK API.
    pub fn api_version() -> (u32, u32, u32) {
        (
            SDK_API_VERSION_MAJOR,
            SDK_API_VERSION_MINOR,
            SDK_API_VERSION_PATCH,
        )
    }

    /// Discovers live host CPU and System RAM capabilities without allocating virtual devices.
    pub fn discover_host() -> JxResult<CpuCapabilities> {
        jxvgpu_core::detect_cpu_capabilities()
    }

    /// Returns the number of currently active virtual devices tracked by the process-wide runtime.
    pub fn active_device_count() -> usize {
        SHARED_RUNTIME
            .get()
            .and_then(|m| m.lock().ok())
            .map(|rt| rt.list_devices().len())
            .unwrap_or(0)
    }

    /// Creates an isolated native CPU virtual compute device handle backed by the process-wide
    /// `DeviceManager`, enforcing global CPU thread and System RAM budgets across handles (JXV-H12).
    pub fn create_device(config: DeviceConfig) -> JxResult<VirtualDeviceHandle> {
        let rt_lock = shared_runtime()?;
        let mut runtime = rt_lock
            .lock()
            .map_err(|_| JxError::Device("shared JX-VGPU runtime lock poisoned".into()))?;
        let device_id = runtime.create_device(config)?;
        let capabilities = runtime
            .device_manager()
            .get_device(&device_id)?
            .capabilities()
            .clone();
        let ctx = runtime.device_runtime(&device_id)?.clone();

        Ok(VirtualDeviceHandle {
            device_id: device_id.clone(),
            capabilities,
            memory: ctx.memory,
            executor: ctx.executor,
            kernels: ctx.kernels,
            tensor_backend: ctx.tensor_backend,
            telemetry: ctx.telemetry,
            _lease: Arc::new(DeviceLease {
                device_id,
                runtime: rt_lock,
            }),
        })
    }
}

/// Safe public handle to an active virtual compute device.
/// Dropping the last clone shuts down the device's worker pool and reclaims host CPU/RAM quotas.
#[derive(Clone)]
pub struct VirtualDeviceHandle {
    device_id: String,
    capabilities: DeviceCapabilities,
    memory: VirtualMemoryEngine,
    executor: Arc<ParallelExecutor>,
    kernels: KernelEngine,
    tensor_backend: TensorBackend,
    telemetry: Arc<KernelTelemetryCounters>,
    _lease: Arc<DeviceLease>,
}

impl VirtualDeviceHandle {
    pub fn id(&self) -> &str {
        &self.device_id
    }

    pub fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    pub fn active_simd_tier(&self) -> SimdTier {
        self.kernels.dispatcher().selected_isa()
    }

    pub fn allocate(&self, size_bytes: usize) -> JxResult<DeviceBuffer> {
        self.memory.allocate(size_bytes)
    }

    pub fn free(&self, buffer: &DeviceBuffer) -> JxResult<()> {
        self.memory.free(buffer)
    }

    pub fn copy(&self, src: &DeviceBuffer, dst: &DeviceBuffer) -> JxResult<()> {
        self.memory.copy(src, dst)
    }

    pub fn fill(&self, buffer: &DeviceBuffer, value: u8) -> JxResult<()> {
        self.memory.fill(buffer, value)
    }

    pub fn memory_status(&self) -> MemorySnapshot {
        self.memory.snapshot()
    }

    /// Returns measured kernel execution telemetry recorded on this virtual device (JXV-H13).
    pub fn telemetry(&self) -> KernelMetricsSnapshot {
        self.telemetry.snapshot()
    }

    pub fn tensor_backend(&self) -> &TensorBackend {
        &self.tensor_backend
    }

    pub fn create_command_queue(&self) -> JxResult<VirtualCommandQueue> {
        let queue = self.executor.create_command_queue(&self.executor);
        Ok(VirtualCommandQueue {
            queue,
            kernels: self.kernels.clone(),
            telemetry: Arc::clone(&self.telemetry),
            last_dispatch: Arc::new(Mutex::new(None)),
        })
    }

    /// Loads a real pretrained GGUF model via zero-copy OS `mmap`, bound to this virtual device's
    /// memory budget, SIMD dispatcher, and parallel worker pool (SDK ABI 0.2.0).
    pub fn load_gguf_model(
        &self,
        path: impl AsRef<Path>,
        max_context_len: Option<usize>,
    ) -> JxResult<VirtualModelHandle> {
        let model_mem = Arc::new(ModelMemoryManager::new(self.memory.clone()));
        let model = TransformerModel::from_gguf_file(
            path,
            max_context_len,
            model_mem,
            self.kernels.dispatcher().clone(),
            Arc::clone(&self.executor),
        )?;
        Ok(VirtualModelHandle {
            engine: InferenceEngine::new(Arc::new(model)),
            _lease: Arc::clone(&self._lease),
        })
    }
}

/// Per-prompt output from batched text generation (`VirtualModelHandle::generate_text_batch`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchTextItem {
    pub request_id: u64,
    pub prompt: String,
    pub generated_text: String,
    pub generated_tokens: Vec<u32>,
}

/// Complete batched text inference result with aggregate `ContinuousBatchScheduler` telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchTextResult {
    pub items: Vec<BatchTextItem>,
    pub metrics: BatchExecutionMetrics,
}

/// Model inspection summary returned by `VirtualModelHandle::info()` / `jxvgpu_model_info_json()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfoSummary {
    pub spec: Option<ValidatedModelSpec>,
    pub weight_format: String,
    pub has_tokenizer: bool,
    pub memory: ModelMemoryBreakdown,
}

/// Safe public handle to a loaded GGUF LLM bound to a `VirtualDeviceHandle`.
/// Supports single-request generation, incremental UTF-8 token streaming with cooperative
/// cancellation, and genuine continuous batched decode via `ContinuousBatchScheduler`.
pub struct VirtualModelHandle {
    engine: InferenceEngine,
    _lease: Arc<DeviceLease>,
}

impl VirtualModelHandle {
    pub fn model(&self) -> &Arc<TransformerModel> {
        self.engine.model()
    }

    pub fn info(&self) -> ModelInfoSummary {
        let m = self.engine.model();
        ModelInfoSummary {
            spec: m.gguf_spec().cloned(),
            weight_format: m.weight_format().to_string(),
            has_tokenizer: m.tokenizer().is_some(),
            memory: m.memory_manager().breakdown(),
        }
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        cfg: &GenerationConfig,
    ) -> JxResult<TextGenerationResult> {
        self.engine.generate_text(prompt, cfg)
    }

    pub fn generate_text_streaming<F>(
        &self,
        prompt: &str,
        cfg: &GenerationConfig,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> JxResult<TextGenerationResult>
    where
        F: FnMut(&StreamToken) -> bool,
    {
        self.engine
            .generate_text_streaming(prompt, cfg, cancel_flag, on_token)
    }

    /// Executes multiple text prompts concurrently using genuine batched decode (`ContinuousBatchScheduler`).
    pub fn generate_text_batch(
        &self,
        prompts: &[String],
        cfg: &GenerationConfig,
        max_batch_size: usize,
    ) -> JxResult<BatchTextResult> {
        if prompts.is_empty() {
            return Err(JxError::InvalidArgument(
                "prompts slice cannot be empty".into(),
            ));
        }
        let m = self.engine.model();
        let tokenizer = m.tokenizer().ok_or_else(|| {
            JxError::Unsupported(
                "model has no embedded GGUF tokenizer for text batch generation".into(),
            )
        })?;
        let mut effective_cfg = cfg.clone();
        if effective_cfg.eos_token_id.is_none() {
            effective_cfg.eos_token_id = tokenizer.eos_token_id();
        }
        effective_cfg.validate(Some(m.config().vocab_size))?;

        let batch_cap = if max_batch_size == 0 {
            prompts.len().clamp(1, 32)
        } else {
            max_batch_size
        };
        let mut scheduler = ContinuousBatchScheduler::try_new(Arc::clone(m), batch_cap)?;
        for (idx, prompt) in prompts.iter().enumerate() {
            if prompt.is_empty() {
                return Err(JxError::InvalidArgument(format!(
                    "prompts[{idx}] cannot be empty"
                )));
            }
            let prompt_tokens = tokenizer.encode(prompt, None);
            if prompt_tokens.is_empty() {
                return Err(JxError::InvalidArgument(format!(
                    "prompts[{idx}] tokenized to zero tokens"
                )));
            }
            scheduler.try_enqueue(InferenceRequest {
                request_id: idx as u64,
                prompt_tokens,
                max_new_tokens: effective_cfg.max_new_tokens,
                eos_token_id: effective_cfg.eos_token_id,
                generation_config: Some(effective_cfg.clone()),
            })?;
        }

        let (mut outputs, metrics) = scheduler.run_until_empty_with_metrics()?;
        outputs.sort_by_key(|(req_id, _)| *req_id);
        let items = outputs
            .into_iter()
            .map(|(req_id, tokens)| {
                let text = tokenizer.decode(&tokens, true);
                BatchTextItem {
                    request_id: req_id,
                    prompt: prompts[req_id as usize].clone(),
                    generated_text: text,
                    generated_tokens: tokens,
                }
            })
            .collect();

        Ok(BatchTextResult { items, metrics })
    }
}

impl ComputeBackendProvider for VirtualDeviceHandle {
    fn provider_name(&self) -> &'static str {
        "JX-VGPU Native CPU"
    }

    fn is_physical_gpu(&self) -> bool {
        self.capabilities.is_physical_gpu
    }

    fn active_simd_tier(&self) -> SimdTier {
        self.kernels.dispatcher().selected_isa()
    }

    fn vec_add_f32(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt> {
        let t0 = Instant::now();
        let receipt = self.kernels.vec_add_f32(a, b, out)?;
        self.telemetry.record(t0.elapsed().as_micros() as u64, 0);
        Ok(receipt)
    }

    fn vec_mul_f32(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt> {
        let t0 = Instant::now();
        let receipt = self.kernels.vec_mul_f32(a, b, out)?;
        self.telemetry.record(t0.elapsed().as_micros() as u64, 0);
        Ok(receipt)
    }

    fn dot_f32(&self, a: &[f32], b: &[f32]) -> JxResult<(f32, DispatchReceipt)> {
        let t0 = Instant::now();
        let res = self.kernels.dot_f32(a, b)?;
        self.telemetry.record(t0.elapsed().as_micros() as u64, 0);
        Ok(res)
    }

    fn relu_f32(&self, input: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt> {
        let t0 = Instant::now();
        let receipt = jxvgpu_kernels::relu_f32(self.kernels.dispatcher(), input, out)?;
        self.telemetry.record(t0.elapsed().as_micros() as u64, 0);
        Ok(receipt)
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> JxResult<DispatchReceipt> {
        let t0 = Instant::now();
        let receipt = self.kernels.matmul_f32(a, b, c, m, k, n)?;
        self.telemetry.record(t0.elapsed().as_micros() as u64, 0);
        Ok(receipt)
    }
}

/// Command queue bound to a `VirtualDeviceHandle` for dispatching compute kernels and synchronizing.
pub struct VirtualCommandQueue {
    queue: CommandQueue,
    kernels: KernelEngine,
    telemetry: Arc<KernelTelemetryCounters>,
    last_dispatch: Arc<Mutex<Option<DispatchReceipt>>>,
}

impl VirtualCommandQueue {
    /// Enqueues a compute kernel onto the device's work-stealing command queue.
    /// Operates **zero-copy** directly over mapped aligned `DeviceBuffer` slices whenever output
    /// buffers do not alias input buffers (JXV-H11), falling back safely on aliased in-place buffers.
    pub fn execute(&self, kernel: ComputeKernel) -> JxResult<()> {
        let kernels = self.kernels.clone();
        let telemetry = Arc::clone(&self.telemetry);
        let last_dispatch = Arc::clone(&self.last_dispatch);
        let enqueued_at = Instant::now();

        match kernel {
            ComputeKernel::VectorAddF32 {
                a,
                b,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_vec_add_f32", move |_| {
                    let started_at = Instant::now();
                    let wait_us = started_at.duration_since(enqueued_at).as_micros() as u64;
                    let receipt = if out.id() == a.id() || out.id() == b.id() {
                        let va = a.read_f32(elements)?;
                        let vb = b.read_f32(elements)?;
                        let mut vout = vec![0.0f32; elements];
                        let r = kernels.vec_add_f32(&va, &vb, &mut vout)?;
                        out.write_f32(&vout)?;
                        r
                    } else if a.id() == b.id() {
                        let ga = a.map()?;
                        let mut gout = out.map_mut()?;
                        let sa = ga.as_f32_slice(elements)?;
                        let sout = gout.as_f32_slice_mut(elements)?;
                        kernels.vec_add_f32(sa, sa, sout)?
                    } else {
                        let ga = a.map()?;
                        let gb = b.map()?;
                        let mut gout = out.map_mut()?;
                        kernels.vec_add_f32(
                            ga.as_f32_slice(elements)?,
                            gb.as_f32_slice(elements)?,
                            gout.as_f32_slice_mut(elements)?,
                        )?
                    };
                    telemetry.record(started_at.elapsed().as_micros() as u64, wait_us);
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::VectorMulF32 {
                a,
                b,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_vec_mul_f32", move |_| {
                    let started_at = Instant::now();
                    let wait_us = started_at.duration_since(enqueued_at).as_micros() as u64;
                    let receipt = if out.id() == a.id() || out.id() == b.id() {
                        let va = a.read_f32(elements)?;
                        let vb = b.read_f32(elements)?;
                        let mut vout = vec![0.0f32; elements];
                        let r = kernels.vec_mul_f32(&va, &vb, &mut vout)?;
                        out.write_f32(&vout)?;
                        r
                    } else if a.id() == b.id() {
                        let ga = a.map()?;
                        let mut gout = out.map_mut()?;
                        let sa = ga.as_f32_slice(elements)?;
                        let sout = gout.as_f32_slice_mut(elements)?;
                        kernels.vec_mul_f32(sa, sa, sout)?
                    } else {
                        let ga = a.map()?;
                        let gb = b.map()?;
                        let mut gout = out.map_mut()?;
                        kernels.vec_mul_f32(
                            ga.as_f32_slice(elements)?,
                            gb.as_f32_slice(elements)?,
                            gout.as_f32_slice_mut(elements)?,
                        )?
                    };
                    telemetry.record(started_at.elapsed().as_micros() as u64, wait_us);
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::DotProductF32 {
                a,
                b,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_dot_f32", move |_| {
                    let started_at = Instant::now();
                    let wait_us = started_at.duration_since(enqueued_at).as_micros() as u64;
                    let (sum, receipt) = if out.id() == a.id() || out.id() == b.id() {
                        let va = a.read_f32(elements)?;
                        let vb = b.read_f32(elements)?;
                        kernels.dot_f32(&va, &vb)?
                    } else if a.id() == b.id() {
                        let ga = a.map()?;
                        let sa = ga.as_f32_slice(elements)?;
                        kernels.dot_f32(sa, sa)?
                    } else {
                        let ga = a.map()?;
                        let gb = b.map()?;
                        kernels.dot_f32(ga.as_f32_slice(elements)?, gb.as_f32_slice(elements)?)?
                    };
                    {
                        let mut gout = out.map_mut()?;
                        gout.as_f32_slice_mut(1)?[0] = sum;
                    }
                    telemetry.record(started_at.elapsed().as_micros() as u64, wait_us);
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::MatMulF32 { a, b, c, m, k, n } => {
                self.queue.enqueue("sdk_matmul_f32", move |_| {
                    let started_at = Instant::now();
                    let wait_us = started_at.duration_since(enqueued_at).as_micros() as u64;
                    let receipt = if c.id() == a.id() || c.id() == b.id() {
                        let va = a.read_f32(m * k)?;
                        let vb = b.read_f32(k * n)?;
                        let mut vc = vec![0.0f32; m * n];
                        let r = kernels.matmul_f32(&va, &vb, &mut vc, m, k, n)?;
                        c.write_f32(&vc)?;
                        r
                    } else if a.id() == b.id() {
                        let ga = a.map()?;
                        let mut gc = c.map_mut()?;
                        let sa = ga.as_f32_slice(m * k)?;
                        let sc = gc.as_f32_slice_mut(m * n)?;
                        kernels.matmul_f32(sa, sa, sc, m, k, n)?
                    } else {
                        let ga = a.map()?;
                        let gb = b.map()?;
                        let mut gc = c.map_mut()?;
                        kernels.matmul_f32(
                            ga.as_f32_slice(m * k)?,
                            gb.as_f32_slice(k * n)?,
                            gc.as_f32_slice_mut(m * n)?,
                            m,
                            k,
                            n,
                        )?
                    };
                    telemetry.record(started_at.elapsed().as_micros() as u64, wait_us);
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::ReluF32 {
                input,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_relu_f32", move |_| {
                    let started_at = Instant::now();
                    let wait_us = started_at.duration_since(enqueued_at).as_micros() as u64;
                    let receipt = if out.id() == input.id() {
                        let vin = input.read_f32(elements)?;
                        let mut vout = vec![0.0f32; elements];
                        let r = jxvgpu_kernels::relu_f32(kernels.dispatcher(), &vin, &mut vout)?;
                        out.write_f32(&vout)?;
                        r
                    } else {
                        let gin = input.map()?;
                        let mut gout = out.map_mut()?;
                        jxvgpu_kernels::relu_f32(
                            kernels.dispatcher(),
                            gin.as_f32_slice(elements)?,
                            gout.as_f32_slice_mut(elements)?,
                        )?
                    };
                    telemetry.record(started_at.elapsed().as_micros() as u64, wait_us);
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
        }
    }

    /// Blocks until all enqueued kernels complete and returns their execution receipts.
    pub fn synchronize(&self) -> JxResult<Vec<TaskReceipt>> {
        self.queue.synchronize()
    }

    pub fn last_dispatch_receipt(&self) -> JxResult<Option<DispatchReceipt>> {
        self.last_dispatch
            .lock()
            .map(|g| g.clone())
            .map_err(|_| JxError::Device("dispatch receipt lock poisoned".into()))
    }
}

#[cfg(test)]
pub(crate) static TEST_RUNTIME_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_rust_sdk_device_buffer_and_command_queue_workflow() {
        let _guard = TEST_RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device = JxVgpu::create_device(
            DeviceConfig::cpu()
                .with_max_threads(1)
                .with_memory_budget_bytes(64 * 1024 * 1024),
        )
        .expect("create_device");
        assert!(!device.capabilities().is_physical_gpu);
        assert_eq!(JxVgpu::api_version(), (0, 2, 0));

        let n = 1024usize;
        let a = device.allocate(n * 4).expect("alloc a");
        let b = device.allocate(n * 4).expect("alloc b");
        let out = device.allocate(n * 4).expect("alloc out");

        let va: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let vb: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
        a.write_f32(&va).expect("write a");
        b.write_f32(&vb).expect("write b");

        let queue = device.create_command_queue().expect("create_command_queue");
        queue
            .execute(ComputeKernel::VectorAddF32 {
                a: a.clone(),
                b: b.clone(),
                out: out.clone(),
                elements: n,
            })
            .expect("execute");
        let receipts = queue.synchronize().expect("synchronize");
        assert_eq!(receipts.len(), 1);

        let result = out.read_f32(n).expect("read out");
        for (i, &val) in result.iter().enumerate() {
            assert!((val - (3 * i) as f32).abs() < 1e-5);
        }

        // Verify aliased in-place execution does not deadlock RwLock (JXV-H11)
        queue
            .execute(ComputeKernel::VectorAddF32 {
                a: out.clone(),
                b: a.clone(),
                out: out.clone(),
                elements: n,
            })
            .expect("aliased execute");
        queue.synchronize().expect("aliased sync");
        let aliased = out.read_f32(n).expect("read aliased");
        assert!((aliased[5] - 20.0).abs() < 1e-4);

        // Verify DotProduct + ReLU + MatMul
        let dot_out = device.allocate(4).unwrap();
        queue
            .execute(ComputeKernel::DotProductF32 {
                a: a.clone(),
                b: b.clone(),
                out: dot_out.clone(),
                elements: 4,
            })
            .unwrap();
        queue.synchronize().unwrap();
        // 0*0 + 1*2 + 2*4 + 3*6 = 28
        assert!((dot_out.read_f32(1).unwrap()[0] - 28.0).abs() < 1e-4);

        let ma = device.allocate(4 * 4 * 4).unwrap();
        let mb = device.allocate(4 * 4 * 4).unwrap();
        let mc = device.allocate(4 * 4 * 4).unwrap();
        ma.write_f32(&[2.0f32; 16]).unwrap();
        mb.write_f32(&[3.0f32; 16]).unwrap();
        queue
            .execute(ComputeKernel::MatMulF32 {
                a: ma,
                b: mb,
                c: mc.clone(),
                m: 4,
                k: 4,
                n: 4,
            })
            .unwrap();
        queue.synchronize().unwrap();
        let mat_out = mc.read_f32(16).unwrap();
        assert!(mat_out.iter().all(|&v| (v - 24.0).abs() < 1e-4));

        // Verify live kernel telemetry counters incremented (JXV-H13)
        assert!(device.telemetry().kernels_executed >= 4);

        // Verify decoupled ComputeBackendProvider trait
        let provider: &dyn ComputeBackendProvider = &device;
        assert_eq!(provider.provider_name(), "JX-VGPU Native CPU");
        assert!(!provider.is_physical_gpu());
        let mut relu_out = [0.0f32; 4];
        provider
            .relu_f32(&[-2.0, -0.5, 0.0, 3.5], &mut relu_out)
            .unwrap();
        assert_eq!(relu_out, [0.0, 0.0, 0.0, 3.5]);
    }

    #[test]
    fn shared_runtime_enforces_global_quotas_and_reclaims_on_drop() {
        let _guard = TEST_RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let host = JxVgpu::discover_host().expect("host");
        let full = JxVgpu::create_device(
            DeviceConfig::cpu()
                .with_max_threads(host.logical_cores)
                .with_memory_budget_bytes(32 * 1024 * 1024),
        )
        .expect("full host threads device");
        assert_eq!(JxVgpu::active_device_count(), 1);

        // Requesting another device must fail with ResourceLimitExceeded (no oversubscription!)
        let err = JxVgpu::create_device(
            DeviceConfig::cpu()
                .with_max_threads(1)
                .with_memory_budget_bytes(32 * 1024 * 1024),
        );
        assert!(matches!(err, Err(JxError::ResourceLimitExceeded(_))));

        // Dropping the device lease reclaims all threads immediately
        drop(full);
        assert_eq!(JxVgpu::active_device_count(), 0);

        let reclaimed = JxVgpu::create_device(
            DeviceConfig::cpu()
                .with_max_threads(1)
                .with_memory_budget_bytes(32 * 1024 * 1024),
        )
        .expect("quota reclaimed after drop");
        assert_eq!(JxVgpu::active_device_count(), 1);
        drop(reclaimed);
        assert_eq!(JxVgpu::active_device_count(), 0);
    }
}
