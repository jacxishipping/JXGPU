pub mod c_abi;

use std::sync::{Arc, Mutex};

use jxvgpu_core::{CpuCapabilities, JxError, JxResult, RuntimeConfig, SimdTier};
use jxvgpu_device::{DeviceCapabilities, DeviceConfig};
use jxvgpu_kernels::{DispatchReceipt, KernelEngine};
use jxvgpu_memory::{DeviceBuffer, MemorySnapshot, VirtualMemoryEngine};
use jxvgpu_runtime::JxVgpuRuntime;
use jxvgpu_scheduler::{CommandQueue, ParallelExecutor, TaskReceipt};
use jxvgpu_tensor::TensorBackend;

pub const SDK_API_VERSION_MAJOR: u32 = 0;
pub const SDK_API_VERSION_MINOR: u32 = 1;
pub const SDK_API_VERSION_PATCH: u32 = 0;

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
    DotF32 {
        a: DeviceBuffer,
        b: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    SoftmaxF32 {
        input: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    GeluF32 {
        input: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
    },
    LayerNormF32 {
        input: DeviceBuffer,
        weight: DeviceBuffer,
        bias: Option<DeviceBuffer>,
        out: DeviceBuffer,
        elements: usize,
        eps: f32,
    },
    RmsNormF32 {
        input: DeviceBuffer,
        weight: DeviceBuffer,
        out: DeviceBuffer,
        elements: usize,
        eps: f32,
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

    /// Creates an isolated native CPU virtual compute device handle ready for memory allocation
    /// and command queue kernel execution.
    pub fn create_device(config: DeviceConfig) -> JxResult<VirtualDeviceHandle> {
        let rt_cfg = RuntimeConfig {
            auto_create_default_device: false,
            ..RuntimeConfig::default()
        };
        let mut runtime = JxVgpuRuntime::initialize(rt_cfg)?;
        let device_id = runtime.create_device(config)?;
        let capabilities = runtime
            .device_manager()
            .get_device(&device_id)?
            .capabilities()
            .clone();
        let ctx = runtime.device_runtime(&device_id)?.clone();

        Ok(VirtualDeviceHandle {
            device_id,
            capabilities,
            memory: ctx.memory,
            executor: ctx.executor,
            kernels: ctx.kernels,
            tensor_backend: ctx.tensor_backend,
            _runtime: Arc::new(Mutex::new(runtime)),
        })
    }
}

/// Safe public handle to an active virtual compute device.
/// Dropping the last handle shuts down the device's worker pool and reclaims host RAM quotas.
#[derive(Clone)]
pub struct VirtualDeviceHandle {
    device_id: String,
    capabilities: DeviceCapabilities,
    memory: VirtualMemoryEngine,
    executor: Arc<ParallelExecutor>,
    kernels: KernelEngine,
    tensor_backend: TensorBackend,
    _runtime: Arc<Mutex<JxVgpuRuntime>>,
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

    pub fn tensor_backend(&self) -> &TensorBackend {
        &self.tensor_backend
    }

    pub fn create_command_queue(&self) -> JxResult<VirtualCommandQueue> {
        let queue = self.executor.create_command_queue(&self.executor);
        Ok(VirtualCommandQueue {
            queue,
            kernels: self.kernels.clone(),
            last_dispatch: Arc::new(Mutex::new(None)),
        })
    }
}

/// Command queue bound to a `VirtualDeviceHandle` for dispatching compute kernels and synchronizing.
pub struct VirtualCommandQueue {
    queue: CommandQueue,
    kernels: KernelEngine,
    last_dispatch: Arc<Mutex<Option<DispatchReceipt>>>,
}

impl VirtualCommandQueue {
    /// Enqueues a compute kernel onto the device's work-stealing command queue.
    pub fn execute(&self, kernel: ComputeKernel) -> JxResult<()> {
        let kernels = self.kernels.clone();
        let last_dispatch = Arc::clone(&self.last_dispatch);

        match kernel {
            ComputeKernel::VectorAddF32 {
                a,
                b,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_vec_add_f32", move |_| {
                    let va = a.read_f32(elements)?;
                    let vb = b.read_f32(elements)?;
                    let mut vout = vec![0.0f32; elements];
                    let receipt = kernels.vec_add_f32(&va, &vb, &mut vout)?;
                    out.write_f32(&vout)?;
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
                    let va = a.read_f32(elements)?;
                    let vb = b.read_f32(elements)?;
                    let mut vout = vec![0.0f32; elements];
                    let receipt = kernels.vec_mul_f32(&va, &vb, &mut vout)?;
                    out.write_f32(&vout)?;
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::MatMulF32 { a, b, c, m, k, n } => {
                self.queue.enqueue("sdk_matmul_f32", move |_| {
                    let va = a.read_f32(m * k)?;
                    let vb = b.read_f32(k * n)?;
                    let mut vc = vec![0.0f32; m * n];
                    let receipt = kernels.matmul_f32(&va, &vb, &mut vc, m, k, n)?;
                    c.write_f32(&vc)?;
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
                    let vin = input.read_f32(elements)?;
                    let mut vout = vec![0.0f32; elements];
                    let receipt =
                        jxvgpu_kernels::relu_f32(kernels.dispatcher(), &vin, &mut vout)?;
                    out.write_f32(&vout)?;
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::DotF32 {
                a,
                b,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_dot_f32", move |_| {
                    let va = a.read_f32(elements)?;
                    let vb = b.read_f32(elements)?;
                    let (value, receipt) = kernels.dot_f32(&va, &vb)?;
                    out.write_f32(&[value])?;
                    if let Ok(mut g) = last_dispatch.lock() {
                        *g = Some(receipt);
                    }
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::SoftmaxF32 {
                input,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_softmax_f32", move |_| {
                    let vin = input.read_f32(elements)?;
                    let mut vout = vec![0.0f32; elements];
                    kernels.softmax_f32(&vin, &mut vout)?;
                    out.write_f32(&vout)?;
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::GeluF32 {
                input,
                out,
                elements,
            } => {
                self.queue.enqueue("sdk_gelu_f32", move |_| {
                    let vin = input.read_f32(elements)?;
                    let mut vout = vec![0.0f32; elements];
                    kernels.gelu_f32(&vin, &mut vout)?;
                    out.write_f32(&vout)?;
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::LayerNormF32 {
                input,
                weight,
                bias,
                out,
                elements,
                eps,
            } => {
                self.queue.enqueue("sdk_layer_norm_f32", move |_| {
                    let vin = input.read_f32(elements)?;
                    let vw = weight.read_f32(elements)?;
                    let vb = match bias.as_ref() {
                        Some(buf) => Some(buf.read_f32(elements)?),
                        None => None,
                    };
                    let mut vout = vec![0.0f32; elements];
                    kernels.layer_norm_f32(&vin, &vw, vb.as_deref(), &mut vout, eps)?;
                    out.write_f32(&vout)?;
                    Ok(())
                })?;
                Ok(())
            }
            ComputeKernel::RmsNormF32 {
                input,
                weight,
                out,
                elements,
                eps,
            } => {
                self.queue.enqueue("sdk_rms_norm_f32", move |_| {
                    let vin = input.read_f32(elements)?;
                    let vw = weight.read_f32(elements)?;
                    let mut vout = vec![0.0f32; elements];
                    kernels.rms_norm_f32(&vin, &vw, &mut vout, eps)?;
                    out.write_f32(&vout)?;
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
mod tests {
    use super::*;

    #[test]
    fn public_rust_sdk_device_buffer_and_command_queue_workflow() {
        let device = JxVgpu::create_device(DeviceConfig::cpu()).expect("create_device");
        assert!(!device.capabilities().is_physical_gpu);
        assert_eq!(JxVgpu::api_version(), (0, 1, 0));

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

        // Verify explicit MatMul via SDK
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
    }
}
