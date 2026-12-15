# JX-VGPU Public API Reference (v0.1.0)

**Stability Policy:** JX-VGPU follows Semantic Versioning (`MAJOR.MINOR.PATCH`). Internal runtime crates (`jxvgpu-runtime`, `jxvgpu-scheduler`, etc.) are implementation details; external applications should target **`jxvgpu-api`** (Rust SDK), **`bindings/c/jxvgpu.h`** (C11 ABI), **`bindings/cpp/jxvgpu.hpp`** (C++20 RAII SDK), or **`bindings/python/jxvgpu.py`** (Python SDK).

---

## 1. Rust SDK (`jxvgpu-api`)

```rust
use jxvgpu_api::{ComputeKernel, JxVgpu};
use jxvgpu_device::DeviceConfig;

fn main() -> jxvgpu_core::JxResult<()> {
    let device = JxVgpu::create_device(DeviceConfig::cpu())?;
    let a = device.allocate(1024 * 4)?;
    let b = device.allocate(1024 * 4)?;
    let out = device.allocate(1024 * 4)?;

    a.write_f32(&vec![1.5; 1024])?;
    b.write_f32(&vec![2.5; 1024])?;

    let queue = device.create_command_queue()?;
    queue.execute(ComputeKernel::VectorAddF32 {
        a,
        b,
        out: out.clone(),
        elements: 1024,
    })?;
    queue.synchronize()?;

    let result = out.read_f32(1024)?;
    assert_eq!(result[0], 4.0);
    Ok(())
}
```

### Core Rust SDK Entrypoints
- `JxVgpu::api_version() -> (u32, u32, u32)`
- `JxVgpu::discover_host() -> JxResult<CpuCapabilities>`
- `JxVgpu::create_device(config: DeviceConfig) -> JxResult<VirtualDeviceHandle>`
- `VirtualDeviceHandle::{id, capabilities, active_simd_tier, allocate, free, copy, fill, memory_status, tensor_backend, create_command_queue}`
- `VirtualCommandQueue::{execute, synchronize, last_dispatch_receipt}`

---

## 2. C11 ABI (`bindings/c/jxvgpu.h` + `jxvgpu_api.{dll,so,dylib}`)

Build the shared library with `cargo build --release -p jxvgpu-api`.

| Function | Description |
| --- | --- |
| `jxvgpu_sdk_version()` | Returns `JxVgpuVersionC { major, minor, patch }` |
| `jxvgpu_discover_host_json()` | Returns newly allocated JSON string of live host capabilities (free with `jxvgpu_string_free`) |
| `jxvgpu_device_create_cpu(threads, mem_bytes, &dev)` | Creates native CPU virtual device (`0` = default host quota) |
| `jxvgpu_device_get_info(dev, &info)` | Populates `is_physical_gpu` (`0`), `cuda_compatible` (`0`), thread/RAM quotas |
| `jxvgpu_device_destroy(dev)` | Destroys device and reclaims worker threads and RAM quota |
| `jxvgpu_buffer_allocate(dev, bytes, &buf)` | Allocates 64B/4096B-aligned host System RAM virtual buffer |
| `jxvgpu_buffer_write_f32(buf, src, count)` / `read_f32` | Bounds-checked host <-> buffer `float` transfers |
| `jxvgpu_buffer_free(buf)` | Releases virtual buffer back to slab pool/OS |
| `jxvgpu_queue_create(dev, &q)` / `destroy(q)` | Creates/destroys a work-stealing command queue |
| `jxvgpu_queue_vec_add_f32` / `matmul_f32` | Enqueues SIMD + parallel compute kernels |
| `jxvgpu_queue_synchronize(q)` | Blocks until all enqueued work completes |

---

## 3. C++20 RAII SDK (`bindings/cpp/jxvgpu.hpp`)

Header-only RAII wrapper over `bindings/c/jxvgpu.h` with move semantics and automatic deterministic cleanup (`jxvgpu::Device`, `jxvgpu::Buffer`, `jxvgpu::CommandQueue`).

```cpp
#include "jxvgpu.hpp"

auto device = jxvgpu::Device::create_cpu(4, 64ULL * 1024 * 1024);
auto a = device.allocate(1024 * sizeof(float));
auto b = device.allocate(1024 * sizeof(float));
auto out = device.allocate(1024 * sizeof(float));
auto queue = device.create_command_queue();
queue.vec_add_f32(a, b, out, 1024);
queue.synchronize();
```

---

## 4. Python SDK (`bindings/python/jxvgpu.py`)

Zero-dependency Python 3 bindings loading `jxvgpu_api.{dll,so,dylib}` automatically (or via `JXVGPU_LIB_PATH`).

```python
import jxvgpu

with jxvgpu.Device(max_threads=4) as dev:
    a = dev.allocate(256 * 4)
    b = dev.allocate(256 * 4)
    out = dev.allocate(256 * 4)
    a.write_f32([1.0] * 256)
    b.write_f32([2.0] * 256)
    q = dev.create_command_queue()
    q.vec_add_f32(a, b, out, 256)
    q.synchronize()
    assert out.read_f32(256)[0] == 3.0
```

---

## 5. Command-Line Interface (`jxvgpu`)

| Command | Description |
| --- | --- |
| `jxvgpu --version` | Show CLI & runtime semantic version |
| `jxvgpu doctor [--json]` | Run all 10 live hardware, ABI, memory, SIMD, tensor, AI, and benchmark checks |
| `jxvgpu device list [--json]` | List active virtual compute devices |
| `jxvgpu device info [ID] [--json]` | Detailed device capabilities, SIMD ceiling, and health |
| `jxvgpu memory status [--json]` | Virtual host RAM budgets, active bytes, slab pool cache, fragmentation, pressure |
| `jxvgpu kernel list [--json]` | List all 14 registered compute kernels and active SIMD tier |
| `jxvgpu benchmark [vector\|matmul\|tensor\|ai] [--json]` | Run live reproducible comparative benchmarks |
| `jxvgpu monitor [--samples N] [--interval-ms MS] [--json]` | Real-time OS CPU utilization, RAM, worker pool, and device monitor |
| `jxvgpu config show` | Show active configuration and derived resource budgets |
| `jxvgpu config set <KEY> <VALUE>` | Validate and persist configuration to `~/.jxvgpu/config.json` |
| `jxvgpu server init-pki [--out-dir DIR] [--coordinator-sans SANS]` | Generate persisted Cluster CA + coordinator + worker PEM mTLS certificates |
| `jxvgpu server start [--bind ADDR] [--pki-dir DIR] [--local-workers N]` | Start the mTLS Master Coordinator server |
| `jxvgpu server status` | Display distributed coordinator protocol & security status |
| `jxvgpu worker status` | Display local worker node hardware readiness & quotas |
| `jxvgpu worker join --coordinator ADDR --worker-id ID --pki-dir DIR` | Connect a remote CPU machine to a Coordinator over mTLS |

---

## 6. AI Model Inference, Streaming & Continuous Batching SDK (ABI `0.2.0`)

Added backward-compatibly in SDK ABI `0.2.0` across Rust, C11, C++20 RAII, and Python 3:

### C11 ABI (`bindings/c/jxvgpu.h`)
- `jxvgpu_generation_config_default()` — deterministic greedy `JxVgpuGenerationConfigC`.
- `jxvgpu_model_load_gguf(device, path_utf8, max_context_len, &out_model)` — zero-copy OS `mmap` GGUF model bound to the device's RAM budget, SIMD dispatcher, and parallel worker pool.
- `jxvgpu_model_destroy(model)` — releases model weights and memory guards (`NULL` is a safe no-op).
- `jxvgpu_model_info_json(model)` — returns validated spec & memory breakdown JSON (free via `jxvgpu_string_free`).
- `jxvgpu_model_generate_text_json(model, prompt_utf8, config, &out_json)` — single-request generation.
- `jxvgpu_model_generate_stream_json(model, prompt_utf8, config, callback, user_data, &out_json)` — token-by-token streaming; returning non-zero from `JxVgpuTokenCallback` stops generation cleanly.
- `jxvgpu_model_generate_batch_json(model, prompts_utf8, num_prompts, max_batch_size, config, &out_json)` — genuine continuous batched decode via `ContinuousBatchScheduler`.

### C++20 RAII (`bindings/cpp/jxvgpu.hpp`)
```cpp
auto device = jxvgpu::Device::create_cpu(4, 2ULL * 1024 * 1024 * 1024);
auto model = device.load_gguf_model("model.gguf", 512);
auto cfg = jxvgpu::Model::default_generation_config();
cfg.max_new_tokens = 64;
model.generate_stream_json("Once upon a time", [](uint32_t, std::string_view delta, size_t) {
    std::fwrite(delta.data(), 1, delta.size(), stdout);
    return true; // return false to stop early
}, &cfg);
```

### Python 3 (`bindings/python/jxvgpu.py`)
```python
with jxvgpu.Device(max_threads=4) as dev:
    with dev.load_gguf_model("model.gguf", max_context_len=512) as model:
        cfg = jxvgpu.GenerationConfig(max_new_tokens=64, temperature=0.0)
        for tok in model.iter_stream("Once upon a time", config=cfg):
            print(tok["text_delta"], end="", flush=True)
        batch = model.generate_batch(["Prompt A", "Prompt B"], max_batch_size=2, config=cfg)
```
