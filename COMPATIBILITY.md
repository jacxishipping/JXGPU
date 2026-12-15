# JX-VGPU Compatibility Matrix & Platform Boundaries

## 1. Explicit Capability Distinction

JX-VGPU strictly separates four distinct engineering domains and never conflates them:

| Domain | Description | JX-VGPU Status |
| --- | --- | --- |
| **A. Native CPU Compute Backend** | Executes parallel numerical, tensor, and AI workloads on host CPU cores + System RAM through the JX-VGPU virtual device runtime. | **Primary Core Capability (Phases 1–7)** |
| **B. GPU API Compatibility Layer** | Translating third-party GPU compute APIs (OpenCL, SPIR-V compute, selected CUDA subset) onto JX-VGPU. | **Not implemented** (Research planned for Phase 8; NEVER advertised until validated) |
| **C. Software Graphics Renderer** | Rasterizing Direct3D/OpenGL/Vulkan graphics pipelines on CPU (e.g., Mesa llvmpipe). | **Out of scope for core compute runtime** (Phase 8 research only) |
| **D. Physical GPU Passthrough** | Direct access to physical NVIDIA/AMD/Intel GPU hardware & VRAM. | **Future heterogeneous backend** (Post-core CPU engine) |

> **Important Limitation**: Creating a JX-VGPU virtual device does **not** make a physical NVIDIA or AMD GPU appear to existing CUDA/DirectX/Vulkan applications. Applications must target the JX-VGPU API (or a future explicitly validated compatibility layer).

## 2. Operating System & Architecture Support

| Platform | Architecture | Build Toolchain | Status |
| --- | --- | --- | --- |
| Windows 10 / 11 / Server | `x86_64` | Rust MSVC + MSVC C++20 / CMake | **Verified Locally & in GitHub Actions CI** (Scalar, AVX2+FMA, F16C, AVX-512F) |
| Linux (Native & WSL2) | `x86_64` | Rust GNU + GCC/Clang C++20 / CMake | **Verified in GitHub Actions CI** (including C++20 ASan + UBSan) |
| Linux | `aarch64` | Rust GNU + GCC/Clang C++20 | **Implemented (`cpp/kernels/kernels_neon.cpp` + `simd/neon.rs`), pending external ARM64 hardware CI verification** |
| macOS | `aarch64` / `x86_64` | Rust + Apple Clang | **Future Target** (not yet tested in CI) |

## 3. Data Type Hardware Honesty

- Hardware-native FP16 or BF16 acceleration is ONLY reported when the detected CPU exposes corresponding ISA instructions (`F16C`, `AVX512-FP16`, `AVX512-BF16`, ARM `FP16`/`BF16`).
- Software-emulated FP16/BF16 storage and conversion paths are explicitly tagged as software-converted (`hardware_native: false`) rather than hardware-native.
- Real pretrained GGUF inference supports `F32`, `F16` (hardware F16C or software fallback), `BF16`, `Q8_0`, `Q4_0`, and `Q6_K` tensor decoding for validated LLaMA-family transformer architectures (`llama`, `mistral`, `qwen2`, `tinyllama`) with SentencePiece and GPT-2 Byte-Level BPE tokenizers. Unsupported architectures or tensor quantization types fail explicitly at load time.

## 4. Third-Party GPU API Compatibility Research Boundaries

Consistent with `docs/architecture/gpu-compatibility-strategy.md`, JX-VGPU evaluates third-party GPU API compatibility strictly by technical feasibility and never fakes physical GPU presence:

| Technology | Technical Feasibility on CPU | Current Status in JX-VGPU |
| --- | --- | --- |
| **Native JX-VGPU Compute API** (Rust, C11, C++20, Python) | First-class, zero translation overhead, explicit `is_physical_gpu = false` | **Implemented & Verified** |
| **OpenCL ICD / PoCL Interoperability** | High feasibility (OpenCL explicitly defines `CL_DEVICE_TYPE_CPU` and ICD loader registration) | **Research Complete; Not Yet Implemented** (planned as optional future ICD adapter) |
| **SPIR-V Compute -> LLVM CPU JIT** | Moderate-high feasibility via LLVM/MLIR lowering to vectorized CPU machine code | **Research Complete; Not Yet Implemented** |
| **CUDA Runtime / Driver API Subset** | Low-to-moderate feasibility (warp-synchronous semantics, PTX intrinsics, cuBLAS/cuDNN expectations do not map cleanly to CPU threads without severe impedance mismatch) | **Not Implemented & NEVER Advertised** (`cuda_compatible = false`) |
| **Software Graphics Rendering (Mesa llvmpipe)** | Separate graphics rasterization stack; orthogonal to compute runtime | **Out of Scope** |
