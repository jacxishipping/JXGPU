# JX-VGPU Performance Baseline & Benchmarking Plan

## 1. Honesty & Reproducibility Policy

- **Never fabricate or extrapolate performance figures.**
- Every published benchmark result MUST record:
  1. CPU model, physical/logical core count, detected SIMD ISA set, cache hierarchy, and RAM capacity.
  2. OS version, kernel version, compiler versions (`rustc`, MSVC/Clang/GCC), and build profile (`release` portable vs native).
  3. Thread count, data type, exact workload dimensions, warm-up iterations, and measurement iterations.
  4. Absolute latency / throughput (e.g., GFLOP/s, GB/s, tokens/sec) AND relative speedup against baselines.
  5. Numerical accuracy (max absolute error / relative L2 error vs FP64 or FP32 scalar reference).
- A CPU virtual compute implementation is NOT considered successful merely because it beats an unoptimized single-threaded scalar loop.

## 2. Reference Host Hardware (Initial Development Baseline)

Measured directly on the current development host during Phase 0:
- **CPU**: Intel(R) Xeon(R) Platinum 8259CL @ 2.50GHz (4 physical cores, 8 logical processors)
- **RAM**: ~31.54 GiB total visible host RAM
- **OS**: Microsoft Windows Server 2025 Datacenter (`10.0.26100`, `x86_64`)
- **Toolchains**: `rustc 1.100.1 (x86_64-pc-windows-msvc)`, MSVC `14.52.37025`

*(Exact runtime-detected SIMD flags, cache sizes, and NUMA topology are reported live by `jxvgpu doctor`.)*

## 3. Planned Benchmark Suite Matrix

| Benchmark Category | Workload Sizes | Primary Metrics | Reference Baselines | Target Phase |
| --- | --- | --- | --- | --- |
| Vector Add / Mul / Dot (FP32) | 1K, 64K, 1M, 16M elems | GB/s, latency (us) | Scalar 1T, SIMD 1T, Parallel SIMD | Phases 2–3 |
| Dense GEMM (FP32) | 128³, 512³, 1024³, 2048³, 4096×1024×4096 | GFLOP/s, efficiency vs peak | Naive 1T, Blocked MT, OpenBLAS / BLIS / oneDNN | Phases 3–4 |
| Quantized GEMV / GEMM (`Q8_0`, `Q4_0`) | LLM decode (`M=1`) & prefill (`M=128..512`) | GFLOP/s, effective GB/s | Reference dequant+FP32, `llama.cpp` | Phase 5 |
| Reduction / Softmax / RMSNorm / GELU | 1K, 32K, 128K | GB/s, max abs error | Scalar FP64 reference | Phases 3–4 |
| Memory Allocator & Pool | 4KB, 1MB, 64MB alloc/free cycles | ns/op, fragmentation ratio | System `malloc`/aligned alloc | Phase 2 |
| Scheduler Overhead | 1..100K micro-tasks | dispatch latency (ns), scaling | Direct call, Rayon baseline | Phase 2 |
| End-to-End LLM Inference | Identical GGUF model, quant, ctx | prompt tok/s, gen tok/s, RSS | `llama.cpp` on identical host | Phase 5 |

## 4. Dispatch Threshold Calibration Rules

Multithreading adds wakeup and synchronization overhead. Before setting any parallel dispatch threshold `T_mt`, benchmarks MUST measure crossover points across small/medium/large inputs on target hardware so small kernels execute single-threaded with zero thread-pool penalty.

## 5. Measured Phase 3 Baseline Results (2026-12-13)

- **Host:** `Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz` (4 physical / 8 logical cores, SMT enabled, L1d=32 KiB, L2=1024 KiB, L3=36608 KiB)
- **OS & Toolchain:** Windows Server 2025 Datacenter (`x86_64`), `rustc 1.100.1`, MSVC `19.52.37029.0`, `--release` profile (`ABI 0.2.0`)
- **Command:** `cargo run --release -p jxvgpu-cli -- benchmark` and `cargo run --release -p jxvgpu-cli -- benchmark matmul --dim 512`

| Workload | Dimensions | Backend | Threads | Mean Latency (us) | Throughput | Speedup vs Scalar 1T | Max Abs Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `vector_add_f32` | `N=1,048,576` (12 MiB) | Scalar (1T Reference) | 1 | 547.2 | 22.99 GB/s | 1.00x | `0.00e0` |
| `vector_add_f32` | `N=1,048,576` (12 MiB) | AVX-512 (1T SIMD) | 1 | 587.0 | 21.44 GB/s | 0.93x (DRAM BW bound) | `0.00e0` |
| `vector_add_f32` | `N=1,048,576` (12 MiB) | AVX-512 (8T Parallel) | 8 | 266.8 | **47.16 GB/s** | **2.05x** | `0.00e0` |
| `matmul_f32` | `256×256×256` | Scalar Tiled (1T Reference) | 1 | 3529.9 | 9.51 GFLOP/s | 1.00x | `0.00e0` |
| `matmul_f32` | `256×256×256` | AVX2+FMA Tiled (1T) | 1 | 3004.1 | 11.17 GFLOP/s | 1.18x | `2.38e-6` |
| `matmul_f32` | `256×256×256` | AVX-512F Tiled (1T) | 1 | 2886.2 | 11.63 GFLOP/s | 1.22x | `2.38e-6` |
| `matmul_f32` | `256×256×256` | AVX-512 Tiled (8T Parallel) | 8 | 865.6 | **38.76 GFLOP/s** | **4.08x** | `2.38e-6` |
| `matmul_f32` | `512×512×512` | Scalar Tiled (1T Reference) | 1 | 33266.9 | 8.07 GFLOP/s | 1.00x | `0.00e0` |
| `matmul_f32` | `512×512×512` | AVX2+FMA Tiled (1T) | 1 | 15772.6 | 17.02 GFLOP/s | 2.11x | `4.77e-6` |
| `matmul_f32` | `512×512×512` | AVX-512F Tiled (1T) | 1 | 12429.1 | 21.60 GFLOP/s | 2.68x | `4.77e-6` |
| `matmul_f32` | `512×512×512` | AVX-512 Tiled (8T Parallel) | 8 | 2887.6 | **92.96 GFLOP/s** | **11.52x** | `4.77e-6` |
| `tensor_pipeline` | `[2, 128, 256]` (Batched MatMul + Broadcast Bias + RMSNorm) | Scalar Tensor (1T Reference) | 1 | 7265.7 | 4.62 GFLOP/s | 1.00x | `0.00e0` |
| `tensor_pipeline` | `[2, 128, 256]` (Batched MatMul + Broadcast Bias + RMSNorm) | AVX-512 Tensor (8T Parallel) | 8 | 3267.9 | **10.27 GFLOP/s** | **2.22x** | `9.54e-7` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | FP32 Scalar (1T Reference) | 1 | 44428.2 | 540.20 tok/s | 1.00x | `0.00e0` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | FP32 AVX-512 (8T) | 8 | 17416.1 | **1378.03 tok/s** | **2.55x** | `0.00e0` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | Q8_0 AVX-512 (8T) | 8 | 21642.0 | **1108.95 tok/s** | **2.05x** | `0.00e0` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | Q4_0 AVX-512 (8T) | 8 | 21397.0 | **1121.65 tok/s** | **2.08x** | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | FP32 Scalar (1T Reference) | 1 | 613143.1 | 39.14 tok/s | 1.00x | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | FP32 AVX-512 (8T) | 8 | 47848.5 | **501.58 tok/s** | **12.81x** | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | Q8_0 AVX-512 (8T) | 8 | 43536.9 | **551.26 tok/s** | **14.08x** | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | Q4_0 AVX-512 (8T) | 8 | 42480.2 | **564.97 tok/s** | **14.43x** | `0.00e0` |

## 6. Real Pretrained GGUF LLM Parity & Benchmark vs `llama.cpp` (Phase R2 Baseline, 2026-12-14)

- **Models (Real Pretrained Weights, Zero Synthetic Weights):**
  - `ggml-org/models/tinyllamas/stories15M-q4_0.gguf` (`19.08 MB`, LLaMA 6L, H=288, 6Q/6KV heads, vocab=32,000, `Q4_0` linear weights + `F16` embeddings/LM head)
  - `ggml-org/models/tinyllamas/stories15M-q8_0.gguf` (`26.67 MB`, LLaMA 6L, H=288, 6Q/6KV heads, vocab=32,000, `Q8_0` linear weights + `F16` embeddings/LM head)
- **Identical Conditions:** Prompt `"Once upon a time"` (5 tokens including BOS), `--max-tokens 48`, `--temperature 0.0` (greedy), `4` threads, `ctx=256`, `mmap` backing, Intel Xeon Platinum 8259CL @ 2.50GHz (4P/8L cores, AVX-512F), Windows Server 2025 x64.
- **Reference Engine:** Official `llama.cpp` release `b13269` (`llama-completion.exe`, `win-cpu-x64`).

| Model | Engine | Threads | Greedy Token Parity vs `llama.cpp` | Load Time | Prefill (tok/s) | Decode (tok/s) | Ratio vs `llama.cpp` Decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `stories15M-q4_0.gguf` | `llama.cpp b13269` | 4 | Baseline (48/48 tokens) | — | 2140.4 | **739.3** | 1.00x |
| `stories15M-q4_0.gguf` | `JX-VGPU` (Phase R2, pre-R3 opt) | 4 | **48/48 exact match (100%)** | 18.0 ms | 452.2 | **247.4** | 0.33x |
| `stories15M-q8_0.gguf` | `llama.cpp b13269` | 4 | Baseline (48/48 tokens) | — | 439.0 | **668.9** | 1.00x |
| `stories15M-q8_0.gguf` | `JX-VGPU` (Phase R2, pre-R3 opt) | 4 | **48/48 exact match (100%)** | 21.9 ms | 399.6 | **246.9** | 0.37x |

**Observed Bottlenecks for Phase R3 Optimization:**
1. `lm_head` (`32000 x 288`, `F16`) executes via a scalar Rust `f16_to_f32` loop instead of a C++20 AVX2/AVX-512 F16C vectorized `matvec_f16_f32` kernel.
2. Quantized `Q4_0`/`Q8_0` linear layers currently make 1 FFI call per output row and decode `f16` scales in scalar bit-ops rather than multi-row C++20 F16C GEMV kernels.
3. Dense FP32 GEMM uses row-streaming tiling instead of register-blocked, B-packed micro-kernels.

## 7. Phase R3 Optimization Results — Before vs After (ABI `0.5.0`, 2026-12-15)

- **Host & Toolchain:** Same host (`Intel(R) Xeon(R) Platinum 8259CL @ 2.50GHz`, 4P/8L cores, AVX2+FMA+F16C+AVX-512F, Windows Server 2025 x64, `rustc 1.100.1`, MSVC `19.52.37029.0`, `--release`).
- **Optimizations Applied:**
  1. Register-blocked, L1-resident B-packed GEMM micro-kernels (`6x16` AVX2+FMA, `6x32` AVX-512F, `KC=64/128`, zero register spills).
  2. Multi-row unrolled C++20 GEMV kernels (`matvec_f32`, `matvec_f16_f32`, `matvec_q8_0_f32`, `matvec_q4_0_f32`) with hardware F16C (`_mm_cvtph_ps`, `_mm256_cvtph_ps`, `_mm512_cvtph_ps`).
  3. SIMD C++20 `rms_norm_f32` and `reduce_sum_f32` + real ARM NEON `<arm_neon.h>` kernel translation unit (`cpp/kernels/kernels_neon.cpp`).
  4. Calling-thread chunk-0 execution inside `ParallelExecutor::parallel_for` (eliminating 1 thread wake + per-chunk `String` allocation per barrier) and calibrated parallel dispatch threshold (`131,072` ops).

### 7.1 Dense FP32 GEMM (`512x512x512`) — Before vs After

| Backend | Threads | Before (Phase 3 Baseline) | After (Phase R3 Register-Blocked) | Speedup vs Before | Speedup vs Scalar 1T | Max Abs Error |
| --- | --- | --- | --- | --- | --- | --- |
| Scalar Tiled (1T Ref) | 1 | 8.07 GFLOP/s | 7.95 GFLOP/s | 0.99x | 1.00x | `0.00e0` |
| AVX2+FMA (`6x16` packed) | 1 | 17.02 GFLOP/s | **47.15 GFLOP/s** | **2.77x** | 5.93x | `1.29e-5` |
| AVX-512F (`6x32` packed) | 1 | 21.60 GFLOP/s | **84.68 GFLOP/s** | **3.92x** | 10.65x | `1.24e-5` |
| AVX-512F Parallel (`6x32`) | 8 | 92.96 GFLOP/s | **278.09 GFLOP/s** | **2.99x** | **34.97x** | `1.24e-5` |

### 7.2 Real Pretrained GGUF LLM Inference (`stories15M`, 4 Threads, `ctx=256`, Greedy)

| Model | Engine / Phase | Greedy Parity | Prefill (tok/s) | Decode (tok/s) | Decode Speedup vs R2 | Ratio vs `llama.cpp` |
| --- | --- | --- | --- | --- | --- | --- |
| `stories15M-q4_0.gguf` | `llama.cpp b13269` | Baseline (48/48) | 2140.4 | 739.3 | — | 1.00x |
| `stories15M-q4_0.gguf` | `JX-VGPU` Phase R2 (Before) | 48/48 (100%) | 452.2 | 247.4 | 1.00x | 0.33x |
| `stories15M-q4_0.gguf` | `JX-VGPU` **Phase R3 (After)** | **48/48 (100%)** | **632.2** (+39.8%) | **450.0** | **1.82x** | **0.61x** |
| `stories15M-q8_0.gguf` | `llama.cpp b13269` | Baseline (48/48) | 439.0 | 668.9 | — | 1.00x |
| `stories15M-q8_0.gguf` | `JX-VGPU` Phase R2 (Before) | 48/48 (100%) | 399.6 | 246.9 | 1.00x | 0.37x |
| `stories15M-q8_0.gguf` | `JX-VGPU` **Phase R3 (After)** | **48/48 (100%)** | **565.4** (+41.5%, **1.29x vs llama.cpp**) | **441.4** | **1.79x** | **0.66x** |

### 7.3 System Allocator, Memory Bandwidth & Scheduler Overhead (`jxvgpu benchmark system`)

| Workload | Dimensions | Mean Latency (us) | Throughput | Notes |
| --- | --- | --- | --- | --- |
| `mem_alloc_direct` | 64 KiB OS aligned alloc+free | 28.2 | 35,468 ops/s | `DirectOnly` baseline |
| `mem_alloc_pooled` | 64 KiB slab pool reuse | **3.5** | **287,439 ops/s** | **8.10x faster** than OS alloc |
| `mem_copy_bw` | 16 MiB `DeviceBuffer::copy` | 4563.9 | 7.35 GB/s | Single-threaded host copy |
| `scheduler_dispatch` | 1 micro-task submit+wait (8T) | 19.5 | 51,203 tasks/s | `SchedulingPolicy::Latency` |

## 8. Phase R7 Real Pretrained Batched Decode & Tokenizer Parity (2026-12-15)

- **Host & Toolchain:** Same host (`Intel(R) Xeon(R) Platinum 8259CL @ 2.50GHz`, 4P/8L cores, AVX2+FMA+F16C+AVX-512F, Windows Server 2025 x64, `rustc 1.100.1`, MSVC `19.52.37029.0`, `--release`).
- **Command:** `jxvgpu benchmark batch --model <PATH> --batches 1,2,4,8,16 --max-tokens 32 --ctx 256 --threads 4`
- **Architecture:** Genuine batched decode (`TransformerModel::forward_batch_step`) + L1d-cache-tiled (`~24 KiB` weight row blocks) quantized linear projections + reusable `KvCachePool` inside `ContinuousBatchScheduler`.
- **Parity Guarantee:** Every batch size (`B=1, 2, 4, 8, 16`) is verified token-for-token against single-sequence `B=1` greedy execution.

### 8.1 `stories15M-q4_0.gguf` (Load: 18.0 ms, Resident Weights: 17.50 MiB, AVX-512, 4T, 32 tok/req)

| Batch Size | Total Wall Time (ms) | Latency / Req (ms) | Aggregate Decode Throughput (tok/s) | Speedup vs B=1 | Token Parity vs B=1 |
| --- | --- | --- | --- | --- | --- |
| 1 | 91.4 | 91.38 | 339.2 | 1.00x | **EXACT (100%)** |
| 2 | 174.5 | 87.27 | 355.2 | 1.05x | **EXACT (100%)** |
| 4 | 284.5 | 71.13 | 435.8 | 1.28x | **EXACT (100%)** |
| 8 | 490.6 | 61.32 | 505.5 | 1.49x | **EXACT (100%)** |
| 16 | 872.7 | 54.55 | **568.3** | **1.68x** | **EXACT (100%)** |

### 8.2 `stories15M-q8_0.gguf` (Load: 17.3 ms, Resident Weights: 24.74 MiB, AVX-512, 4T, 32 tok/req)

| Batch Size | Total Wall Time (ms) | Latency / Req (ms) | Aggregate Decode Throughput (tok/s) | Speedup vs B=1 | Token Parity vs B=1 |
| --- | --- | --- | --- | --- | --- |
| 1 | 82.4 | 82.36 | 376.4 | 1.00x | **EXACT (100%)** |
| 2 | 175.4 | 87.69 | 353.5 | 0.94x | **EXACT (100%)** |
| 4 | 276.4 | 69.10 | 448.6 | 1.19x | **EXACT (100%)** |
| 8 | 465.6 | 58.20 | 532.6 | 1.42x | **EXACT (100%)** |
| 16 | 862.3 | 53.89 | **575.2** | **1.53x** | **EXACT (100%)** |

### 8.3 Reference Tokenizer Token-ID Parity (`llama.cpp b13269 llama-tokenize.exe` vs `jxvgpu`)

Tested on `stories15M-q4_0.gguf` (SentencePiece 32K vocabulary) across 6 diverse prompts covering prose, punctuation, multi-digit numbers, contractions, em-dash, newline (`\n`), tab (`\t`), double spaces, and accented UTF-8 Unicode (`"Café naïve résumé"`):
- **Result:** **6 / 6 (100% exact token-ID match)** against `llama-tokenize.exe --ids`.

## 9. Phase R10 Real 1.1B Pretrained GQA Model Validation & ABI `0.6.0` Optimization (2026-12-15)

- **Model (Real Pretrained 1B-Class Weights, Zero Synthetic Weights):**
  - `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` → `tinyllama-1.1b-chat-v1.0.Q4_0.gguf`
  - **SHA-256:** `da3087fb14ae...` (full hash recorded in `docs/benchmarks/r10_1b_comparison.json`)
  - **Architecture:** LLaMA 22 layers, `H=2048`, `I=5632`, **32Q / 4KV Grouped-Query Attention (8:1 GQA)**, `vocab=32,000`, `ctx=2048` (`608.16 MiB` file, `606.53 MiB` resident `mmap` weights: `45 F32`, `155 Q4_0`, `1 Q6_K` `output.weight` `32000×2048`).
- **Optimizations Applied (C++20 Kernel ABI `0.6.0`):**
  1. 2-row unrolled C++20 SIMD `matvec_q6_k_f32` (`Scalar`, `AVX2+FMA+F16C`, `AVX-512F+F16C` 16-wide exact sub-block vectorization, and `ARM NEON`) eliminating the scalar Rust `Q6_K` `lm_head` bottleneck.
  2. Genuine batched `matmul_q4_0_f32` (`Scalar`, `AVX2+FMA+F16C`, `AVX-512F+F16C` 2-row × 8-sequence register-resident ZMM micro-kernel, `ARM NEON`), unpacking each 4-bit block once and reusing across up to 8 batch/prefill vectors simultaneously.
  3. `_mm_prefetch(..., _MM_HINT_T0)` software prefetching across streaming `Q8_0`, `Q4_0`, and `Q6_K` weight rows.

### 9.1 Single-Request Parity & Speed vs `llama.cpp b13269` (4 Threads, `ctx=256`, Greedy, 32 Tokens)

| Engine / Version | Tokenizer ID Parity | Greedy Parity (32 tok) | Load Time (ms) | Decode (tok/s) | Speedup vs Before |
| --- | :---: | :---: | ---: | ---: | ---: |
| `llama.cpp b13269` (Reference) | Baseline | Baseline | 1027.8 | **20.0 – 23.3** | — |
| `JX-VGPU` ABI `0.5.0` (Before `Q6_K` SIMD) | **EXACT** | **32/32 EXACT (100%)** | 73.0 | 8.0 | 1.00× |
| `JX-VGPU` **ABI `0.6.0` (After `Q6_K` SIMD)** | **EXACT** | **32/32 EXACT (100%)** | **104.1** | **9.4 – 12.9** | **up to 1.61×** |

### 9.2 Genuine Batched Decode Scaling on `TinyLlama-1.1B` (`Q4_0`, 4T, AVX-512, 32 tok/req, `docs/benchmarks/r10_1b_comparison.md`)

| Batch Size | Total Wall Time (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 3123.5 | 3123.51 | 9.9 | 1.00× | **EXACT (100%)** |
| 2 | 5616.8 | 2808.41 | 11.0 | 1.11× | **EXACT (100%)** |
| 4 | 9514.6 | 2378.66 | 13.0 | 1.31× | **EXACT (100%)** |
| 8 | 9823.2 | 1227.90 | **25.2** | **2.54×** | **EXACT (100%)** |

## 10. Phase R10 Real 3B-Class Llama-3.2 Pretrained Validation (`Llama-3.2-3B-Instruct-Q4_0.gguf`, 2026-12-15)

- **Model (Real Pretrained 3.2B Weights, Zero Synthetic Weights):**
  - `bartowski/Llama-3.2-3B-Instruct-GGUF` → `Llama-3.2-3B-Instruct-Q4_0.gguf`
  - **SHA-256:** `4d491003bf6b...` (full hash in `docs/benchmarks/r10_3b_comparison.json`)
  - **Architecture:** LLaMA-3.2 28 layers, `H=3072`, `I=8192`, **24Q / 8KV GQA**, `vocab=128,256`, `ctx=131,072`, `rope_theta=500,000`, `rope_freqs.weight` frequency scaling, tied embeddings (`1832.88 MiB` file, `1825.40 MiB` `mmap` tensors: `58 F32`, `193 Q4_0`, `3 Q4_1`, `1 Q6_K`).
- **LLaMA-3 Byte-Level BPE Tokenizer Parity (`llama-tokenize.exe` vs `jxvgpu`):**
  - Tested across 6 diverse prompts (prose, punctuation, 4- and 6-digit numbers, `'t`/`'ll`/`'ve` contractions, `\n`/`\t`, double spaces, UTF-8 `"Café naïve résumé"`): **6 / 6 (100% EXACT token-ID match)**.
- **Single-Request Greedy Parity & Speed (4 Threads, `ctx=256`, AVX-512):**
  - **Greedy Parity vs `llama.cpp b13269`:** **24 / 24 EXACT (100%)** (`"The capital of France is Paris. The capital of France is located in the Île-de-France region. The capital of France is also known"`).
  - **Cold Load (`mmap`):** `470.2 – 498.8 ms` (vs `llama.cpp`'s `3099.7 ms`).
  - **Decode Throughput:** `2.6 – 3.7 tok/s` (vs `llama.cpp`'s `6.16 tok/s` quiet / `2.9 tok/s` under VM contention; see `docs/benchmarks/r10_3b_comparison.md`).
  - **Batched Decode (`B=1, 2, 4`, 16 tok/req):** `2.2 → 3.2 agg tok/s` (**`1.44×`** at `B=4`, **100% EXACT** parity at every batch size).

## 11. C++20 Kernel ABI `0.9.0` (256-Bit AVX2 Integer `maddubs_epi16` `ActQ8_0` GEMV + Zero-Alloc `ForkJoinSlot`, 2026-12-15)

- **Root Cause Profiled on `Intel(R) Xeon(R) Platinum 8259CL`:**
  1. Single-request (`seq_len == 1`) decode was bottlenecked by FP32 dequantization + port-5 shuffles + Skylake-X AVX-512 downclocking (`4.19 GB/s` L3 / `~4.3 GB/s` DRAM) and multi-stream 4-row DRAM striding (`14.17 GB/s` at 4T).
  2. `ParallelExecutor::parallel_for` incurred per-call heap allocations (`Arc<F>`, `Vec<TaskHandle>`, `String`, `Box<dyn FnOnce>`) and OS `Condvar` wakeups across ~155 projections/token.
- **Optimizations Applied & Verified:**
  1. **C++20 Kernel ABI `0.9.0` (`jxvgpu_act_q8_0_block_t`, 40 bytes: `float d; int16_t sum_q_lo; int16_t sum_q_hi; int8_t qs[32]`):** Quantizes activations once per `linear_forward` (stack buffer up to 16,384 dims, zero heap alloc) and executes strictly-linear 1-row 4-block-unrolled 256-bit AVX2 `maddubs_epi16` + `madd_epi16` + batched `vcvtph2ps` + `int32`-folded bias GEMV for **`Q4_0`, `Q8_0`, `Q5_0`** (`9.56 GB/s` L3 / `16.09 GB/s` 4T DRAM streaming) plus 2-row integer SIMD `ActQ8_0` GEMV for **`Q4_K`** and **`Q6_K`**.
  2. **Zero-Alloc Static-Partition `ForkJoinSlot` (`jxvgpu-scheduler`):** Eliminates per-chunk `TaskHandle`/`Arc`/`Box`/`String` allocations and separates `fj_sleepers` for participating workers (`0..N-2`) so worker `N-1` stays parked without triggering `WakeAllConditionVariable` syscalls during hot inference.
  3. **Disciplined Rejection of Slower Experiment:** Benchmarked 4-sequence AVX2 `matmul_*_q8_0` for `seq_len > 1` and reverted it after measuring `1.5×` regression vs existing zero-spill 8-sequence AVX-512 `matmul_*_f32` (`58.4` vs `40.0 tok/s` on `Qwen2.5-0.5B B=8`, `30.2` vs `21.2 tok/s` on `TinyLlama B=8`).

### 11.1 Full 4-Model Reproducible Comparison vs `llama.cpp b13269` (`docs/benchmarks/r10_abi090_full_comparison.{json,md}`, 4T, `ctx=256`, 24 tok, 1 warmup + 3 measured)

| Model | Quant | JX ABI `0.8.0` Decode (tok/s) | **JX ABI `0.9.0` Decode (tok/s)** | Speedup vs `0.8.0` | `llama.cpp b13269` (tok/s) | Ratio vs `llama.cpp` | Tok-ID Parity | Greedy Parity | Batched `B=8` Aggregate (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `stories15M-q8_0.gguf` | `Q8_0` | 376.4 | **437.6** | **1.16×** | 832.9 | 0.53× | **EXACT** | **EXACT** | **884.8** (`2.28×`) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q4_K`/`Q5_0`/`Q6_K` | 18.9 | **26.7** (`12.3` @ 1T) | **1.41×** | 36.8 (`10.7` @ 1T) | **0.72×** (`1.15×` @ 1T) | **EXACT** | EXACT on `"The capital of France is"` / `"2 + 2 ="`; 1-tok tie on `"Once upon a time"` | **58.4** (`2.39×`) |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0`/`Q6_K` | 12.5 | **18.4** (`8.3` @ 1T) | **1.47×** | 29.1 (`10.1` @ 1T) | **0.63×** | **EXACT** | **EXACT** | **30.2** (`1.83×`, EXACT `B=1..8`) |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0`/`Q4_1`/`Q6_K` | 3.7 | **6.0** (`2.7` @ 1T) | **1.62×** | 9.7 | **0.62×** | **EXACT** | **EXACT** | **10.0** (`1.78×`, EXACT `B=1..8`) |

## 12. Fused Single-Barrier Projections, Zero-`hadd` 1-Row AVX2 `ActQ8_0` Kernels, Zero-Alloc Logits & Parallel GQA (2026-12-15)

- **Optimizations Applied (`perf/r7-5-fused-projections-and-simd-attention`):**
  1. **Zero-`hadd`, Strictly-Linear 1-Row AVX2 `ActQ8_0` Kernels (`cpp/kernels/kernels_avx2.cpp`):** Replaced Port-5-bound `vphaddd` trees and 2-row DRAM striding across all five quantized GEMV kernels (`Q4_0`, `Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`) with hoisted per-block activation scales / pre-folded bias arrays, direct 2-accumulator 256-bit FP32 FMAs, and tuned T0 software prefetching (microbenchmarked `Q4_0`: `6.43 → 7.78 GB/s` 1T [`+21%`] / `16.95 → 19.42–20.44 GB/s` 4T; `Q6_K`: `5.35 → 7.94 GB/s` 1T [`+48%`] / `16.36 → 23.93 GB/s` 4T [`+46%`]) — zero ABI changes, zero extra RAM, 100% zero-copy `mmap`.
  2. **Fused Single-Barrier QKV (`QuantizedWeightMatrix::linear_forward_triple_vec`):** Quantizes `attn_norm` activations ONCE into `ActQ8_0` and dispatches `[0 .. q_rows + k_rows + v_rows)` across ONE `parallel_for` barrier (eliminating 2 redundant quantizations + 2 thread barriers per layer). Verified bit-for-bit (`fused_triple_qkv_and_swiglu_match_sequential_bit_for_bit`).
  3. **Fused Single-Barrier SwiGLU FFN (`QuantizedWeightMatrix::linear_forward_swiglu_vec`):** Quantizes `ffn_norm` activations ONCE and computes `gate`, `up`, and in-place `silu(gate) * up` inside ONE `parallel_for` barrier while row tiles remain hot in L1d cache. Verified bit-for-bit.
  4. **Zero-Allocation Single-Token GQA & Parallel Long-Context GQA (`grouped_query_attention_f32_parallel`):** Eliminates per-layer `scores`/`probs` heap allocations via stack `[0.0f32; 1024]` scratch buffers, 4-way unrolls dot products, and parallelizes across query heads when `valid_kv_len * num_q_heads * head_dim >= 131,072`. Verified bit-for-bit (`parallel_gqa_matches_sequential_bit_for_bit`).
  5. **Zero-Per-Token-Allocation Logits Buffer (`TransformerModel::forward_tokens_into_logits`):** Reuses a single pre-allocated `Vec<f32>` logits buffer across all decode steps, eliminating 513–608 KiB/token OS page faults on `128K–152K`-vocab models.

### 12.1 Full 4-Model Reproducible Comparison vs `llama.cpp b13269` (`docs/benchmarks/r10_fused_projections_comparison.{json,md}`, 4T, `ctx=256`, 24 tok, 1 warmup + 3 measured)

| Model | Quant | JX `v0.2.0-rc.6` (tok/s) | **JX Optimized Decode (tok/s)** | Speedup vs `rc.6` | `llama.cpp b13269` (tok/s) | **Ratio vs `llama.cpp`** | Tok-ID Parity | Greedy Parity | Batched `B=8` Aggregate (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `stories15M-q8_0.gguf` | `Q8_0` | 437.6 | **928.4** | **2.12× (+112.1%)** | 1195.2 | **0.78×** | **EXACT** | **EXACT** | **1272.4** (`1.98×`) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q4_K`/`Q5_0`/`Q6_K` | 26.7 | **35.1** | **1.31× (+31.5%)** | 40.8 | **0.86×** | **EXACT** | **EXACT** | **72.0** (`2.12×`) |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0`/`Q6_K` | 18.4 | **25.4** (`11.19` @ 1T) | **1.38× (+38.0%)** | 32.7 (`12.34` @ 1T) | **0.78×** (`0.91×` @ 1T) | **EXACT** | **EXACT** | **42.0** (`1.82×`) |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0`/`Q4_1`/`Q6_K` | 6.0 | **8.7** (`3.48` @ 1T) | **1.45× (+45.0%)** | 9.8 (`3.87` @ 1T) | **0.89×** (`0.90×` @ 1T) | **EXACT** | **EXACT** | **13.0** (`1.63×`, EXACT `B=1..8`) |

## 13. C++20 Kernel ABI `0.10.0`: GGML `Q5_K`, `Q5_1` & ARM64 NEON `ActQ8_0` (2026-12-16)

- **Capabilities Added (`feat/r7-q5k-and-neon-actq8`):**
  1. **GGML `Q5_K` (`176 B / 256 weights`, type `13`) & `Q5_1` (`24 B / 32 weights`, type `7`):** Full `Scalar`, `AVX2+FMA+F16C` (zero-`hadd` 1-row `ActQ8_0` GEMV + `f32` GEMV/GEMM), `AVX-512F+F16C` (zero-spill `BS=1..8` batched GEMM), and `ARM NEON` implementations, wired end-to-end through GGUF v2/v3 parsing, `WeightFormat::{Q5K, Q5_1}`, and fused QKV/SwiGLU projections.
  2. **ARM64 NEON `ActQ8_0` Integer SIMD Kernels (`cpp/kernels/kernels_neon.cpp`):** Implemented `jxvgpu_quantize_act_q8_0_f32_neon` and `matvec_{q4_0,q8_0,q5_0,q5_1,q4_k,q5_k,q6_k}_q8_0_neon` with `#if defined(__ARM_FEATURE_DOTPROD)` `vdotq_s32` fast path and portable ARMv8.0 `vmull_s8`/`vpadalq_s16` fallback, wired into `SimdDispatcher` for `SimdTier::Neon`.

### 13.1 Real Pretrained `Q5_K_M` Hardware Validation vs `llama.cpp b13269` (`docs/benchmarks/r10_q5km_comparison.{json,md}`, 4T, `ctx=256`, 24 tok)

| Model | Tensor Mix | JX Load (ms) | **JX Decode (tok/s)** | `llama.cpp b13269` (tok/s) | **Ratio** | Tok-ID Parity | Greedy Parity | Batched `B=8` Aggregate (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `qwen2.5-0.5b-instruct-q5_k_m.gguf` | `133 Q5_1`, `12 Q5_K`, `12 Q6_K`, `13 Q8_0`, `121 F32` | 184.5 | **35.6** | 40.7 | **0.87×** | **EXACT** | EXACT on `"2 + 2 ="`; 13-tok exact prefix on `"Once upon a time"` | **67.2** (`2.16×`) |
| `tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf` | `135 Q5_K`, `21 Q6_K`, `45 F32` (`746.7 MiB`) | 63.0 | **18.5** | 25.5 | **0.73×** | **EXACT** | **EXACT** | **24.6** (`1.50×`, **EXACT `B=1..8`**) |

## 14. C++20 Kernel ABI `0.11.0`: Batched `ActQ8_0` Integer SIMD GEMM (`BS = 1..4`) & GGML `Q3_K` (2026-12-16)

- **Capabilities & Dispatch Engineering (`feat/r7-prefill-batch-int8-and-q3k`):**
  1. **Zero-`hadd`, Stack-Buffered Batched `ActQ8_0` GEMM (`matmul_{q4_0,q8_0,q5_0,q5_1,q3_k,q4_k,q5_k,q6_k}_q8_0_{scalar,avx2,neon}`):** Unpacks each quantized weight block once across `BS = 1..4` quantized activation vectors using stack-backed `SmallFloatBuf` (zero heap allocations up to 16,384 input dims) and 4-block vectorized `vcvtph2ps` + `vpmaddubsw`.
  2. **Empirically Calibrated Hybrid Dispatch Boundary (`crates/jxvgpu-ai/src/quantized_matmul.rs`):**
     - On **AVX-512 hosts**: `seq_len == 1` uses `matvec_*_q8_0_avx2`; `seq_len == 2..3` uses batched `matmul_*_q8_0_avx2` (`+17.9%` to `+20.6%` faster than AVX-512 FP32 at `B=2`, avoiding 512-bit turbo downclocking); `seq_len >= 4` uses 32-ZMM 8-sequence 1-pass `matmul_*_f32_avx512` (halving DRAM passes at `B=8` for `+10%..+31%` higher `B=4..8` throughput and 4/4 exact FP32 prompt-prefill parity vs `llama.cpp`).
     - On **AVX2-only & ARM64 NEON hosts**: all `seq_len >= 1` (`B=1..8` + prompt prefill) automatically dispatch through `ActQ8_0` integer SIMD.
     - Rejected a dynamic-lane `switch (j)` rewrite after measuring a ~35% regression due to defeated MSVC unrolling (`29.1 → 20.2 tok/s` on TinyLlama `B=2`).
  3. **GGML `Q3_K` (`110 B / 256 weights`, type `11`):** Full `Scalar`, `AVX2+FMA+F16C` (SIMD `_mm_sub_epi8` scale unpack + unrolled 8-group `ActQ8_0` GEMV/GEMM + `f32`), `AVX-512F+F16C` (pure AVX-512F masked high-bit subtract + `BS=1..8` GEMM), and `ARM NEON` (`f32` + `ActQ8_0`), wired through `GgmlType::Q3K`, `WeightFormat::Q3K`, and `dequantize_block_q3_k`.

### 14.1 Hybrid Batched `ActQ8_0` / AVX-512 Comparison (`docs/benchmarks/r10_batched_actq8_comparison.{json,md}`, 4T, `ctx=256`, 24 tok)

| Model | Quant | **JX `B=1` Decode (tok/s)** | `llama.cpp b13269` | Ratio | **JX `B=2` (vs `rc.8`)** | **JX `B=4`** | **JX `B=8`** | Tok-ID & Greedy Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `stories15M-q8_0.gguf` | `Q8_0` | **830.2** | 1161.5 | 0.71× | **826.7** (`1.17×`) | **1000.1** | **1212.0** (`1.71×`) | **EXACT / EXACT** |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q4_K`/`Q5_0`/`Q6_K` | **37.2** | 41.0 | **0.91×** | **43.3** (`+20.6%` vs `35.9`) | **58.2** | **79.0** (`2.35×`) | **EXACT / EXACT** |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0`/`Q6_K` | **25.8** | 31.8 | **0.81×** | **28.8** (`+19.0%` vs `24.2`) | **34.6** | **46.9** (`1.99×`) | **EXACT / EXACT** |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0`/`Q4_1`/`Q6_K` | **8.8** | 10.5 | **0.84×** | **9.9** (`+17.9%` vs `8.4`, EXACT) | **11.4** | **13.0** (`1.63×`, EXACT) | **EXACT / EXACT** |

### 14.2 Real Pretrained `Q3_K_M` Hardware Validation (`docs/benchmarks/r10_q3km_comparison.{json,md}`, 4T, `ctx=256`, 24 tok)

| Model | File Size / SHA-256 Prefix | JX Load (ms) | JX TTFT (ms) | **JX Decode (tok/s)** | `llama.cpp b13269` | Ratio | Tok-ID Parity | Greedy Parity | Batched `B=8` Aggregate (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `tinyllama-1.1b-chat-v1.0.Q3_K_M.gguf` | `525.3 MiB` (`ec461c4d2b60`) | 59.4 | 244.4 | **20.4** | 32.5 | **0.63×** | **EXACT** | First 17 consecutive tokens identical (`", there was a young woman named Lily. She was a kind-hearted and"`) | **33.7** (`1.82×`, **EXACT `B=4/B=8`**) |

*(Note: `qwen2.5-0.5b-instruct-q3_k_m.gguf` uses GGML type `20` (`IQ4_NL`) for its non-256-multiple `H=896` tensors and is cleanly rejected with an explicit unsupported-type error until `IQ4_NL` is implemented and validated.)*

## AVX-512 VNNI rows-in-lanes kernels (R11)

Q4_0, Q5_0, Q8_0, Q4_K and Q6_K weights are repacked at model load
(`QuantizedWeightMatrix::into_vnni_packed`, selected when the host reports AVX-512F + BW + VNNI +
F16C; other hosts keep the previous kernels) into a rows-in-lanes layout consumed by AVX-512 VNNI
(`vpdpbusd`) kernels (`cpp/kernels/kernels_avx512_vnni.cpp`):

- **Layouts** (16-row groups; `kLaneRow` maps zmm dword lane -> row; per-row scales in lane order):
  - `Q4_0` (288 B per 32-weight block, same as GGUF): 8x32 B nibble chunks + 16 f16 scales.
  - `Q5_0` (352 B, same as GGUF): 8x32 B nibble chunks + 8x8 B high-bit masks + 16 f16 scales.
  - `Q8_0` (544 B, same as GGUF): 8x64 B sign-flipped byte chunks + 16 f16 scales.
  - `Q4_K` (2368 B per 256-weight super-block, +2.8%): 8 sub-blocks x 8x32 B nibble chunks
    + 16 f16 `d`/`dmin` + 8x16 u8 scales + 8x16 u8 mins.
  - `Q6_K` (3360 B per 256-weight super-block, same as GGUF): 8 groups of 8x32 B nibble chunks
    + 8x16 B high-2-bit masks + 2x16 B i8 scales + 16 f16 `d`.
- **Decode GEMV:** 16 rows share the zmm lanes; one `vpdpbusd` per 64 weights. Two blocks per
  iteration with independent accumulator chains hide `vpdpbusd` latency.
- **Prefill GEMM:** one unpacked weight block serves 8 tokens before advancing (BS=8/4/1 split),
  amortising the nibble unpack across tokens.
- **Repack:** AVX-512 intrinsics with a 16x16 byte transpose + `vpermt2w`/`vpermt2d`, split
  across host threads for large matrices (cold repack ~6 GB/s warm; load time is now dominated
  by page faults on the newly allocated packed buffer).
- **Attention:** AVX2+FMA single-head kernel with vectorised Cephes `exp` for scores, softmax and
  value accumulation, shared by the sequential and parallel paths (bit-identical between them).
  Prefill parallelises over `(query, head)` tasks.
- **SwiGLU:** AVX2+FMA `silu_mul_inplace` replaces scalar libm `exp` over the FFN intermediate.
- **Greedy sampling:** skips the full-vocabulary copy when no repetition penalty rewrites logits.

### Benchmark (2 vCPU AMD EPYC 9654, 2 threads, greedy temp=0, 139-164-token prompt)

| Model | Metric | JX-VGPU | llama.cpp b13435 | Ratio |
|---|---|---:|---:|---:|
| TinyLlama-1.1B-Chat Q4_0 (608 MB) | Prompt prefill | 185–193 tok/s | 131–137 tok/s | **1.4–1.5×** |
| TinyLlama-1.1B-Chat Q4_0 (608 MB) | Decode | 33 tok/s | 36 tok/s | 0.92× |
| Qwen2.5-0.5B-Instruct Q5_0/Q8_0/Q4_K/Q6_K (491 MB) | Prompt prefill | 325–330 tok/s | 175–183 tok/s | **1.8×** |
| Qwen2.5-0.5B-Instruct Q5_0/Q8_0/Q4_K/Q6_K (491 MB) | Decode | 50 tok/s | 41 tok/s | **1.2×** |

Load time: TinyLlama Q4_0 ~490 ms (was ~1.2 s with the scalar repack; the packed layout is an
owned copy of the weights, so page faults on the new buffer dominate). Greedy output text is
unchanged from the pre-change build on the prompt-parity checks.

## 15. Scale and long-context validation (2026-12-18, main `b238c6e`; Q5_K_M post-merge `c57b923`)

**Host:** 2 vCPU AMD EPYC 9654, 8 GiB RAM, AVX-512 (VNNI/F16C), Linux; release build of `main`
(`b238c6e`); greedy (`temperature=0`), 8 new tokens; medians of 3 runs (2 runs for the 3B model).
**Command:** `jxvgpu infer --model <path> --prompt <text> --max-tokens 8 --threads <1|2> --ctx <512|2048> --json`.
The long prompt is the same 80-word sentence repeated to fill the context; token counts are those
reported in `prompt_tokens` (the 2k cap is 2048). Models are `tinyllama-q4_0.gguf`,
`qwen2.5-0.5b-q4km.gguf`, `tinyllama-q5km.gguf` and `llama-3.2-3b-q4_0.gguf` (Llama-3.2-3B-Instruct
Q4_0, 1.8 GiB).

| Model | Context (prompt tokens) | Threads | Prefill tok/s | Decode tok/s | Load ms | KV cache bytes (f32) |
|---|---|---:|---:|---:|---:|---:|
| TinyLlama-1.1B Q4_0 | short (23) | 1 | 90.1 | 31.6 | 506 | 92,274,688 |
| TinyLlama-1.1B Q4_0 | short (23) | 2 | 147.0 | 34.7 | 483 | 92,274,688 |
| TinyLlama-1.1B Q4_0 | long (1682) | 1 | 75.6 | 16.0 | 507 | 92,274,688 |
| TinyLlama-1.1B Q4_0 | long (1682) | 2 | 116.1 | 24.4 | 516 | 92,274,688 |
| Qwen2.5-0.5B Q4_K_M | short (20) | 1 | 220.6 | 42.0 | 514 | 50,331,648 |
| Qwen2.5-0.5B Q4_K_M | short (20) | 2 | 274.0 | 46.3 | 476 | 50,331,648 |
| Qwen2.5-0.5B Q4_K_M | long (1521) | 1 | 171.2 | 31.8 | 464 | 50,331,648 |
| Qwen2.5-0.5B Q4_K_M | long (1521) | 2 | 249.3 | 38.0 | 485 | 50,331,648 |
| TinyLlama-1.1B Q5_K_M | short (23) | 1 | 24.9 | 11.6 | 212 | 92,274,688 |
| TinyLlama-1.1B Q5_K_M | short (23) | 2 | 47.7 | 20.4 | 206 | 92,274,688 |
| TinyLlama-1.1B Q5_K_M | long (1682) | 1 | 23.6 | 8.2 | 212 | 92,274,688 |
| TinyLlama-1.1B Q5_K_M | long (1682) | 2 | 43.2 | 14.4 | 204 | 92,274,688 |
| Llama-3.2-3B Q4_0 | short (21) | 1 | 24.1 | 9.1 | 1662 | 117,440,512 |
| Llama-3.2-3B Q4_0 | short (21) | 2 | 44.1 | 11.9 | 1304 | 117,440,512 |
| Llama-3.2-3B Q4_0 | 512-cap (97) | 1 | 29.5 | 8.8 | 1323 | 117,440,512 |
| Llama-3.2-3B Q4_0 | 512-cap (97) | 2 | 52.4 | 11.8 | 1320 | 117,440,512 |

**Observations:**
- Long context cuts TinyLlama Q4_0 decode from 34.7 to 24.4 tok/s at 2 threads (~0.70x) because
  the f32 KV cache (92 MiB at 2048 tokens) is read on every decode step; Qwen2.5-0.5B drops from
  46.3 to 38.0 tok/s and Q5_K_M from 20.4 to 14.4 tok/s. This is the motivation for the quantized
  KV-cache work (Q8_0 shows 3.76x smaller KV and 1.36x decode at 2k in its own benchmark).
- TinyLlama Q5_K_M loads in ~205 ms on the pre-merge `b238c6e` build, where Q5_K is not packed;
  packed Q4_0 takes ~500 ms because load-time repack adds page-fault cost on the owned packed
  buffer. Q5_K VNNI packing (PR #5) and the Q5_K decode fix (PR #14, L2 prefetch + scheduler spin)
  are merged on main as of `c57b923`; warm packed-cache Q5_K_M load is ~35 ms.
- 3B Q4_0 is limited by the 2-vCPU host (prefill 52 tok/s, decode 11.8 tok/s at 2 threads); these
  numbers replace the older 4-thread hardware numbers as a 2-vCPU reference point.

**Post-merge Q5_K_M decode (main `c57b923`, 2 vCPU AMD EPYC 9654, vs `llama.cpp b13435`):**

| Context | Threads | JX decode tok/s | llama.cpp b13435 tok/s | Ratio |
|---|---:|---:|---:|---:|
| short | 2 | 57.1 | 44.6 | ~1.28x |
| long (F32 KV) | 2 | 30.3 | 32.1 | ~0.94x |
| short | 1 | 35.1 | 33.5 | ~1.05x |

The long-context 2-thread run uses the F32 KV cache; `--kv-cache-format q8_0` reached ~27 tok/s at
long context earlier (with identical tokens).
