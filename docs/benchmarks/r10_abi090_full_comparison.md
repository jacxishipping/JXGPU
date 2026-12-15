# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T17:52:07Z`
- **JX-VGPU Version:** `0.2.0-rc.5`
- **CPU:** `Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz` (4P / 8L cores, `x86_64`)
- **Detected SIMD:** `SSE2, SSE4.2, AVX, AVX2, FMA, F16C, AVX-512F, AVX-512BW, AVX-512DQ, AVX-512VL` (Best: `Avx512`)
- **Host RAM:** `31.54 GiB` total
- **OS:** `Windows 2025Server (10.0.26100)`
- **Rust Compiler:** `rustc 1.100.1 (20ddd0171 2026-11-25)`
- **C++ Compiler:** `unknown`
- **Build Flags:** `cargo build --release (portable runtime SIMD dispatch)`

## Single-Request Inference vs `llama.cpp`

| Model | Quant | SHA-256 (prefix) | Threads | Ctx | JX Load (ms) | JX TTFT (ms) | JX Prefill (tok/s) | JX Decode (tok/s) | llama.cpp Decode (tok/s) | Ratio | Tok-ID Parity | Greedy Parity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `stories15M-q8_0.gguf` | `Q8_0` | `2eda49203f2f` | 4 | 256 | 18.2 | 8.11 | 633.7 | **437.6** | 832.9 | 0.53x | EXACT | EXACT |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q5_0` | `74a4da8c9fdb` | 4 | 256 | 228.5 | 142.63 | 28.1 | **26.7** | 36.8 | 0.72x | EXACT | DIFF |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0` | `da3087fb14ae` | 4 | 256 | 66.0 | 240.28 | 20.8 | **18.4** | 29.1 | 0.63x | EXACT | EXACT |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0` | `4d491003bf6b` | 4 | 256 | 319.4 | 807.28 | 6.3 | **6.0** | 9.7 | 0.62x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `stories15M-q8_0.gguf` (`Q8_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 59.2 | 59.23 | **388.3** | 1.00x | EXACT |
| 2 | 61.6 | 30.81 | **746.5** | 1.92x | EXACT |
| 4 | 108.7 | 27.17 | **846.5** | 2.18x | DIFF |
| 8 | 207.9 | 25.99 | **884.8** | 2.28x | DIFF |

### `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`Q5_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 940.9 | 940.93 | **24.4** | 1.00x | EXACT |
| 2 | 1385.3 | 692.67 | **33.2** | 1.36x | DIFF |
| 4 | 1939.8 | 484.95 | **47.4** | 1.94x | DIFF |
| 8 | 3149.2 | 393.64 | **58.4** | 2.39x | DIFF |

### `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1392.2 | 1392.21 | **16.5** | 1.00x | EXACT |
| 2 | 2970.9 | 1485.45 | **15.5** | 0.94x | EXACT |
| 4 | 3298.5 | 824.64 | **27.9** | 1.69x | EXACT |
| 8 | 6088.4 | 761.06 | **30.2** | 1.83x | EXACT |

### `Llama-3.2-3B-Instruct-Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 4118.1 | 4118.05 | **5.6** | 1.00x | EXACT |
| 2 | 7026.8 | 3513.39 | **6.5** | 1.17x | EXACT |
| 4 | 9807.8 | 2451.95 | **9.4** | 1.68x | EXACT |
| 8 | 18472.1 | 2309.01 | **10.0** | 1.78x | EXACT |

