# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T23:43:23Z`
- **JX-VGPU Version:** `0.2.0-rc.6`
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
| `stories15M-q8_0.gguf` | `Q8_0` | `2eda49203f2f` | 4 | 256 | 18.3 | 6.16 | 812.2 | **928.4** | 1195.2 | 0.78x | EXACT | EXACT |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q5_0` | `74a4da8c9fdb` | 4 | 256 | 212.1 | 121.47 | 32.9 | **35.1** | 40.8 | 0.86x | EXACT | EXACT |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0` | `da3087fb14ae` | 4 | 256 | 68.9 | 205.99 | 24.3 | **25.4** | 32.7 | 0.78x | EXACT | EXACT |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0` | `4d491003bf6b` | 4 | 256 | 291.6 | 611.85 | 8.2 | **8.7** | 9.8 | 0.89x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `stories15M-q8_0.gguf` (`Q8_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 35.8 | 35.75 | **643.4** | 1.00x | EXACT |
| 2 | 51.2 | 25.58 | **899.1** | 1.40x | EXACT |
| 4 | 94.1 | 23.53 | **977.6** | 1.52x | DIFF |
| 8 | 144.6 | 18.08 | **1272.4** | 1.98x | DIFF |

### `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`Q5_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 678.1 | 678.12 | **33.9** | 1.00x | EXACT |
| 2 | 1281.6 | 640.79 | **35.9** | 1.06x | EXACT |
| 4 | 1628.7 | 407.18 | **56.5** | 1.67x | DIFF |
| 8 | 2556.7 | 319.59 | **72.0** | 2.12x | DIFF |

### `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 998.0 | 998.03 | **23.1** | 1.00x | EXACT |
| 2 | 1900.7 | 950.35 | **24.2** | 1.05x | DIFF |
| 4 | 2615.3 | 653.82 | **35.2** | 1.53x | DIFF |
| 8 | 4375.8 | 546.97 | **42.0** | 1.82x | DIFF |

### `Llama-3.2-3B-Instruct-Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 2884.4 | 2884.36 | **8.0** | 1.00x | EXACT |
| 2 | 5502.9 | 2751.46 | **8.4** | 1.05x | EXACT |
| 4 | 7637.0 | 1909.24 | **12.1** | 1.51x | EXACT |
| 8 | 14185.4 | 1773.18 | **13.0** | 1.63x | EXACT |

