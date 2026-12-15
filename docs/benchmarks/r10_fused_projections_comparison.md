# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T23:26:58Z`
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
| `stories15M-q8_0.gguf` | `Q8_0` | `2eda49203f2f` | 4 | 256 | 19.2 | 6.93 | 733.9 | **755.7** | 715.7 | 1.06x | EXACT | EXACT |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q5_0` | `74a4da8c9fdb` | 4 | 256 | 194.7 | 122.29 | 32.7 | **31.1** | 33.6 | 0.92x | EXACT | DIFF |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0` | `da3087fb14ae` | 4 | 256 | 78.0 | 212.88 | 23.5 | **20.2** | 28.9 | 0.70x | EXACT | EXACT |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0` | `4d491003bf6b` | 4 | 256 | 334.2 | 636.25 | 7.9 | **6.8** | 9.6 | 0.71x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `stories15M-q8_0.gguf` (`Q8_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 30.6 | 30.57 | **752.3** | 1.00x | EXACT |
| 2 | 51.0 | 25.50 | **902.1** | 1.20x | EXACT |
| 4 | 84.9 | 21.23 | **1083.2** | 1.44x | DIFF |
| 8 | 153.3 | 19.16 | **1200.6** | 1.60x | DIFF |

### `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`Q5_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1053.1 | 1053.13 | **21.8** | 1.00x | EXACT |
| 2 | 1246.4 | 623.22 | **36.9** | 1.69x | DIFF |
| 4 | 1670.9 | 417.73 | **55.1** | 2.52x | DIFF |
| 8 | 3167.6 | 395.95 | **58.1** | 2.66x | DIFF |

### `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1225.8 | 1225.77 | **18.8** | 1.00x | EXACT |
| 2 | 1929.9 | 964.93 | **23.8** | 1.27x | EXACT |
| 4 | 2803.7 | 700.92 | **32.8** | 1.75x | EXACT |
| 8 | 4986.4 | 623.30 | **36.9** | 1.97x | EXACT |

### `Llama-3.2-3B-Instruct-Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 3577.7 | 3577.66 | **6.4** | 1.00x | EXACT |
| 2 | 6436.3 | 3218.15 | **7.2** | 1.11x | EXACT |
| 4 | 8489.4 | 2122.34 | **10.8** | 1.69x | DIFF |
| 8 | 12953.5 | 1619.19 | **14.2** | 2.21x | DIFF |

