# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-16T00:52:08Z`
- **JX-VGPU Version:** `0.2.0-rc.8`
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
| `stories15M-q8_0.gguf` | `Q8_0` | `2eda49203f2f` | 4 | 256 | 17.1 | 7.14 | 714.9 | **830.2** | 1161.5 | 0.71x | EXACT | EXACT |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q5_0` | `74a4da8c9fdb` | 4 | 256 | 202.6 | 124.73 | 32.2 | **37.2** | 41.0 | 0.91x | EXACT | EXACT |
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0` | `da3087fb14ae` | 4 | 256 | 58.6 | 200.79 | 24.9 | **25.8** | 31.8 | 0.81x | EXACT | EXACT |
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0` | `4d491003bf6b` | 4 | 256 | 291.4 | 622.04 | 8.0 | **8.8** | 10.5 | 0.84x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `stories15M-q8_0.gguf` (`Q8_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 32.4 | 32.44 | **708.9** | 1.00x | EXACT |
| 2 | 55.6 | 27.82 | **826.7** | 1.17x | EXACT |
| 4 | 92.0 | 23.00 | **1000.1** | 1.41x | DIFF |
| 8 | 151.8 | 18.98 | **1212.0** | 1.71x | DIFF |

### `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`Q5_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 683.3 | 683.30 | **33.7** | 1.00x | EXACT |
| 2 | 1061.6 | 530.79 | **43.3** | 1.29x | DIFF |
| 4 | 1579.3 | 394.84 | **58.2** | 1.73x | DIFF |
| 8 | 2327.7 | 290.96 | **79.0** | 2.35x | DIFF |

### `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 974.5 | 974.46 | **23.6** | 1.00x | EXACT |
| 2 | 1599.7 | 799.86 | **28.8** | 1.22x | DIFF |
| 4 | 2655.2 | 663.81 | **34.6** | 1.47x | DIFF |
| 8 | 3922.8 | 490.35 | **46.9** | 1.99x | DIFF |

### `Llama-3.2-3B-Instruct-Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 2876.1 | 2876.06 | **8.0** | 1.00x | EXACT |
| 2 | 4634.9 | 2317.47 | **9.9** | 1.24x | EXACT |
| 4 | 8070.9 | 2017.73 | **11.4** | 1.43x | EXACT |
| 8 | 14129.6 | 1766.20 | **13.0** | 1.63x | EXACT |

