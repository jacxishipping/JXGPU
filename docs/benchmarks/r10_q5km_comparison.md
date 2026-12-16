# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-16T00:07:29Z`
- **JX-VGPU Version:** `0.2.0-rc.7`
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
| `qwen2.5-0.5b-instruct-q5_k_m.gguf` | `Q5_1` | `041474553fca` | 4 | 256 | 184.5 | 135.00 | 29.6 | **35.6** | 40.7 | 0.87x | EXACT | DIFF |
| `tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf` | `Q5_K` | `aa54a5fb99ac` | 4 | 256 | 63.0 | 298.43 | 16.8 | **18.5** | 25.5 | 0.73x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `qwen2.5-0.5b-instruct-q5_k_m.gguf` (`Q5_1`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 740.0 | 740.03 | **31.1** | 1.00x | EXACT |
| 2 | 1177.3 | 588.67 | **39.1** | 1.26x | DIFF |
| 4 | 1673.0 | 418.26 | **55.0** | 1.77x | DIFF |
| 8 | 2739.4 | 342.43 | **67.2** | 2.16x | DIFF |

### `tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf` (`Q5_K`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1402.8 | 1402.75 | **16.4** | 1.00x | EXACT |
| 2 | 2834.7 | 1417.36 | **16.2** | 0.99x | EXACT |
| 4 | 4453.2 | 1113.30 | **20.7** | 1.26x | EXACT |
| 8 | 7481.1 | 935.13 | **24.6** | 1.50x | EXACT |

