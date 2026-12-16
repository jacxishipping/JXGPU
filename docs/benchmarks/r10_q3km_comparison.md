# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-16T01:03:25Z`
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
| `tinyllama-1.1b-chat-v1.0.Q3_K_M.gguf` | `Q3_K` | `ec461c4d2b60` | 4 | 256 | 59.4 | 244.40 | 20.5 | **20.4** | 32.5 | 0.63x | EXACT | DIFF |

## Genuine Batched Decode Scaling

### `tinyllama-1.1b-chat-v1.0.Q3_K_M.gguf` (`Q3_K`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1241.6 | 1241.64 | **18.5** | 1.00x | EXACT |
| 2 | 2132.1 | 1066.06 | **21.6** | 1.17x | DIFF |
| 4 | 3742.7 | 935.68 | **24.6** | 1.33x | EXACT |
| 8 | 5455.1 | 681.89 | **33.7** | 1.82x | EXACT |

