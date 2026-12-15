# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T16:19:37Z`
- **JX-VGPU Version:** `0.2.0-rc.4`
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
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `Q5_0` | `74a4da8c9fdb` | 4 | 256 | 245.3 | 177.02 | 22.6 | **18.9** | 33.7 | 0.56x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`Q5_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1224.0 | 1223.96 | **18.8** | 1.00x | EXACT |
| 2 | 1576.7 | 788.33 | **29.2** | 1.55x | EXACT |
| 4 | 2061.3 | 515.32 | **44.6** | 2.38x | EXACT |
| 8 | 3160.8 | 395.10 | **58.2** | 3.10x | EXACT |

