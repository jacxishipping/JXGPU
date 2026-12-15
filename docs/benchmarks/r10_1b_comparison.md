# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T08:45:11Z`
- **JX-VGPU Version:** `0.2.0-rc.2`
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
| `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` | `Q4_0` | `da3087fb14ae` | 4 | 256 | 104.1 | 549.44 | 10.9 | **9.4** | 20.0 | 0.47x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 3123.5 | 3123.51 | **9.9** | 1.00x | EXACT |
| 2 | 5616.8 | 2808.41 | **11.0** | 1.11x | EXACT |
| 4 | 9514.6 | 2378.66 | **13.0** | 1.31x | EXACT |
| 8 | 9823.2 | 1227.90 | **25.2** | 2.54x | EXACT |

