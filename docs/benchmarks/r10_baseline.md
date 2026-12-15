# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T08:08:44Z`
- **JX-VGPU Version:** `0.2.0-rc.1`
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
| `stories15M-q4_0.gguf` | `Q4_0` | `66967fbece6d` | 4 | 256 | 17.8 | 8.70 | 575.2 | **435.0** | 397.0 | 1.10x | EXACT | EXACT |
| `stories15M-q8_0.gguf` | `Q8_0` | `2eda49203f2f` | 4 | 256 | 24.9 | 11.27 | 464.0 | **366.7** | 188.1 | 1.95x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `stories15M-q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 81.8 | 81.77 | **379.1** | 1.00x | EXACT |
| 2 | 176.8 | 88.41 | **350.6** | 0.93x | EXACT |
| 4 | 278.5 | 69.64 | **445.2** | 1.17x | EXACT |
| 8 | 580.8 | 72.60 | **427.0** | 1.13x | EXACT |
| 16 | 887.2 | 55.45 | **559.1** | 1.48x | EXACT |

### `stories15M-q8_0.gguf` (`Q8_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 115.5 | 115.53 | **268.3** | 1.00x | EXACT |
| 2 | 223.6 | 111.81 | **277.3** | 1.03x | EXACT |
| 4 | 512.1 | 128.03 | **242.1** | 0.90x | EXACT |
| 8 | 592.9 | 74.12 | **418.2** | 1.56x | EXACT |
| 16 | 1772.5 | 110.78 | **279.8** | 1.04x | EXACT |

