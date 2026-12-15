# JX-VGPU Phase R10 Reproducible Benchmark Report

- **Generated (UTC):** `2026-12-15T09:00:12Z`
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
| `Llama-3.2-3B-Instruct-Q4_0.gguf` | `Q4_0` | `4d491003bf6b` | 4 | 256 | 470.2 | 2024.58 | 3.0 | **3.5** | 2.9 | 1.22x | EXACT | EXACT |

## Genuine Batched Decode Scaling

### `Llama-3.2-3B-Instruct-Q4_0.gguf` (`Q4_0`, 4T, `Avx512`)

| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 6771.4 | 6771.45 | **2.2** | 1.00x | EXACT |
| 2 | 15950.0 | 7975.00 | **1.9** | 0.85x | EXACT |
| 4 | 18821.1 | 4705.27 | **3.2** | 1.44x | EXACT |

