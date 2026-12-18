# Changelog

All notable changes to JX-VGPU will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Performance — AVX-512 VNNI rows-in-lanes Q4_0 kernels, SIMD attention & SwiGLU
- Added `cpp/kernels/kernels_avx512_vnni.cpp`: 16-rows-in-lanes packed Q4_0 GEMV/GEMM using `vpdpbusd` (runtime-gated on AVX-512F+BW+VNNI+F16C), fed by `QuantizedWeightMatrix::into_vnni_packed` at model load. Standalone GEMV reaches ~43 GB/s on 638 MB of weights (near the host's 44 GB/s DRAM read ceiling); prefill GEMM processes 8 tokens per weight unpack.
- Rewrote decode/prefill attention around a shared AVX2+FMA single-head kernel with a vectorised Cephes `exp` softmax; prefill attention now parallelises over `(query, head)` tasks.
- Vectorised SwiGLU via `silu_mul_inplace` (AVX2+FMA), and greedy sampling now avoids the full-vocabulary logits copy when no repetition penalty is active.
- Measured on a 2-vCPU AMD EPYC 9654 host (TinyLlama-1.1B Q4_0, 2 threads, greedy): prefill **195–214 tok/s vs llama.cpp b13435 131–137 tok/s (1.5–1.6×)**, single-stream decode 36.0–37.0 vs 38.6 tok/s (0.94×), with unchanged output text.

### Added & Optimized — C++20 Kernel ABI `0.11.0`: Batched `ActQ8_0` Integer SIMD GEMM (`BS=1..4`) & GGML `Q3_K`
- **Batched `ActQ8_0` Integer SIMD GEMM (`cpp/include/jxvgpu_kernels_abi.h`, `cpp/kernels/kernels_{scalar,avx2,neon}.cpp`):**
  - Added `jxvgpu_kernel_matmul_{q4_0,q8_0,q5_0,q5_1,q3_k,q4_k,q5_k,q6_k}_q8_0_{scalar,avx2,neon}` using stack-backed `SmallFloatBuf` (zero heap allocations up to 16,384 dims) and 4-block vectorized `vcvtph2ps` + `vpmaddubsw` across `BS = 1..4` tiles.
  - Wired empirically calibrated hybrid dispatch in `crates/jxvgpu-ai/src/quantized_matmul.rs`: `seq_len <= 3` on AVX-512 hosts (and all `seq_len >= 1` on AVX2-only & ARM64 NEON hosts) uses `ActQ8_0`, while `seq_len >= 4` on AVX-512 hosts retains 32-ZMM 8-seq 1-pass `matmul_*_f32_avx512`.
  - Measured gains (`docs/benchmarks/r10_batched_actq8_comparison.{json,md}`, 4T vs `llama.cpp b13269`, 4/4 EXACT tok-ID & greedy parity): `Qwen2.5-0.5B-Q4_K_M` **`37.2 tok/s`** (**`0.91×` `llama.cpp`**, `B=2: 43.3` [`+20.6%`], `B=8: 79.0`), `TinyLlama-1.1B-Q4_0` **`25.8 tok/s`** (`0.81×`, `B=2: 28.8` [`+19.0%`], `B=8: 46.9`), `Llama-3.2-3B-Q4_0` **`8.8 tok/s`** (`0.84×`, `B=2: 9.9` [`+17.9%`], `B=8: 13.0`, EXACT `B=1..8`).
- **GGML `Q3_K` (`110 B / 256 weights`, type `11`):**
  - Implemented full `Scalar`, `AVX2+FMA+F16C` (`_mm_sub_epi8` scale unpack + unrolled 8-group `ActQ8_0` GEMV/GEMM + `f32`), `AVX-512F+F16C` (pure AVX-512F masked high-bit subtract + `BS=1..8` GEMM), and `ARM NEON` (`f32` + `ActQ8_0`), wired into `GgmlType::Q3K`, `WeightFormat::Q3K`, and `dequantize_block_q3_k`.
  - Hardware-validated `tinyllama-1.1b-chat-v1.0.Q3_K_M.gguf` (`525.3 MiB`, `docs/benchmarks/r10_q3km_comparison.{json,md}`): **`20.4 tok/s`** (`0.63×` `llama.cpp`), `B=8: 33.7 agg tok/s` (`1.82×`, EXACT `B=4/B=8`), EXACT tok-ID parity & first 17 consecutive tokens bit-for-bit identical, C++20 & Python 3 SDK live tests passing.

## [0.2.0-rc.8] - 2026-12-16

### Added — C++20 Kernel ABI `0.10.0`: GGML `Q5_K`, `Q5_1` & ARM64 NEON `ActQ8_0` Integer SIMD
- **GGML `Q5_K` (`176 B / 256 weights`, type `13`) & `Q5_1` (`24 B / 32 weights`, type `7`):**
  - Implemented full `Scalar`, zero-`hadd` 1-row `AVX2+FMA+F16C` `ActQ8_0` GEMV + `f32` GEMV/GEMM, zero-spill compile-time `BS=1..8` `AVX-512F+F16C` batched GEMM, and `ARM NEON` kernels (`cpp/include/jxvgpu_kernels_abi.h`, `cpp/kernels/kernels_{scalar,avx2,avx512,neon}.cpp`).
  - Wired into GGUF v2/v3 parsing (`GgmlType::{Q5K, Q5_1}`), `WeightFormat::{Q5K, Q5_1}`, `SimdDispatcher`, and fused QKV/SwiGLU projections.
- **ARM64 NEON `ActQ8_0` Integer SIMD (`cpp/kernels/kernels_neon.cpp`):**
  - Added `jxvgpu_quantize_act_q8_0_f32_neon` and `matvec_{q4_0,q8_0,q5_0,q5_1,q4_k,q5_k,q6_k}_q8_0_neon` (`vdotq_s32` fast path under `__ARM_FEATURE_DOTPROD` + portable ARMv8.0 `vmull_s8`/`vpadalq_s16` fallback), enabled for `SimdTier::Neon` in `SimdDispatcher`.
- **Hardware-Validated Real Pretrained `Q5_K_M` Models vs `llama.cpp b13269` (`docs/benchmarks/r10_q5km_comparison.md`, 4T):**
  - `qwen2.5-0.5b-instruct-q5_k_m.gguf` (`Q5_1`+`Q5_K`+`Q6_K`+`Q8_0`): **`35.6 tok/s`** (**`0.87×` `llama.cpp`**), `B=8: 67.2 agg tok/s`, EXACT tok-ID & 24/24 EXACT on `"2 + 2 ="`, C++20 & Python 3 SDKs passing.
  - `tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf` (`Q5_K`+`Q6_K`): **`18.5 tok/s`** (**`0.73×` `llama.cpp`**), **EXACT** tok-ID, greedy, & `B=1..8` parity, C++20 & Python 3 SDKs passing.

## [0.2.0-rc.7] - 2026-12-15

### Optimized — Zero-`hadd` 1-Row AVX2 `ActQ8_0` Kernels, Fused Single-Barrier QKV/SwiGLU, Zero-Alloc Logits & Parallel GQA
- **Zero-`hadd` 1-Row AVX2 `ActQ8_0` GEMV Kernels (`cpp/kernels/kernels_avx2.cpp`):**
  - Replaced Port-5-bound `vphaddd` trees and 2-row DRAM striding across all five quantized GEMV kernels (`Q4_0`, `Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`) with hoisted activation scales/biases, direct 2-accumulator 256-bit FP32 FMAs, and tuned T0 prefetching (`Q4_0`: `20.4 GB/s` 4T; `Q6_K`: `23.9 GB/s` 4T, `+46%`).
- **Fused Single-Barrier Projections (`crates/jxvgpu-ai/src/quantized_matmul.rs`, `transformer.rs`):**
  - Added `QuantizedWeightMatrix::linear_forward_triple_vec` (1 activation quantization + 1 `parallel_for` barrier for `Q + K + V`) and `QuantizedWeightMatrix::linear_forward_swiglu_vec` (1 activation quantization + 1 `parallel_for` barrier computing `gate`, `up`, and L1d-hot in-place `silu(gate) * up`), verified bit-for-bit against sequential projections (`fused_triple_qkv_and_swiglu_match_sequential_bit_for_bit`).
- **Zero-Allocation Logits & Parallel Long-Context GQA (`crates/jxvgpu-ai/src/{transformer,inference,attention}.rs`):**
  - Added `TransformerModel::forward_tokens_into_logits` and reused a single pre-allocated logits buffer across all decode steps, eliminating `513–608 KiB/token` OS page faults on `128K–152K`-vocab models.
  - Added stack-allocated scratch + 4-way unrolled dot products and multi-head parallelization for long contexts (`grouped_query_attention_f32_parallel`), verified bit-for-bit (`parallel_gqa_matches_sequential_bit_for_bit`).
- **Measured Single-Request Decode Speedups vs `v0.2.0-rc.6` (4T, `docs/benchmarks/r10_fused_projections_comparison.md`, 4/4 EXACT tok-ID & greedy parity vs `llama.cpp b13269`):**
  - `stories15M-q8_0.gguf`: `437.6 → 928.4 tok/s` (**`+112.1%`**, `0.78×` `llama.cpp`, `B=8: 1272.4 agg tok/s`).
  - `qwen2.5-0.5b-instruct-q4_k_m.gguf`: `26.7 → 35.1 tok/s` (**`+31.5%`**, **`0.86×` `llama.cpp`**, `B=8: 72.0 agg tok/s`).
  - `tinyllama-1.1b-chat-v1.0.Q4_0.gguf`: `18.4 → 25.4 tok/s` (**`+38.0%`**, **`0.78×` `llama.cpp`**, **`0.91×` @ 1T**, `B=8: 42.0 agg tok/s`).
  - `Llama-3.2-3B-Instruct-Q4_0.gguf`: `6.0 → 8.7 tok/s` (**`+45.0%`**, **`0.89×` `llama.cpp`**, **`0.90×` @ 1T**, `B=8: 13.0 agg tok/s`, EXACT `B=1..8`).

## [0.2.0-rc.6] - 2026-12-15

### Added & Optimized — C++20 Kernel ABI `0.9.0` (`ActQ8_0` AVX2 Integer SIMD GEMV) & Zero-Alloc `ForkJoinSlot`
- **C++20 Kernel ABI `0.9.0`:**
  - Added 40-byte `jxvgpu_act_q8_0_block_t` (`d`, `sum_q_lo`, `sum_q_hi`, `qs[32]`) and `jxvgpu_quantize_act_q8_0_f32_{scalar,avx2}` for stack-allocated, single-pass activation quantization.
  - Implemented strictly-linear 1-row 4-block-unrolled 256-bit AVX2 `maddubs_epi16` GEMV for `Q4_0`, `Q8_0`, and `Q5_0` (`16.09 GB/s` 4T DRAM streaming) plus 2-row AVX2 integer SIMD `ActQ8_0` GEMV for `Q4_K` and `Q6_K`, eliminating AVX-512 downclocking on single-request decode while preserving zero-spill 8-sequence AVX-512 batched GEMM for `seq_len > 1`.
- **Zero-Alloc Static-Partition `ForkJoinSlot` (`jxvgpu-scheduler`):**
  - Eliminated per-chunk `Arc`/`Box`/`String`/`TaskHandle` heap allocations in `ParallelExecutor::parallel_for` with RAII unwind-safe join guards, separated `fj_sleepers` to eliminate `WakeAllConditionVariable` syscalls during hot inference, and added immediate-startup race regression test `fork_join_immediate_startup_has_no_generation_race`.
- **Python SDK (`bindings/python/jxvgpu.py`):** Made `Device.close()` defensive against partial `__init__` errors.
- **Measured Single-Request Decode Speedups vs `v0.2.0-rc.5` (4T, `docs/benchmarks/r10_abi090_full_comparison.md`):**
  - `stories15M-q8_0.gguf`: `376.4 → 437.6 tok/s` (`+16%`, `B=8: 884.8 agg tok/s`).
  - `qwen2.5-0.5b-instruct-q4_k_m.gguf`: `18.9 → 26.7 tok/s` (`+41%`, `0.72×` of `llama.cpp b13269` at 4T; `1.15×` at 1T; `B=8: 58.4 agg tok/s`).
  - `tinyllama-1.1b-chat-v1.0.Q4_0.gguf`: `12.5 → 18.4 tok/s` (`+47%`, `0.63×` of `llama.cpp b13269`, `B=8: 30.2 agg tok/s`, 100% exact parity).
  - `Llama-3.2-3B-Instruct-Q4_0.gguf`: `3.7 → 6.0 tok/s` (`+62%`, `0.62×` of `llama.cpp b13269`, `B=8: 10.0 agg tok/s`, 100% exact parity).

## [0.2.0-rc.5] - 2026-12-15

### Added & Hardware-Validated — C++20 Kernel ABI `0.8.0` (`Q4_K`/`Q5_0`) & `Qwen2`/`Qwen2.5` Support
- **C++20 Kernel ABI `0.8.0`:**
  - Added multi-row SIMD `matvec` and zero-spill compile-time `BS=1..8` batched `matmul` kernels for **GGML `Q4_K`** (`144 B / 256 weights`, type `12`) and **GGML `Q5_0`** (`22 B / 32 weights`, type `6`, using single-instruction AVX-512F masked 5th-bit unpack) across `Scalar`, `AVX2+FMA+F16C`, `AVX-512F+F16C`, and `ARM NEON`.
- **`Qwen2` / `Qwen2.5` Architecture & Tokenizer:**
  - Added `general.architecture == "qwen2"` support with optional QKV biases (`blk.{l}.attn_{q,k,v}.bias`) across prefill, single-decode, and genuine batched decode.
  - Added **NeoX half-split RoPE** (`RopeTable::with_neox_style(true)`) and exact **Qwen2 single-digit BPE pre-tokenization** (`\p{N}`).
  - Hardware-validated **`qwen2.5-0.5b-instruct-q4_k_m.gguf`** (`468.6 MiB`, 291 tensors: `F32`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`, `vocab=151,936`): **6/6 exact Qwen2 BPE token-ID parity** vs `llama-tokenize.exe`, **24/24 exact greedy parity** vs `llama.cpp b13269`, **`3.10×` batched decode scaling (`58.2 agg tok/s` at `B=8`)** (`docs/benchmarks/r10_qwen2_q4km_comparison.{json,md}`), and end-to-end C++20/Python 3 SDK streaming & batch validation.

## [0.2.0-rc.4] - 2026-12-15

### Added & Optimized — C++20 Kernel ABI `0.7.0` & Public SDK ABI `0.2.0`
- **C++20 Kernel ABI `0.7.0`:**
  - Added SIMD `jxvgpu_kernel_matvec_q4_1_f32` (`Scalar`, `AVX2+FMA+F16C`, `AVX-512F+F16C`, `ARM NEON`) eliminating the scalar Rust fallback on `Q4_1` tensors.
  - Added genuine batched `jxvgpu_kernel_matmul_q8_0_f32` and `jxvgpu_kernel_matmul_q6_k_f32` across all four ISA backends, unpacking each weight block / 256-weight `Q6_K` superblock once per batch tile.
  - Eliminated ZMM accumulator stack spills across all batch sizes `BS = 1..8` via C++20 compile-time `template <size_t BS>` specialization in `cpp/kernels/kernels_avx512.cpp`.
  - **Measured end-to-end batched decode speedups (4T AVX-512, 100% exact parity):**
    - `stories15M-q8_0.gguf` (`B=16`): `1.53× → 2.68×` (`823.0 agg tok/s`).
    - `TinyLlama-1.1B-Chat-v1.0.Q4_0.gguf` (`B=2/4/8`): `17.7 / 25.3 / 28.8 agg tok/s` (`2.47×` at `B=8`).
    - `Llama-3.2-3B-Instruct-Q4_0.gguf` (`B=1/2/4`): `3.7 / 5.4 / 7.2 agg tok/s` (`2.84×` faster at `B=2`, `2.25×` faster at `B=4`, `1.97×` scaling vs `B=1`).
- **Public SDK ABI `0.2.0` (Backward-Compatible Extension):**
  - Added `VirtualDeviceHandle::load_gguf_model()` and `VirtualModelHandle` (`info`, `generate_text`, `generate_text_streaming`, `generate_text_batch`) in `jxvgpu-api`.
  - Added `jxvgpu_generation_config_default`, `jxvgpu_model_load_gguf`, `jxvgpu_model_destroy`, `jxvgpu_model_info_json`, `jxvgpu_model_generate_text_json`, `jxvgpu_model_generate_stream_json` (with `JxVgpuTokenCallback` early-stop cancellation), and `jxvgpu_model_generate_batch_json` to the stable C11 ABI (`bindings/c/jxvgpu.h`).
  - Added RAII `jxvgpu::Model` (with exception-safe callback trampoline) in `bindings/cpp/jxvgpu.hpp` and `jxvgpu.Model` (`generate`, `stream`, `iter_stream` early-break cancellation generator, `generate_batch`) in `bindings/python/jxvgpu.py`, verified end-to-end against real pretrained `stories15M-q4_0.gguf`.

## [0.2.0-rc.3] - 2026-12-15

### Added & Optimized — C++20 Kernel ABI `0.6.0`, 1B/3B Pretrained GQA & Llama-3.2 BPE Support
- Implemented 2-row unrolled C++20 SIMD `jxvgpu_kernel_matvec_q6_k_f32` (`Scalar`, `AVX2+FMA+F16C`, `AVX-512F+F16C`, `ARM NEON`) eliminating scalar `Q6_K` `lm_head` overhead (**+61%** single-request decode speedup on `TinyLlama-1.1B-Chat-v1.0.Q4_0.gguf`).
- Implemented genuine batched `jxvgpu_kernel_matmul_q4_0_f32` (`Scalar`, `AVX2+FMA+F16C`, `AVX-512F+F16C` 2-row × 8-sequence ZMM register-resident micro-kernel, `ARM NEON`) + `_mm_prefetch` software prefetching across `Q8_0`/`Q4_0`/`Q6_K`, achieving **`2.54×` batch `B=8` scaling (`25.2 agg tok/s`)** on `TinyLlama-1.1B` with 100% exact parity.
- Hardware-validated 1B-class real pretrained GQA inference (`TinyLlama-1.1B-Chat-v1.0.Q4_0.gguf`, 22L, `32Q/4KV` GQA, `Q4_0` + `Q6_K`) to **100% exact token-ID & greedy token parity** against `llama.cpp b13269` (`docs/benchmarks/r10_1b_comparison.{json,md}`).
- Added `GgmlType::Q4_1` / `WeightFormat::Q4_1`, optional `rope_freqs.weight` Llama-3.1/3.2 frequency scaling (`RopeTable::precompute_with_freq_factors`), and exact zero-dependency Llama-3 / `cl100k_base` BPE pre-tokenizer (`split_llama3_bpe_chunks` + default `add_bos=true` for `llama-bpe`).
- Hardware-validated 3B-class real pretrained inference (`Llama-3.2-3B-Instruct-Q4_0.gguf`, 28L, `24Q/8KV` GQA, `vocab=128,256`, tied embeddings) to **6/6 exact LLaMA-3 BPE token-ID parity** and **24/24 exact greedy token parity** against `llama.cpp b13269` (`docs/benchmarks/r10_3b_comparison.{json,md}`).

## [0.2.0-rc.2] - 2026-12-15

### Added & Hardened — Phases R6–R10
- **Security Dependency Fix (`RUSTSEC-2026-0620`):** Upgraded `ed25519-dalek` to `3.0.0` / `curve25519-dalek` to `5.1.0`, verified with 0 advisories via `cargo-audit` in CI.
- **R6.1 SIMD Dispatch Safety:** Added `OsExtendedState` and `verify_os_xsave_state()` (`CPUID OSXSAVE` + `XGETBV(0)` XCR0 YMM/ZMM verification), fallible `SimdDispatcher::try_new` / `with_isa_override -> JxResult`, hardware-independent dispatch tests, and guarded AVX2/F16C/AVX-512 C++ tests.
- **R6.2 Inference Config & Logit Validation:** Added `GenerationConfig::validate` and `validate_logits` rejecting non-finite/negative temperature, invalid top-p/repetition penalty, out-of-range EOS/prompt tokens, empty/NaN/`+Inf`/all-`-Inf` logits, and zero batch size; verified `max_new_tokens == 0` emits zero tokens.
- **R6.3 GGUF Loading Reliability:** Hardened GGUF v2/v3 parser to reject duplicate metadata keys/tensor names, unaligned or overlapping tensor byte ranges, invalid `rms_norm_eps`/`rope_theta`/`context_length`, quantized norm weights, and non-block-divisible quantized dimensions, with zero-leak failure cleanup tests.
- **R6.4 C ABI & FFI Hardening:** Added `cpp/kernels/abi_validate.hpp` (`OVERFLOW`, `MISALIGNED`, `INVALID_ARG` checks), `jxvgpu-api` matmul overflow checks, explicit allocator/ownership documentation in `bindings/c/jxvgpu.h`, and negative C/C++ FFI tests.
- **R7.2 Tokenizer & Chat Templates:** Added special-token literal splitting, `tokenizer.chat_template` reading, `ChatTemplateFormat::{ChatMl, Llama2Inst, Llama3}`, and verified **6/6 exact token-ID parity** against `llama.cpp b13269 llama-tokenize.exe`.
- **R7.3 / R7.4 / R7.6 Genuine Batched Decode, KV Pool & Budget Pre-Check:** Implemented `TransformerModel::forward_batch_step`, L1d-tiled (`~24 KiB`) quantized linear projections, `KvCachePool` with reuse metrics and sliding-window sink eviction, upfront `ModelMemoryManager::check_budget()`, and `jxvgpu benchmark batch --model <PATH>` verified at `B=1, 2, 4, 8, 16` (`1.68x` speedup on `stories15M-q4_0`, 100% exact parity).
- **R8.2–R8.5 Distributed Compute Hardening:** Added 128-bit CSPRNG nonce `ReplayGuard`, per-IP sliding-window `PeerRateLimiter`, resource-aware `score_worker_capabilities` + capacity-weighted partitioning + communication-vs-compute `evaluate_offload_cost`, distributed `Q8_0`/`Q4_0` quantized matvec kernels with local-vs-remote parity tests, live execution/transfer/throughput cluster telemetry, CLI `jxvgpu cluster status` & `jxvgpu worker start`, and `docs/architecture/DISTRIBUTED_TWO_HOST_TESTING.md`.
- **R9.2 CI/CD & R10 Benchmarking & DX:** Pinned all GitHub Actions in `.github/workflows/{ci,release}.yml` to immutable 40-char commit SHAs with least-privilege `permissions:` and `cargo-audit`; added `InferenceEngine::generate_streaming` / `generate_text_streaming` + `AtomicBool` cancellation; added CLI `jxvgpu info`, `jxvgpu model inspect`, and `jxvgpu model run`; added reproducible `benchmarks/run_r10_comparison.py` (`docs/benchmarks/r10_baseline.{json,md}`) and `IMPLEMENTATION_STATUS.md`.

## [0.2.0-rc.1] - 2026-12-15

### Security, Safety & Concurrency Fixes (Phases R1–R5)
- Eliminated C++ pointer-provenance UB (`.wrapping_sub`) across `jxvgpu-core::ffi` and all C++20 `matmul_*_rows` kernels (`JXV-C01`).
- Added RAII `JoinAllGuard` in `ParallelExecutor::parallel_for` preventing use-after-free on partial task submission failure (`JXV-C02`).
- Replaced `DeviceBuffer::mapped_flag` with `active_maps: AtomicUsize`, added atomic `try_write` free protection, and enforced strict `active + pool_cached <= budget_bytes` RAM quota invariants (`JXV-H01`, `JXV-H02`).
- Unified `queued_tasks` backpressure across `PriorityWorkQueue` and `WorkStealingRing` (`JXV-H03`) and implemented real Linux `sched_setaffinity` (`JXV-H06`).
- Fixed `Tensor::to_f32_vec` storage `byte_offset()` handling and dtype-preserving non-contiguous `Tensor::reshape` (`JXV-H07`).
- Guarded every C ABI entrypoint with `catch_unwind` and thread-local `jxvgpu_last_error()` propagated through C, C++, and Python SDKs (`JXV-H10`).
- Hardened GGUF parser against nested-array DoS/OOM and malformed inputs; replaced full-file heap reads with zero-dependency OS `mmap` (`JXV-C04`).
- Hardened distributed coordinator with bounded non-blocking mTLS handshakes (`MAX_CONCURRENT_HANDSHAKES = 32`, Slowloris protection), background heartbeat reaper, cooperative job cancellation, live remote status counters, `0600` private key permissions, and persisted Ed25519 allowlists (`JXV-H08`, `JXV-H09`).

### Added — Real Pretrained GGUF LLM Inference, ABI `0.5.0` SIMD Optimization & SDK Polish
- Complete pretrained GGUF LLM pipeline (`jxvgpu-ai`): SentencePiece & GPT-2 Byte-Level BPE `GgufTokenizer`, zero-copy `mmap` weights (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q6_K`), single-copy `DeviceBuffer` KV cache with RAII memory reclamation, full `Sampler` (greedy/temperature/top-k/top-p/repetition penalty), and CLI `jxvgpu infer` verified to **48/48 exact token parity** against `llama.cpp b13269`.
- C++20 Kernel ABI `0.5.0`: register-blocked L1 B-packed GEMM micro-kernels (`6x16` AVX2+FMA `47.15 GFLOP/s` 1T, `6x32` AVX-512F `84.68 GFLOP/s` 1T / `278.09 GFLOP/s` 8T), 4-row F16C/Q8_0/Q4_0 multi-row GEMV (`+81.9%` real `stories15M-q4_0` decode speedup to `450.0 tok/s`), C++20 SIMD `rms_norm_f32` and `reduce_sum_f32`, real ARM NEON `<arm_neon.h>` kernel file (`cpp/kernels/kernels_neon.cpp`), and `jxvgpu benchmark system`.
- Expanded distributed compute cluster APIs: `distributed_vec_add_f32`, `distributed_vec_mul_f32`, `distributed_dot_f32`, `distributed_reduce_sum_f32`, `distributed_rms_norm_rows_f32`, `distributed_softmax_rows_f32`, and `distributed_matmul_batch_f32`.
- Upgraded SDKs: zero-copy `VirtualCommandQueue::execute` with aliasing protection, process-wide shared runtime quota enforcement with RAII `DeviceLease` reclamation, live `KernelTelemetryCounters`, decoupled `ComputeBackendProvider` trait, expanded C/C++/Python SDK ops (`vec_mul`, `relu`, `dot`, context managers, `pyproject.toml`), and CLI unit tests.
- Hardened CI (`cargo fmt --check`, C++20 `test_cpp_sdk` on Linux & Windows), dynamic version extraction in release scripts, and added `AUDIT_REPORT.md` and `PRODUCTION_READINESS.md`.

## [0.1.0] - 2026-12-14

### Added — Phase 0 (Research & Architecture)
- System architecture specification (`ARCHITECTURE.md`) and ADR-001 (`docs/architecture/adr-001-workspace-and-abi.md`).
- CPU ISA capability matrix and runtime dispatch safety specification (`docs/architecture/cpu-capability-matrix.md`).
- Rust <-> C++20 C11 ABI specification (`docs/architecture/rust-cpp-c-abi.md`).
- Competitive math and AI inference library analysis (`docs/architecture/competitive-analysis.md`).
- Phased engineering roadmap (`ROADMAP.md`), security threat model (`SECURITY.md`), performance baseline plan (`PERFORMANCE.md`), and compatibility matrix (`COMPATIBILITY.md`).

### Added — Phase 1 (Native Runtime Foundation)
- Rust workspace (`jxvgpu-core`, `jxvgpu-device`, `jxvgpu-runtime`, `jxvgpu-cli`) and C++20 kernel library (`cpp/` + `CMakeLists.txt`).
- Module A (`jxvgpu-core::cpu`): live host CPU model/vendor, physical/logical core topology, SMT, runtime SIMD detection, cache hierarchy, frequency, NUMA topology, affinity, and System RAM detection on Windows and Linux.
- Safe Rust C ABI bridge (`jxvgpu-core::ffi`) with version handshake and baseline C++20 scalar kernels (`vec_add_f32_scalar`, `dot_f32_scalar`).
- Module B (`jxvgpu-device`): Virtual Device Manager (`JX-VGPU-CPU-0`), context isolation, health monitoring, and non-oversubscription CPU thread & host RAM resource quotas.
- `jxvgpu` CLI supporting `--version`, `doctor [--json]`, `device list [--json]`, `device info [id] [--json]`, and `config show`.

### Added — Phase 2 (Virtual Memory and Execution)
- Module C (`jxvgpu-memory`): 64-byte and 4096-byte aligned host RAM `AlignedBlock` allocator, segregated power-of-two `MemoryPool`, reference-counted `DeviceBuffer` (`allocate`, `free`, `copy`, `fill`, `map`, `unmap`, `synchronize`), `TensorStorage`, `MemoryTracker`, and `MemoryPolicy` with quota and pressure management.
- Module F (`jxvgpu-scheduler`): lock-free `WorkStealingRing`, 3-tier `PriorityWorkQueue` with backpressure, cooperative `CancellationToken`, execution timeouts, panic-isolated worker threads, core affinity pinning, and `CommandQueue`.

### Added — Phase 3 (CPU Acceleration & Compute Kernels)
- Module E (`jxvgpu-kernels::simd` + `cpp/kernels/`): isolated C++20 translation units for Scalar, AVX2+FMA (`/arch:AVX2` / `-mavx2 -mfma`), and AVX-512F (`/arch:AVX512` / `-mavx512f`), plus workload-size-aware `SimdDispatcher`.
- Module D (`jxvgpu-kernels::kernels`): all 14 core compute kernels (vector add, vector mul, reduction, cache-blocked SIMD matmul, transpose, dot product, softmax, ReLU, GELU, LayerNorm, RMSNorm, INT8 quantization, INT8 dequantization, tensor copy).
- CLI extensions: `jxvgpu memory status`, `jxvgpu kernel list`, `jxvgpu benchmark [vector|matmul]`.

### Added — Phase 4 (Tensor Computation Engine)
- Module G (`jxvgpu-tensor`): `Shape`, `Strides`, `TensorLayout`, `DType` (`F32`, `F16`, `BF16`, `I8`, `I4`), `TensorBackend` with explicit hardware vs software conversion reporting, zero-copy views (`transpose`, `slice_dim`, `broadcast_to`, `reshape`), NumPy-style broadcasting arithmetic, 2D & batched N-D `matmul`, axis reductions, `relu`, `gelu`, `softmax_last_dim`, `layer_norm`, and `rms_norm`.
- CLI extension: `jxvgpu benchmark tensor` and `tensor_engine` health check in `jxvgpu doctor`.

### Added — Phase 5 (AI Compute Backend)
- Module H (`jxvgpu-ai`): GGUF v2/v3 binary parser and architecture validator, `ModelMemoryManager`, GGML-compatible `Q8_0`/`Q4_0` block-quantized linear layers with intra-host parallel dispatch, Rotary Position Embeddings (RoPE), causal Grouped-Query Attention (GQA), pre-allocated virtual device `KvCache`, LLaMA-style SwiGLU `TransformerModel`, `InferenceEngine`, `ContinuousBatchScheduler`, and decoupled `JxAiBackendAdapter`.
- CLI extension: `jxvgpu benchmark ai` and `ai_inference_backend` health check in `jxvgpu doctor`.

### Added — Phase 6 (SDK, API, Monitoring & Full CLI)
- `jxvgpu-monitor`: real OS CPU utilization delta sampling (`GetSystemTimes` on Windows, `/proc/stat` on Linux), kernel/scheduler counters, `TelemetryCollector`, and terminal monitor frame formatter.
- `jxvgpu-api`: versioned public Rust SDK (`JxVgpu`, `VirtualDeviceHandle`, `VirtualCommandQueue`, `ComputeKernel`) and panic-safe C11 ABI exported as `cdylib` (`jxvgpu_api.dll` / `.so` / `.dylib`).
- External language bindings: C11 header (`bindings/c/jxvgpu.h`), C++20 RAII SDK (`bindings/cpp/jxvgpu.hpp`), and Python 3 SDK (`bindings/python/jxvgpu.py`) with live verification tests.
- CLI extensions: `jxvgpu monitor [--samples N] [--interval-ms MS] [--json]` and persistent validated `jxvgpu config set <KEY> <VALUE>`.
- Complete `API_REFERENCE.md`.

### Added — Phase 7 (Distributed CPU Computing)
- `distributed/protocol`: versioned framed wire protocol (`WireMessage`, `AllowlistedTask`, `WorkerCapabilities`, `ClusterStatusSnapshot`) with 64 MiB frame cap and zero arbitrary remote code execution.
- `distributed/transport`: `ClusterPki` X.509 CA + mutual TLS (`rustls` + `WebPkiClientVerifier`), `WorkerIdentityKey` Ed25519 registration signatures, and framed mTLS I/O.
- `distributed/worker`: sandboxed remote CPU compute worker with mTLS+Ed25519 registration, capability advertisement, heartbeats, and allowlisted kernel execution.
- `distributed/coordinator`: `ClusterCoordinator` with worker admission allowlists, audit logging, coarse-grained distributed MatMul partitioning, and automatic task reassignment when a worker disconnects mid-job.
- CLI extensions: `jxvgpu server start`, `jxvgpu server status`, `jxvgpu worker status`.

### Added — Phases 8 & 9 (Compatibility Research, Production Hardening & Release Packaging)
- Phase 8 GPU compatibility research strategy (`docs/architecture/gpu-compatibility-strategy.md`).
- High-concurrency memory pooling + parallel SIMD stress test suite (`crates/jxvgpu-runtime/tests/stress_concurrency.rs`).
- Cross-platform GitHub Actions CI (`ubuntu-latest` + `windows-latest`, including Linux C++20 ASan/UBSan) and tagged release packaging workflows (`.github/workflows/ci.yml`, `release.yml`).
- Portable release packaging scripts with SBOM (`Cargo.lock`) and SHA-256 checksum generation (`scripts/package-release.ps1`, `scripts/package-release.sh`).
- Complete documentation set: `LICENSE` (MIT/Apache-2.0), `INSTALLATION.md`, `BENCHMARKING.md`, and `TROUBLESHOOTING.md`.

### Added — C++20 SIMD Quantized Inference, Multi-Machine PKI & Signed Provenance (`ABI 0.3.0`)
- Native C++20 AVX-512F and AVX2+FMA `Q8_0` and `Q4_0` block dot-product kernels (`jxvgpu_kernel_dot_q8_0_f32_*`, `jxvgpu_kernel_dot_q4_0_f32_*`), achieving **14.43x** speedup (`564.97 tok/s` vs `39.14 tok/s` Scalar 1T) on `H=1024` LLM inference and outperforming FP32 AVX-512.
- Persisted PEM mTLS PKI (`NodeTlsCredentials::{save_pem_files, load_pem_files}`), `jxvgpu server init-pki`, `--pki-dir`, and `jxvgpu worker join` for multi-machine LAN/cloud clusters.
- Sigstore build provenance attestation (`actions/attest-build-provenance@v2`) added to `.github/workflows/release.yml` on both Linux (`runcloud-standard-4`) and Windows (`windows-latest`).
