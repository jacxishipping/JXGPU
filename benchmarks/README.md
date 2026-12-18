# Benchmark regression guard

`benchmarks/benchmark_guard.py` is a reproducible, low-noise regression gate for
JX-VGPU GGUF inference. It runs a fixed single-request workload, alternates
JX-VGPU and llama.cpp measurements across `N` runs so host drift cancels, takes
median values, emits machine-readable JSON plus a readable summary, and exits
non-zero when a threshold fails.

## Fixed configuration

Defaults (override only if you also update `benchmarks/baselines.json`):

| Setting | Value |
| --- | --- |
| Prompt | `Once upon a time` |
| Generated tokens | `48` |
| Context | `256` |
| Threads | `2` |
| Warmup iterations | `1` |
| Measured runs | `5` (interleaved, order alternates) |
| Temperature | `0.0` (greedy) |

## Usage

```bash
# Build the release CLI first
cargo build --release -p jxvgpu-cli

# Full paired guard against llama.cpp
python3 benchmarks/benchmark_guard.py \
  --jxvgpu target/release/jxvgpu \
  --model /tmp/models/tinyllama-q4_0.gguf \
  --llama-completion /tmp/llamacpp/llama-b13435/llama-completion \
  --baseline benchmarks/baselines.json \
  --out-json /tmp/benchmark-guard.json \
  --out-md /tmp/benchmark-guard.md

# Fallback: no llama.cpp binary, recorded-baseline self-regression floors only
python3 benchmarks/benchmark_guard.py \
  --jxvgpu target/release/jxvgpu \
  --model /tmp/models/tinyllama-q4_0.gguf \
  --baseline benchmarks/baselines.json
```

Exit codes: `0` pass, `1` threshold regression, `2` configuration/run error.

## What is gated and why

Host throughput varies by roughly ±40%, so single absolute numbers are not a
safe gate. The guard combines:

1. **Primary host-independent ratio gate (when llama.cpp is supplied).**
   For each run `i`, compute `ratio_i = JX metric_i / llama.cpp metric_i`, then
   gate on the median paired ratio. Because both processes run back-to-back in
   alternating order on the same host, shared CPU/frequency drift cancels.
   - `decode_ratio_vs_llamacpp >= 0.30` (recorded baseline is 0.75x on the
     2-vCPU AMD EPYC reference host; historical reports range 0.47x–0.92x).
     At ±40% per-process noise the ratio can swing down to ~0.43x of nominal
     (~0.32x), so 0.30x is deliberately below the noise envelope while still
     catching a regression of roughly 2–3x or worse.
   - `prefill_ratio_vs_llamacpp >= 0.15` (recorded baseline ~0.55x; historical
     reports range 0.19x–1.5x). Useful as a secondary sanity floor.
2. **Lenient self-regression floor (always checked, fallback when llama is
   unavailable).**
   `jx_decode_tokens_per_sec >= 6.0` and `jx_prefill_tokens_per_sec >= 8.0`.
   These sit at roughly 29% of the recorded reference-host medians
   (~20.96 tok/s decode, ~28.51 tok/s prefill) so ±40% noise alone cannot
   trip them; they only catch catastrophic regressions or broken execution.
3. **Same-host relative self-regression (when the host profile matches the
   recorded baseline).**
   Observed JX decode must stay above `self_regression_fraction` (0.40) of the
   recorded median. On a different CI runner this check is reported as skipped
   rather than risk a false failure.

All thresholds and recorded medians live in `benchmarks/baselines.json`; the
script never changes thresholds automatically. `--update-baseline` (explicit
opt-in) records observed medians into the baseline file.

## CI

The `Benchmark Regression Guard (Linux)` job in `.github/workflows/ci.yml`
builds the release CLI, downloads the pinned TinyLlama Q4_0 model
(SHA-256 verified), and downloads the pinned, SHA-256-verified llama.cpp
`b13435` prebuilt Linux binary. If the llama.cpp download, checksum, or binary
check fails, the job emits a
warning and runs the guard without `--llama-completion`, falling back to the
recorded-baseline/self-regression floors. Reports are uploaded as the
`benchmark-guard-report` artifact.

## Reference baseline

Captured with this script on the 2-vCPU reference workspace (AMD EPYC 7V73X,
AVX2+FMA, 2 threads) using pinned llama.cpp `b13435` (commit `0c93da0d7`) and
`tinyllama-q4_0.gguf` SHA-256
`da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556`.
See `benchmarks/baselines.json` for the exact medians.
