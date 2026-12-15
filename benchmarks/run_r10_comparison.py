#!/usr/bin/env python3
"""Reproducible Phase R10 Benchmark Suite: JX-VGPU vs llama.cpp.

Runs identical pretrained GGUF models, prompts, context lengths, thread counts,
warmup iterations, and measurement iterations on both JX-VGPU and llama.cpp,
verifying tokenizer token-ID parity, greedy generation parity, load latency,
TTFT, prefill/decode throughput, batch 1..16 scaling, and memory footprint.

Emits both machine-readable JSON and human-readable Markdown reports containing
full host hardware, OS, compiler, Rust version, and model SHA-256 provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def detect_toolchain_info() -> dict[str, str]:
    info: dict[str, str] = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "rustc_version": "unknown",
        "cpp_compiler": "unknown",
        "build_flags": "cargo build --release (portable runtime SIMD dispatch)",
    }
    try:
        r = run_cmd(["rustc", "--version"], timeout=15)
        if r.returncode == 0:
            info["rustc_version"] = r.stdout.strip()
    except OSError:
        pass
    for cc in (["cl"], ["g++", "--version"], ["clang++", "--version"]):
        try:
            r = run_cmd(cc, timeout=15)
            out = (r.stdout or r.stderr).splitlines()
            if out:
                info["cpp_compiler"] = out[0].strip()
                break
        except OSError:
            continue
    return info


def parse_llamacpp_timings(stderr: str) -> dict[str, float | None]:
    prompt_tps: float | None = None
    decode_tps: float | None = None
    load_ms: float | None = None
    prompt_ms: float | None = None

    m_load = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", stderr)
    if m_load:
        load_ms = float(m_load.group(1))
    m_prompt = re.search(
        r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*\d+\s*tokens.*?([0-9.]+)\s*tokens per second",
        stderr,
    )
    if m_prompt:
        prompt_ms = float(m_prompt.group(1))
        prompt_tps = float(m_prompt.group(2))
    m_eval = re.search(
        r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*\d+\s*runs.*?([0-9.]+)\s*tokens per second",
        stderr,
    )
    if m_eval:
        decode_tps = float(m_eval.group(2))

    return {
        "load_ms": load_ms,
        "prompt_ms": prompt_ms,
        "prefill_tok_per_sec": prompt_tps,
        "decode_tok_per_sec": decode_tps,
    }


def benchmark_model(
    jxvgpu_bin: Path,
    model_path: Path,
    llama_completion: Path | None,
    llama_tokenize: Path | None,
    prompt: str,
    max_tokens: int,
    ctx: int,
    threads: int,
    batches: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    model_sha256 = sha256_file(model_path)
    inspect_proc = run_cmd([str(jxvgpu_bin), "--json", "model", "inspect", "--model", str(model_path)])
    if inspect_proc.returncode != 0:
        raise RuntimeError(f"jxvgpu model inspect failed: {inspect_proc.stderr}")
    inspect_data = json.loads(inspect_proc.stdout)

    # 1. Warmup + measured single-request inference on JX-VGPU
    jx_runs: list[dict[str, Any]] = []
    for i in range(warmup + iters):
        proc = run_cmd(
            [
                str(jxvgpu_bin),
                "--json",
                "infer",
                "--model",
                str(model_path),
                "--prompt",
                prompt,
                "--max-tokens",
                str(max_tokens),
                "--temperature",
                "0.0",
                "--ctx",
                str(ctx),
                "--threads",
                str(threads),
            ]
        )
        if proc.returncode != 0:
            raise RuntimeError(f"jxvgpu infer failed: {proc.stderr}")
        if i >= warmup:
            jx_runs.append(json.loads(proc.stdout))

    jx_load_ms = statistics.mean(r["load_time_ms"] for r in jx_runs)
    jx_prefill_tps = statistics.mean(r["output"]["raw"]["prefill_tokens_per_sec"] for r in jx_runs)
    jx_decode_tps = statistics.mean(r["output"]["raw"]["decode_tokens_per_sec"] for r in jx_runs)
    jx_ttft_ms = statistics.mean(r["output"]["raw"]["prefill_latency_us"] / 1000.0 for r in jx_runs)
    jx_text = jx_runs[0]["output"]["generated_text"]
    jx_prompt_tokens = jx_runs[0]["output"]["raw"]["prompt_tokens"]
    jx_mem = jx_runs[0]["output"]["raw"]["memory_breakdown"]

    # 2. Genuine batched decode benchmark (B=1,2,4,8,16)
    batch_proc = run_cmd(
        [
            str(jxvgpu_bin),
            "--json",
            "benchmark",
            "batch",
            "--model",
            str(model_path),
            "--batches",
            batches,
            "--max-tokens",
            str(min(max_tokens, 32)),
            "--ctx",
            str(ctx),
            "--threads",
            str(threads),
        ]
    )
    if batch_proc.returncode != 0:
        raise RuntimeError(f"jxvgpu benchmark batch failed: {batch_proc.stderr}")
    batch_data = json.loads(batch_proc.stdout)

    # 3. Optional llama.cpp reference comparison on identical model/config
    llama_result: dict[str, Any] | None = None
    tokenizer_id_parity: bool | None = None
    greedy_text_parity: bool | None = None

    if llama_tokenize and llama_tokenize.exists():
        tok_proc = run_cmd(
            [str(llama_tokenize), "-m", str(model_path), "--ids", "--log-disable", "-p", prompt]
        )
        if tok_proc.returncode == 0:
            ref_ids = json.loads(tok_proc.stdout.strip())
            tokenizer_id_parity = ref_ids == jx_prompt_tokens

    if llama_completion and llama_completion.exists():
        lc_prefills: list[float] = []
        lc_decodes: list[float] = []
        lc_loads: list[float] = []
        lc_ttfts: list[float] = []
        lc_text = ""
        for i in range(warmup + iters):
            proc = run_cmd(
                [
                    str(llama_completion),
                    "-m",
                    str(model_path),
                    "-p",
                    prompt,
                    "-n",
                    str(max_tokens),
                    "--temp",
                    "0",
                    "-c",
                    str(ctx),
                    "-t",
                    str(threads),
                    "-no-cnv",
                    "--no-display-prompt",
                ]
            )
            if proc.returncode != 0:
                raise RuntimeError(f"llama-completion failed: {proc.stderr}")
            if i >= warmup:
                timings = parse_llamacpp_timings(proc.stderr)
                if timings["prefill_tok_per_sec"] is not None:
                    lc_prefills.append(timings["prefill_tok_per_sec"])
                if timings["decode_tok_per_sec"] is not None:
                    lc_decodes.append(timings["decode_tok_per_sec"])
                if timings["load_ms"] is not None:
                    lc_loads.append(timings["load_ms"])
                if timings["prompt_ms"] is not None:
                    lc_ttfts.append(timings["prompt_ms"])
                lc_text = proc.stdout.strip()

        greedy_text_parity = lc_text == jx_text.strip()
        llama_result = {
            "binary": str(llama_completion),
            "load_time_ms": statistics.mean(lc_loads) if lc_loads else None,
            "ttft_ms": statistics.mean(lc_ttfts) if lc_ttfts else None,
            "prefill_tokens_per_sec": statistics.mean(lc_prefills) if lc_prefills else None,
            "decode_tokens_per_sec": statistics.mean(lc_decodes) if lc_decodes else None,
            "generated_text_preview": lc_text[:120],
        }

    return {
        "model_filename": model_path.name,
        "model_sha256": model_sha256,
        "file_size_bytes": inspect_data["file_size_bytes"],
        "quantization": jx_runs[0]["primary_weight_format"],
        "architecture": inspect_data["spec"]["architecture"],
        "layers": inspect_data["spec"]["num_layers"],
        "hidden_dim": inspect_data["spec"]["hidden_dim"],
        "context_length": ctx,
        "threads": threads,
        "warmup_iterations": warmup,
        "measured_iterations": iters,
        "selected_isa": jx_runs[0]["selected_isa"],
        "jxvgpu": {
            "load_time_ms": round(jx_load_ms, 2),
            "ttft_ms": round(jx_ttft_ms, 2),
            "prefill_tokens_per_sec": round(jx_prefill_tps, 2),
            "decode_tokens_per_sec": round(jx_decode_tps, 2),
            "resident_weight_bytes": jx_mem["weight_bytes"],
            "kv_cache_bytes": jx_mem["kv_cache_bytes"],
            "generated_text_preview": jx_text.strip()[:120],
        },
        "llamacpp": llama_result,
        "parity": {
            "tokenizer_token_id_exact_match": tokenizer_id_parity,
            "greedy_text_exact_match": greedy_text_parity,
        },
        "batch_scaling": [
            {
                "batch_size": p["batch_size"],
                "total_ms": round(p["metrics"]["elapsed_ms"], 2),
                "ms_per_req": round(p["per_request_latency_ms"], 2),
                "aggregate_decode_tok_per_sec": round(
                    p["metrics"]["aggregate_decode_tok_per_sec"], 2
                ),
                "speedup_vs_b1": round(p["speedup_vs_b1"], 3),
                "exact_parity_vs_b1": p["exact_parity_vs_b1"],
            }
            for p in batch_data["points"]
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    host = report["host"]
    lines = [
        "# JX-VGPU Phase R10 Reproducible Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **JX-VGPU Version:** `{host['runtime_version']}`",
        f"- **CPU:** `{host['cpu_model']}` ({host['physical_cores']}P / {host['logical_cores']}L cores, `{host['architecture']}`)",
        f"- **Detected SIMD:** `{', '.join(host['detected_simd'])}` (Best: `{host['best_simd']}`)",
        f"- **Host RAM:** `{host['total_host_ram_bytes'] / (1024**3):.2f} GiB` total",
        f"- **OS:** `{env['os']}`",
        f"- **Rust Compiler:** `{env['rustc_version']}`",
        f"- **C++ Compiler:** `{env['cpp_compiler']}`",
        f"- **Build Flags:** `{env['build_flags']}`",
        "",
        "## Single-Request Inference vs `llama.cpp`",
        "",
        "| Model | Quant | SHA-256 (prefix) | Threads | Ctx | JX Load (ms) | JX TTFT (ms) | JX Prefill (tok/s) | JX Decode (tok/s) | llama.cpp Decode (tok/s) | Ratio | Tok-ID Parity | Greedy Parity |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for m in report["models"]:
        jx = m["jxvgpu"]
        lc = m["llamacpp"]
        lc_dec = f"{lc['decode_tokens_per_sec']:.1f}" if lc and lc.get("decode_tokens_per_sec") else "N/A"
        ratio = (
            f"{jx['decode_tokens_per_sec'] / lc['decode_tokens_per_sec']:.2f}x"
            if lc and lc.get("decode_tokens_per_sec")
            else "N/A"
        )
        tok_p = "EXACT" if m["parity"]["tokenizer_token_id_exact_match"] else ("N/A" if m["parity"]["tokenizer_token_id_exact_match"] is None else "DIFF")
        gen_p = "EXACT" if m["parity"]["greedy_text_exact_match"] else ("N/A" if m["parity"]["greedy_text_exact_match"] is None else "DIFF")
        lines.append(
            f"| `{m['model_filename']}` | `{m['quantization']}` | `{m['model_sha256'][:12]}` | {m['threads']} | {m['context_length']} | "
            f"{jx['load_time_ms']:.1f} | {jx['ttft_ms']:.2f} | {jx['prefill_tokens_per_sec']:.1f} | **{jx['decode_tokens_per_sec']:.1f}** | "
            f"{lc_dec} | {ratio} | {tok_p} | {gen_p} |"
        )

    lines.extend(["", "## Genuine Batched Decode Scaling", ""])
    for m in report["models"]:
        lines.extend(
            [
                f"### `{m['model_filename']}` (`{m['quantization']}`, {m['threads']}T, `{m['selected_isa']}`)",
                "",
                "| Batch | Total (ms) | Latency / Req (ms) | Aggregate Decode (tok/s) | Speedup vs B=1 | Parity vs B=1 |",
                "| ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for p in m["batch_scaling"]:
            lines.append(
                f"| {p['batch_size']} | {p['total_ms']:.1f} | {p['ms_per_req']:.2f} | **{p['aggregate_decode_tok_per_sec']:.1f}** | {p['speedup_vs_b1']:.2f}x | {'EXACT' if p['exact_parity_vs_b1'] else 'DIFF'} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="JX-VGPU Phase R10 Reproducible Benchmark Suite")
    parser.add_argument("--jxvgpu", required=True, type=Path, help="Path to release jxvgpu binary")
    parser.add_argument("--models", required=True, nargs="+", type=Path, help="One or more pretrained .gguf model files")
    parser.add_argument("--llama-completion", type=Path, default=None, help="Optional path to llama-completion binary")
    parser.add_argument("--llama-tokenize", type=Path, default=None, help="Optional path to llama-tokenize binary")
    parser.add_argument("--prompt", default="Once upon a time", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=48, help="Tokens to generate per single-request run")
    parser.add_argument("--ctx", type=int, default=256, help="Context window")
    parser.add_argument("--threads", type=int, default=4, help="CPU worker threads")
    parser.add_argument("--batches", default="1,2,4,8,16", help="Comma-separated batch sizes")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=3, help="Measured iterations")
    parser.add_argument("--out-json", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--out-md", type=Path, required=True, help="Output Markdown report path")
    args = parser.parse_args()

    info_proc = run_cmd([str(args.jxvgpu), "--json", "info"])
    if info_proc.returncode != 0:
        raise RuntimeError(f"jxvgpu info failed: {info_proc.stderr}")
    host_info = json.loads(info_proc.stdout)

    results = []
    for model_path in args.models:
        results.append(
            benchmark_model(
                jxvgpu_bin=args.jxvgpu,
                model_path=model_path,
                llama_completion=args.llama_completion,
                llama_tokenize=args.llama_tokenize,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                ctx=args.ctx,
                threads=args.threads,
                batches=args.batches,
                warmup=args.warmup,
                iters=args.iters,
            )
        )

    report = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": detect_toolchain_info(),
        "host": host_info,
        "models": results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    args.out_md.write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
