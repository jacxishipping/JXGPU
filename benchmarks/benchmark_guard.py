#!/usr/bin/env python3
"""Reproducible benchmark regression guard for JX-VGPU.

Runs a fixed single-request inference workload against a release ``jxvgpu``
binary and, when ``--llama-completion`` is supplied, alternates JX-VGPU and
llama.cpp runs so host drift affects both measurements equally. Reports the
median of N runs as machine-readable JSON and a readable summary, then gates:

* JX-VGPU-vs-llama.cpp decode and prefill ratios (host-independent, primary).
* Lenient absolute self-regression floors from ``benchmarks/baselines.json``
  (fallback when llama.cpp is unavailable).
* A same-host relative self-regression floor against recorded medians.

Exit codes: 0 = pass, 1 = regression threshold violated, 2 = run/config error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINE = SCRIPT_DIR / "baselines.json"

DEFAULT_PROMPT = "Once upon a time"
DEFAULT_MAX_TOKENS = 48
DEFAULT_CTX = 256
DEFAULT_THREADS = 2
DEFAULT_WARMUP = 1
DEFAULT_RUNS = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_cmd(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def parse_llamacpp_timings(stderr: str) -> dict[str, float | None]:
    prompt_tps: float | None = None
    decode_tps: float | None = None
    load_ms: float | None = None
    prompt_ms: float | None = None

    match = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", stderr)
    if match:
        load_ms = float(match.group(1))
    match = re.search(
        r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*\d+\s*tokens[^\n]*?"
        r"([0-9.]+)\s*tokens per second",
        stderr,
    )
    if match:
        prompt_ms = float(match.group(1))
        prompt_tps = float(match.group(2))
    match = re.search(
        r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*\d+\s*runs[^\n]*?"
        r"([0-9.]+)\s*tokens per second",
        stderr,
    )
    if match:
        decode_tps = float(match.group(2))

    return {
        "load_ms": load_ms,
        "prompt_ms": prompt_ms,
        "prefill_tokens_per_sec": prompt_tps,
        "decode_tokens_per_sec": decode_tps,
    }


def host_profile(host_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "os": host_info.get("os"),
        "architecture": host_info.get("architecture"),
        "cpu_model": host_info.get("cpu_model"),
        "logical_cores": host_info.get("logical_cores"),
        "physical_cores": host_info.get("physical_cores"),
        "best_simd": host_info.get("best_simd"),
    }


def measure_jxvgpu(jxvgpu: Path, model: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    start = time.monotonic()
    proc = run_cmd(
        [
            str(jxvgpu),
            "--json",
            "infer",
            "--model",
            str(model),
            "--prompt",
            cfg["prompt"],
            "--max-tokens",
            str(cfg["max_tokens"]),
            "--temperature",
            "0.0",
            "--ctx",
            str(cfg["ctx"]),
            "--threads",
            str(cfg["threads"]),
        ]
    )
    wall_ms = (time.monotonic() - start) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"jxvgpu infer failed ({proc.returncode}): {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    raw = data["output"]["raw"]
    return {
        "selected_isa": data.get("selected_isa"),
        "prefill_tokens_per_sec": float(raw["prefill_tokens_per_sec"]),
        "decode_tokens_per_sec": float(raw["decode_tokens_per_sec"]),
        "ttft_ms": float(raw["prefill_latency_us"]) / 1000.0,
        "load_ms": float(data["load_time_ms"]),
        "wall_ms": wall_ms,
        "generated_tokens": len(raw["generated_tokens"]),
        "generated_text": data["output"]["generated_text"],
    }


def measure_llamacpp(
    llama_completion: Path, model: Path, cfg: dict[str, Any]
) -> dict[str, Any]:
    start = time.monotonic()
    proc = run_cmd(
        [
            str(llama_completion),
            "-m",
            str(model),
            "-p",
            cfg["prompt"],
            "-n",
            str(cfg["max_tokens"]),
            "--temp",
            "0",
            "-c",
            str(cfg["ctx"]),
            "-t",
            str(cfg["threads"]),
            "-no-cnv",
            "--no-display-prompt",
        ]
    )
    wall_ms = (time.monotonic() - start) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-completion failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    timings = parse_llamacpp_timings(proc.stderr)
    if timings["decode_tokens_per_sec"] is None:
        raise RuntimeError(
            "could not parse llama.cpp eval time from stderr; refusing to gate on missing data"
        )
    if timings["prefill_tokens_per_sec"] is None:
        raise RuntimeError("could not parse llama.cpp prompt eval time from stderr")
    return {
        "prefill_tokens_per_sec": timings["prefill_tokens_per_sec"],
        "decode_tokens_per_sec": timings["decode_tokens_per_sec"],
        "ttft_ms": timings["prompt_ms"],
        "load_ms": timings["load_ms"],
        "wall_ms": wall_ms,
        "generated_text": proc.stdout.strip(),
    }


def median_of(iterations: list[dict[str, Any]], who: str, key: str) -> float | None:
    values = [
        float(item[who][key])
        for item in iterations
        if item.get(who) and item[who].get(key) is not None
    ]
    return statistics.median(values) if values else None


def spread_of(iterations: list[dict[str, Any]], who: str, key: str) -> dict[str, float] | None:
    values = [
        float(item[who][key])
        for item in iterations
        if item.get(who) and item[who].get(key) is not None
    ]
    if not values:
        return None
    return {"min": min(values), "max": max(values)}


def paired_ratios(
    iterations: list[dict[str, Any]], key: str
) -> list[float]:
    ratios: list[float] = []
    for item in iterations:
        jx = item.get("jxvgpu")
        llama = item.get("llamacpp")
        if jx and llama and llama[key] > 0:
            ratios.append(float(jx[key]) / float(llama[key]))
    return ratios


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    observed: float | None,
    threshold: float,
    detail: str,
) -> None:
    if observed is None:
        checks.append(
            {
                "name": name,
                "status": "fail",
                "observed": None,
                "threshold": threshold,
                "detail": detail,
            }
        )
        return
    checks.append(
        {
            "name": name,
            "status": "pass" if observed >= threshold else "fail",
            "observed": round(observed, 4),
            "threshold": threshold,
            "detail": detail,
        }
    )


def skip_check(checks: list[dict[str, Any]], name: str, reason: str) -> None:
    checks.append({"name": name, "status": "skipped", "detail": reason})


def benchmark_model(
    jxvgpu: Path,
    model: Path,
    llama_completion: Path | None,
    cfg: dict[str, Any],
    baseline: dict[str, Any],
    host_info: dict[str, Any],
) -> dict[str, Any]:
    model_sha = sha256_file(model)
    entry = baseline.get("models", {}).get(model.name, {})
    thresholds: dict[str, Any] = dict(baseline.get("default_thresholds", {}))
    thresholds.update(entry.get("thresholds", {}))

    jx_warmup = measure_jxvgpu(jxvgpu, model, cfg)
    llama_warmup = (
        measure_llamacpp(llama_completion, model, cfg) if llama_completion else None
    )

    iterations: list[dict[str, Any]] = []
    for index in range(cfg["runs"]):
        if llama_completion is None:
            order = ["jxvgpu"]
        elif index % 2 == 0:
            order = ["jxvgpu", "llamacpp"]
        else:
            order = ["llamacpp", "jxvgpu"]
        record: dict[str, Any] = {"iteration": index + 1, "order": order}
        for who in order:
            if who == "jxvgpu":
                record["jxvgpu"] = measure_jxvgpu(jxvgpu, model, cfg)
            else:
                record["llamacpp"] = measure_llamacpp(llama_completion, model, cfg)
        iterations.append(record)

    jx_decode = median_of(iterations, "jxvgpu", "decode_tokens_per_sec")
    jx_prefill = median_of(iterations, "jxvgpu", "prefill_tokens_per_sec")
    jx_ttft = median_of(iterations, "jxvgpu", "ttft_ms")
    llama_decode = (
        median_of(iterations, "llamacpp", "decode_tokens_per_sec")
        if llama_completion
        else None
    )
    llama_prefill = (
        median_of(iterations, "llamacpp", "prefill_tokens_per_sec")
        if llama_completion
        else None
    )
    llama_ttft = (
        median_of(iterations, "llamacpp", "ttft_ms") if llama_completion else None
    )

    decode_ratio_pairs = paired_ratios(iterations, "decode_tokens_per_sec")
    prefill_ratio_pairs = paired_ratios(iterations, "prefill_tokens_per_sec")
    decode_ratio = statistics.median(decode_ratio_pairs) if decode_ratio_pairs else None
    prefill_ratio = (
        statistics.median(prefill_ratio_pairs) if prefill_ratio_pairs else None
    )

    checks: list[dict[str, Any]] = []
    min_jx_decode = thresholds.get("min_decode_tokens_per_sec")
    if min_jx_decode is not None:
        add_check(
            checks,
            "jx_decode_self_regression_floor",
            jx_decode,
            float(min_jx_decode),
            "absolute JX-VGPU decode floor (fallback when llama.cpp is unavailable)",
        )
    else:
        skip_check(checks, "jx_decode_self_regression_floor", "no threshold configured")

    min_jx_prefill = thresholds.get("min_prefill_tokens_per_sec")
    if min_jx_prefill is not None:
        add_check(
            checks,
            "jx_prefill_self_regression_floor",
            jx_prefill,
            float(min_jx_prefill),
            "absolute JX-VGPU prefill floor (fallback when llama.cpp is unavailable)",
        )
    else:
        skip_check(checks, "jx_prefill_self_regression_floor", "no threshold configured")

    if llama_completion is not None:
        min_ratio = thresholds.get("min_decode_ratio_vs_llamacpp")
        if min_ratio is not None:
            add_check(
                checks,
                "decode_ratio_vs_llamacpp",
                decode_ratio,
                float(min_ratio),
                "median of paired JXGPU/llama.cpp decode throughput ratios",
            )
        else:
            skip_check(checks, "decode_ratio_vs_llamacpp", "no threshold configured")

        min_prefill_ratio = thresholds.get("min_prefill_ratio_vs_llamacpp")
        if min_prefill_ratio is not None:
            add_check(
                checks,
                "prefill_ratio_vs_llamacpp",
                prefill_ratio,
                float(min_prefill_ratio),
                "median of paired JXGPU/llama.cpp prefill throughput ratios",
            )
        else:
            skip_check(
                checks, "prefill_ratio_vs_llamacpp", "no threshold configured"
            )
    else:
        skip_check(
            checks,
            "decode_ratio_vs_llamacpp",
            "llama-completion not provided; using recorded-baseline floors",
        )
        skip_check(
            checks,
            "prefill_ratio_vs_llamacpp",
            "llama-completion not provided; using recorded-baseline floors",
        )

    current_host = host_profile(host_info)
    recorded = entry.get("recorded")
    recorded_delta: dict[str, Any] | None = None
    if recorded:
        rec_decode = recorded.get("jx_decode_tokens_per_sec")
        rec_prefill = recorded.get("jx_prefill_tokens_per_sec")
        recorded_delta = {}
        if rec_decode:
            recorded_delta["jx_decode_pct"] = round(
                (jx_decode / rec_decode - 1.0) * 100.0, 2
            )
        if rec_prefill:
            recorded_delta["jx_prefill_pct"] = round(
                (jx_prefill / rec_prefill - 1.0) * 100.0, 2
            )
        fraction = thresholds.get("self_regression_fraction")
        if fraction is not None and rec_decode and recorded.get("host_profile") == current_host:
            add_check(
                checks,
                "jx_decode_same_host_self_regression",
                jx_decode,
                float(rec_decode) * float(fraction),
                f"same-host recorded median {rec_decode:.2f} tok/s x {fraction}",
            )
        elif fraction is not None:
            skip_check(
                checks,
                "jx_decode_same_host_self_regression",
                "recorded baseline was captured on a different host profile",
            )

    parity = {
        "tokenizer_token_id_match": None,
        "greedy_text_match": None,
    }
    if llama_completion is not None:
        inline = iterations[0]
        parity["greedy_text_match"] = (
            inline["jxvgpu"]["generated_text"].strip()
            == inline["llamacpp"]["generated_text"].strip()
        )

    passed = all(check["status"] != "fail" for check in checks)

    result = {
        "model_filename": model.name,
        "model_sha256": model_sha,
        "selected_isa": jx_warmup.get("selected_isa"),
        "iterations": iterations,
        "medians": {
            "jx_decode_tokens_per_sec": round(jx_decode, 4),
            "jx_prefill_tokens_per_sec": round(jx_prefill, 4),
            "jx_ttft_ms": round(jx_ttft, 4) if jx_ttft is not None else None,
            "llamacpp_decode_tokens_per_sec": (
                round(llama_decode, 4) if llama_decode is not None else None
            ),
            "llamacpp_prefill_tokens_per_sec": (
                round(llama_prefill, 4) if llama_prefill is not None else None
            ),
            "llamacpp_ttft_ms": (
                round(llama_ttft, 4) if llama_ttft is not None else None
            ),
        },
        "spread": {
            "jx_decode_tokens_per_sec": spread_of(
                iterations, "jxvgpu", "decode_tokens_per_sec"
            ),
            "jx_prefill_tokens_per_sec": spread_of(
                iterations, "jxvgpu", "prefill_tokens_per_sec"
            ),
            "llamacpp_decode_tokens_per_sec": (
                spread_of(iterations, "llamacpp", "decode_tokens_per_sec")
                if llama_completion
                else None
            ),
            "llamacpp_prefill_tokens_per_sec": (
                spread_of(iterations, "llamacpp", "prefill_tokens_per_sec")
                if llama_completion
                else None
            ),
        },
        "ratios_vs_llamacpp": {
            "decode_paired_median": (
                round(decode_ratio, 4) if decode_ratio is not None else None
            ),
            "prefill_paired_median": (
                round(prefill_ratio, 4) if prefill_ratio is not None else None
            ),
            "decode_ratio_of_medians": (
                round(jx_decode / llama_decode, 4)
                if llama_decode
                else None
            ),
            "prefill_ratio_of_medians": (
                round(jx_prefill / llama_prefill, 4)
                if llama_prefill
                else None
            ),
        },
        "thresholds": thresholds,
        "recorded_baseline_delta_pct": recorded_delta,
        "parity": parity,
        "checks": checks,
        "passed": passed,
        "warmup": {
            "jx_decode_tokens_per_sec": round(
                jx_warmup["decode_tokens_per_sec"], 4
            ),
            "llamacpp_decode_tokens_per_sec": (
                round(llama_warmup["decode_tokens_per_sec"], 4)
                if llama_warmup
                else None
            ),
        },
    }
    return result


def render_summary(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "# JX-VGPU Benchmark Regression Guard",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **JX-VGPU:** `{report['environment']['jxvgpu_version']}` "
        f"(`{report['host'].get('cpu_model')}`, {report['host'].get('logical_cores')} logical cores, "
        f"`{report['host'].get('best_simd')}`)",
        f"- **llama.cpp:** "
        + (
                    f"`{report['environment']['llamacpp_version']}` (`{report['environment']['llamacpp_binary']}`)"
            if report["environment"].get("llamacpp_version")
            else "not available (self-regression floors only)"
        ),
        f"- **Config:** prompt=`{cfg['prompt']}`, max_tokens={cfg['max_tokens']}, "
        f"ctx={cfg['ctx']}, threads={cfg['threads']}, warmup={cfg['warmup']}, runs={cfg['runs']}",
        "",
        "## Results",
        "",
        "| Model | JX Decode (tok/s) | llama Decode (tok/s) | Decode Ratio | Threshold | JX Prefill (tok/s) | llama Prefill (tok/s) | Prefill Ratio | Threshold | Result |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for model in report["models"]:
        med = model["medians"]
        ratios = model["ratios_vs_llamacpp"]
        th = model["thresholds"]

        def fmt(value: float | None) -> str:
            return f"{value:.2f}" if value is not None else "N/A"

        decode_ratio = ratios["decode_paired_median"]
        prefill_ratio = ratios["prefill_paired_median"]
        decode_ratio_str = f"{decode_ratio:.2f}x" if decode_ratio is not None else "N/A"
        prefill_ratio_str = (
            f"{prefill_ratio:.2f}x" if prefill_ratio is not None else "N/A"
        )
        decode_threshold = th.get("min_decode_ratio_vs_llamacpp")
        prefill_threshold = th.get("min_prefill_ratio_vs_llamacpp")
        lines.append(
            f"| `{model['model_filename']}` | {fmt(med['jx_decode_tokens_per_sec'])} | "
            f"{fmt(med['llamacpp_decode_tokens_per_sec'])} | "
            f"{decode_ratio_str} | "
            f"{'>= ' + fmt(decode_threshold) + 'x' if decode_threshold is not None else 'n/a'} | "
            f"{fmt(med['jx_prefill_tokens_per_sec'])} | "
            f"{fmt(med['llamacpp_prefill_tokens_per_sec'])} | "
            f"{prefill_ratio_str} | "
            f"{'>= ' + fmt(prefill_threshold) + 'x' if prefill_threshold is not None else 'n/a'} | "
            f"{'PASS' if model['passed'] else 'FAIL'} |"
        )

    lines.extend(["", "## Checks", ""])
    for model in report["models"]:
        lines.append(f"### `{model['model_filename']}`")
        lines.append("")
        lines.append(
            f"SHA-256: `{model['model_sha256']}`; spread (JX decode): "
            f"{model['spread']['jx_decode_tokens_per_sec']}"
        )
        lines.append("")
        for check in model["checks"]:
            status = check["status"].upper()
            if status == "SKIPPED":
                lines.append(f"- **SKIP** `{check['name']}` — {check.get('detail', '')}")
                continue
            observed = check.get("observed")
            observed_str = f"{observed:.2f}" if observed is not None else "N/A"
            lines.append(
                f"- **{status}** `{check['name']}`: observed `{observed_str}` vs "
                f"threshold `{check['threshold']:.2f}` — {check.get('detail', '')}"
            )
        if model.get("recorded_baseline_delta_pct"):
            lines.append(
                f"- Recorded baseline delta: `{json.dumps(model['recorded_baseline_delta_pct'])}`"
            )
        lines.append("")

    lines.append(f"**OVERALL: {'PASS' if report['passed'] else 'FAIL'}**")
    return "\n".join(lines) + "\n"


def update_baseline_file(
    baseline_path: Path,
    report: dict[str, Any],
) -> None:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline.setdefault("schema_version", 1)
    baseline.setdefault("models", {})
    default_thresholds = baseline.get("default_thresholds", {})
    for model in report["models"]:
        entry = baseline["models"].setdefault(model["model_filename"], {})
        entry.setdefault("thresholds", dict(default_thresholds))
        entry["sha256"] = model["model_sha256"]
        med = model["medians"]
        entry["recorded"] = {
            "recorded_utc": report["generated_utc"],
            "host_profile": host_profile(report["host"]),
            "jx_decode_tokens_per_sec": med["jx_decode_tokens_per_sec"],
            "jx_prefill_tokens_per_sec": med["jx_prefill_tokens_per_sec"],
            "llamacpp_decode_tokens_per_sec": med[
                "llamacpp_decode_tokens_per_sec"
            ],
            "llamacpp_prefill_tokens_per_sec": med[
                "llamacpp_prefill_tokens_per_sec"
            ],
            "decode_ratio_vs_llamacpp": model["ratios_vs_llamacpp"][
                "decode_paired_median"
            ],
            "prefill_ratio_vs_llamacpp": model["ratios_vs_llamacpp"][
                "prefill_paired_median"
            ],
            "config": report["config"],
        }
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="JX-VGPU reproducible benchmark regression guard"
    )
    parser.add_argument("--jxvgpu", required=True, type=Path, help="Release jxvgpu binary")
    parser.add_argument(
        "--model",
        required=True,
        action="append",
        type=Path,
        help="GGUF model path (repeatable)",
    )
    parser.add_argument(
        "--llama-completion",
        type=Path,
        default=None,
        help="Optional llama.cpp llama-completion binary for paired ratio gating",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Committed baseline/threshold JSON",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Record observed medians into --baseline (does not change thresholds)",
    )
    args = parser.parse_args()

    if args.runs < 1:
        print("error: --runs must be >= 1", file=sys.stderr)
        return 2
    for model in args.model:
        if not model.exists():
            print(f"error: model not found: {model}", file=sys.stderr)
            return 2
    if not args.jxvgpu.exists():
        print(f"error: jxvgpu binary not found: {args.jxvgpu}", file=sys.stderr)
        return 2
    if args.llama_completion is not None and not args.llama_completion.exists():
        print(
            f"error: llama-completion binary not found: {args.llama_completion}",
            file=sys.stderr,
        )
        return 2
    if not args.baseline.exists():
        print(f"error: baseline file not found: {args.baseline}", file=sys.stderr)
        return 2

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    cfg = {
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "ctx": args.ctx,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
    }

    try:
        info_proc = run_cmd([str(args.jxvgpu), "--json", "info"])
        if info_proc.returncode != 0:
            raise RuntimeError(f"jxvgpu info failed: {info_proc.stderr.strip()}")
        host_info = json.loads(info_proc.stdout)

        llama_version: str | None = None
        if args.llama_completion is not None:
            version_proc = run_cmd([str(args.llama_completion), "--version"])
            llama_version = (version_proc.stdout + version_proc.stderr).strip().splitlines()[
                0
            ]

        model_results = []
        for model in args.model:
            model_results.append(
                benchmark_model(
                    args.jxvgpu,
                    model,
                    args.llama_completion,
                    cfg,
                    baseline,
                    host_info,
                )
            )
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "jxvgpu_binary": str(args.jxvgpu),
            "jxvgpu_version": host_info.get("runtime_version"),
            "llamacpp_binary": (
                str(args.llama_completion) if args.llama_completion else None
            ),
            "llamacpp_version": llama_version,
            "baseline_path": str(args.baseline),
        },
        "host": host_info,
        "config": cfg,
        "models": model_results,
        "passed": all(model["passed"] for model in model_results),
    }

    summary = render_summary(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(summary, encoding="utf-8")
    if args.update_baseline:
        update_baseline_file(args.baseline, report)
    print(summary, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
