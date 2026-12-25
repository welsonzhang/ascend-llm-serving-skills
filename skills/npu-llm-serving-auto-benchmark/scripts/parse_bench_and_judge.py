#!/usr/bin/env python3
"""Parse vLLM bench serve logs, judge cookbook SLA, and summarize JSONL rows.

Closest-row score (lower is better), among ``status=="ok"`` rows that did not
pass SLA::

    max(0, p50_ttft_ms - max_p50_ttft_ms)
    + max(0, p50_tpot_ms - max_p50_tpot_ms)
    + max(0, min_success_rate - success_rate) * 1000

Missing latency fields count as an infinite breach. Missing success_rate is
treated as 0.0.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

LOG_LABELS: tuple[tuple[str, str], ...] = (
    ("Successful requests", "successful_requests"),
    ("Benchmark duration (s)", "benchmark_duration_s"),
    ("Request throughput (req/s)", "request_throughput"),
    ("Output token throughput (tok/s)", "output_token_throughput"),
    ("Total Token throughput (tok/s)", "total_token_throughput"),
    ("Mean TTFT (ms)", "mean_ttft_ms"),
    ("Median TTFT (ms)", "p50_ttft_ms"),
    ("P99 TTFT (ms)", "p99_ttft_ms"),
    ("Mean TPOT (ms)", "mean_tpot_ms"),
    ("Median TPOT (ms)", "p50_tpot_ms"),
    ("P99 TPOT (ms)", "p99_tpot_ms"),
    ("Mean ITL (ms)", "mean_itl_ms"),
    ("Median ITL (ms)", "p50_itl_ms"),
    ("P99 ITL (ms)", "p99_itl_ms"),
)

STATUS_MAP = {
    "ok": "ok",
    "timeout": "timeout",
    "boot_failed": "failed",
    "bench_failed": "failed",
}

SLA_KEYS = ("max_p50_ttft_ms", "max_p50_tpot_ms", "min_success_rate")


def parse_bench_log(text: str) -> dict:
    metrics: dict[str, float | None] = {}
    for label, key in LOG_LABELS:
        match = re.search(
            rf"^{re.escape(label)}\s*:\s*([0-9.]+)",
            text,
            re.M,
        )
        metrics[key] = float(match.group(1)) if match else None
    return metrics


def judge_sla(metrics: dict, sla: dict, num_prompts: int) -> tuple[bool, float]:
    successful = metrics.get("successful_requests")
    if successful is None or not num_prompts:
        success_rate = 0.0
    else:
        success_rate = float(successful) / float(num_prompts)

    p50_ttft = metrics.get("p50_ttft_ms")
    p50_tpot = metrics.get("p50_tpot_ms")
    if p50_ttft is None or p50_tpot is None:
        return False, success_rate

    passed = (
        float(p50_ttft) <= float(sla["max_p50_ttft_ms"])
        and float(p50_tpot) <= float(sla["max_p50_tpot_ms"])
        and success_rate >= float(sla["min_success_rate"])
    )
    return passed, success_rate


def append_result_row(path: Path, row: dict) -> None:
    path = Path(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _row_success_rate(row: dict) -> float:
    metrics = row.get("metrics") or {}
    rate = metrics.get("success_rate")
    if rate is None:
        return 0.0
    return float(rate)


def _positive_breach(value: Any, limit: Any) -> float:
    if value is None or limit is None:
        return float("inf")
    return max(0.0, float(value) - float(limit))


def _closest_score(row: dict, sla: dict) -> float:
    metrics = row.get("metrics") or {}
    ttft = _positive_breach(metrics.get("p50_ttft_ms"), sla.get("max_p50_ttft_ms"))
    tpot = _positive_breach(metrics.get("p50_tpot_ms"), sla.get("max_p50_tpot_ms"))
    min_rate = sla.get("min_success_rate")
    if min_rate is None:
        success_shortfall = float("inf")
    else:
        success_shortfall = max(0.0, float(min_rate) - _row_success_rate(row)) * 1000.0
    return ttft + tpot + success_shortfall


def summarize(rows: list[dict], sla: dict) -> dict:
    passers = [
        row
        for row in rows
        if row.get("status") == "ok" and (row.get("sla") or {}).get("passed")
    ]
    winner = None
    if passers:
        winner = max(
            passers,
            key=lambda row: float(
                (row.get("metrics") or {}).get("output_token_throughput") or 0.0
            ),
        )

    closest = None
    non_passers = [
        row
        for row in rows
        if row.get("status") == "ok" and not (row.get("sla") or {}).get("passed")
    ]
    if non_passers:
        closest = min(non_passers, key=lambda row: _closest_score(row, sla))

    return {"passers": passers, "winner": winner, "closest": closest}


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _sla_from_args_or_rows(sla_json: str | None, rows: list[dict]) -> dict:
    if sla_json:
        return json.loads(sla_json)
    for row in rows:
        raw = row.get("sla") or {}
        extracted = {key: raw[key] for key in SLA_KEYS if key in raw}
        if len(extracted) == len(SLA_KEYS):
            return extracted
    raise SystemExit("summarize-only requires --sla-json or JSONL rows with SLA keys")


def _print_summary(summary: dict) -> None:
    winner = summary.get("winner")
    closest = summary.get("closest")
    passers = summary.get("passers") or []
    if winner is not None:
        metrics = winner.get("metrics") or {}
        print(
            f"winner: {winner.get('candidate_id')} "
            f"output_token_throughput={metrics.get('output_token_throughput')} "
            f"passers={len(passers)}"
        )
        return
    print("all-failed: no SLA passers")
    if closest is not None:
        metrics = closest.get("metrics") or {}
        print(
            f"closest: {closest.get('candidate_id')} "
            f"p50_ttft_ms={metrics.get('p50_ttft_ms')} "
            f"p50_tpot_ms={metrics.get('p50_tpot_ms')} "
            f"output_token_throughput={metrics.get('output_token_throughput')}"
        )


def _build_row(
    args: argparse.Namespace,
    sla: dict,
    parsed: dict,
    passed: bool,
    success_rate: float,
) -> dict:
    schema_status = STATUS_MAP[args.status]
    phase = args.phase
    scenario = args.scenario or phase
    if args.input_len is not None:
        input_len = args.input_len
    else:
        input_len = 512 if phase == "smoke" else 1000
    if args.output_len is not None:
        output_len = args.output_len
    else:
        output_len = 64 if phase == "smoke" else 1000
    return {
        "framework": "vllm_ascend",
        "candidate_id": args.candidate_id,
        "model": os.environ.get("MODEL_NAME", "Qwen/Qwen3.5-9B"),
        "status": schema_status,
        "measurement_kind": "timing",
        "verification_level": "L3" if args.status == "ok" else "L2",
        "failure_reason": args.failure_reason or "",
        "workload": {
            "kind": "random",
            "scenario": scenario,
            "max_concurrency": 16,
            "num_prompts": args.num_prompts,
            "input_len": input_len,
            "output_len": output_len,
            "endpoint": "/v1/completions" if phase == "smoke" else "/v1/chat/completions",
        },
        "sla": {**sla, "passed": passed},
        "metrics": {**parsed, "success_rate": success_rate},
        "server_command": args.server_command or "",
        "benchmark_command": args.benchmark_command or "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-log")
    parser.add_argument("--results-jsonl", required=True)
    parser.add_argument("--candidate-id")
    parser.add_argument("--phase", choices=("smoke", "cookbook"))
    parser.add_argument("--scenario")
    parser.add_argument("--input-len", type=int)
    parser.add_argument("--output-len", type=int)
    parser.add_argument("--sla-json")
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument(
        "--status",
        choices=("ok", "boot_failed", "bench_failed", "timeout"),
    )
    parser.add_argument("--failure-reason", default="")
    parser.add_argument("--server-command", default="")
    parser.add_argument("--benchmark-command", default="")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)

    results_path = Path(args.results_jsonl)

    if args.summarize_only:
        rows = _load_jsonl(results_path)
        sla = _sla_from_args_or_rows(args.sla_json, rows)
        _print_summary(summarize(rows, sla))
        return 0

    missing = [
        name
        for name, value in (
            ("--candidate-id", args.candidate_id),
            ("--phase", args.phase),
            ("--sla-json", args.sla_json),
            ("--num-prompts", args.num_prompts),
            ("--status", args.status),
        )
        if value is None
    ]
    if missing:
        parser.error("append mode requires " + ", ".join(missing))

    sla = json.loads(args.sla_json)
    log_text = ""
    if args.bench_log:
        log_path = Path(args.bench_log)
        if log_path.exists():
            log_text = log_path.read_text(encoding="utf-8")
        elif args.status == "ok":
            parser.error(f"--bench-log not found: {args.bench_log}")

    parsed = parse_bench_log(log_text)
    passed, success_rate = judge_sla(parsed, sla, num_prompts=args.num_prompts)
    if args.status != "ok":
        passed = False

    append_result_row(
        results_path,
        _build_row(args, sla, parsed, passed, success_rate),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
