# Result Schema

Write one JSON object per candidate, scenario and measurement. Keep failed
candidates in the same file so the final summary explains what was tried.

**v1 scope:** This file is the field-name contract only. `normalize_serving_result.py`
and `compare_benchmark_results.py` for Ascend are deferred to v1.1+; do not assume
those scripts exist in this repo yet.

## SLA Key Convention

One canonical naming across this skill. Config files and normalized result rows
must agree.

| Key | Where | Type |
| --- | --- | --- |
| `max_p50_ttft_ms` | both | float, milliseconds, p50 |
| `max_p50_tpot_ms` | both | float, milliseconds, p50 |
| `max_p50_e2e_ms` | both | float, milliseconds, median whole-request latency |
| `max_p50_itl_ms` | both | float, median observed streaming interval in ms |
| `max_p99_itl_ms` | both | float, 99th percentile observed streaming interval in ms |
| `min_success_rate` | both | float in [0, 1] |
| `passed` | result only | bool; recomputed after the run |

Do not use `max_ttft_ms` or `max_tpot_ms` without the `p50_` prefix; those names
hide whether the target is a mean, median, or tail latency. When replaying archived
result rows, a future comparator may still check tail limits such as
`max_p99_ttft_ms`, `max_p99_tpot_ms` and `max_p99_e2e_ms` against recorded p99
metrics.

The config-level SLA block lives under `benchmark.sla` in Ascend plan and
cookbook configs, including `example-plan.yaml` in this repo. Top-level `sla`
is not part of the Ascend example-plan layout; keep SLA nested under `benchmark`
and use the key names in this table.

## Framework values

Result row `framework` must be one of:

- `mindie`
- `vllm_ascend`
- `sglang_ascend`

## JSONL Row

The values below are illustrative. Replace them with the actual target hardware and
measured values.

```json
{
  "framework": "vllm_ascend",
  "framework_version": "0.6.0",
  "framework_commit": "abcdef0",
  "candidate_id": "vllm-ascend-tp1",
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "status": "ok",
  "measurement_kind": "timing",
  "verification_level": "L2",
  "failure_reason": "",
  "hardware": {
    "npu_model": "ascend910b",
    "npu_count": 1,
    "visible_devices": "0",
    "cann_version": "8.0.0"
  },
  "workload": {
    "kind": "random",
    "scenario": "chat",
    "streaming": true,
    "dataset_path": "",
    "input_len": 1000,
    "output_len": 1000,
    "input_len_p50": 1000,
    "input_len_p95": 1000,
    "output_len_p50": 1000,
    "output_len_p95": 1000,
    "num_prompts": 100,
    "request_rate": null,
    "max_concurrency": 32,
    "endpoint": "/v1/completions"
  },
  "sla": {
    "max_p50_ttft_ms": 1500,
    "max_p50_tpot_ms": 40,
    "min_success_rate": 0.99,
    "passed": true
  },
  "metrics": {
    "request_throughput": 12.5,
    "output_token_throughput": 9800.0,
    "total_token_throughput": 19500.0,
    "p50_ttft_ms": 380.0,
    "mean_ttft_ms": 400.0,
    "p99_ttft_ms": 1200.0,
    "p50_tpot_ms": 22.0,
    "mean_tpot_ms": 24.0,
    "p99_tpot_ms": 65.0,
    "p50_e2e_ms": 5200.0,
    "mean_e2e_ms": 5400.0,
    "p99_e2e_ms": 14000.0,
    "success_rate": 0.995
  },
  "spec_decode": {
    "enabled": false,
    "algorithm": null,
    "num_steps": null,
    "num_draft_tokens": null,
    "mean_accept_length": null,
    "mean_accept_length_source": null,
    "acceptance_rate": null
  },
  "phase_metrics": {
    "pre_scheduler_ms": null,
    "scheduler_ms": null,
    "tokenizer_ms": null,
    "detokenizer_ms": null,
    "queue_ms": null
  },
  "cache": {
    "prefix_cache_enabled": null,
    "prefix_cache_hit_rate": null,
    "kv_cache_tokens": null,
    "kv_cache_utilization": null
  },
  "memory": {
    "npu_memory_utilization": 0.9,
    "kv_cache_dtype": null,
    "cpu_offload_gb": null,
    "npu_resident_weight_gb": null
  },
  "normalization": {
    "same_npu_count": true,
    "same_model_weights": true,
    "same_tokenizer": true,
    "same_endpoint": true,
    "notes": ""
  },
  "server_command": "vllm serve Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 1 ...",
  "benchmark_command": "vllm bench serve --base-url http://127.0.0.1:8000/v1 ...",
  "validated_cli_flags": {
    "server": ["max_model_len", "tensor_parallel_size"],
    "benchmark": ["dataset_name", "num_prompts", "max_concurrency"]
  },
  "artifacts": {
    "server_config": null,
    "server_log": "/bench/vllm/server.log",
    "raw_result": "/bench/vllm/results.jsonl",
    "server_help": "/bench/vllm/help_serve.txt",
    "benchmark_help": "/bench/vllm/help_bench_serve.txt"
  }
}
```

Use `memory.npu_memory_utilization` (and related NPU residency fields) instead of
GPU-only names such as `gpu_memory_utilization` in new Ascend result rows. Downstream
normalize/compare work in v1.1+ may map legacy client exports where stacks still emit
GPU-oriented metric keys.

`input_len` and `output_len` are the representative scenario lengths used for
synthetic workloads or a named bucket. For custom production-like datasets,
also include p50/p95 buckets when available.

Optional blocks (`spec_decode`, `phase_metrics`, `cache`, `memory`, `normalization`)
stay aligned with the upstream skill so a future importer can share logic.

## Status Values

- `ok`: benchmark finished and metrics are trustworthy
- `failed`: command failed for a known non-OOM reason
- `oom`: model or candidate exhausted NPU/host memory
- `timeout`: server or benchmark timed out
- `skipped`: intentionally not run, with a reason in `failure_reason`

## Verification Level

Result rows may include `verification_level` using the skill's evidence ladder:
`L0` (offline validator), `L1` (captured `--help`), `L2` (smoke: server boots,
`/v1/models` responds, one chat request succeeds), or `L3` (full benchmark).
Only report a stack as engine-verified after L2. For MindIE, record the
`config.json` path in `artifacts.server_config`; `server_command` is
`mindie_llm_server` with the overrides already applied.

## Measurement provenance

Use `measurement_kind: "timing"` for the unprofiled workload used to rank
deployments, `"profile"` for a profiler-enabled request and `"smoke"` for a
readiness or correctness probe. Rows without this field follow the legacy
timing convention.

## Ranking Rule (contract)

The default ranking is:

1. `status == "ok"`
2. `sla.passed == true`
3. higher `metrics.request_throughput`
4. higher `metrics.output_token_throughput`
5. lower `metrics.p50_ttft_ms`
6. lower `metrics.p50_tpot_ms`
7. lower `hardware.npu_count`

A future `compare_benchmark_results.py` port will implement this table; v1 documents
the rule only.

Missing metric semantics (for comparators):

- If `metrics.p50_ttft_ms` is absent, fall back to `metrics.mean_ttft_ms`; if both
  are absent, treat TTFT as worst-case for ranking.
- If `metrics.p50_tpot_ms` is absent, fall back to `metrics.mean_tpot_ms`; if both
  are absent, treat TPOT as worst-case for ranking.
- Do not write `0` as a placeholder for "no measurement"; leave the field out or
  set it to `null`.

## Final Report Tables (contract)

When compare tooling ships, the markdown summary should include:

1. **Best Commands By Framework** — one table per framework (`mindie`, `vllm_ascend`,
   `sglang_ascend`).
2. **Cross-Framework Best Comparison** — best command per scenario across the three
   stacks.
3. **Candidates Excluded From Ranking** — failed, skipped, or ineligible rows with
   concrete reasons.
