---
name: npu-llm-serving-auto-benchmark
description: Use when tuning or selecting an Ascend NPU LLM serving deployment command for one model — compares MindIE, vLLM-Ascend, and SGLang Ascend under the same workload, NPU budget, and latency SLA.
---

# NPU LLM Serving Auto Benchmark

## Overview

Compare MindIE, vLLM-Ascend, and SGLang Ascend for the same model and workload
on Ascend NPU. Config-driven: keep launch-only capacity in `base_server_flags`,
put search knobs in `search_space`, generate a bounded candidate list with the
baseline first, and pick the best SLA-passing candidate after a real run.

Prefer shipped configs in `configs/cookbook-npu/`. Validate before allocating NPUs:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Preview candidates or check flags against captured `--help` text without
launching servers:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml

python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --help-dir ./help-snapshots \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

## Skill Scope

Playbook + config/validator toolchain — not a turn-key orchestrator. The
operator launches servers, drives workloads, and writes normalized JSONL rows.

v1 ships `scripts/validate_cookbook_configs.py` only. Result schema is
documented in `references/result-schema.md`; normalize/compare scripts are
deferred to v1.1+. `references/example-plan.yaml` is a one-off plan skeleton
and is intentionally not cookbook-valid.

## Required Inputs

- model/tokenizer path, enabled frameworks, `npu_model` / `npu_count`, precision
- endpoint shape, dataset scenarios, SLA, search budget, artifact directory
- version manifest: framework version/commit, CANN, container image, `--help` snapshots

## Offline Self-Check

Run this gate before touching hardware:

```bash
python -m unittest discover -s tests
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

The validator checks:

- `schema_version: 1`; `source.kind` is `npu_llm_serving_cookbook`
- only the three Ascend frameworks exist (`mindie`, `vllm_ascend`, `sglang_ascend`)
- `hardware.npu_model`, positive `hardware.npu_count`, `multi_node: false`
- aligned dataset length pairs and scenarios; positive `num_prompts`
- `search.candidate_generation` / `tier` / `max_candidates_per_framework`
- every sequence limit covers `max(input_len + output_len)`
- MindIE `model_name` / SGLang `model_path` match `model.name`
- single-card TP/parallel sizes stay within `npu_count`
- only known framework flags; optional `--help-dir` flag-name drift check
- disabled framework sections carry `support_status: user_excluded`
- SLA keys (deprecated or unknown keys rejected) and `benchmark.output_dir`

## CLI Reference

| Mode | Purpose |
| --- | --- |
| default | Validate configs; exit 1 with one line per error |
| `--print-commands` | Print one baseline command per enabled framework |
| `--print-candidates` | Print the bounded candidate sweep (baseline first) |
| `--help-dir DIR` | Check flag names against captured `--help` files |

`--help-dir` expects files whose names identify the stack, for example
`mindie_help.txt`, `vllm_serve_help.txt`, `sglang_launch_help.txt`. A missing
directory, a missing snapshot for an enabled framework, or a flag absent from
the snapshot fails validation.

## Fairness Rules

Same NPU model and count, weights, tokenizer, precision policy, prompt
distribution, output length, and sampling. Record CANN, driver, image, framework
version, visible NPU ids, launch command, and benchmark command. Keep failed
candidates. Report SLA-passing throughput, not the fastest failing candidate.

If the caller supplies a framework subset, omitted stacks are recorded as
**user-excluded**, not unsupported. Operators disable a stack (for example
after OOM) with per-framework `enabled: false` and
`support_status: user_excluded`. The validator also accepts the legacy alias
`not_verified_at_recorded_head` for disabled sections.

## Workflow

### 1. Preflight

On the target Ascend host/container, capture help and device state for enabled
frameworks only (`mindie`, `vllm_ascend`, `sglang_ascend`):

```bash
mkdir -p help-snapshots
mindie_llm_server --help > help-snapshots/mindie_help.txt 2>&1 || true
vllm serve --help > help-snapshots/vllm_serve_help.txt 2>&1 || true
python -m sglang.launch_server --help > help-snapshots/sglang_launch_help.txt 2>&1 || true
npu-smi info > help-snapshots/npu-smi.txt
```

Use `references/framework-reference.md` as a starting point, then trust local
`--help` and re-run the validator with `--help-dir help-snapshots`. Confirm free
NPUs with `npu-smi` before a performance comparison.

### 2. Normalize The Workload

Use one canonical workload for all frameworks. Default cookbook scenarios are
aligned `chat` / `summarization` length pairs — not a cartesian product.

Every candidate sequence limit must cover `max(input_len + output_len)`.

### 3. Search

Default Tier 2, `baseline_first_bounded_product`, max 8 candidates per
framework. Single-card baselines use TP/parallel size 1. Run
`--print-candidates` to capture the exact launch commands for the runbook.

### 4. Run and Record

Operator launches each candidate, warms up, benchmarks, and writes one JSONL
row per candidate/scenario using `references/result-schema.md` field names
(`npu_model`, `npu_count`, `cann_version`). Keep failed rows.

### 5. Select Winner

Only after requested frameworks have been searched. Caller-supplied framework
lists must not silently gain extra stacks. Omitted stacks stay **user-excluded**,
not unsupported. A disabled section uses `enabled: false` with
`support_status: user_excluded`. Rank with the rule in
`references/result-schema.md`: SLA-passing rows first, then throughput, then
latency, then lower `npu_count`.

## References

- `references/framework-reference.md`
- `references/result-schema.md`
- `references/example-plan.yaml`
- `configs/cookbook-npu/README.md`
