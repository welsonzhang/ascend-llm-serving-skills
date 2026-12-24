---
name: npu-llm-serving-auto-benchmark
description: Ascend NPU LLM serving benchmark skill for comparing MindIE, vLLM-Ascend, and SGLang Ascend under the same workload, NPU budget, and latency SLA. Use when tuning or selecting an Ascend deployment command for one model.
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

Add `--print-candidates` to preview commands. Optional `--help-dir` checks flag
names against captured help text without launching servers.

## Skill Scope

Playbook + config/validator toolchain — not a turn-key orchestrator. The
operator launches servers, drives workloads, and writes normalized JSONL rows.

v1 ships `validate_cookbook_configs.py` only. Result schema is documented in
`references/result-schema.md`; normalize/compare scripts are deferred.

## Required Inputs

- model/tokenizer path, enabled frameworks, `npu_model` / `npu_count`, precision
- endpoint shape, dataset scenarios, SLA, search budget, artifact directory
- version manifest: framework version/commit, CANN, container image, `--help` snapshots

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
frameworks only (`mindie`, `vllm_ascend`, `sglang_ascend`). Use
`references/framework-reference.md` as a starting point, then trust local
`--help`. Confirm free NPUs with `npu-smi` before a performance comparison.

### 2. Normalize The Workload

Use one canonical workload for all frameworks. Default cookbook scenarios are
aligned `chat` / `summarization` length pairs — not a cartesian product.

Every candidate sequence limit must cover `max(input_len + output_len)`.

### 3. Search

Default Tier 2, `baseline_first_bounded_product`, max 8 candidates per
framework. Single-card baselines use TP/parallel size 1.

### 4. Run and Record

Operator launches each candidate, warms up, benchmarks, and writes one JSONL
row per candidate/scenario using `references/result-schema.md` field names
(`npu_model`, `npu_count`, `cann_version`).

### 5. Select Winner

Only after requested frameworks have been searched. Caller-supplied framework
lists must not silently gain extra stacks. Omitted stacks stay **user-excluded**,
not unsupported. A disabled section uses `enabled: false` with
`support_status: user_excluded`.

## References

- `references/framework-reference.md`
- `references/result-schema.md`
- `configs/cookbook-npu/README.md`