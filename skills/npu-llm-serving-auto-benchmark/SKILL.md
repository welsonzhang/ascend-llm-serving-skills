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
MindIE 3.x is configured through `conf/config.json` (`config_file` plus
`ModelDeployConfig` / `ScheduleConfig` overrides); vLLM-Ascend and SGLang
Ascend use CLI flags. SGLang Ascend baselines set `--attention-backend ascend`.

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

Playbook + config/validator toolchain. For vLLM-Ascend, `scripts/run_vllm_search.sh`
runs the L3 search loop (smoke, then cookbook chat). MindIE and SGLang Ascend
remain operator-launched. Result schema is documented in
`references/result-schema.md`; normalize/compare scripts are deferred to v1.1+.
`references/example-plan.yaml` is a one-off plan skeleton and is intentionally
not cookbook-valid.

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
- MindIE `config_file`, `model_weight_path`, `world_size`, `npu_device_ids`,
  `max_seq_len`, `max_input_token_len`, `max_iter_times`, `max_prefill_tokens`
  and valid `ScheduleConfig` batch sizes
- SGLang `attention_backend` is set when `device: npu`
- `model.precision` is explicit and matches `dtype` for vLLM/SGLang
- benchmark backend/endpoint pairs agree (`openai-chat` with
  `/v1/chat/completions`, `openai` with `/v1/completions`) and tokenizer matches
- single-card TP/parallel sizes stay within `npu_count`
- fairness-sensitive keys and memory fractions are rejected in `search_space`
- only known framework flags/config keys; optional `--help-dir` flag-name drift check
- disabled framework sections carry `support_status: user_excluded`
- SLA keys (deprecated or unknown keys rejected) and `benchmark.output_dir`

## Verification Levels

Offline validation is not engine verification. Report the highest level reached
for each framework and never claim a higher level than was observed:

| Level | Evidence | What It Proves |
| --- | --- | --- |
| L0 | validator + unit tests | schema and rendered commands only |
| L1 | captured `--help` snapshot | flag names exist in the target image |
| L2 | smoke run on the target host | server boots, `/v1/models` responds, one chat request succeeds |
| L3 | benchmark run | workload metrics and SLA results |

A stack counts as engine-verified only after L2 has passed on a named host.
`--help-dir` snapshots must look like captured CLI help (a `usage:` header);
bare hand-written flag lists are rejected.

## CLI Reference

| Mode | Purpose |
| --- | --- |
| default | Validate configs; exit 1 with one line per error |
| `--print-commands` | Print one baseline per enabled framework (MindIE also prints `config_file` and `config_overrides`) |
| `--print-candidates` | Print the bounded candidate sweep (baseline first; MindIE prints config overrides) |
| `--help-dir DIR` | Check flag names against captured `--help` files |

`--help-dir` expects files whose names identify the stack, for example
`mindie_help.txt`, `vllm_serve_help.txt`, `sglang_launch_help.txt`. A missing
directory, a missing snapshot for an enabled framework, or a flag absent from
the snapshot fails validation. For MindIE, the snapshot check verifies the
server help exists; MindIE config keys are validated against the
`config.json` contract rather than CLI flags.

## L3 search loop (vLLM-Ascend)

Run smoke first, then cookbook chat, against
`configs/cookbook-npu/qwen3.5-9b.yaml`. Smoke uses `--backend vllm` with
random 512/64 and `--ignore-eos`. Cookbook chat uses `--backend openai-chat`,
`--endpoint /v1/chat/completions`, and random 1000/1000. Both phases keep
`--num-prompts 160`, `--max-concurrency 16`, and `--temperature 0`. Bench
wall-clock limits are 15 min (smoke) and 45 min (cookbook); a timeout records
`status=timeout` and the sweep continues. Summarization (8000/1000) is a
follow-up: pass `--scenario summarization` on `--phase cookbook`. Chat is the
default scenario. Summarization writes JSONL under
`$OUTPUT_ROOT/cookbook-summarization/` so resume does not collide with chat.

On Kunlun, set:

```bash
export PYTHONPATH=/vllm-workspace/vllm:$PYTHONPATH
export NO_PROXY=127.0.0.1,localhost
```

`--model-path /root/work/models/Qwen3.5-9B` rewrites the HF id in each
`vllm serve` command. `--served-name` defaults to `qwen3.5-9b`. Resume is on
when cookbook `search.resume` is true: candidates already recorded with
`status=ok` in that phase's `results.jsonl` are skipped. Pass
`--no-resume` to force a full sweep. `--dry-run` prints stop/start/ready/bench
commands and does not start processes or write JSONL.

Dry-run (no NPU):

```bash
skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase smoke --dry-run --model-path /root/work/models/Qwen3.5-9B

skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase cookbook --dry-run --model-path /root/work/models/Qwen3.5-9B
```

Live Kunlun invoke (smoke, then cookbook chat):

```bash
skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase smoke \
  --model-path /root/work/models/Qwen3.5-9B \
  --output-root /root/work/bench-logs/search-smoke

skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase cookbook \
  --model-path /root/work/models/Qwen3.5-9B \
  --output-root /root/work/bench-logs/search-cookbook
```

The loop appends one JSONL row per candidate. Field names follow
`references/result-schema.md`. After the sweep it prints SLA passers and the
highest `output_token_throughput` among them. Boot or bench failure records a
failed row and continues. Do not claim cookbook SLA L3 if every smoke row
fails SLA.

## Fairness Rules

Same NPU model and count, weights, tokenizer, precision policy, prompt
distribution, output length, and sampling. Record CANN, driver, image, framework
version, visible NPU ids, launch command, and benchmark command. Keep failed
candidates. Report SLA-passing throughput, not the fastest failing candidate.

Use one benchmark client for every stack: `vllm bench serve --backend openai-chat`
against `/v1/chat/completions`. Capture its flags with
`vllm bench serve --help=all`; pass the server root as `--base-url` plus
`--endpoint /v1/chat/completions` (the default endpoint is `/v1/completions`),
and `--temperature 0` for greedy decoding. Do not mix `vllm bench serve`,
`sglang` traffic tools, and vendor clients in the final ranking. Use explicit
`bfloat16` (or `float16`) precision: vLLM/SGLang set `--dtype`, and MindIE must
use the same `torch_dtype` in the model config.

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
timeout 120 mindie_llm_server --help > help-snapshots/mindie_help.txt 2>&1 || true
timeout 120 vllm serve --help=all > help-snapshots/vllm_serve_help.txt 2>&1 || true
timeout 120 python -m sglang.launch_server --help > help-snapshots/sglang_launch_help.txt 2>&1 || true
timeout 30 npu-smi info > help-snapshots/npu-smi.txt 2>&1 || true
```

`vllm serve --help` only lists config groups; `--help=all` is required to capture
the actual flags.

Use `references/framework-reference.md` as a starting point, then trust local
`--help` and re-run the validator with `--help-dir help-snapshots`. Confirm free
NPUs with `npu-smi` before a performance comparison. For the benchmark client,
capture `vllm bench serve --help=all` as well.

### 2. Normalize The Workload

Use one canonical workload for all frameworks. Default cookbook scenarios are
aligned `chat` / `summarization` length pairs — not a cartesian product.

Every candidate sequence limit must cover `max(input_len + output_len)`.

### 3. Search

Default Tier 2, `baseline_first_bounded_product`, max 8 candidates per
framework. Single-card baselines use TP/parallel size 1. Run
`--print-candidates` to capture the exact launch commands for the runbook.
For vLLM-Ascend, run `scripts/run_vllm_search.sh` (smoke, then cookbook); see
**L3 search loop**. MindIE and SGLang Ascend stay on the printed candidate
commands. For MindIE, apply the printed `config_overrides` to `config_file` and
start `mindie_llm_server`; do not pass those keys as CLI flags.

### 4. Run and Record

For vLLM-Ascend, `scripts/run_vllm_search.sh` launches, benches, and records
JSONL. For MindIE and SGLang Ascend, the operator launches each candidate,
warms up, benchmarks, and writes one JSONL row per candidate/scenario using
`references/result-schema.md` field names (`npu_model`, `npu_count`,
`cann_version`). Benchmark every stack with the same
`vllm bench serve --backend openai-chat` client, `--base-url` server root,
`--endpoint /v1/chat/completions`, and `--temperature 0`. Keep failed rows.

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
