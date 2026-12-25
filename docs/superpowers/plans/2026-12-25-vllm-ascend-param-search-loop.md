# vLLM-Ascend Parameter Search Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a Qwen3.5-9B cookbook plus a runnable vLLM-Ascend search loop (smoke then cookbook phases) that restarts serve per candidate, benches at fixed c=16, writes JSONL, and picks the SLA winner.

**Architecture:** Reuse `validate_cookbook_configs.py --print-candidates` for the server grid. Add `parse_bench_and_judge.py` for metrics/SLA/JSONL/summary. Drive lifecycle with `run_vllm_search.sh` on Kunlun (`MODEL_PATH` override). MindIE/SGLang stay `user_excluded` in the new cookbook.

**Tech Stack:** Python 3.11+, PyYAML, unittest, bash, existing vLLM Ascend CLI (`vllm serve` / `vllm bench serve`).

## Global Constraints

- Spec: `docs/superpowers/specs/2026-12-25-vllm-ascend-param-search-loop-design.md`
- Skill root: `skills/npu-llm-serving-auto-benchmark/`
- SLA (exact): `max_p50_ttft_ms: 1500`, `max_p50_tpot_ms: 40`, `min_success_rate: 0.99`
- Search axes (exact): `max_num_seqs` × `max_num_batched_tokens` only
- Client (exact): `max-concurrency=16`, `num-prompts=160`
- Phases: `smoke` (512/64 random) then `cookbook` (openai-chat chat ~1000→1000 first)
- Winner: among `sla.passed`, highest `metrics.output_token_throughput`
- Do not add fairness/memory keys to `search_space`
- JSONL must follow `references/result-schema.md` (`framework: vllm_ascend`)
- Offline tests must pass without Ascend hardware; Kunlun run is a manual/Computer Use step after Task 3

---

## File Structure

| Path | Responsibility |
| --- | --- |
| `configs/cookbook-npu/qwen3.5-9b.yaml` | Declared search + SLA for Qwen3.5-9B / 910B / vLLM-only |
| `scripts/parse_bench_and_judge.py` | Parse bench log → metrics; judge SLA; append JSONL; print summary |
| `scripts/run_vllm_search.sh` | Candidate loop: stop/start serve, wait ready, bench, call judge |
| `tests/test_parse_bench_and_judge.py` | Unit tests for parse/judge/resume/summary |
| `tests/test_npu_llm_serving_cookbook_configs.py` | Extend acceptance for new cookbook |
| `SKILL.md`, `configs/cookbook-npu/README.md`, `README.md` | Document search-loop invoke |

---

### Task 1: Qwen3.5-9B cookbook YAML + offline acceptance

**Files:**
- Create: `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml`
- Modify: `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/README.md`
- Modify: `tests/test_npu_llm_serving_cookbook_configs.py` (only if cookbooks are enumerated by name; otherwise glob already covers `*.yaml`)

**Interfaces:**
- Consumes: existing validator rules (`schema_version: 1`, `source.kind: npu_llm_serving_cookbook`, SLA under `benchmark.sla`, `user_excluded` for disabled frameworks)
- Produces: cookbook path used by Task 3 as `COOKBOOK=.../qwen3.5-9b.yaml`; offline `vllm serve …` candidate strings with HF model id `Qwen/Qwen3.5-9B` (Kunlun substitutes path via env in Task 3)

- [ ] **Step 1: Write the cookbook**

Create `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml` modeled on `qwen2.5-7b-instruct.yaml` with these differences:

```yaml
schema_version: 1
source:
  kind: npu_llm_serving_cookbook
  source_recipe_file: qwen3.5-9b.yaml
  translation: Ascend 910B single-card vLLM-Ascend search for Qwen3.5-9B (Kunlun).
model:
  name: Qwen/Qwen3.5-9B
  tokenizer: Qwen/Qwen3.5-9B
  precision: bfloat16
  quantization: model default
hardware:
  npu_model: ascend910b
  npu_count: 1
  multi_node: false
dataset:
  kind: random
  num_prompts: 160
  scenario_names:
  - chat
  - summarization
  input_len:
  - 1000
  - 8000
  output_len:
  - 1000
  - 1000
benchmark:
  endpoint: /v1/chat/completions
  backend: openai-chat
  tokenizer: Qwen/Qwen3.5-9B
  max_concurrency:
  - 16
  extra_request_body:
    temperature: 0.0
  qps:
    lower: 0.25
    upper: 4.0
    tolerance: 0.1
  sla:
    max_p50_ttft_ms: 1500
    max_p50_tpot_ms: 40
    min_success_rate: 0.99
  output_dir: ./auto_benchmark_results/cookbook-npu/qwen3.5-9b
search:
  tier: 2
  max_candidates_per_framework: 8
  candidate_generation: baseline_first_bounded_product
  resume: true
frameworks:
  mindie:
    enabled: false
    support_status: user_excluded
    server_command: mindie_llm_server
    config_file: /usr/local/Ascend/mindie/latest/mindie-service/conf/config.json
    base_server_flags:
      model_name: Qwen/Qwen3.5-9B
      model_weight_path: Qwen/Qwen3.5-9B
      world_size: 1
      npu_device_ids: [[0]]
      max_seq_len: 12288
      max_input_token_len: 8192
      truncation: false
      max_iter_times: 1024
      max_prefill_tokens: 8192
      max_prefill_batch_size: 8
      max_batch_size: 8
      trust_remote_code: false
    search_space: {}
  vllm_ascend:
    enabled: true
    server_command: vllm serve
    base_server_flags:
      tensor_parallel_size: 1
      max_model_len: 12288
      dtype: bfloat16
      max_num_seqs: 64
      max_num_batched_tokens: 4096
      enable_prefix_caching: true
    search_space:
      max_num_seqs:
      - 32
      - 64
      - 128
      max_num_batched_tokens:
      - 4096
      - 8192
  sglang_ascend:
    enabled: false
    support_status: user_excluded
    server_command: python -m sglang.launch_server
    base_server_flags:
      model_path: Qwen/Qwen3.5-9B
      device: npu
      attention_backend: ascend
      tp_size: 1
      context_length: 12288
      mem_fraction_static: 0.8
      dtype: bfloat16
      max_running_requests: 32
    search_space: {}
```

Disabled frameworks still need the same required keys the validator expects for excluded stacks (mirror `test_disabled_framework_user_excluded_validates` fixtures / existing cookbooks’ disabled shape). If validation errors on empty `search_space`, copy a minimal valid `search_space` from an enabled stack but keep `enabled: false`.

- [ ] **Step 2: Validate offline**

Run:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml
```

Expected: exit 0; only `vllm_ascend` candidates printed; first candidate includes `--max-num-seqs 64 --max-num-batched-tokens 4096`; six candidates (baseline + product).

- [ ] **Step 3: Unit tests + README one-liner**

Run:

```bash
python -m unittest discover -s tests
```

Expected: PASS (glob already picks up new YAML). Add a bullet to `configs/cookbook-npu/README.md` listing `qwen3.5-9b.yaml`.

- [ ] **Step 4: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/README.md
git commit -m "$(cat <<'EOF'
Add Qwen3.5-9B Ascend cookbook for vLLM search.

EOF
)"
```

---

### Task 2: Bench parse + SLA judge (TDD)

**Files:**
- Create: `skills/npu-llm-serving-auto-benchmark/scripts/parse_bench_and_judge.py`
- Create: `tests/test_parse_bench_and_judge.py`

**Interfaces:**
- Consumes: raw `vllm bench serve` log text; SLA dict with keys `max_p50_ttft_ms`, `max_p50_tpot_ms`, `min_success_rate`
- Produces:
  - `parse_bench_log(text: str) -> dict` with at least: `successful_requests` (float|None), `benchmark_duration_s`, `request_throughput`, `output_token_throughput`, `total_token_throughput`, `mean_ttft_ms`, `p50_ttft_ms` (from Median TTFT), `p99_ttft_ms`, `mean_tpot_ms`, `p50_tpot_ms`, `p99_tpot_ms`, `mean_itl_ms`, `p50_itl_ms`, `p99_itl_ms`
  - `judge_sla(metrics: dict, sla: dict, num_prompts: int) -> tuple[bool, float]` → `(passed, success_rate)` where `success_rate = successful_requests/num_prompts` (0.0 if missing)
  - `append_result_row(path: Path, row: dict) -> None` (JSONL append)
  - `summarize(rows: list[dict]) -> dict` with keys `passers` (list), `winner` (row|None), `closest` (row|None)
  - CLI: `python parse_bench_and_judge.py --bench-log FILE --results-jsonl FILE --candidate-id ID --phase smoke|cookbook --sla-json '{...}' --num-prompts 160 --status ok|boot_failed|bench_failed|timeout [--failure-reason TEXT] [--server-command CMD] [--benchmark-command CMD] [--summarize-only]`

Map vLLM log labels:

| Log substring | metrics key |
| --- | --- |
| `Successful requests` | `successful_requests` |
| `Benchmark duration (s)` | `benchmark_duration_s` |
| `Request throughput (req/s)` | `request_throughput` |
| `Output token throughput (tok/s)` | `output_token_throughput` |
| `Total Token throughput (tok/s)` | `total_token_throughput` |
| `Mean TTFT (ms)` | `mean_ttft_ms` |
| `Median TTFT (ms)` | `p50_ttft_ms` |
| `P99 TTFT (ms)` | `p99_ttft_ms` |
| `Mean TPOT (ms)` | `mean_tpot_ms` |
| `Median TPOT (ms)` | `p50_tpot_ms` |
| `P99 TPOT (ms)` | `p99_tpot_ms` |
| `Mean ITL (ms)` | `mean_itl_ms` |
| `Median ITL (ms)` | `p50_itl_ms` |
| `P99 ITL (ms)` | `p99_itl_ms` |

SLA pass requires all of: `p50_ttft_ms <= max_p50_ttft_ms`, `p50_tpot_ms <= max_p50_tpot_ms`, `success_rate >= min_success_rate`. Missing required latency fields ⇒ fail.

`summarize`: `passers` = rows with `status=="ok"` and `sla.passed`; `winner` = max `metrics.output_token_throughput` among passers; `closest` = among non-passers with ok status, minimize sum of positive breaches `(ttft-lim)+` + `(tpot-lim)+` + success shortfall scaled by 1000 (document formula in module docstring).

- [ ] **Step 1: Write failing tests**

`tests/test_parse_bench_and_judge.py`:

```python
import json
import tempfile
import unittest
from pathlib import Path

from skills.npu_llm_serving_auto_benchmark_scripts_loader import load  # see Step 3 import note

# Prefer importing via importlib from file path to avoid package layout issues:
import importlib.util

SPEC = Path("skills/npu-llm-serving-auto-benchmark/scripts/parse_bench_and_judge.py")

def _load():
    spec = importlib.util.spec_from_file_location("parse_bench_and_judge", SPEC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE = """
Successful requests:                     160
Benchmark duration (s):                  232.10
Request throughput (req/s):              0.69
Output token throughput (tok/s):         176.47
Total Token throughput (tok/s):          700.00
Mean TTFT (ms):                          2842.81
Median TTFT (ms):                        2050.95
P99 TTFT (ms):                           8966.88
Mean TPOT (ms):                          79.78
Median TPOT (ms):                        78.63
P99 TPOT (ms):                           109.11
Mean ITL (ms):                           79.78
Median ITL (ms):                         49.38
P99 ITL (ms):                            689.31
"""

SLA = {"max_p50_ttft_ms": 1500, "max_p50_tpot_ms": 40, "min_success_rate": 0.99}


class ParseBenchTests(unittest.TestCase):
    def test_parse_medians_as_p50(self):
        m = _load()
        metrics = m.parse_bench_log(SAMPLE)
        self.assertEqual(metrics["successful_requests"], 160.0)
        self.assertEqual(metrics["p50_ttft_ms"], 2050.95)
        self.assertEqual(metrics["p50_tpot_ms"], 78.63)
        self.assertEqual(metrics["output_token_throughput"], 176.47)

    def test_sla_fails_when_over_limits(self):
        m = _load()
        metrics = m.parse_bench_log(SAMPLE)
        passed, rate = m.judge_sla(metrics, SLA, num_prompts=160)
        self.assertFalse(passed)
        self.assertAlmostEqual(rate, 1.0)

    def test_sla_passes_fast_metrics(self):
        m = _load()
        metrics = {
            "successful_requests": 160.0,
            "p50_ttft_ms": 400.0,
            "p50_tpot_ms": 22.0,
            "output_token_throughput": 200.0,
        }
        passed, rate = m.judge_sla(metrics, SLA, num_prompts=160)
        self.assertTrue(passed)
        self.assertAlmostEqual(rate, 1.0)

    def test_summarize_picks_highest_throughput_passer(self):
        m = _load()
        rows = [
            {"status": "ok", "sla": {"passed": True}, "metrics": {"output_token_throughput": 100.0, "p50_ttft_ms": 1, "p50_tpot_ms": 1}, "candidate_id": "a"},
            {"status": "ok", "sla": {"passed": True}, "metrics": {"output_token_throughput": 200.0, "p50_ttft_ms": 1, "p50_tpot_ms": 1}, "candidate_id": "b"},
            {"status": "ok", "sla": {"passed": False}, "metrics": {"output_token_throughput": 900.0, "p50_ttft_ms": 9000, "p50_tpot_ms": 90}, "candidate_id": "c"},
        ]
        summary = m.summarize(rows, SLA)
        self.assertEqual(summary["winner"]["candidate_id"], "b")
        self.assertEqual(len(summary["passers"]), 2)

    def test_append_jsonl(self):
        m = _load()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "results.jsonl"
            m.append_result_row(path, {"candidate_id": "x", "status": "ok"})
            m.append_result_row(path, {"candidate_id": "y", "status": "failed"})
            lines = path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["candidate_id"], "x")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
python -m unittest tests.test_parse_bench_and_judge -v
```

Expected: FAIL (module missing / import error).

- [ ] **Step 3: Implement `parse_bench_and_judge.py`**

Implement functions and CLI described in Interfaces. Regex: `rf'^{re.escape(label)}\s*:\s*([0-9.]+)'` with `re.M`. For CLI append mode, build a row:

```python
{
  "framework": "vllm_ascend",
  "candidate_id": args.candidate_id,
  "model": os.environ.get("MODEL_NAME", "Qwen/Qwen3.5-9B"),
  "status": args.status,  # map boot_failed/bench_failed/timeout → schema status values: use "failed"/"timeout"/"ok"; put detail in failure_reason
  "measurement_kind": "timing",
  "verification_level": "L3" if args.status == "ok" else "L2",
  "failure_reason": args.failure_reason or "",
  "workload": {
    "kind": "random",
    "scenario": args.phase,
    "max_concurrency": 16,
    "num_prompts": args.num_prompts,
    "input_len": 512 if args.phase == "smoke" else 1000,
    "output_len": 64 if args.phase == "smoke" else 1000,
    "endpoint": "/v1/completions" if args.phase == "smoke" else "/v1/chat/completions",
  },
  "sla": {**sla, "passed": passed},
  "metrics": {**parsed, "success_rate": success_rate},
  "server_command": args.server_command or "",
  "benchmark_command": args.benchmark_command or "",
}
```

Status mapping for schema: `ok`→`ok`; `timeout`→`timeout`; `boot_failed`/`bench_failed`→`failed`.

`--summarize-only`: read JSONL, print human summary (winner / all-failed + closest).

- [ ] **Step 4: Run tests — expect PASS**

```bash
python -m unittest tests.test_parse_bench_and_judge -v
python -m unittest discover -s tests
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/scripts/parse_bench_and_judge.py \
  tests/test_parse_bench_and_judge.py
git commit -m "$(cat <<'EOF'
Add bench log parser and cookbook SLA judge.

EOF
)"
```

---

### Task 3: `run_vllm_search.sh` smoke phase

**Files:**
- Create: `skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh` (executable)

**Interfaces:**
- Consumes: cookbook path; `parse_bench_and_judge.py`; validator `--print-candidates`
- Produces: under `$OUTPUT_ROOT/$PHASE/`: `results.jsonl`, `serve-<id>.log`, `bench-<id>.log`, `pid` file; exit 0 after summary even if no SLA passers

Env / flags (document in script header):

| Var / flag | Default | Meaning |
| --- | --- | --- |
| `--cookbook` | required | path to `qwen3.5-9b.yaml` |
| `--phase` | `smoke` | `smoke` \| `cookbook` |
| `--output-root` | `./auto_benchmark_results/cookbook-npu/qwen3.5-9b` | artifact root |
| `--model-path` | from first `vllm serve` token after rewrite | Kunlun: `/root/work/models/Qwen3.5-9B` |
| `--base-url` | `http://127.0.0.1:8000` | |
| `--resume` | on if cookbook `search.resume` | skip `status=ok` candidate_ids |
| `--dry-run` | off | print commands only |
| `PYTHONPATH` | must include `/vllm-workspace/vllm` on Kunlun | |
| `NO_PROXY` | `127.0.0.1,localhost` | |

Algorithm:

1. `validate_cookbook_configs.py "$COOKBOOK"` (fail fast).  
2. Capture candidates:  
   `python …/validate_cookbook_configs.py --print-candidates "$COOKBOOK" | awk '/^vllm serve/{print}'`  
3. For each serve line, `candidate_id` = `vllm-seqs${seqs}-bat${bat}` parsed from flags (regex `--max-num-seqs ([0-9]+)` and `--max-num-batched-tokens ([0-9]+)`).  
4. If `--model-path` set, replace HF model token in serve command with that path (first non-flag arg after `vllm serve`).  
5. If resume and JSONL has matching `candidate_id` with `status=ok`, skip.  
6. Stop previous server: if `$OUT/vllm.pid` exists, `kill $(cat …)` and wait until `! curl -sf --noproxy '*' $BASE_URL/v1/models`.  
7. Start: `nohup env PYTHONPATH=… NO_PROXY=… $SERVE_CMD --host 127.0.0.1 --port 8000 > serve-$id.log 2>&1 & echo $! > vllm.pid`.  
8. Ready loop: up to 600s, every 5s `curl -sf --noproxy '*' "$BASE_URL/v1/models"`; on timeout call judge with `--status boot_failed` and continue.  
9. Bench smoke:

```bash
vllm bench serve --backend vllm --base-url "$BASE_URL" \
  --model "$SERVED_NAME" --tokenizer "$MODEL_PATH" \
  --dataset-name random --random-input-len 512 --random-output-len 64 \
  --ignore-eos --num-prompts 160 --max-concurrency 16 \
  | tee "bench-$id.log"
```

`SERVED_NAME` default `qwen3.5-9b` (pass `--served-model-name` on serve to match).

10. On bench success: judge `--status ok`; on non-zero: `--status bench_failed`.  
11. After all candidates: `parse_bench_and_judge.py --summarize-only --results-jsonl …`.

Dry-run: steps 6–10 print only.

- [ ] **Step 1: Write the shell script** with `set -euo pipefail`, help text, and the algorithm above.

- [ ] **Step 2: Dry-run locally (no NPU)**

```bash
chmod +x skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh
skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase smoke --dry-run --model-path /root/work/models/Qwen3.5-9B
```

Expected: prints 6 serve commands and matching bench commands; no processes started.

- [ ] **Step 3: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh
git commit -m "$(cat <<'EOF'
Add vLLM Ascend search loop script (smoke/cookbook phases).

EOF
)"
```

- [ ] **Step 4: Kunlun smoke (manual / Computer Use) — evidence gate**

On Kunlun `vllm` env:

```bash
export PYTHONPATH=/vllm-workspace/vllm:$PYTHONPATH
export NO_PROXY=127.0.0.1,localhost
# sync or copy repo scripts + cookbook onto the host
skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook …/qwen3.5-9b.yaml \
  --phase smoke \
  --model-path /root/work/models/Qwen3.5-9B \
  --output-root /root/work/bench-logs/search-smoke
```

Expected: `results.jsonl` has one row per attempted candidate; summary printed; script exits 0. Paste summary into Feishu wiki or keep JSONL path in the PR description. **Do not claim L3 for cookbook SLA if all smoke rows fail SLA** — still valid loop proof.

---

### Task 4: Cookbook phase + docs

**Files:**
- Modify: `skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh` (cookbook bench command branch)
- Modify: `skills/npu-llm-serving-auto-benchmark/SKILL.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: Task 3 script + cookbook `benchmark.backend` / lengths
- Produces: `--phase cookbook` runs:

```bash
vllm bench serve --backend openai-chat --base-url "$BASE_URL" \
  --model "$SERVED_NAME" --tokenizer "$MODEL_PATH" \
  --endpoint /v1/chat/completions \
  --dataset-name random --random-input-len 1000 --random-output-len 1000 \
  --num-prompts 160 --max-concurrency 16 \
  | tee "bench-$id.log"
```

(Ignore-eos optional for chat phase — default off for cookbook.)  
Document that summarization (8000/1000) is a follow-up flag `--scenario summarization`, not required for this task’s done-when.

- [ ] **Step 1: Add cookbook phase branch + `--scenario chat|summarization` (chat default)**

- [ ] **Step 2: Dry-run cookbook phase**

```bash
skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase cookbook --dry-run --model-path /root/work/models/Qwen3.5-9B
```

Expected: bench lines show `openai-chat`, `1000`/`1000`, no smoke lengths.

- [ ] **Step 3: Update SKILL.md + README**

SKILL.md: new subsection **“L3 search loop (vLLM-Ascend)”** with smoke→cookbook order, env vars, resume, pointer to result-schema.  
README.md: short “Search loop” section with the two dry-run commands and Kunlun invoke.

- [ ] **Step 4: Full offline regression**

```bash
python -m unittest discover -s tests
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Expected: PASS / exit 0.

- [ ] **Step 5: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  skills/npu-llm-serving-auto-benchmark/SKILL.md README.md
git commit -m "$(cat <<'EOF'
Document and enable cookbook-phase vLLM search loop.

EOF
)"
```

---

## Spec coverage (self-review)

| Spec requirement | Task |
| --- | --- |
| `qwen3.5-9b.yaml` + user_excluded stacks | Task 1 |
| Server grid max_num_seqs × max_num_batched_tokens, baseline-first ≤8 | Task 1 (YAML) + Task 3 (consume print-candidates) |
| Fixed c=16 / 160 prompts | Task 3–4 |
| Smoke 512/64 then cookbook chat 1000/1000 | Task 3–4 |
| Cookbook SLA + max out_tps among passers | Task 2 |
| JSONL result-schema | Task 2 |
| Boot/bench failure continue + resume | Task 2–3 |
| Ready timeout 10 min / proxy / PYTHONPATH | Task 3 |
| SKILL/README | Task 4 |
| Offline unittest + validator | Tasks 1–2, 4 |
| Kunlun evidence | Task 3 Step 4 |

**Placeholder scan:** none intentional.  
**Type consistency:** `parse_bench_log` / `judge_sla` / `summarize` / `append_result_row` names used uniformly in Task 2–3.

**Resolved open points from spec:** HF id in cookbook + `--model-path` override on Kunlun; cookbook phase chat-only first (`--scenario summarization` optional later).
