# vLLM-Ascend Parameter Search Loop — Design

Date: 2026-12-25  
Status: pending user review of this file  
Repo: `/Users/admin/github/ascend-llm-serving-skills`  
Related: `docs/superpowers/specs/2026-12-24-ascend-llm-serving-skills-design.md` (v1 offline playbook)

## Goal

Close the gap between cookbook `search_space` (declared, validated offline) and a
**runnable** server-side search on Ascend: generate candidates → restart
`vllm serve` → bench → JSONL → pick winner under cookbook SLA.

Deliver both:

1. A minimal search loop that runs on the Kunlun Ascend 910B env (Qwen3.5-9B).
2. Skill artifacts: Qwen3.5-9B cookbook YAML + scripts/docs wired into
   `npu-llm-serving-auto-benchmark`.

## Decisions (locked)

| Topic | Choice |
| --- | --- |
| Scope this round | C: runnable loop on Kunlun **and** skill scripts/cookbook |
| Optimality | Cookbook SLA, then max Output tok/s among passers |
| SLA keys | `max_p50_ttft_ms: 1500`, `max_p50_tpot_ms: 40`, `min_success_rate: 0.99` |
| Search axes | Server only: `max_num_seqs` × `max_num_batched_tokens` |
| Client concurrency | Fixed **c=16** (`num-prompts = 160`) |
| Workload phases | **C then B**: short smoke first, then cookbook-aligned load |
| Skill packaging | Shell search loop + `qwen3.5-9b.yaml` cookbook |
| Orchestration style | Shell primary; reuse validator `--print-candidates`; small Python judge |
| Frameworks on host | **vLLM-Ascend only** this round; MindIE/SGLang `user_excluded` in new cookbook |

## Non-goals

- Searching client `max-concurrency` in the same loop (defer to a later pass on the winner)
- Putting fairness/memory knobs (`gpu_memory_utilization`, etc.) in `search_space`
- Full MindIE / SGLang orchestration on Kunlun
- Shipping `normalize_serving_result.py` / `compare_benchmark_results.py` (still v1.1+)
- Auto “保存镜像” on the platform

## Architecture

### Layers

1. **Cookbook (declaration)**  
   `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml`  
   - Model/tokenizer paths for Kunlun: `/root/work/models/Qwen3.5-9B` (also document HF-style name for offline validate)  
   - `hardware.npu_model: ascend910b`, `npu_count: 1`  
   - `vllm_ascend.enabled: true`; MindIE/SGLang `enabled: false` + `support_status: user_excluded`  
   - `search_space` same shape as other cookbooks; `search.resume: true`

2. **Search loop (execution)**  
   `skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh`  
   optional `scripts/parse_bench_and_judge.py` for metrics + SLA + JSONL append.

```
validate --print-candidates
    → for each candidate:
         stop serve → start serve (candidate flags) → wait /v1/models
         → vllm bench (fixed c=16) → parse → append JSONL
    → summarize: SLA passers + max out_tps; or “all failed” + closest
```

Computer Use / human only **invokes** the script on Kunlun; logic lives in-repo.

### Boundary

Does not replace the skill’s offline validator. Raises verification toward **L2/L3**
on a named host when the loop completes successfully.

## Candidates and workloads

### Server grid (baseline-first, ≤8)

| Order | max_num_seqs | max_num_batched_tokens | Notes |
| ---: | ---: | ---: | --- |
| 0 | 64 | 4096 | baseline (`base_server_flags`) |
| 1–5 | {32,64,128} × {4096,8192} minus duplicate baseline | product, capped at 8 |

Fixed baseline flags (not in `search_space`): `tensor_parallel_size: 1`,
`dtype: bfloat16`, `enable_prefix_caching: true`.  
`max_model_len`: smoke may use 8192; cookbook phase must cover longest scenario
(e.g. 12288 when summarization 8000+1000 is enabled).

### Client (fixed)

- `max-concurrency=16`
- `num-prompts=160`

### Phase smoke (C)

| Item | Value |
| --- | --- |
| dataset | random |
| input / output | **512 / 64** |
| ignore-eos | yes |
| SLA | same cookbook thresholds (may all fail; still validates the loop) |
| purpose | fast iterate restart → bench → JSONL → summary |

### Phase cookbook (B)

| Item | Value |
| --- | --- |
| backend | `openai-chat` → `/v1/chat/completions` |
| scenarios | chat ~1000→1000 first; optional summarization ~8000→1000 |
| SLA | as locked above |
| winner | among `passed`, highest Output token throughput (tok/s) |

### Artifacts

```
auto_benchmark_results/cookbook-npu/qwen3.5-9b/
  smoke/
    results.jsonl
    serve-<candidate_id>.log
    bench-<candidate_id>.log
  cookbook/
    … same layout …
```

On Kunlun, allow override root e.g. `/root/work/bench-logs/search-<phase>/`.

JSONL rows follow `references/result-schema.md` (`framework: vllm_ascend`,
`verification_level` L2/L3, `passed`, workload + metrics fields).

## Failure handling, restart, timeouts

1. Before start: kill previous `vllm serve` via pid file; wait for port 8000 free (~30s max).  
2. Boot: log to `serve-*.log`; export `PYTHONPATH=/vllm-workspace/vllm` and
   `NO_PROXY=127.0.0.1,localhost` (Kunlun proxy pitfalls).  
3. Ready: poll `GET /v1/models` without proxy; **10 min** timeout →
   `status=boot_failed`, skip bench, continue.  
4. Bench timeout: configurable (defaults ~15 min smoke, ~45 min cookbook chat);
   failure → `status=bench_failed`, still append JSONL.  
5. Missing metric fields ⇒ SLA fail.  
6. `--resume`: skip candidates already `status=ok` in `results.jsonl`.  
7. Single-candidate failure does not abort the sweep.  
8. End summary: passers + best tok/s; if none, list closest by SLA breach.  
9. OOM / NPU busy: scrape serve log keywords into `failure_reason`.

## Skill / docs updates

- `SKILL.md`: document L3 search-loop path, phases, env vars, resume.  
- `configs/cookbook-npu/README.md`: mention `qwen3.5-9b.yaml`.  
- Root `README.md`: one paragraph + example invoke for `run_vllm_search.sh`.  
- Offline gate unchanged: new YAML must pass `validate_cookbook_configs.py`.

## Testing (no NPU required)

- Validator accepts `qwen3.5-9b.yaml`; `--print-candidates` golden/snapshot test.  
- Judge unit tests with synthetic bench log snippets (pass / fail / missing fields).  
- Optional dry-run mode: print commands without starting serve.

## Implementation order (for writing-plans)

1. Add `qwen3.5-9b.yaml` + validator/tests green.  
2. `parse_bench_and_judge.py` + unit tests.  
3. `run_vllm_search.sh` (smoke phase end-to-end on Kunlun).  
4. Cookbook phase flag + chat scenario.  
5. SKILL/README updates; record one real smoke (and if time) cookbook run in Feishu or `results.jsonl`.

## Open points (resolved in plan if needed)

- Exact HF vs local path dual representation for offline CI vs Kunlun.  
- Whether cookbook phase runs summarization in v1 of the loop or chat-only.
