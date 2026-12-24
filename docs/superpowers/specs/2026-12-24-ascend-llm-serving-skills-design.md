# Ascend LLM Serving Skills — Design

Date: 2026-12-24  
Status: approved for implementation planning  
Repo: `/Users/admin/github/ascend-llm-serving-skills`

## Goal

Build a new independent monorepo whose core deliverable is an Ascend NPU–focused migration of the `llm-serving-auto-benchmark` skill from `AI-Infra-Auto-Driven-SKILLS`.

v1 answers: given one model, one single-card Ascend budget, and one workload/SLA, generate and validate bounded serving candidates across MindIE, vLLM-Ascend, and SGLang Ascend — without requiring a live NPU run.

## Decisions (locked)

| Topic | Choice |
| --- | --- |
| Project shape | Standalone Ascend-only skill migration; drop NVIDIA-only content |
| Frameworks (v1) | `mindie`, `vllm_ascend`, `sglang_ascend` |
| Hardware focus | Single-card first; single-host TP; no multi-node search in v1 |
| Cookbook size | Lean: 3 models |
| Repo layout | Small monorepo `ascend-llm-serving-skills`; skill under `skills/` |
| Approach | Contract migration + NPU rewrite (not whole-tree copy; not plugin platform) |
| v1 done-when | Docs + toolchain: SKILL.md, framework reference, validator, cookbooks pass offline validation |

## Non-goals (v1)

- Real server launch, load generation, or result collection automation
- Cross GPU↔NPU fair comparison
- Multi-node / PD-disaggregation search
- Migrating the full NVIDIA `cookbook-llm` set
- Bidirectional sync with `AI-Infra-Auto-Driven-SKILLS`
- Shipping `normalize_serving_result.py` / `compare_benchmark_results.py` (deferred to v1.1+; schema documented only)
- Quantization matrix expansion (W8A8 etc.) as search dimensions

## Architecture

### Repository layout

```
ascend-llm-serving-skills/
├── README.md
├── docs/
│   └── superpowers/
│       ├── specs/          # this design and future specs
│       └── plans/          # implementation plans
├── skills/
│   └── npu-llm-serving-auto-benchmark/
│       ├── SKILL.md
│       ├── configs/cookbook-npu/
│       ├── scripts/
│       └── references/
└── tests/
```

### Skill role

Same role as upstream: **playbook + config/validator toolchain**, not a turn-key orchestrator. The operator still launches servers and runs benchmarks; the skill defines fairness rules, candidate generation, and offline validation.

Upstream reference (read-only inspiration, one-time contract borrow):

`AI-Infra-Auto-Driven-SKILLS/skills/llm-serving-auto-benchmark/`

### Workflow (config-driven)

1. **Preflight (documented)** — capture target-env `--help`, framework versions, CANN, driver, `npu-smi` / device ids.
2. **Normalize workload** — shared dataset scenarios, endpoint shape, SLA.
3. **Search tier** — default Tier 2; `baseline_first_bounded_product`; `npu_count: 1`; TP baseline starts at 1.
4. **Candidate render** — per-framework `base_server_flags` + `search_space` → bounded candidates (baseline first).
5. **Compare (contract reserved)** — result field names and SLA keys documented in v1; normalize/compare scripts deferred.

### Framework keys

| YAML key | Meaning |
| --- | --- |
| `mindie` | MindIE / MindIE-LLM OpenAI-compatible serving |
| `vllm_ascend` | vLLM-Ascend (`vllm serve` + Ascend-specific flags) |
| `sglang_ascend` | SGLang with Ascend/NPU backend |

Caller-controlled enablement: if the caller supplies a framework subset, only those run; omitted stacks are recorded as user-excluded, not unsupported.

### Fairness rules

Same model weights, tokenizer, Ascend device model, NPU count, precision policy, prompt distribution, output length target, and sampling settings. Record CANN version, driver, container image, framework version/commit, visible NPU ids, launch command, and benchmark command. Unknown flags must not be silently passed (validator + optional `--help-dir`).

## Cookbook design

### Seed models

| File | Model | Role |
| --- | --- | --- |
| `qwen2.5-7b-instruct.yaml` | Qwen2.5-7B-Instruct | Primary chat path |
| `llama-3.1-8b-instruct.yaml` | Llama-3.1-8B-Instruct | Second lineage control |
| `qwen2.5-14b-instruct.yaml` | Qwen2.5-14B-Instruct | Heavier single-card stress; all three frameworks ship `enabled: true` with conservative baseline flags; operators may disable per-framework if the target card OOMs |

Default hardware:

- `hardware.npu_model: ascend910b` (overridable in config)
- `hardware.npu_count: 1`
- `hardware.multi_node: false`

### YAML contract (relative to upstream)

Keep:

- `schema_version`, `source`, `model`, `dataset`, `benchmark`, `search`
- `frameworks.<name>.enabled`
- `frameworks.<name>.server_command`
- `frameworks.<name>.base_server_flags`
- `frameworks.<name>.search_space`

Change:

- `hardware.gpu_count` → `npu_count`; add `npu_model`
- Framework blocks only: `mindie`, `vllm_ascend`, `sglang_ascend`
- Source kind: exactly `npu_llm_serving_cookbook` (distinct from upstream `llm_serving_cookbook`)

Default dataset shape (aligned pairs, not cartesian):

- scenarios: `chat`, `summarization`
- example lengths: input `[1000, 8000]`, output `[1000, 1000]`
- every candidate’s sequence limit must cover `max(input_len + output_len)`

Search defaults:

- `tier: 2`
- `candidate_generation: baseline_first_bounded_product`
- `max_candidates_per_framework: 8`
- baseline `tp` / parallel size = 1 on single card
- sweep a small set of high-impact runtime knobs only (framework-native names); do not search memory fractions by default unless a stack requires an explicit safe default in `base_server_flags`

Precision: `auto` / model default; no quantization search matrix in v1.

## Tooling

### v1 required

`skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py`

- Load cookbook YAMLs
- Validate schema, SLA keys, context coverage, bounded candidate generation
- `--print-candidates` / `--print-commands`
- Optional `--help-dir` for flag-name checks against captured help text
- Borrow generation structure from upstream validator; rewrite framework maps and `npu_*` fields
- Do **not** port TensorRT-LLM backend rejection rules, TokenSpeed, or `inspect_sglang_recipes.py`

### v1 deferred (document only)

- `normalize_serving_result.py`
- `compare_benchmark_results.py`
- Full container runbook (optional short stub allowed; not an acceptance gate)

### References (v1)

- `framework-reference.md` — entrypoints and flag families for the three stacks; always re-verify with target `--help`
- `result-schema.md` — SLA keys and result row fields including `npu_model`, `npu_count`, CANN version placeholders
- `example-plan.yaml` — one-off runtime plan skeleton; not required to pass as a cookbook config
- `configs/cookbook-npu/README.md` — how to validate and print candidates

### Tests

- Unit tests for validator behavior
- All three cookbooks must pass `validate_cookbook_configs.py`
- Optional golden/snapshot checks for candidate command shape

## Acceptance criteria (v1)

1. Repo exists at `/Users/admin/github/ascend-llm-serving-skills` with README describing purpose and how to install/use the skill.
2. `skills/npu-llm-serving-auto-benchmark/SKILL.md` documents the Ascend three-stack workflow; no NVIDIA-only deploy paths as first-class flows.
3. Three cookbook YAMLs + validator run offline successfully, including `--print-candidates`.
4. Offline validation does not require Ascend hardware.

## Out-of-scope follow-ups (explicit backlog)

- v1.1: normalize + compare scripts with Ascend metadata
- Operator smoke runbook for single-card Ascend
- Multi-card single-host cookbooks
- Additional models / quantization recipes
- Real smoke validation on a named Ascend host

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Framework CLI flag names drift across CANN/image versions | Treat shipped flags as candidate families; require `--help` / `--help-dir` before real runs |
| One of three stacks cannot serve a seed model | Keep model list small; allow per-framework `enabled: false` with recorded reason |
| Over-porting upstream NVIDIA assumptions | Rewrite SKILL/reference from Ascend vocabulary; reject GPU-only knobs in schema |
| Scope creep into orchestrator | Hard non-goal for v1; validator must not launch servers |

## Implementation notes for planning

Preferred build order:

1. Scaffold monorepo + README
2. Port/adapt result schema + framework reference stubs
3. Implement NPU validator + tests
4. Author three cookbooks until validator green
5. Write Ascend-focused `SKILL.md` wiring the workflow

Spec location for plans: `docs/superpowers/plans/` (created when writing the implementation plan).
