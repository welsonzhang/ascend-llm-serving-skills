# NPU LLM Serving Auto Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scaffold `ascend-llm-serving-skills` and ship an offline-validatable Ascend NPU skill that compares MindIE, vLLM-Ascend, and SGLang Ascend for three single-card cookbooks.

**Architecture:** Contract-migrate the upstream GPU `llm-serving-auto-benchmark` playbook into a lean Ascend-only skill. v1 delivers SKILL.md, framework/result references, a rewritten cookbook validator, three `cookbook-npu` YAMLs, and unittest coverage. No live NPU launch or normalize/compare scripts.

**Tech Stack:** Python 3.11+, PyYAML, unittest, Markdown skill docs, YAML cookbooks.

## Global Constraints

- Repo root: `/Users/admin/github/ascend-llm-serving-skills`
- Skill path: `skills/npu-llm-serving-auto-benchmark/`
- Framework YAML keys (exact): `mindie`, `vllm_ascend`, `sglang_ascend`
- Source kind (exact): `npu_llm_serving_cookbook`
- Hardware defaults: `npu_model: ascend910b`, `npu_count: 1`, `multi_node: false`
- Search: `max_candidates_per_framework: 8`, `candidate_generation: baseline_first_bounded_product`
- Seed cookbooks: `qwen2.5-7b-instruct.yaml`, `llama-3.1-8b-instruct.yaml`, `qwen2.5-14b-instruct.yaml`
- v1 must validate offline with no Ascend hardware
- Do not port TensorRT-LLM, TokenSpeed, NVIDIA cookbooks, `inspect_sglang_recipes.py`, normalize/compare scripts
- Spec: `docs/superpowers/specs/2026-12-24-ascend-llm-serving-skills-design.md`

---

## File Structure

| Path | Responsibility |
| --- | --- |
| `README.md` | Repo purpose, skill install hint, validate command |
| `.gitignore` | Python/cache noise |
| `requirements-dev.txt` | `PyYAML` for local validate/tests |
| `skills/npu-llm-serving-auto-benchmark/SKILL.md` | Ascend three-stack playbook |
| `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml` | Three seed cookbooks |
| `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/README.md` | How to validate/print candidates |
| `skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py` | Load, validate, render candidates |
| `skills/npu-llm-serving-auto-benchmark/references/framework-reference.md` | Entrypoints + flag families |
| `skills/npu-llm-serving-auto-benchmark/references/result-schema.md` | SLA + JSONL row with NPU fields |
| `skills/npu-llm-serving-auto-benchmark/references/example-plan.yaml` | One-off plan skeleton (not cookbook-valid) |
| `tests/test_npu_llm_serving_cookbook_configs.py` | Validator + cookbook acceptance tests |

---

### Task 1: Repo scaffold + result/framework references

**Files:**
- Create: `README.md`
- Create: `.gitignore`
- Create: `requirements-dev.txt`
- Create: `skills/npu-llm-serving-auto-benchmark/references/result-schema.md`
- Create: `skills/npu-llm-serving-auto-benchmark/references/framework-reference.md`
- Create: `skills/npu-llm-serving-auto-benchmark/references/example-plan.yaml`
- Test: manual file presence + markdown content checks in this task's commit review

**Interfaces:**
- Consumes: design spec locked decisions
- Produces: documented SLA keys (`max_p50_ttft_ms`, `max_p50_tpot_ms`, `min_success_rate`, …); hardware field names `npu_model`, `npu_count`, `cann_version`; framework entrypoint strings used by later cookbooks

- [ ] **Step 1: Write scaffold files**

`README.md`:

```markdown
# ascend-llm-serving-skills

Ascend NPU–focused LLM serving skills. The first skill,
`npu-llm-serving-auto-benchmark`, migrates the config-driven auto-benchmark
playbook to MindIE, vLLM-Ascend, and SGLang Ascend for single-card tuning.

## Install (Cursor / Claude skill)

Point your skill loader at:

`skills/npu-llm-serving-auto-benchmark/`

## Offline validate cookbooks

```bash
python -m pip install -r requirements-dev.txt
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

v1 does not launch Ascend servers. Operators still run serving and benchmarks
manually after validating candidate commands.
```

`.gitignore`:

```
__pycache__/
*.py[cod]
.pytest_cache/
.venv/
venv/
.DS_Store
*.egg-info/
.mypy_cache/
.ruff_cache/
```

`requirements-dev.txt`:

```
PyYAML>=6.0
```

- [ ] **Step 2: Write `result-schema.md`**

Create `skills/npu-llm-serving-auto-benchmark/references/result-schema.md` with:

- Same SLA key table as upstream (`max_p50_ttft_ms`, `max_p50_tpot_ms`, `max_p50_e2e_ms`, `max_p50_itl_ms`, `max_p99_itl_ms`, `min_success_rate`, result-only `passed`)
- JSONL example where `hardware` uses:

```json
"hardware": {
  "npu_model": "ascend910b",
  "npu_count": 1,
  "visible_devices": "0",
  "cann_version": "8.0.0"
}
```

- `framework` values: `mindie` | `vllm_ascend` | `sglang_ascend`
- `memory.npu_memory_utilization` instead of GPU-only names where applicable; keep other metric blocks aligned with upstream for later normalize work
- Explicit note: normalize/compare scripts are v1.1+; this file is the contract only

- [ ] **Step 3: Write `framework-reference.md`**

Document these native entry points (flag names are candidate families; re-check with target `--help`):

| Framework | Server | Benchmark |
| --- | --- | --- |
| MindIE | `mindie_llm_server` (OpenAI-compatible; confirm binary on image) | OpenAI-compatible client / `vllm bench serve --backend openai-chat` |
| vLLM-Ascend | `vllm serve` | `vllm bench serve` |
| SGLang Ascend | `python -m sglang.launch_server` with `--device npu` | `python -m sglang.benchmark.server_traffic` or OpenAI-compatible client |

Include short command templates with `tp=1` / `tensor_parallel_size=1`, host/port, and a note to record `ASCEND_RT_VISIBLE_DEVICES` / `npu-smi` outside the command string when needed.

- [ ] **Step 4: Write `example-plan.yaml`**

Minimal non-cookbook skeleton:

```yaml
schema_version: 1
model:
  name: Qwen/Qwen2.5-7B-Instruct
hardware:
  npu_model: ascend910b
  npu_count: 1
  multi_node: false
dataset:
  kind: random
  num_prompts: 20
  scenario_names: [chat]
  input_len: [1000]
  output_len: [1000]
benchmark:
  endpoint: /v1/completions
  backend: openai-compatible
  sla:
    max_p50_ttft_ms: 1500
    max_p50_tpot_ms: 40
    min_success_rate: 0.99
search:
  tier: 1
  max_candidates_per_framework: 3
frameworks:
  vllm_ascend:
    enabled: true
    server_command: vllm serve
```

Do not expect this file to pass the cookbook validator.

- [ ] **Step 5: Commit**

```bash
git add README.md .gitignore requirements-dev.txt \
  skills/npu-llm-serving-auto-benchmark/references/
git commit -m "$(cat <<'EOF'
Add Ascend skill scaffold and NPU reference contracts.

Document result schema and three-stack entrypoints before the validator lands.
EOF
)"
```

---

### Task 2: Validator core (TDD) — load, render, validate schema

**Files:**
- Create: `skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py`
- Create: `tests/test_npu_llm_serving_cookbook_configs.py`
- Test: `tests/test_npu_llm_serving_cookbook_configs.py`

**Interfaces:**
- Consumes: SLA keys and framework names from Task 1 docs
- Produces:
  - `FRAMEWORKS = ("mindie", "vllm_ascend", "sglang_ascend")`
  - `ALLOWED_SOURCE_KINDS = {"npu_llm_serving_cookbook"}`
  - `SEQUENCE_LIMIT_KEY = {"mindie": "max_seq_len", "vllm_ascend": "max_model_len", "sglang_ascend": "context_length"}`
  - `load_yaml(path: Path) -> dict[str, Any]`
  - `render_command(framework: str, config: dict[str, Any], flags: dict[str, Any]) -> str`
  - `validate_config(path: Path, help_flags: dict[str, set[str]] | None = None) -> list[str]`
  - `main() -> None` CLI with `--print-commands`, `--print-candidates`, `--help-dir`

- [ ] **Step 1: Write failing unit tests (no cookbooks yet)**

Create `tests/test_npu_llm_serving_cookbook_configs.py`:

```python
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "skills" / "npu-llm-serving-auto-benchmark"
VALIDATOR = SKILL_ROOT / "scripts" / "validate_cookbook_configs.py"
CONFIG_ROOT = SKILL_ROOT / "configs" / "cookbook-npu"


def load_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_cookbook_configs", VALIDATOR
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def minimal_config(**overrides):
    cfg = {
        "schema_version": 1,
        "source": {
            "kind": "npu_llm_serving_cookbook",
            "source_recipe_file": "fixture.yaml",
        },
        "model": {
            "name": "Qwen/Qwen2.5-7B-Instruct",
            "tokenizer": "Qwen/Qwen2.5-7B-Instruct",
            "precision": "auto",
            "quantization": "model default",
        },
        "hardware": {
            "npu_model": "ascend910b",
            "npu_count": 1,
            "multi_node": False,
        },
        "dataset": {
            "kind": "random",
            "num_prompts": 80,
            "scenario_names": ["chat", "summarization"],
            "input_len": [1000, 8000],
            "output_len": [1000, 1000],
        },
        "benchmark": {
            "endpoint": "/v1/completions",
            "backend": "openai-compatible",
            "tokenizer": "Qwen/Qwen2.5-7B-Instruct",
            "sla": {
                "max_p50_ttft_ms": 1500,
                "max_p50_tpot_ms": 40,
                "min_success_rate": 0.99,
            },
            "output_dir": "./auto_benchmark_results/cookbook-npu/fixture",
        },
        "search": {
            "tier": 2,
            "max_candidates_per_framework": 8,
            "candidate_generation": "baseline_first_bounded_product",
            "resume": True,
        },
        "frameworks": {
            "mindie": {
                "enabled": True,
                "server_command": "mindie_llm_server",
                "base_server_flags": {
                    "model_name": "Qwen/Qwen2.5-7B-Instruct",
                    "npu_device_ids": "0",
                    "max_seq_len": 12288,
                    "max_iter_times": 512,
                },
                "search_space": {
                    "max_batch_size": [8, 16],
                },
            },
            "vllm_ascend": {
                "enabled": True,
                "server_command": "vllm serve",
                "base_server_flags": {
                    "tensor_parallel_size": 1,
                    "max_model_len": 12288,
                    "dtype": "auto",
                    "max_num_seqs": 64,
                },
                "search_space": {
                    "max_num_seqs": [64, 128],
                    "max_num_batched_tokens": [4096, 8192],
                },
            },
            "sglang_ascend": {
                "enabled": True,
                "server_command": "python -m sglang.launch_server",
                "base_server_flags": {
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "device": "npu",
                    "tp_size": 1,
                    "context_length": 12288,
                    "mem_fraction_static": 0.8,
                },
                "search_space": {
                    "max_running_requests": [32, 64],
                    "chunked_prefill_size": [4096, 8192],
                },
            },
        },
    }
    for key, value in overrides.items():
        cfg[key] = value
    return cfg


class NpuValidatorUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_validator()

    def write_tmp(self, config: dict) -> Path:
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False, encoding="utf-8"
        )
        with tmp:
            yaml.safe_dump(config, tmp)
        return Path(tmp.name)

    def test_framework_constants(self) -> None:
        self.assertEqual(
            self.mod.FRAMEWORKS,
            ("mindie", "vllm_ascend", "sglang_ascend"),
        )
        self.assertEqual(
            self.mod.ALLOWED_SOURCE_KINDS, {"npu_llm_serving_cookbook"}
        )

    def test_validate_minimal_config_ok(self) -> None:
        path = self.write_tmp(minimal_config())
        self.assertEqual(self.mod.validate_config(path), [])

    def test_reject_wrong_source_kind(self) -> None:
        cfg = minimal_config()
        cfg["source"]["kind"] = "llm_serving_cookbook"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("source.kind" in e for e in errors))

    def test_reject_short_sequence_limit(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["base_server_flags"]["max_model_len"] = 1000
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("max_model_len" in e for e in errors))

    def test_render_commands_are_framework_native(self) -> None:
        cfg = minimal_config()
        vllm = self.mod.render_command(
            "vllm_ascend", cfg, cfg["frameworks"]["vllm_ascend"]["base_server_flags"]
        )
        self.assertIn("vllm serve Qwen/Qwen2.5-7B-Instruct", vllm)
        self.assertIn("--tensor-parallel-size 1", vllm)

        sgl = self.mod.render_command(
            "sglang_ascend",
            cfg,
            cfg["frameworks"]["sglang_ascend"]["base_server_flags"],
        )
        self.assertIn("--model-path Qwen/Qwen2.5-7B-Instruct", sgl)
        self.assertIn("--device npu", sgl)
        self.assertIn("--tp-size 1", sgl)

        mindie = self.mod.render_command(
            "mindie", cfg, cfg["frameworks"]["mindie"]["base_server_flags"]
        )
        self.assertIn("mindie_llm_server", mindie)
        self.assertIn("--model-name Qwen/Qwen2.5-7B-Instruct", mindie)

    def test_reject_unknown_flag(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["base_server_flags"]["cuda_graph"] = True
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("cuda_graph" in e for e in errors))

    def test_reject_gpu_hardware_field_as_required_npu(self) -> None:
        cfg = minimal_config()
        del cfg["hardware"]["npu_count"]
        cfg["hardware"]["gpu_count"] = 1
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("npu_count" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests — expect import/file failure**

```bash
cd /Users/admin/github/ascend-llm-serving-skills
python -m pip install -r requirements-dev.txt
python -m unittest tests.test_npu_llm_serving_cookbook_configs -v
```

Expected: FAIL (validator module missing / import error).

- [ ] **Step 3: Implement `validate_cookbook_configs.py`**

Create `skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py` adapted from upstream, with these exact differences:

```python
FRAMEWORKS = ("mindie", "vllm_ascend", "sglang_ascend")
ALLOWED_SOURCE_KINDS = {"npu_llm_serving_cookbook"}

SEQUENCE_LIMIT_KEY = {
    "mindie": "max_seq_len",
    "vllm_ascend": "max_model_len",
    "sglang_ascend": "context_length",
}

STATIC_SERVER_FLAGS = {
    "mindie": {
        "model_name",
        "npu_device_ids",
        "max_seq_len",
        "max_iter_times",
        "max_batch_size",
        "host",
        "port",
        "dtype",
        "trust_remote_code",
    },
    "vllm_ascend": {
        "tensor_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "dtype",
        "kv_cache_dtype",
        "gpu_memory_utilization",  # vLLM Ascend still uses this flag name today
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "block_size",
        "host",
        "port",
        "trust_remote_code",
        "distributed_executor_backend",
    },
    "sglang_ascend": {
        "model_path",
        "device",
        "tp_size",
        "context_length",
        "mem_fraction_static",
        "max_running_requests",
        "chunked_prefill_size",
        "attention_backend",
        "host",
        "port",
        "trust_remote_code",
        "dtype",
        "schedule_policy",
    },
}

NEGATIVE_FLAGS = {
    ("vllm_ascend", "enable_chunked_prefill"): "--no-enable-chunked-prefill",
    ("vllm_ascend", "enable_prefix_caching"): "--no-enable-prefix-caching",
    ("vllm_ascend", "trust_remote_code"): "--no-trust-remote-code",
}

HELP_FILE_HINTS = {
    "mindie": ("mindie",),
    "vllm_ascend": ("vllm", "serve"),
    "sglang_ascend": ("sglang", "launch"),
}
```

Command rendering rules:

- `vllm_ascend`: append `model.name` after `server_command` tokens (like upstream vLLM)
- `mindie`: do **not** append model as a positional; use `--model-name` from flags
- `sglang_ascend`: do **not** append model positional; use `--model-path` from flags
- Flag spelling: `--` + `key.replace("_", "-")` for all three frameworks

`validate_config` extras beyond upstream:

- Require `hardware.npu_count` to be a positive int
- Require `hardware.npu_model` to be a non-empty string
- Reject deprecated GPU-only top-level requirement: if `npu_count` missing, error even if `gpu_count` present
- Keep SLA validation identical to upstream allow/deprecate tables
- Skip TensorRT backend policy checks entirely
- For sequence limits: `sglang_ascend` defaults missing `context_length` to `required_sequence` (like upstream sglang); `mindie` and `vllm_ascend` require explicit base values ≥ required sequence

Reuse upstream helpers structure: `_candidate_dicts`, `_known_flag`, `_validate_framework`, `load_help_flags`, `main` CLI. Do **not** implement `tokenizer_command` / `--print-tokenizer-commands` in v1.

- [ ] **Step 4: Re-run unit tests**

```bash
python -m unittest tests.test_npu_llm_serving_cookbook_configs -v
```

Expected: all `NpuValidatorUnitTest` tests PASS.

- [ ] **Step 5: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  tests/test_npu_llm_serving_cookbook_configs.py
git commit -m "$(cat <<'EOF'
Add NPU cookbook validator with Ascend framework maps.

Offline schema and candidate rendering for mindie, vllm_ascend, and sglang_ascend.
EOF
)"
```

---

### Task 3: Three seed cookbooks + cookbook README

**Files:**
- Create: `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen2.5-7b-instruct.yaml`
- Create: `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/llama-3.1-8b-instruct.yaml`
- Create: `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen2.5-14b-instruct.yaml`
- Create: `skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/README.md`
- Modify: `tests/test_npu_llm_serving_cookbook_configs.py` (add cookbook suite)
- Test: `tests/test_npu_llm_serving_cookbook_configs.py`

**Interfaces:**
- Consumes: `validate_config`, `render_command`, `FRAMEWORKS` from Task 2
- Produces: three cookbooks with all frameworks `enabled: true`, `npu_count: 1`, sequence limits ≥ 9000

- [ ] **Step 1: Extend tests for shipped cookbooks**

Append to `tests/test_npu_llm_serving_cookbook_configs.py`:

```python
class NpuCookbookConfigsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_validator()

    def config_paths(self) -> list[Path]:
        return sorted(CONFIG_ROOT.glob("*.yaml"))

    def load_config(self, path: Path) -> dict:
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_expected_cookbook_files_exist(self) -> None:
        names = {p.name for p in self.config_paths()}
        self.assertEqual(
            names,
            {
                "qwen2.5-7b-instruct.yaml",
                "llama-3.1-8b-instruct.yaml",
                "qwen2.5-14b-instruct.yaml",
            },
        )

    def test_all_cookbook_configs_validate(self) -> None:
        for path in self.config_paths():
            with self.subTest(path=path.name):
                self.assertEqual(self.mod.validate_config(path), [])

    def test_every_config_has_three_enabled_frameworks(self) -> None:
        for path in self.config_paths():
            with self.subTest(path=path.name):
                config = self.load_config(path)
                self.assertEqual(
                    set(config["frameworks"]),
                    {"mindie", "vllm_ascend", "sglang_ascend"},
                )
                self.assertEqual(config["hardware"]["npu_count"], 1)
                self.assertEqual(config["source"]["kind"], "npu_llm_serving_cookbook")
                for name, section in config["frameworks"].items():
                    self.assertTrue(section["enabled"], name)
                    cmd = self.mod.render_command(
                        name, config, section["base_server_flags"]
                    )
                    self.assertTrue(cmd)
                    self.assertIn(config["model"]["name"], cmd)
```

Also add:

```python
    def test_cli_print_candidates_smoke(self) -> None:
        import subprocess
        import sys

        proc = subprocess.run(
            [
                sys.executable,
                str(VALIDATOR),
                "--print-candidates",
                str(CONFIG_ROOT / "qwen2.5-7b-instruct.yaml"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("vllm_ascend", proc.stdout)
        self.assertIn("mindie", proc.stdout)
        self.assertIn("sglang_ascend", proc.stdout)
```

- [ ] **Step 2: Run cookbook tests — expect FAIL (missing YAMLs)**

```bash
python -m unittest tests.NpuCookbookConfigsTest -v 2>/dev/null || \
  python -m unittest tests.test_npu_llm_serving_cookbook_configs.NpuCookbookConfigsTest -v
```

Expected: FAIL — no/missing cookbook files.

- [ ] **Step 3: Author the three YAML cookbooks**

Shared shape (substitute model fields per file):

`qwen2.5-7b-instruct.yaml` model: `Qwen/Qwen2.5-7B-Instruct`  
`llama-3.1-8b-instruct.yaml` model: `meta-llama/Llama-3.1-8B-Instruct`  
`qwen2.5-14b-instruct.yaml` model: `Qwen/Qwen2.5-14B-Instruct`

```yaml
schema_version: 1
source:
  kind: npu_llm_serving_cookbook
  source_recipe_file: qwen2.5-7b-instruct.yaml
  translation: Ascend single-card baselines for MindIE, vLLM-Ascend, and SGLang NPU.
model:
  name: Qwen/Qwen2.5-7B-Instruct
  tokenizer: Qwen/Qwen2.5-7B-Instruct
  precision: auto
  quantization: model default
hardware:
  npu_model: ascend910b
  npu_count: 1
  multi_node: false
dataset:
  kind: random
  num_prompts: 80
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
  endpoint: /v1/completions
  backend: openai-compatible
  tokenizer: Qwen/Qwen2.5-7B-Instruct
  max_concurrency:
  - null
  - 4
  - 8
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
  output_dir: ./auto_benchmark_results/cookbook-npu/qwen2.5-7b-instruct
search:
  tier: 2
  max_candidates_per_framework: 8
  candidate_generation: baseline_first_bounded_product
  resume: true
frameworks:
  mindie:
    enabled: true
    server_command: mindie_llm_server
    base_server_flags:
      model_name: Qwen/Qwen2.5-7B-Instruct
      npu_device_ids: "0"
      max_seq_len: 12288
      max_iter_times: 1024
      max_batch_size: 8
    search_space:
      max_batch_size:
      - 8
      - 16
      - 32
  vllm_ascend:
    enabled: true
    server_command: vllm serve
    base_server_flags:
      tensor_parallel_size: 1
      max_model_len: 12288
      dtype: auto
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
    enabled: true
    server_command: python -m sglang.launch_server
    base_server_flags:
      model_path: Qwen/Qwen2.5-7B-Instruct
      device: npu
      tp_size: 1
      context_length: 12288
      mem_fraction_static: 0.8
      max_running_requests: 32
    search_space:
      max_running_requests:
      - 16
      - 32
      - 64
      chunked_prefill_size:
      - 4096
      - 8192
```

Repeat for Llama and Qwen2.5-14B with matching `model` / `tokenizer` / `output_dir` / `source_recipe_file` / per-framework model flag values. For 14B keep the same search knobs but use slightly more conservative MindIE `max_batch_size` baseline `4` and search `[4, 8, 16]`.

- [ ] **Step 4: Write cookbook README**

`skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/README.md`:

```markdown
# cookbook-npu

Single-card Ascend cookbooks for MindIE, vLLM-Ascend, and SGLang Ascend.

Validate:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Print candidates:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Flag names are version-sensitive. Capture target-image `--help` into a directory
and pass `--help-dir` before a real Ascend run.
```

- [ ] **Step 5: Run tests + validator CLI**

```bash
python -m unittest tests.test_npu_llm_serving_cookbook_configs -v
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Expected: all tests PASS; CLI prints baseline-first candidates for three frameworks × three models; exit 0.

- [ ] **Step 6: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu \
  tests/test_npu_llm_serving_cookbook_configs.py
git commit -m "$(cat <<'EOF'
Add three Ascend single-card cookbook configs.

Qwen2.5-7B/14B and Llama-3.1-8B recipes validate and print NPU candidates.
EOF
)"
```

---

### Task 4: Ascend-focused `SKILL.md`

**Files:**
- Create: `skills/npu-llm-serving-auto-benchmark/SKILL.md`
- Modify: `tests/test_npu_llm_serving_cookbook_configs.py` (content guards)
- Test: `tests/test_npu_llm_serving_cookbook_configs.py`

**Interfaces:**
- Consumes: cookbooks, validator CLI flags, references from Tasks 1–3
- Produces: agent-facing playbook that is the skill entrypoint

- [ ] **Step 1: Add failing content-guard tests**

```python
class NpuSkillDocTest(unittest.TestCase):
    def test_skill_md_covers_three_stacks_and_validator(self) -> None:
        text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
        for needle in (
            "mindie",
            "vllm_ascend",
            "sglang_ascend",
            "validate_cookbook_configs.py",
            "npu_count",
            "cookbook-npu",
        ):
            self.assertIn(needle, text)
        for banned in ("tensorrt_llm", "tokenspeed", "trtllm-serve"):
            self.assertNotIn(banned, text)
```

- [ ] **Step 2: Run test — expect FAIL (missing SKILL.md)**

```bash
python -m unittest tests.test_npu_llm_serving_cookbook_configs.NpuSkillDocTest -v
```

Expected: FAIL — file missing or needles absent.

- [ ] **Step 3: Write `SKILL.md`**

Front matter + body (keep lean; mirror upstream sections that still apply):

```markdown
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
lists must not silently gain extra stacks.

## References

- `references/framework-reference.md`
- `references/result-schema.md`
- `configs/cookbook-npu/README.md`
```

Expand slightly if needed for clarity, but do not reintroduce NVIDIA-only frameworks as first-class flows.

- [ ] **Step 4: Run full test suite**

```bash
python -m unittest tests.test_npu_llm_serving_cookbook_configs -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add skills/npu-llm-serving-auto-benchmark/SKILL.md \
  tests/test_npu_llm_serving_cookbook_configs.py
git commit -m "$(cat <<'EOF'
Add Ascend NPU auto-benchmark skill playbook.

Wire MindIE, vLLM-Ascend, and SGLang Ascend workflow to the cookbook validator.
EOF
)"
```

---

### Task 5: Acceptance gate

**Files:**
- Modify: none required if Tasks 1–4 green; optional README polish only if a command path is wrong
- Test: full unittest + validator CLI over all cookbooks

**Interfaces:**
- Consumes: entire v1 tree
- Produces: evidence that design acceptance criteria 1–4 hold

- [ ] **Step 1: Run acceptance commands**

```bash
cd /Users/admin/github/ascend-llm-serving-skills
test -f README.md
test -f skills/npu-llm-serving-auto-benchmark/SKILL.md
python -m unittest tests.test_npu_llm_serving_cookbook_configs -v
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-commands \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Expected:

- All tests PASS
- Validator exit 0
- `--print-commands` shows one baseline per enabled framework per cookbook
- `--print-candidates` shows up to 8 distinct commands per framework
- No Ascend device required

- [ ] **Step 2: Grep guard for out-of-scope ports**

```bash
rg -n "tensorrt_llm|tokenspeed|trtllm-serve|inspect_sglang_recipes|normalize_serving_result|compare_benchmark_results" \
  skills/npu-llm-serving-auto-benchmark || true
```

Expected: no matches in skill tree (mentions only allowed if explicitly marked deferred in `result-schema.md` / `SKILL.md` as “deferred” prose — if present, they must not be runnable script paths under `scripts/`).

- [ ] **Step 3: Final commit only if Step 1–2 caused doc fixes**

```bash
git status
# if dirty:
git add -u
git commit -m "$(cat <<'EOF'
Polish v1 acceptance docs after offline validation gate.
EOF
)"
```

If clean, skip commit.

---

## Spec coverage self-check

| Spec requirement | Task |
| --- | --- |
| Monorepo `ascend-llm-serving-skills` + README | Task 1, 5 |
| Skill under `skills/npu-llm-serving-auto-benchmark/` | Tasks 1–4 |
| Frameworks `mindie` / `vllm_ascend` / `sglang_ascend` | Tasks 2–4 |
| Single-card `npu_count: 1`, no multi-node search | Task 3 |
| Three seed cookbooks | Task 3 |
| Validator with print candidates / optional help-dir | Task 2 |
| `framework-reference.md` + `result-schema.md` + example plan | Task 1 |
| `SKILL.md` Ascend playbook, no NVIDIA first-class paths | Task 4 |
| Offline acceptance without NPU | Task 5 |
| Deferred normalize/compare | documented Task 1/4; not implemented |

## Placeholder / consistency notes (resolved in plan)

- MindIE binary name locked for v1 as `mindie_llm_server` (operator must verify on image; `--help-dir` catches drift)
- Sequence keys locked: MindIE `max_seq_len`, vLLM-Ascend `max_model_len`, SGLang Ascend `context_length`
- `max_candidates_per_framework: 8` everywhere
- Source kind locked: `npu_llm_serving_cookbook`
