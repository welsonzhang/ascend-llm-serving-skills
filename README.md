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
  --print-commands \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Optional flag-name check against captured `--help` output:

```bash
mkdir -p help-snapshots
timeout 120 mindie_llm_server --help > help-snapshots/mindie_help.txt 2>&1 || true
timeout 120 vllm serve --help=all > help-snapshots/vllm_serve_help.txt 2>&1 || true
timeout 120 python -m sglang.launch_server --help > help-snapshots/sglang_launch_help.txt 2>&1 || true

python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --help-dir ./help-snapshots \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

`vllm serve --help` only lists config groups; capture `--help=all` for the
actual flag surface. Snapshots must contain a `usage:` header.

Then run the offline self-check (validator + unittest suite):

```bash
python -m unittest discover -s tests
```

v1 does not launch Ascend servers. Offline validation is L0 only; a framework
counts as verified after an L2 smoke run on a named Ascend host (server boots,
`/v1/models` responds, one chat request succeeds). Operators still run full
benchmarks manually. MindIE 3.x candidates print `config.json` overrides to apply
to `config_file` before starting `mindie_llm_server`.
