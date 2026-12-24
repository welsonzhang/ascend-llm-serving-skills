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
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --help-dir ./help-snapshots \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Then run the offline self-check (validator + unittest suite):

```bash
python -m unittest discover -s tests
```

v1 does not launch Ascend servers. Operators still run serving and benchmarks
manually after validating candidate commands.
