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
