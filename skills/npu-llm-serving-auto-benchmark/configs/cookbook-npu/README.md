# cookbook-npu

Single-card Ascend cookbooks for MindIE, vLLM-Ascend, and SGLang Ascend.

Validate:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Print baselines:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-commands \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Print candidates:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --print-candidates \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

Flag names are version-sensitive. Capture target-image `--help` into a directory
(for example `mindie_help.txt`, `vllm_serve_help.txt`, `sglang_launch_help.txt`)
and pass `--help-dir` before a real Ascend run:

```bash
python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --help-dir ./help-snapshots \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

A missing `--help-dir`, a missing snapshot for an enabled framework, or a flag
absent from the captured help fails validation.
