# cookbook-npu

Single-card Ascend cookbooks for MindIE, vLLM-Ascend, and SGLang Ascend.

- `qwen3.5-9b.yaml` — Qwen3.5-9B vLLM-Ascend parameter search (MindIE/SGLang `user_excluded`).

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
and pass `--help-dir` before a real Ascend run. Use `vllm serve --help=all`;
the default help only lists config groups:

```bash
mkdir -p help-snapshots
timeout 120 mindie_llm_server --help > help-snapshots/mindie_help.txt 2>&1 || true
timeout 120 vllm serve --help=all > help-snapshots/vllm_serve_help.txt 2>&1 || true
timeout 120 python -m sglang.launch_server --help > help-snapshots/sglang_launch_help.txt 2>&1 || true

python skills/npu-llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py \
  --help-dir ./help-snapshots \
  skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/*.yaml
```

A missing `--help-dir`, a missing snapshot for an enabled framework, or a flag
absent from the captured help fails validation. Snapshots must contain a
`usage:` header; bare flag lists are rejected.

MindIE 3.x uses `conf/config.json` (path in `config_file`) instead of CLI flags.
`--print-candidates` prints `config_overrides`; apply them to `config_file` and
start `mindie_llm_server`. SGLang Ascend baselines include
`--attention-backend ascend`.
