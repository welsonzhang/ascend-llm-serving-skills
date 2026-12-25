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

## Search loop

`skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh` drives the
vLLM-Ascend candidate sweep for `qwen3.5-9b.yaml`: smoke (512/64), then
cookbook chat (`openai-chat`, 1000/1000, c=16, 160 prompts). Summarization
(8000/1000) is a later `--scenario summarization` follow-up.

Dry-run (no NPU):

```bash
skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase smoke --dry-run --model-path /root/work/models/Qwen3.5-9B

skills/npu-llm-serving-auto-benchmark/scripts/run_vllm_search.sh \
  --cookbook skills/npu-llm-serving-auto-benchmark/configs/cookbook-npu/qwen3.5-9b.yaml \
  --phase cookbook --dry-run --model-path /root/work/models/Qwen3.5-9B
```

On Kunlun, export `PYTHONPATH=/vllm-workspace/vllm:$PYTHONPATH` and
`NO_PROXY=127.0.0.1,localhost`, then run smoke followed by cookbook chat:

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

Offline validation is L0 only; a framework counts as verified after an L2 smoke
run on a named Ascend host (server boots, `/v1/models` responds, one chat
request succeeds). MindIE 3.x candidates print `config.json` overrides to apply
to `config_file` before starting `mindie_llm_server`. MindIE and SGLang Ascend
benchmarks stay operator-driven.
