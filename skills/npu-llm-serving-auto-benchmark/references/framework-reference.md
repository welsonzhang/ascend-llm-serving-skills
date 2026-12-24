# Framework Reference (Ascend v1)

Native entry points for MindIE, vLLM-Ascend, and SGLang Ascend. Flag names below
are **candidate families** used by cookbooks and the validator; always re-check the
target image with `mindie_llm_server --help`, `vllm serve --help`, and
`python -m sglang.launch_server --help` before a real run.

## Entry points

| Framework | Server | Benchmark |
| --- | --- | --- |
| MindIE | `mindie_llm_server` (OpenAI-compatible; confirm binary on image) | OpenAI-compatible client / `vllm bench serve --backend openai-chat` |
| vLLM-Ascend | `vllm serve` | `vllm bench serve` |
| SGLang Ascend | `python -m sglang.launch_server` with `--device npu` | `python -m sglang.benchmark.server_traffic` or OpenAI-compatible client |

YAML framework keys (cookbooks and result rows): `mindie`, `vllm_ascend`, `sglang_ascend`.

## Device visibility

Record `ASCEND_RT_VISIBLE_DEVICES` and `npu-smi` output in run notes or result
metadata. Prefer setting visibility in the shell environment rather than embedding
device ids in the server command string when your deployment policy allows it.

## Command templates (single-card, tp=1)

Replace host, port, model id, and paths with your environment. Sequence limits must
cover `max(input_len + output_len)` from the workload.

### MindIE

```bash
export ASCEND_RT_VISIBLE_DEVICES=0   # set outside command when possible
mindie_llm_server \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --max-seq-len 8192 \
  --host 0.0.0.0 --port 8080
```

Benchmark (example with vLLM OpenAI-compatible client against the MindIE endpoint):

```bash
vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --num-prompts 100
```

### vLLM-Ascend

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 1 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 8192
```

```bash
vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --num-prompts 100
```

### SGLang Ascend

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --device npu \
  --tp-size 1 \
  --host 0.0.0.0 --port 30000 \
  --context-length 8192
```

```bash
python -m sglang.benchmark.server_traffic \
  --host 127.0.0.1 --port 30000 \
  --dataset-name random \
  --num-prompts 100
```

## Flag families (validator / cookbooks)

| Concern | MindIE | vLLM-Ascend | SGLang Ascend |
| --- | --- | --- | --- |
| Tensor parallel (single card) | tp / parallel size per MindIE docs | `--tensor-parallel-size 1` | `--tp-size 1` (`tp_size` in cookbooks) |
| Sequence limit | `max_seq_len` | `max_model_len` | `context_length` |
| NPU backend | (stack default) | Ascend plugin / device flags per image | `--device npu` |
| Memory fraction | stack-specific | `--gpu-memory-utilization` or Ascend equivalent on image | `--mem-fraction-static` or NPU util flags per image |

Cookbook `base_server_flags` use framework-native names; the offline validator maps
them to CLI tokens. When in doubt, capture `--help` under `--help-dir` and refresh
flag names for your CANN/container version.
