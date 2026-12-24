# Framework Reference (Ascend v1)

Native entry points for MindIE, vLLM-Ascend, and SGLang Ascend. Flag names below
are **candidate families** used by cookbooks and the validator; always re-check the
target image before a real run. Capture vLLM with `vllm serve --help=all` (plain
`--help` only lists config groups), MindIE with `mindie_llm_server --help`, and
SGLang with `python -m sglang.launch_server --help`. For the benchmark client, `vllm bench serve --help` also only lists groups; use `vllm bench serve --help=all` to see flags.

## Entry points

| Framework | Server | Benchmark |
| --- | --- | --- |
| MindIE | `mindie_llm_server` configured by `conf/config.json` | `vllm bench serve --backend openai-chat` |
| vLLM-Ascend | `vllm serve` | `vllm bench serve --backend openai-chat` |
| SGLang Ascend | `python -m sglang.launch_server` with `--device npu` | `vllm bench serve --backend openai-chat` |

Use the same OpenAI-compatible benchmark client for all three stacks:
`vllm bench serve --backend openai-chat` sends requests to
`/v1/chat/completions`. Pass the server root as `--base-url` and
`--endpoint /v1/chat/completions` explicitly; the default endpoint is
`/v1/completions`. Set `--temperature 0` for greedy decoding and pass
`--tokenizer` when the served model name is not a Hugging Face id. If an HTTP
proxy is configured, bypass it for localhost. SGLang's
`python -m sglang.benchmark.server_traffic` is useful for single-stack debugging,
but do not mix clients in the final ranking.

YAML framework keys (cookbooks and result rows): `mindie`, `vllm_ascend`, `sglang_ascend`.

## Device visibility

Record `ASCEND_RT_VISIBLE_DEVICES` and `npu-smi` output in run notes or result
metadata. Prefer setting visibility in the shell environment rather than embedding
device ids in the server command string when your deployment policy allows it.

## Command templates (single-card, tp=1)

Replace host, port, model id, and paths with your environment. Sequence limits must
cover `max(input_len + output_len)` from the workload.

### MindIE

MindIE 3.x reads `ModelDeployConfig` and `ScheduleConfig` from
`/usr/local/Ascend/mindie/latest/mindie-service/conf/config.json`; it does not
use `--model-name` / `--max-seq-len` CLI flags. Apply the candidate's
`config_overrides` to `config_file`, then start the server:

```json
{
  "ModelDeployConfig": {
    "maxSeqLen": 12288,
    "maxInputTokenLen": 8192,
    "truncation": false,
    "ModelConfig": [
      {
        "modelName": "Qwen/Qwen2.5-7B-Instruct",
        "modelWeightPath": "/models/Qwen2.5-7B-Instruct",
        "worldSize": 1,
        "npuDeviceIds": [[0]],
        "trustRemoteCode": false
      }
    ]
  },
  "ScheduleConfig": {
    "maxPrefillTokens": 8192,
    "maxPrefillBatchSize": 8,
    "maxIterTimes": 1024,
    "maxBatchSize": 8
  }
}
```

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
mindie_llm_server
```

Set the model's `torch_dtype` in the model config to `bfloat16` (or `float16`)
so MindIE matches the precision policy used by vLLM-Ascend and SGLang Ascend.
Cookbooks use the model id as a placeholder for `modelWeightPath`; if your
MindIE image requires a local weights directory, set it to that path.

```bash
vllm bench serve --backend openai-chat \
  --base-url http://127.0.0.1:8080 \
  --endpoint /v1/chat/completions \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --num-prompts 100 \
  --temperature 0
```

### vLLM-Ascend

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 8192
```

```bash
vllm bench serve --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --num-prompts 100 \
  --temperature 0
```

### SGLang Ascend

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --device npu \
  --attention-backend ascend \
  --dtype bfloat16 \
  --tp-size 1 \
  --host 0.0.0.0 --port 30000 \
  --context-length 8192
```

```bash
vllm bench serve --backend openai-chat \
  --base-url http://127.0.0.1:30000 \
  --endpoint /v1/chat/completions \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random \
  --num-prompts 100 \
  --temperature 0
```

## Flag families (validator / cookbooks)

| Concern | MindIE (config.json) | vLLM-Ascend | SGLang Ascend |
| --- | --- | --- | --- |
| Tensor parallel (single card) | `ModelConfig[0].worldSize = 1` | `--tensor-parallel-size 1` | `--tp-size 1` |
| Sequence limit | `ModelDeployConfig.maxSeqLen` | `max_model_len` | `context_length` |
| Input/output limits | `maxInputTokenLen`, `ScheduleConfig.maxIterTimes` | covered by `max_model_len` | covered by `context_length` |
| NPU backend | stack default | Ascend plugin (auto) | `--device npu --attention-backend ascend` |
| Precision | model config `torch_dtype` | `--dtype bfloat16` | `--dtype bfloat16` |
| Memory fraction | stack-specific | `--gpu-memory-utilization` (base only) | `--mem-fraction-static` (base only) |

Cookbook `base_server_flags` use framework-native names; the offline validator
maps CLI frameworks to tokens and MindIE to `config.json` overrides. When in
doubt, capture `--help` under `--help-dir` and refresh flag names for your
CANN/container version. Memory fractions stay in `base_server_flags`, not the
default search space.
