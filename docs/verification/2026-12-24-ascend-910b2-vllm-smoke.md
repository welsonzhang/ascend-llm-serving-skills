# Verification Report — Ascend 910B2 / vLLM-Ascend Smoke

Date: 2026-12-24
Host: Ascend 910B2, single card, 65536 MB HBM
Driver / npu-smi: 25.5.2
CANN: 8.5.0
vLLM: 0.16.0rc2.dev55+g65bb4942b
vllm-ascend: 0.14.0rc2.dev119+g52aa9c006
Model: /root/work/models/Qwen3.5-9B (served as `qwen3.5-9b`)

## Result

| Framework | L0 offline | L1 real --help | L2 smoke | L3 benchmark |
| --- | --- | --- | --- | --- |
| vLLM-Ascend | pass | pass | pass | pass (tiny 4-request smoke) |
| SGLang Ascend | pass | not run (package not installed) | not run | not run |
| MindIE | pass | not run (binary not installed) | not run | not run |

## L1 — captured help

```bash
timeout 120 vllm serve --help=all > help-snapshots/vllm_serve_help.txt 2>&1
```

- `vllm serve --help=all` produced 1365 lines / 281 unique flags.
- Plain `vllm serve --help` produced only config groups and a single `--help`
  token, so it fails flag-name validation. The skill now requires `--help=all`.
- Running the validator with `--help-dir` containing the real snapshot passed
  for a vLLM-only config (MindIE and SGLang marked `user_excluded`).
- `vllm bench serve --help` also only lists groups; `vllm bench serve --help=all`
  produced 355 lines and confirmed `--backend openai-chat`.

## L2 — real server smoke

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /root/work/models/Qwen3.5-9B   --served-model-name qwen3.5-9b   --tensor-parallel-size 1   --max-model-len 8192   --dtype bfloat16   --gpu-memory-utilization 0.9   --host 127.0.0.1 --port 8000
```

- `GET /v1/models` returned HTTP 200 with `qwen3.5-9b` and `max_model_len: 8192`.
- `POST /v1/chat/completions` returned HTTP 200 with a completion.
- Server log confirmed `Platform plugin ascend is activated` and `dtype: bfloat16`.

## L3 — benchmark client smoke

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY vllm bench serve --backend openai-chat   --base-url http://127.0.0.1:8000   --endpoint /v1/chat/completions   --model qwen3.5-9b   --tokenizer /root/work/models/Qwen3.5-9B   --trust-remote-code   --dataset-name random   --random-input-len 16 --random-output-len 8   --num-prompts 4 --max-concurrency 1   --ignore-eos --temperature 0
```

- Successful requests: 4 / 4; failed requests: 0.
- Mean TTFT: 1812.58 ms; median TTFT: 2304.49 ms; mean TPOT: 30.79 ms.
- Output token throughput: 3.94 tok/s (tiny smoke size, not a performance result).

## Pitfalls found during verification

- An HTTP proxy (`http_proxy` / `https_proxy`) made localhost benchmark requests
  return `403 Forbidden`; unset proxy variables when targeting localhost.
- `vllm bench serve --backend openai-chat` requires the URL to end in
  `chat/completions`. Pass the server root as `--base-url` and
  `--endpoint /v1/chat/completions`; the default endpoint is `/v1/completions`.
- When the served model name differs from the Hugging Face id, pass a local
  `--tokenizer` path (and `--trust-remote-code` when required).
- Explicit `--temperature 0` is needed for greedy decoding in this vLLM version.

## Not verified on this host

- MindIE: no `mindie_llm_server` / `mindieservice_daemon` installed; no public
  pip package found. The validator now validates MindIE's `config.json` contract,
  but only L0 has run.
- SGLang Ascend: no `sglang` package installed; the 46.7 MB wheel download timed
  out. Flags in the reference are from upstream Ascend examples and still need
  an L1 `python -m sglang.launch_server --help` capture on the target image.
