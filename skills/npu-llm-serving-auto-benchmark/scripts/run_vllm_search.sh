#!/usr/bin/env bash
# run_vllm_search.sh — vLLM-Ascend candidate search loop (smoke / cookbook).
#
# Validates a cookbook, enumerates `vllm serve` candidates, restarts the server
# per candidate, runs `vllm bench serve` at fixed c=16, appends JSONL, and
# prints an SLA summary. Sibling Python helpers are resolved from this
# script's directory so the loop works from any cwd.
#
# Env / flags:
#   --cookbook PATH       required. Path to cookbook YAML (e.g. qwen3.5-9b.yaml).
#   --phase PHASE         smoke | cookbook. Default: smoke.
#   --output-root DIR     Artifact root. Default:
#                         ./auto_benchmark_results/cookbook-npu/qwen3.5-9b
#                         Writes under $OUTPUT_ROOT/$PHASE/ (cookbook chat)
#                         or $OUTPUT_ROOT/cookbook-summarization/ for
#                         --scenario summarization, so resume keys do not
#                         collide with chat: results.jsonl, serve-<id>.log,
#                         bench-<id>.log, vllm.pid
#   --model-path PATH     Replace the HF model token in each serve command
#                         (first non-flag arg after `vllm serve`).
#                         Default: that token as printed by the validator.
#                         Kunlun: /root/work/models/Qwen3.5-9B
#   --base-url URL        Default: http://127.0.0.1:8000
#   --resume              Skip candidate_ids already recorded with status=ok.
#                         Default: on when cookbook search.resume is true.
#   --no-resume           Force a full sweep even if search.resume is true.
#   --dry-run             Print stop/start/ready/bench/judge commands; do not
#                         start processes or write JSONL.
#   --scenario NAME       cookbook phase only: chat | summarization.
#                         Default: chat (1000/1000). summarization uses 8000/1000
#                         and writes to $OUTPUT_ROOT/cookbook-summarization/.
#   --served-name NAME    OpenAI served model name. Default: qwen3.5-9b
#                         (also passed as --served-model-name on serve).
#   -h, --help            Show this help.
#
#   PYTHONPATH            Must include /vllm-workspace/vllm on Kunlun.
#                         Forwarded into the serve process.
#   NO_PROXY              Default: 127.0.0.1,localhost
#   SERVED_NAME           Same as --served-name if the flag is omitted.
#
# Dry-run (no NPU):
#   run_vllm_search.sh --cookbook …/qwen3.5-9b.yaml --phase smoke --dry-run \
#     --model-path /root/work/models/Qwen3.5-9B
#
# Exit 0 after the summary even when no candidate passes SLA.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATOR="${SCRIPT_DIR}/validate_cookbook_configs.py"
JUDGE="${SCRIPT_DIR}/parse_bench_and_judge.py"

COOKBOOK=""
PHASE="smoke"
OUTPUT_ROOT="./auto_benchmark_results/cookbook-npu/qwen3.5-9b"
MODEL_PATH=""
MODEL_PATH_SET=0
BASE_URL="http://127.0.0.1:8000"
RESUME_OVERRIDE=""
DRY_RUN=0
SCENARIO="chat"
SERVED_NAME="${SERVED_NAME:-qwen3.5-9b}"

usage() {
  awk 'NR==1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
  echo "error: $*" >&2
  exit 1
}

need_arg() {
  local flag="$1"
  local value="${2:-}"
  [[ -n "$value" ]] || die "$flag requires a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cookbook)
      need_arg "$1" "${2:-}"
      COOKBOOK="$2"
      shift 2
      ;;
    --phase)
      need_arg "$1" "${2:-}"
      PHASE="$2"
      shift 2
      ;;
    --output-root)
      need_arg "$1" "${2:-}"
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --model-path)
      need_arg "$1" "${2:-}"
      MODEL_PATH="$2"
      MODEL_PATH_SET=1
      shift 2
      ;;
    --base-url)
      need_arg "$1" "${2:-}"
      BASE_URL="$2"
      shift 2
      ;;
    --resume)
      RESUME_OVERRIDE=1
      shift
      ;;
    --no-resume)
      RESUME_OVERRIDE=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --scenario)
      need_arg "$1" "${2:-}"
      SCENARIO="$2"
      shift 2
      ;;
    --served-name)
      need_arg "$1" "${2:-}"
      SERVED_NAME="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1 (try --help)"
      ;;
  esac
done

[[ -n "$COOKBOOK" ]] || die "--cookbook is required"
[[ -f "$COOKBOOK" ]] || die "cookbook not found: $COOKBOOK"
[[ "$PHASE" == "smoke" || "$PHASE" == "cookbook" ]] || die "--phase must be smoke or cookbook"
[[ "$SCENARIO" == "chat" || "$SCENARIO" == "summarization" ]] || die "--scenario must be chat or summarization"
[[ -f "$VALIDATOR" ]] || die "validator not found: $VALIDATOR"
[[ -f "$JUDGE" ]] || die "judge not found: $JUDGE"

if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  die "python3 or python is required"
fi

export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
PYTHONPATH="${PYTHONPATH:-}"

hostport="${BASE_URL#http://}"
hostport="${hostport#https://}"
hostport="${hostport%%/*}"
SERVE_HOST="${hostport%%:*}"
SERVE_PORT="${hostport##*:}"
if [[ "$SERVE_PORT" == "$SERVE_HOST" || -z "$SERVE_PORT" ]]; then
  SERVE_PORT=8000
fi
[[ -n "$SERVE_HOST" ]] || SERVE_HOST="127.0.0.1"

if [[ "$PHASE" == "cookbook" && "$SCENARIO" == "summarization" ]]; then
  OUT="${OUTPUT_ROOT%/}/cookbook-summarization"
else
  OUT="${OUTPUT_ROOT%/}/${PHASE}"
fi
PID_FILE="${OUT}/vllm.pid"
RESULTS_JSONL="${OUT}/results.jsonl"

# --- cookbook metadata -------------------------------------------------------
COOKBOOK_META="$("$PYTHON" - "$COOKBOOK" <<'PY'
import json
import sys

import yaml

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle)

sla = (cfg.get("benchmark") or {}).get("sla") or {}
keys = ("max_p50_ttft_ms", "max_p50_tpot_ms", "min_success_rate")
missing = [key for key in keys if key not in sla]
if missing:
    raise SystemExit(f"cookbook benchmark.sla missing keys: {', '.join(missing)}")

dataset = cfg.get("dataset") or {}
num_prompts = int(dataset.get("num_prompts") or 160)
resume = bool((cfg.get("search") or {}).get("resume"))
input_lens = list(dataset.get("input_len") or [1000, 8000])
output_lens = list(dataset.get("output_len") or [1000, 1000])
while len(input_lens) < 2:
    input_lens.append(input_lens[-1] if input_lens else 1000)
while len(output_lens) < 2:
    output_lens.append(output_lens[-1] if output_lens else 1000)

print(json.dumps({key: sla[key] for key in keys}, separators=(",", ":")))
print(num_prompts)
print("1" if resume else "0")
print(int(input_lens[0]), int(output_lens[0]))
print(int(input_lens[1]), int(output_lens[1]))
PY
)"

SLA_JSON="$(printf '%s\n' "$COOKBOOK_META" | sed -n '1p')"
NUM_PROMPTS="$(printf '%s\n' "$COOKBOOK_META" | sed -n '2p')"
COOKBOOK_RESUME="$(printf '%s\n' "$COOKBOOK_META" | sed -n '3p')"
CHAT_LENS="$(printf '%s\n' "$COOKBOOK_META" | sed -n '4p')"
SUMM_LENS="$(printf '%s\n' "$COOKBOOK_META" | sed -n '5p')"

if [[ -n "$RESUME_OVERRIDE" ]]; then
  RESUME="$RESUME_OVERRIDE"
else
  RESUME="$COOKBOOK_RESUME"
fi

if [[ "$PHASE" == "smoke" ]]; then
  BENCH_INPUT_LEN=512
  BENCH_OUTPUT_LEN=64
  WORKLOAD_SCENARIO="smoke"
  BENCH_TIMEOUT_S=900
else
  BENCH_TIMEOUT_S=2700
  if [[ "$SCENARIO" == "summarization" ]]; then
    BENCH_INPUT_LEN="${SUMM_LENS%% *}"
    BENCH_OUTPUT_LEN="${SUMM_LENS##* }"
    WORKLOAD_SCENARIO="summarization"
  else
    BENCH_INPUT_LEN="${CHAT_LENS%% *}"
    BENCH_OUTPUT_LEN="${CHAT_LENS##* }"
    WORKLOAD_SCENARIO="chat"
  fi
fi

# SIGTERM wait, then SIGKILL, then a second bounded wait. Abort if still up.
STOP_TERM_WAIT_S=30
STOP_KILL_WAIT_S=45

candidate_already_ok() {
  local candidate_id="$1"
  "$PYTHON" - "$RESULTS_JSONL" "$candidate_id" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
candidate_id = sys.argv[2]
if not path.exists():
    raise SystemExit(1)
for line in path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    if row.get("candidate_id") == candidate_id and row.get("status") == "ok":
        raise SystemExit(0)
raise SystemExit(1)
PY
}

first_serve_model() {
  local cmd="$1"
  local rest="${cmd#vllm serve }"
  printf '%s\n' "${rest%% *}"
}

rewrite_serve_model() {
  local cmd="$1"
  local path="$2"
  local rest="${cmd#vllm serve }"
  local model="${rest%% *}"
  local flags="${rest#"$model"}"
  printf 'vllm serve %s%s\n' "$path" "$flags"
}

parse_candidate_id() {
  local cmd="$1"
  local seqs bat
  seqs="$(printf '%s\n' "$cmd" | sed -n 's/.*--max-num-seqs \([0-9][0-9]*\).*/\1/p')"
  bat="$(printf '%s\n' "$cmd" | sed -n 's/.*--max-num-batched-tokens \([0-9][0-9]*\).*/\1/p')"
  [[ -n "$seqs" && -n "$bat" ]] || die "could not parse max-num-seqs / max-num-batched-tokens from: $cmd"
  printf 'vllm-seqs%s-bat%s\n' "$seqs" "$bat"
}

models_ready() {
  curl -sf --max-time 5 --noproxy '*' "${BASE_URL}/v1/models" >/dev/null 2>&1
}

stop_server() {
  if [[ ! -f "$PID_FILE" ]]; then
    return 0
  fi
  local pid
  pid="$(tr -d '[:space:]' < "$PID_FILE" || true)"
  if [[ -n "$pid" ]]; then
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
    local waited=0
    while models_ready && (( waited < STOP_TERM_WAIT_S )); do
      sleep 1
      waited=$((waited + 1))
    done
    if models_ready; then
      kill -9 "$pid" 2>/dev/null || true
      waited=0
      while models_ready && (( waited < STOP_KILL_WAIT_S )); do
        sleep 1
        waited=$((waited + 1))
      done
    fi
    if models_ready; then
      echo "error: server still responding at ${BASE_URL}/v1/models after SIGKILL (pid ${pid}); aborting" >&2
      return 1
    fi
  fi
  rm -f "$PID_FILE"
}

# Run "$@" with a wall-clock limit. Exit 124 on timeout (GNU timeout convention).
# Prefer timeout, then gtimeout; otherwise a portable background watchdog.
run_with_timeout() {
  local secs="$1"
  shift
  local bin=""
  if command -v timeout >/dev/null 2>&1; then
    bin=timeout
  elif command -v gtimeout >/dev/null 2>&1; then
    bin=gtimeout
  fi
  if [[ -n "$bin" ]]; then
    "$bin" "$secs" "$@"
    return $?
  fi
  "$@" &
  local cmd_pid=$!
  local waited=0
  while kill -0 "$cmd_pid" 2>/dev/null; do
    if (( waited >= secs )); then
      kill "$cmd_pid" 2>/dev/null || true
      local kwait=0
      while kill -0 "$cmd_pid" 2>/dev/null && (( kwait < 30 )); do
        sleep 1
        kwait=$((kwait + 1))
      done
      if kill -0 "$cmd_pid" 2>/dev/null; then
        kill -9 "$cmd_pid" 2>/dev/null || true
      fi
      wait "$cmd_pid" 2>/dev/null || true
      return 124
    fi
    sleep 1
    waited=$((waited + 1))
  done
  wait "$cmd_pid"
  return $?
}

build_bench_cmd() {
  if [[ "$PHASE" == "smoke" ]]; then
    printf '%s\n' "vllm bench serve --backend vllm --base-url ${BASE_URL} --model ${SERVED_NAME} --tokenizer ${MODEL_PATH} --dataset-name random --random-input-len 512 --random-output-len 64 --ignore-eos --temperature 0 --num-prompts ${NUM_PROMPTS} --max-concurrency 16"
  else
    printf '%s\n' "vllm bench serve --backend openai-chat --base-url ${BASE_URL} --model ${SERVED_NAME} --tokenizer ${MODEL_PATH} --endpoint /v1/chat/completions --dataset-name random --random-input-len ${BENCH_INPUT_LEN} --random-output-len ${BENCH_OUTPUT_LEN} --temperature 0 --num-prompts ${NUM_PROMPTS} --max-concurrency 16"
  fi
}

run_judge() {
  local candidate_id="$1"
  local status="$2"
  local bench_log="$3"
  local serve_cmd="$4"
  local bench_cmd="$5"
  local failure_reason="${6:-}"
  local -a args=(
    "$JUDGE"
    --results-jsonl "$RESULTS_JSONL"
    --candidate-id "$candidate_id"
    --phase "$PHASE"
    --scenario "$WORKLOAD_SCENARIO"
    --input-len "$BENCH_INPUT_LEN"
    --output-len "$BENCH_OUTPUT_LEN"
    --sla-json "$SLA_JSON"
    --num-prompts "$NUM_PROMPTS"
    --status "$status"
    --server-command "$serve_cmd"
    --benchmark-command "$bench_cmd"
  )
  if [[ -n "$bench_log" ]]; then
    args+=(--bench-log "$bench_log")
  fi
  if [[ -n "$failure_reason" ]]; then
    args+=(--failure-reason "$failure_reason")
  fi
  "$PYTHON" "${args[@]}"
}

# 1. Validate cookbook (fail fast).
"$PYTHON" "$VALIDATOR" "$COOKBOOK"

# 2. Capture vLLM serve candidates.
CANDIDATES=()
while IFS= read -r line; do
  [[ -n "$line" ]] && CANDIDATES+=("$line")
done < <("$PYTHON" "$VALIDATOR" --print-candidates "$COOKBOOK" | awk '/^vllm serve/{print}')

[[ ${#CANDIDATES[@]} -gt 0 ]] || die "no 'vllm serve' candidates from $COOKBOOK"

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$OUT"
fi

echo "phase=${PHASE} candidates=${#CANDIDATES[@]} output=${OUT} resume=${RESUME} dry_run=${DRY_RUN}"

for serve_line in "${CANDIDATES[@]}"; do
  candidate_id="$(parse_candidate_id "$serve_line")"
  serve_cmd="$serve_line"

  # 4. Optional model-path rewrite; otherwise keep the validator token.
  if [[ "$MODEL_PATH_SET" -eq 1 ]]; then
    serve_cmd="$(rewrite_serve_model "$serve_cmd" "$MODEL_PATH")"
  else
    MODEL_PATH="$(first_serve_model "$serve_cmd")"
  fi

  serve_cmd="${serve_cmd} --served-model-name ${SERVED_NAME} --host ${SERVE_HOST} --port ${SERVE_PORT}"
  bench_cmd="$(build_bench_cmd)"
  serve_log="${OUT}/serve-${candidate_id}.log"
  bench_log="${OUT}/bench-${candidate_id}.log"

  # 5. Resume skip.
  if [[ "$RESUME" == "1" ]] && candidate_already_ok "$candidate_id"; then
    echo "skip ${candidate_id} (status=ok in ${RESULTS_JSONL})"
    continue
  fi

  echo "candidate ${candidate_id}"
  echo "serve: ${serve_cmd}"
  echo "bench: ${bench_cmd}"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] stop previous server if ${PID_FILE} exists; wait until ${BASE_URL}/v1/models is down (SIGTERM ${STOP_TERM_WAIT_S}s, SIGKILL, then ${STOP_KILL_WAIT_S}s; abort if still up)"
    echo "[dry-run] start: nohup env PYTHONPATH=${PYTHONPATH} NO_PROXY=${NO_PROXY} ${serve_cmd} > ${serve_log} 2>&1 & echo \$! > ${PID_FILE}"
    echo "[dry-run] ready: poll curl -sf --max-time 5 --noproxy '*' ${BASE_URL}/v1/models (up to 600s, every 5s)"
    echo "[dry-run] bench: timeout ${BENCH_TIMEOUT_S}s ${bench_cmd} | tee ${bench_log}"
    echo "[dry-run] judge: ${PYTHON} ${JUDGE} --bench-log ${bench_log} --results-jsonl ${RESULTS_JSONL} --candidate-id ${candidate_id} --phase ${PHASE} --scenario ${WORKLOAD_SCENARIO} --input-len ${BENCH_INPUT_LEN} --output-len ${BENCH_OUTPUT_LEN} --status ok|bench_failed|boot_failed|timeout"
    continue
  fi

  # 6. Stop previous server.
  stop_server

  # 7. Start candidate server.
  # shellcheck disable=SC2086
  nohup env PYTHONPATH="${PYTHONPATH}" NO_PROXY="${NO_PROXY}" ${serve_cmd} > "${serve_log}" 2>&1 &
  echo $! > "$PID_FILE"

  # 8. Ready loop: up to 600s, every 5s.
  ready=0
  elapsed=0
  while (( elapsed < 600 )); do
    if models_ready; then
      ready=1
      break
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "boot_failed ${candidate_id} (ready timeout 600s)"
    run_judge "$candidate_id" "boot_failed" "" "$serve_cmd" "$bench_cmd" "ready timeout after 600s"
    continue
  fi

  # 9–10. Bench with wall-clock timeout, then judge ok, timeout, or bench_failed.
  set +e
  # shellcheck disable=SC2086
  run_with_timeout "$BENCH_TIMEOUT_S" ${bench_cmd} 2>&1 | tee "$bench_log"
  bench_rc=${PIPESTATUS[0]}
  set -e
  if [[ "$bench_rc" -eq 0 ]]; then
    run_judge "$candidate_id" "ok" "$bench_log" "$serve_cmd" "$bench_cmd"
  elif [[ "$bench_rc" -eq 124 ]]; then
    echo "timeout ${candidate_id} (bench wall-clock ${BENCH_TIMEOUT_S}s)"
    run_judge "$candidate_id" "timeout" "$bench_log" "$serve_cmd" "$bench_cmd" "vllm bench serve timed out after ${BENCH_TIMEOUT_S}s"
  else
    echo "bench_failed ${candidate_id} (exit ${bench_rc})"
    run_judge "$candidate_id" "bench_failed" "$bench_log" "$serve_cmd" "$bench_cmd" "vllm bench serve exited ${bench_rc}"
  fi
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] summarize: ${PYTHON} ${JUDGE} --summarize-only --results-jsonl ${RESULTS_JSONL} --sla-json ${SLA_JSON}"
  echo "dry-run complete: ${#CANDIDATES[@]} serve commands and matching bench commands; no processes started"
  exit 0
fi

stop_server

# 11. Summarize. Exit 0 even if no SLA passers.
"$PYTHON" "$JUDGE" --summarize-only --results-jsonl "$RESULTS_JSONL" --sla-json "$SLA_JSON"
exit 0
