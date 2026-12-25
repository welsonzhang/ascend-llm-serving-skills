#!/usr/bin/env python3
"""Validate Ascend NPU cookbook benchmark configs.

The validator is intentionally shallow: it proves that every config can be
loaded, translated into bounded candidate commands, and checked against the
known server flag surface. It does not launch model servers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import shlex
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import yaml

FRAMEWORKS = ("mindie", "vllm_ascend", "sglang_ascend")
ALLOWED_SOURCE_KINDS = {"npu_llm_serving_cookbook"}
# Canonical status for operator-disabled stacks. The second value is accepted
# only as an upstream/legacy alias so copied configs still validate.
DISABLED_SUPPORT_STATUSES = {
    "user_excluded",
    "not_verified_at_recorded_head",
}

SEQUENCE_LIMIT_KEY = {
    "mindie": "max_seq_len",
    "vllm_ascend": "max_model_len",
    "sglang_ascend": "context_length",
}

# MindIE 3.x is configured through conf/config.json rather than CLI flags.
# Cookbook keys are logical names mapped to the JSON paths below.
MINDIE_CONFIG_PATHS = {
    "model_name": ("ModelDeployConfig", "ModelConfig", 0, "modelName"),
    "model_weight_path": ("ModelDeployConfig", "ModelConfig", 0, "modelWeightPath"),
    "world_size": ("ModelDeployConfig", "ModelConfig", 0, "worldSize"),
    "npu_device_ids": ("ModelDeployConfig", "ModelConfig", 0, "npuDeviceIds"),
    "trust_remote_code": (
        "ModelDeployConfig",
        "ModelConfig",
        0,
        "trustRemoteCode",
    ),
    "max_seq_len": ("ModelDeployConfig", "maxSeqLen"),
    "max_input_token_len": ("ModelDeployConfig", "maxInputTokenLen"),
    "truncation": ("ModelDeployConfig", "truncation"),
    "max_prefill_tokens": ("ScheduleConfig", "maxPrefillTokens"),
    "max_prefill_batch_size": ("ScheduleConfig", "maxPrefillBatchSize"),
    "max_iter_times": ("ScheduleConfig", "maxIterTimes"),
    "max_batch_size": ("ScheduleConfig", "maxBatchSize"),
    "max_preempt_count": ("ScheduleConfig", "maxPreemptCount"),
    "template_type": ("ScheduleConfig", "templateType"),
}

PRECISION_VALUES = {"auto", "float16", "bfloat16"}

BENCHMARK_BACKEND_ENDPOINTS = {
    "openai": "/v1/completions",
    "openai-chat": "/v1/chat/completions",
}

FORBIDDEN_SEARCH_KEYS = {
    "model_name",
    "model_path",
    "model_weight_path",
    "modelName",
    "modelWeightPath",
    "tokenizer",
    "device",
    "host",
    "port",
    "dtype",
    "kv_cache_dtype",
    "quantization",
    "npu_device_ids",
    "npuDeviceIds",
    "served_model_name",
    "trust_remote_code",
}

MEMORY_FRACTION_SEARCH_KEYS = {
    "gpu_memory_utilization",
    "mem_fraction_static",
}

ALLOWED_SLA_KEYS = {
    "max_p50_ttft_ms",
    "max_p50_tpot_ms",
    "min_success_rate",
    "max_p50_e2e_ms",
    "max_p50_itl_ms",
    "max_p99_itl_ms",
}

DEPRECATED_SLA_KEYS = {
    "max_p99_ttft_ms": "max_p50_ttft_ms",
    "max_p99_tpot_ms": "max_p50_tpot_ms",
    "max_p99_e2e_ms": "max_p50_e2e_ms",
    "max_ttft_ms": "max_p50_ttft_ms",
    "max_tpot_ms": "max_p50_tpot_ms",
    "max_e2e_ms": "max_p50_e2e_ms",
}

STATIC_SERVER_FLAGS = {
    "mindie": set(MINDIE_CONFIG_PATHS),
    "vllm_ascend": {
        "tensor_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "dtype",
        "kv_cache_dtype",
        "gpu_memory_utilization",  # vLLM Ascend still uses this flag name today
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "block_size",
        "host",
        "port",
        "trust_remote_code",
        "distributed_executor_backend",
        "enforce_eager",
        "compilation_config",
        "quantization",
        "served_model_name",
        "async_scheduling",
        "additional_config",
    },
    "sglang_ascend": {
        "model_path",
        "device",
        "tp_size",
        "context_length",
        "mem_fraction_static",
        "max_running_requests",
        "chunked_prefill_size",
        "attention_backend",
        "host",
        "port",
        "trust_remote_code",
        "dtype",
        "schedule_policy",
    },
}

NEGATIVE_FLAGS = {
    ("vllm_ascend", "enable_chunked_prefill"): "--no-enable-chunked-prefill",
    ("vllm_ascend", "enable_prefix_caching"): "--no-enable-prefix-caching",
    ("vllm_ascend", "trust_remote_code"): "--no-trust-remote-code",
}

MODEL_ID_FLAG = {
    "mindie": "model_name",
    "sglang_ascend": "model_path",
}

PARALLEL_SIZE_FLAG = {
    "mindie": "world_size",
    "vllm_ascend": "tensor_parallel_size",
    "sglang_ascend": "tp_size",
}

ALLOWED_CANDIDATE_GENERATIONS = {"baseline_first_bounded_product"}

HELP_EXTENSIONS = {".txt", ".log", ".out", ".md"}

HELP_FILE_HINTS = {
    "mindie": ("mindie",),
    "vllm_ascend": ("vllm", "serve"),
    "sglang_ascend": ("sglang", "launch"),
}


def flag_name(framework: str, key: str) -> str:
    return "--" + key.replace("_", "-")


def _rendered_flag(framework: str, key: str, value: Any) -> str | None:
    if value is None:
        return None
    if value is False:
        return NEGATIVE_FLAGS.get((framework, key))
    return flag_name(framework, key)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [value]


def _enabled(config: dict[str, Any], framework: str) -> bool:
    return bool(config.get("frameworks", {}).get(framework, {}).get("enabled", False))


def _dataset_limits(dataset: dict[str, Any]) -> tuple[int, int, int]:
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a mapping")
    input_len = dataset.get("input_len")
    output_len = dataset.get("output_len")
    if not isinstance(input_len, list) or not isinstance(output_len, list):
        raise ValueError("dataset.input_len and dataset.output_len must be lists")
    if len(input_len) != len(output_len):
        raise ValueError("dataset.input_len and dataset.output_len must be aligned")
    if not input_len:
        raise ValueError("dataset.input_len and dataset.output_len must not be empty")
    for label, values in (("input_len", input_len), ("output_len", output_len)):
        for value in values:
            if type(value) is not int or value < 1:
                raise ValueError(f"dataset.{label} entries must be positive integers")
    scenario_names = dataset.get("scenario_names")
    if not isinstance(scenario_names, list) or len(scenario_names) != len(input_len):
        raise ValueError(
            "dataset.scenario_names must be a list aligned with input_len/output_len"
        )
    num_prompts = dataset.get("num_prompts")
    if type(num_prompts) is not int or num_prompts < 1:
        raise ValueError("dataset.num_prompts must be a positive integer")
    max_total = max(i + o for i, o in zip(input_len, output_len, strict=True))
    return max_total, max(input_len), max(output_len)


def _max_required_sequence(dataset: dict[str, Any]) -> int:
    return _dataset_limits(dataset)[0]


def _candidate_dicts(
    base_flags: dict[str, Any],
    search_space: dict[str, Any],
    limit: int,
    *,
    command_for: Callable[[dict[str, Any]], str] | None = None,
) -> list[dict[str, Any]]:
    candidates = []
    signatures = []
    keys = list(search_space)
    values = [_as_list(search_space[key]) for key in keys]
    combinations = (
        base_flags | dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*values)
    )
    for flags in itertools.chain([dict(base_flags)], combinations):
        signature = command_for(flags) if command_for else flags
        if signature in signatures:
            continue
        signatures.append(signature)
        candidates.append(flags)
        if len(candidates) >= limit:
            break
    return candidates


def _command_tokens(
    framework: str,
    config: dict[str, Any],
    flags: dict[str, Any],
) -> list[str]:
    server = config["frameworks"][framework]
    command = shlex.split(server["server_command"])
    model = config["model"]["name"]

    if framework == "vllm_ascend":
        command.append(model)
    if framework == "mindie":
        # MindIE 3.x reads ModelDeployConfig/ScheduleConfig from config.json.
        return command

    for key, value in flags.items():
        flag = _rendered_flag(framework, key, value)
        if flag is None:
            continue
        command.append(flag)
        if not isinstance(value, bool):
            command.append(str(value))

    return command


def render_command(
    framework: str, config: dict[str, Any], flags: dict[str, Any]
) -> str:
    return shlex.join(_command_tokens(framework, config, flags))


def render_config_overrides(
    framework: str, flags: dict[str, Any]
) -> dict[str, Any] | None:
    if framework != "mindie":
        return None
    overrides: dict[str, Any] = {}
    for key, value in flags.items():
        path = MINDIE_CONFIG_PATHS.get(key)
        if path is None:
            continue
        node: Any = overrides
        for index, part in enumerate(path[:-1]):
            next_part = path[index + 1]
            if isinstance(part, int):
                while len(node) <= part:
                    node.append({})
                node = node[part]
            else:
                default: Any = [] if isinstance(next_part, int) else {}
                node = node.setdefault(part, default)
        node[path[-1]] = value
    return overrides


def render_signature(
    framework: str, config: dict[str, Any], flags: dict[str, Any]
) -> str:
    command = render_command(framework, config, flags)
    overrides = render_config_overrides(framework, flags)
    if overrides is None:
        return command
    return command + "\n" + json.dumps(overrides, sort_keys=True)


def _extract_help_flags(text: str) -> set[str]:
    return {
        item.lstrip("-") for item in re.findall(r"--[A-Za-z0-9][A-Za-z0-9_-]*", text)
    }


def _looks_like_help(text: str) -> bool:
    """Reject hand-written flag lists that are not captured CLI help."""
    return re.search(r"(?im)^\s*usage:\s+\S", text) is not None


def load_help_flags(help_dir: Path) -> dict[str, set[str]]:
    help_flags: dict[str, set[str]] = {}
    for framework, hints in HELP_FILE_HINTS.items():
        matches = []
        for path in help_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in HELP_EXTENSIONS:
                continue
            name = path.name.lower()
            if all(hint in name for hint in hints) or (
                framework == "sglang_ascend" and "sglang" in name and "serve" in name
            ):
                matches.append(path)
        if matches:
            flags: set[str] = set()
            for path in matches:
                text = path.read_text(encoding="utf-8", errors="replace")
                if not _looks_like_help(text):
                    continue
                flags.update(_extract_help_flags(text))
            if flags:
                help_flags[framework] = flags
    return help_flags


def _known_flag(
    framework: str,
    key: str,
    help_flags: dict[str, set[str]] | None,
    values: list[Any],
) -> bool:
    static_keys = STATIC_SERVER_FLAGS[framework]
    if key not in static_keys:
        return False
    if framework == "mindie":
        # MindIE keys map to config.json fields, not CLI flags.
        return True
    if help_flags is None or framework not in help_flags:
        return True

    for value in values:
        flag = _rendered_flag(framework, key, value)
        if flag is None:
            continue
        concrete = flag[2:]
        aliases = {concrete, concrete.replace("-", "_"), concrete.replace("_", "-")}
        if not aliases & help_flags[framework]:
            return False
    return True


def _validate_framework(
    config: dict[str, Any],
    framework: str,
    help_flags: dict[str, set[str]] | None,
    max_candidates: int,
) -> list[str]:
    errors: list[str] = []
    server = config["frameworks"].get(framework)
    if not isinstance(server, dict):
        return [f"missing frameworks.{framework}"]
    if not server.get("enabled", False):
        if server.get("support_status") not in DISABLED_SUPPORT_STATUSES:
            return [
                f"{framework}: disabled sections must set "
                "support_status to user_excluded"
            ]
        return []

    if help_flags is not None and framework not in help_flags:
        errors.append(
            f"{framework}: no captured --help snapshot found for enabled framework; "
            "add a --help file to --help-dir or drop --help-dir"
        )

    base_flags = server.get("base_server_flags")
    search_space = server.get("search_space")
    if not isinstance(base_flags, dict):
        errors.append(f"{framework}: base_server_flags must be a mapping")
        base_flags = {}
    if not isinstance(search_space, dict):
        errors.append(f"{framework}: search_space must be a mapping")
        search_space = {}

    model_block = config.get("model")
    model_name = model_block.get("name") if isinstance(model_block, dict) else None
    precision = model_block.get("precision") if isinstance(model_block, dict) else None
    model_flag = MODEL_ID_FLAG.get(framework)
    if model_flag is not None and isinstance(model_name, str):
        if model_flag not in base_flags:
            errors.append(
                f"{framework}: base_server_flags.{model_flag} must be set to model.name ({model_name!r})"
            )
        elif base_flags[model_flag] != model_name:
            errors.append(
                f"{framework}: base_server_flags.{model_flag} ({base_flags[model_flag]!r}) must match model.name ({model_name!r})"
            )

    if framework == "mindie":
        config_file = server.get("config_file")
        if not isinstance(config_file, str) or not config_file.strip():
            errors.append(
                "mindie: config_file must be set to the MindIE conf/config.json path"
            )

    if framework in ("vllm_ascend", "sglang_ascend") and precision in (
        "float16",
        "bfloat16",
    ):
        dtype = base_flags.get("dtype")
        if dtype != precision:
            errors.append(
                f"{framework}: base_server_flags.dtype ({dtype!r}) must match "
                f"model.precision ({precision!r})"
            )

    if framework == "sglang_ascend" and base_flags.get("device") == "npu":
        attention_backend = base_flags.get("attention_backend")
        if not isinstance(attention_backend, str) or not attention_backend.strip():
            errors.append(
                "sglang_ascend: base_server_flags.attention_backend must be set "
                "to a non-empty backend (for example 'ascend') on NPU"
            )

    server_command_is_valid = isinstance(server.get("server_command"), str)
    if not server_command_is_valid:
        errors.append(f"{framework}: server_command must be a string")

    for key in set(base_flags) | set(search_space):
        values = [base_flags.get(key), *_as_list(search_space.get(key))]
        if not _known_flag(framework, key, help_flags, values):
            if framework == "mindie":
                errors.append(f"{framework}: unknown MindIE config key {key!r}")
            else:
                errors.append(
                    f"{framework}: unknown or unsupported server flag {key!r}"
                )

    can_render = server_command_is_valid and isinstance(model_name, str)
    if can_render:
        render = partial(render_command, framework, config)
        signature = partial(render_signature, framework, config)
        for candidate in _candidate_dicts(
            base_flags, search_space, max_candidates, command_for=signature
        ):
            if not render(candidate):
                errors.append(f"{framework}: rendered an empty command")

    return errors


def _validate_hardware(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    hardware = config.get("hardware")
    if not isinstance(hardware, dict):
        return ["hardware must be a mapping with npu_model and npu_count"]

    npu_model = hardware.get("npu_model")
    if not isinstance(npu_model, str) or not npu_model.strip():
        errors.append("hardware.npu_model must be a non-empty string")

    npu_count = hardware.get("npu_count")
    if type(npu_count) is not int or npu_count < 1:
        errors.append("hardware.npu_count must be a positive integer")

    if "gpu_count" in hardware:
        errors.append("hardware.gpu_count is GPU-only; use hardware.npu_count")

    if "multi_node" in hardware:
        if not isinstance(hardware["multi_node"], bool):
            errors.append("hardware.multi_node must be a boolean")
        elif hardware["multi_node"]:
            errors.append(
                "hardware.multi_node must be false; v1 supports single-node runs only"
            )

    return errors


def _flatten_ints(value: Any) -> list[Any]:
    if isinstance(value, list):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(_flatten_ints(item))
        return flattened
    return [value]


def _validate_mindie_config(
    config: dict[str, Any],
    base_flags: dict[str, Any],
    search_space: dict[str, Any],
    max_input_len: int,
    max_output_len: int,
    npu_count: int | None,
) -> list[str]:
    errors: list[str] = []
    required = (
        "model_name",
        "model_weight_path",
        "world_size",
        "npu_device_ids",
        "max_seq_len",
        "max_input_token_len",
        "max_iter_times",
        "max_batch_size",
        "max_prefill_tokens",
    )
    for key in required:
        if key not in base_flags:
            errors.append(
                f"mindie: base_server_flags.{key} is required for MindIE config.json"
            )

    model_weight_path = base_flags.get("model_weight_path")
    if "model_weight_path" in base_flags and (
        not isinstance(model_weight_path, str) or not model_weight_path.strip()
    ):
        errors.append("mindie: model_weight_path must be a non-empty string")

    min_checks = {
        "max_input_token_len": (max_input_len, "largest input_len"),
        "max_iter_times": (max_output_len, "largest output_len"),
    }
    for key, (minimum, label) in min_checks.items():
        if key in base_flags:
            try:
                value = int(base_flags[key])
            except (TypeError, ValueError):
                errors.append(f"mindie: base {key} is not an integer")
            else:
                if value < minimum:
                    errors.append(
                        f"mindie: base {key} ({value}) is smaller than the {label} ({minimum})"
                    )
        if key in search_space:
            for raw in _as_list(search_space[key]):
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    errors.append(
                        f"mindie: search_space {key} candidate {raw!r} is not an integer"
                    )
                else:
                    if value < minimum:
                        errors.append(
                            f"mindie: search_space {key} candidate {raw} is smaller than the {label} ({minimum})"
                        )

    if "max_prefill_tokens" in base_flags and "max_input_token_len" in base_flags:
        try:
            if int(base_flags["max_prefill_tokens"]) < int(
                base_flags["max_input_token_len"]
            ):
                errors.append(
                    "mindie: max_prefill_tokens must be >= max_input_token_len"
                )
        except (TypeError, ValueError):
            errors.append(
                "mindie: max_prefill_tokens and max_input_token_len must be integers"
            )

    for key in ("max_batch_size", "max_prefill_batch_size"):
        values: list[tuple[str, Any]] = []
        if key in base_flags:
            values.append(("base_server_flags", base_flags[key]))
        if key in search_space:
            values.extend(
                ("search_space", item) for item in _as_list(search_space[key])
            )
        for source, value in values:
            if type(value) is not int or value < 1:
                errors.append(
                    f"mindie: {key} ({value!r}) in {source} must be a positive integer"
                )

    for key in ("truncation", "trust_remote_code"):
        if key in base_flags and not isinstance(base_flags[key], bool):
            errors.append(f"mindie: base_server_flags.{key} must be a boolean")

    if "npu_device_ids" in base_flags:
        device_ids = _flatten_ints(base_flags["npu_device_ids"])
        if not device_ids or any(type(item) is not int for item in device_ids):
            errors.append(
                "mindie: npu_device_ids must be a non-empty nested list of integers"
            )
        else:
            if any(
                item < 0 or (npu_count is not None and item >= npu_count)
                for item in device_ids
            ):
                errors.append(
                    f"mindie: npu_device_ids {device_ids} contains ids outside "
                    f"0..{(npu_count - 1) if npu_count is not None else 'npu_count'}"
                )
            world_size = base_flags.get("world_size")
            if type(world_size) is int and world_size >= 1 and len(device_ids) != world_size:
                errors.append(
                    f"mindie: npu_device_ids has {len(device_ids)} ids but world_size is {world_size}"
                )

    return errors


def validate_config(
    path: Path,
    help_flags: dict[str, set[str]] | None = None,
) -> list[str]:
    errors: list[str] = []
    try:
        config = load_yaml(path)
    except Exception as exc:  # noqa: BLE001
        return [str(exc)]

    if config.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    model = config.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("name"), str):
        errors.append("model.name must be set")
    if isinstance(model, dict):
        precision = model.get("precision")
        if precision is not None and precision not in PRECISION_VALUES:
            errors.append(
                f"model.precision must be one of {sorted(PRECISION_VALUES)}"
            )
    source = config.get("source")
    source_kind = source.get("kind") if isinstance(source, dict) else None
    if source_kind not in ALLOWED_SOURCE_KINDS:
        errors.append(f"source.kind must be one of {sorted(ALLOWED_SOURCE_KINDS)}")

    errors.extend(_validate_hardware(config))

    try:
        required_sequence, max_input_len, max_output_len = _dataset_limits(
            config.get("dataset")
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))
        required_sequence = max_input_len = max_output_len = 0

    search = config.get("search")
    if not isinstance(search, dict):
        errors.append("search must be a mapping")
        max_candidates = 1
    else:
        try:
            max_candidates = int(search.get("max_candidates_per_framework", 0))
        except (TypeError, ValueError):
            errors.append("search.max_candidates_per_framework must be an integer")
            max_candidates = 1
        if max_candidates < 1:
            errors.append("search.max_candidates_per_framework must be positive")
            max_candidates = 1
        generation = search.get("candidate_generation")
        if (
            generation is not None
            and generation not in ALLOWED_CANDIDATE_GENERATIONS
        ):
            errors.append(
                "search.candidate_generation must be one of "
                f"{sorted(ALLOWED_CANDIDATE_GENERATIONS)}"
            )
        tier = search.get("tier")
        if tier is not None and (type(tier) is not int or tier < 1):
            errors.append("search.tier must be a positive integer")

    frameworks = config.get("frameworks")
    if not isinstance(frameworks, dict):
        return errors + ["frameworks must be a mapping"]

    for name in sorted(set(frameworks) - set(FRAMEWORKS)):
        errors.append(
            f"unknown framework section {name!r}; supported frameworks are {sorted(FRAMEWORKS)}"
        )

    hardware = config.get("hardware")
    npu_count = hardware.get("npu_count") if isinstance(hardware, dict) else None
    if type(npu_count) is not int or npu_count < 1:
        npu_count = None

    for framework in FRAMEWORKS:
        errors.extend(
            _validate_framework(config, framework, help_flags, max_candidates)
        )

    for framework in FRAMEWORKS:
        if not _enabled(config, framework):
            continue
        key = SEQUENCE_LIMIT_KEY[framework]
        fw = frameworks[framework]
        base_flags = fw.get("base_server_flags", {}) or {}
        search_space = fw.get("search_space", {}) or {}
        if not isinstance(base_flags, dict) or not isinstance(search_space, dict):
            continue

        for search_key in search_space:
            if search_key in FORBIDDEN_SEARCH_KEYS:
                errors.append(
                    f"{framework}: search_space key {search_key!r} is fairness-sensitive and must not be searched"
                )
            elif search_key in MEMORY_FRACTION_SEARCH_KEYS:
                errors.append(
                    f"{framework}: search_space key {search_key!r} must stay in base_server_flags (do not search memory fractions by default)"
                )

        try:
            if framework == "sglang_ascend":
                base_value = int(base_flags.get(key, required_sequence))
            else:
                base_value = int(base_flags.get(key, 0))
        except (TypeError, ValueError):
            errors.append(f"{framework}: base {key} is not an integer")
            continue
        if base_value < required_sequence:
            errors.append(
                f"{framework}: base {key} ({base_value}) is smaller than the largest dataset scenario ({required_sequence})"
            )

        if key in search_space:
            for value in _as_list(search_space[key]):
                try:
                    if int(value) < required_sequence:
                        errors.append(
                            f"{framework}: search_space {key} candidate {value} is smaller than the largest dataset scenario ({required_sequence})"
                        )
                except (TypeError, ValueError):
                    errors.append(
                        f"{framework}: search_space {key} candidate {value!r} is not an integer"
                    )

        parallel_key = PARALLEL_SIZE_FLAG.get(framework)
        if parallel_key is not None and npu_count is not None:
            parallel_values: list[tuple[str, Any]] = []
            if parallel_key in base_flags:
                parallel_values.append(
                    ("base_server_flags", base_flags[parallel_key])
                )
            if parallel_key in search_space:
                parallel_values.extend(
                    ("search_space", value)
                    for value in _as_list(search_space[parallel_key])
                )
            for source, value in parallel_values:
                if type(value) is not int or value < 1 or value > npu_count:
                    errors.append(
                        f"{framework}: {parallel_key} ({value!r}) in {source} must be an integer between 1 and npu_count ({npu_count})"
                    )

        if framework == "mindie":
            errors.extend(
                _validate_mindie_config(
                    config,
                    base_flags,
                    search_space,
                    max_input_len,
                    max_output_len,
                    npu_count,
                )
            )

    benchmark = config.get("benchmark")
    if not isinstance(benchmark, dict):
        errors.append("benchmark must be a mapping")
    else:
        output_dir = benchmark.get("output_dir")
        if not isinstance(output_dir, str) or not output_dir.strip():
            errors.append("benchmark.output_dir must be a non-empty string")
        backend = benchmark.get("backend")
        endpoint = benchmark.get("endpoint")
        if backend not in BENCHMARK_BACKEND_ENDPOINTS:
            errors.append(
                f"benchmark.backend must be one of {sorted(BENCHMARK_BACKEND_ENDPOINTS)}"
            )
        elif endpoint != BENCHMARK_BACKEND_ENDPOINTS[backend]:
            errors.append(
                f"benchmark.endpoint ({endpoint!r}) must be "
                f"{BENCHMARK_BACKEND_ENDPOINTS[backend]!r} for "
                f"benchmark.backend {backend!r}"
            )
        tokenizer = benchmark.get("tokenizer")
        model_tokenizer = model.get("tokenizer") if isinstance(model, dict) else None
        if (
            isinstance(tokenizer, str)
            and isinstance(model_tokenizer, str)
            and tokenizer != model_tokenizer
        ):
            errors.append(
                f"benchmark.tokenizer ({tokenizer!r}) must match model.tokenizer ({model_tokenizer!r})"
            )

    sla_block = (
        config.get("benchmark", {}).get("sla")
        if isinstance(config.get("benchmark"), dict)
        else None
    )
    if sla_block is None:
        sla_block = config.get("sla")
    if sla_block is not None and not isinstance(sla_block, dict):
        errors.append("sla: expected a mapping of thresholds")
    if isinstance(sla_block, dict):
        for key, value in sla_block.items():
            if key in DEPRECATED_SLA_KEYS:
                errors.append(
                    f"sla: {key!r} is deprecated; use {DEPRECATED_SLA_KEYS[key]!r} (see references/result-schema.md)"
                )
            elif key not in ALLOWED_SLA_KEYS:
                errors.append(
                    f"sla: unknown key {key!r}; allowed keys are {sorted(ALLOWED_SLA_KEYS)}"
                )

            elif (
                type(value) not in (int, float)
                or (isinstance(value, float) and not math.isfinite(value))
                or value < 0
                or (key == "min_success_rate" and value > 1)
            ):
                errors.append(f"sla: invalid threshold for {key}: {value!r}")

    return errors


def iter_config_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.rglob("*.yaml")))
            files.extend(sorted(path.rglob("*.yml")))
        else:
            files.append(path)
    return sorted(dict.fromkeys(files))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--help-dir", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--print-commands",
        action="store_true",
        help="Print the baseline for each enabled framework",
    )
    output.add_argument(
        "--print-candidates",
        action="store_true",
        help="Print every distinct candidate command in the bounded sweep",
    )
    args = parser.parse_args()

    if args.help_dir is not None and not args.help_dir.is_dir():
        print(
            f"{args.help_dir}: --help-dir does not exist or is not a directory",
            file=sys.stderr,
        )
        raise SystemExit(1)

    help_flags = load_help_flags(args.help_dir) if args.help_dir else None
    failed = False
    for path in iter_config_files(args.paths):
        errors = validate_config(path, help_flags)
        if errors:
            failed = True
            for error in errors:
                print(f"{path}: {error}")
            continue

        if args.print_commands or args.print_candidates:
            config = load_yaml(path)
            limit = int(config["search"].get("max_candidates_per_framework", 1))
            for framework in FRAMEWORKS:
                if not _enabled(config, framework):
                    continue
                server = config["frameworks"][framework]
                render = partial(render_command, framework, config)
                signature = partial(render_signature, framework, config)
                candidates = _candidate_dicts(
                    server["base_server_flags"],
                    server["search_space"],
                    limit if args.print_candidates else 1,
                    command_for=signature,
                )
                for index, candidate in enumerate(candidates, start=1):
                    label = (
                        f" candidate {index}/{len(candidates)}"
                        if args.print_candidates
                        else ""
                    )
                    print(f"# {path.name} {framework}{label}")
                    if framework == "mindie":
                        print(f"# config_file: {server.get('config_file', '')}")
                        overrides = render_config_overrides(framework, candidate)
                        print(
                            "# config_overrides: "
                            + json.dumps(overrides, sort_keys=True)
                        )
                    print(render(candidate))

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
