from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "skills" / "npu-llm-serving-auto-benchmark"
VALIDATOR = SKILL_ROOT / "scripts" / "validate_cookbook_configs.py"
CONFIG_ROOT = SKILL_ROOT / "configs" / "cookbook-npu"


def load_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_cookbook_configs", VALIDATOR
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def minimal_config(**overrides):
    cfg = {
        "schema_version": 1,
        "source": {
            "kind": "npu_llm_serving_cookbook",
            "source_recipe_file": "fixture.yaml",
        },
        "model": {
            "name": "Qwen/Qwen2.5-7B-Instruct",
            "tokenizer": "Qwen/Qwen2.5-7B-Instruct",
            "precision": "bfloat16",
            "quantization": "model default",
        },
        "hardware": {
            "npu_model": "ascend910b",
            "npu_count": 1,
            "multi_node": False,
        },
        "dataset": {
            "kind": "random",
            "num_prompts": 80,
            "scenario_names": ["chat", "summarization"],
            "input_len": [1000, 8000],
            "output_len": [1000, 1000],
        },
        "benchmark": {
            "endpoint": "/v1/chat/completions",
            "backend": "openai-chat",
            "tokenizer": "Qwen/Qwen2.5-7B-Instruct",
            "sla": {
                "max_p50_ttft_ms": 1500,
                "max_p50_tpot_ms": 40,
                "min_success_rate": 0.99,
            },
            "output_dir": "./auto_benchmark_results/cookbook-npu/fixture",
        },
        "search": {
            "tier": 2,
            "max_candidates_per_framework": 8,
            "candidate_generation": "baseline_first_bounded_product",
            "resume": True,
        },
        "frameworks": {
            "mindie": {
                "enabled": True,
                "server_command": "mindie_llm_server",
                "config_file": "/usr/local/Ascend/mindie/latest/mindie-service/conf/config.json",
                "base_server_flags": {
                    "model_name": "Qwen/Qwen2.5-7B-Instruct",
                    "model_weight_path": "Qwen/Qwen2.5-7B-Instruct",
                    "world_size": 1,
                    "npu_device_ids": [[0]],
                    "max_seq_len": 12288,
                    "max_input_token_len": 8192,
                    "truncation": False,
                    "max_iter_times": 1024,
                    "max_prefill_tokens": 8192,
                    "max_prefill_batch_size": 8,
                    "max_batch_size": 8,
                    "trust_remote_code": False,
                },
                "search_space": {
                    "max_batch_size": [8, 16],
                },
            },
            "vllm_ascend": {
                "enabled": True,
                "server_command": "vllm serve",
                "base_server_flags": {
                    "tensor_parallel_size": 1,
                    "max_model_len": 12288,
                    "dtype": "bfloat16",
                    "max_num_seqs": 64,
                },
                "search_space": {
                    "max_num_seqs": [64, 128],
                    "max_num_batched_tokens": [4096, 8192],
                },
            },
            "sglang_ascend": {
                "enabled": True,
                "server_command": "python -m sglang.launch_server",
                "base_server_flags": {
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "device": "npu",
                    "attention_backend": "ascend",
                    "tp_size": 1,
                    "context_length": 12288,
                    "mem_fraction_static": 0.8,
                    "dtype": "bfloat16",
                },
                "search_space": {
                    "max_running_requests": [32, 64],
                    "chunked_prefill_size": [4096, 8192],
                },
            },
        },
    }
    for key, value in overrides.items():
        cfg[key] = value
    return cfg


class NpuValidatorUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_validator()

    def write_tmp(self, config: dict) -> Path:
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False, encoding="utf-8"
        )
        with tmp:
            yaml.safe_dump(config, tmp)
        return Path(tmp.name)

    def test_framework_constants(self) -> None:
        self.assertEqual(
            self.mod.FRAMEWORKS,
            ("mindie", "vllm_ascend", "sglang_ascend"),
        )
        self.assertEqual(
            self.mod.ALLOWED_SOURCE_KINDS, {"npu_llm_serving_cookbook"}
        )

    def test_validate_minimal_config_ok(self) -> None:
        path = self.write_tmp(minimal_config())
        self.assertEqual(self.mod.validate_config(path), [])

    def test_reject_wrong_source_kind(self) -> None:
        cfg = minimal_config()
        cfg["source"]["kind"] = "llm_serving_cookbook"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("source.kind" in e for e in errors))

    def test_reject_short_sequence_limit(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["base_server_flags"]["max_model_len"] = 1000
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("max_model_len" in e for e in errors))

    def test_render_commands_are_framework_native(self) -> None:
        cfg = minimal_config()
        vllm = self.mod.render_command(
            "vllm_ascend", cfg, cfg["frameworks"]["vllm_ascend"]["base_server_flags"]
        )
        self.assertIn("vllm serve Qwen/Qwen2.5-7B-Instruct", vllm)
        self.assertIn("--tensor-parallel-size 1", vllm)

        sgl = self.mod.render_command(
            "sglang_ascend",
            cfg,
            cfg["frameworks"]["sglang_ascend"]["base_server_flags"],
        )
        self.assertIn("--model-path Qwen/Qwen2.5-7B-Instruct", sgl)
        self.assertIn("--device npu", sgl)
        self.assertIn("--tp-size 1", sgl)

        mindie = self.mod.render_command(
            "mindie", cfg, cfg["frameworks"]["mindie"]["base_server_flags"]
        )
        self.assertEqual(mindie, "mindie_llm_server")
        overrides = self.mod.render_config_overrides(
            "mindie", cfg["frameworks"]["mindie"]["base_server_flags"]
        )
        model_cfg = overrides["ModelDeployConfig"]["ModelConfig"][0]
        self.assertEqual(model_cfg["modelName"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(overrides["ModelDeployConfig"]["maxSeqLen"], 12288)
        self.assertEqual(overrides["ScheduleConfig"]["maxBatchSize"], 8)

    def test_mindie_requires_config_file(self) -> None:
        cfg = minimal_config()
        del cfg["frameworks"]["mindie"]["config_file"]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("config_file" in e for e in errors))

    def test_reject_mindie_short_max_input_token_len(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["mindie"]["base_server_flags"]["max_input_token_len"] = 1000
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("max_input_token_len" in e for e in errors))

    def test_reject_mindie_max_iter_times_too_small(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["mindie"]["base_server_flags"]["max_iter_times"] = 100
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("max_iter_times" in e for e in errors))

    def test_reject_mindie_world_size_above_npu_count(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["mindie"]["base_server_flags"]["world_size"] = 2
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("world_size" in e for e in errors))

    def test_reject_mindie_invalid_npu_device_ids(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["mindie"]["base_server_flags"]["npu_device_ids"] = [[3]]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("npu_device_ids" in e for e in errors))

    def test_reject_precision_dtype_mismatch(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["base_server_flags"]["dtype"] = "float16"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("dtype" in e for e in errors))

    def test_reject_unknown_precision(self) -> None:
        cfg = minimal_config()
        cfg["model"]["precision"] = "int4"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("precision" in e for e in errors))

    def test_reject_sglang_missing_attention_backend(self) -> None:
        cfg = minimal_config()
        del cfg["frameworks"]["sglang_ascend"]["base_server_flags"]["attention_backend"]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("attention_backend" in e for e in errors))

    def test_reject_benchmark_endpoint_backend_mismatch(self) -> None:
        cfg = minimal_config()
        cfg["benchmark"]["endpoint"] = "/v1/completions"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("endpoint" in e and "openai-chat" in e for e in errors))

    def test_reject_unknown_benchmark_backend(self) -> None:
        cfg = minimal_config()
        cfg["benchmark"]["backend"] = "openai-compatible"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("benchmark.backend" in e for e in errors))

    def test_reject_benchmark_tokenizer_mismatch(self) -> None:
        cfg = minimal_config()
        cfg["benchmark"]["tokenizer"] = "other/tokenizer"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("benchmark.tokenizer" in e for e in errors))

    def test_reject_fairness_sensitive_search_keys(self) -> None:
        keys = (
            "model_name",
            "model_path",
            "device",
            "host",
            "port",
            "dtype",
            "kv_cache_dtype",
            "quantization",
        )
        for key in keys:
            with self.subTest(key=key):
                cfg = minimal_config()
                cfg["frameworks"]["vllm_ascend"]["search_space"][key] = ["x"]
                path = self.write_tmp(cfg)
                errors = self.mod.validate_config(path)
                self.assertTrue(
                    any(key in e and "search" in e for e in errors),
                    errors,
                )

    def test_reject_memory_fraction_in_search_space(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["search_space"][
            "gpu_memory_utilization"
        ] = [0.8, 0.9]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(
            any(
                "gpu_memory_utilization" in e and "base_server_flags" in e
                for e in errors
            ),
            errors,
        )

    def test_reject_unknown_flag(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["base_server_flags"]["cuda_graph"] = True
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("cuda_graph" in e for e in errors))

    def test_reject_gpu_hardware_field_as_required_npu(self) -> None:
        cfg = minimal_config()
        del cfg["hardware"]["npu_count"]
        cfg["hardware"]["gpu_count"] = 1
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("npu_count" in e for e in errors))

    def _disable_framework(self, cfg: dict, framework: str, **fields) -> dict:
        section = {"enabled": False}
        section.update(fields)
        cfg["frameworks"][framework] = section
        return cfg

    def test_disabled_framework_user_excluded_validates(self) -> None:
        cfg = self._disable_framework(
            minimal_config(),
            "sglang_ascend",
            support_status="user_excluded",
        )
        path = self.write_tmp(cfg)
        self.assertEqual(self.mod.validate_config(path), [])

    def test_disabled_framework_legacy_status_still_accepted(self) -> None:
        cfg = self._disable_framework(
            minimal_config(),
            "mindie",
            support_status="not_verified_at_recorded_head",
        )
        path = self.write_tmp(cfg)
        self.assertEqual(self.mod.validate_config(path), [])

    def test_disabled_framework_without_status_fails(self) -> None:
        cfg = self._disable_framework(minimal_config(), "vllm_ascend")
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("user_excluded" in e for e in errors))

    def test_disabled_framework_wrong_status_fails(self) -> None:
        cfg = self._disable_framework(
            minimal_config(),
            "vllm_ascend",
            support_status="unsupported",
        )
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("user_excluded" in e for e in errors))


    def test_reject_malformed_model_block_without_crashing(self) -> None:
        cfg = minimal_config()
        cfg["model"] = "Qwen/Qwen2.5-7B-Instruct"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("model" in e for e in errors))

    def test_reject_malformed_source_block_without_crashing(self) -> None:
        cfg = minimal_config()
        cfg["source"] = "npu_llm_serving_cookbook"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("source" in e for e in errors))

    def test_reject_unknown_framework_section(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["tensorrt_llm"] = {
            "enabled": True,
            "server_command": "trtllm-serve",
            "base_server_flags": {},
            "search_space": {},
        }
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(
            any("tensorrt_llm" in e and "unknown framework" in e for e in errors)
        )

    def test_reject_mindie_model_flag_mismatch(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["mindie"]["base_server_flags"]["model_name"] = "other/model"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(
            any("model_name" in e and "model.name" in e for e in errors)
        )

    def test_reject_sglang_missing_model_path(self) -> None:
        cfg = minimal_config()
        del cfg["frameworks"]["sglang_ascend"]["base_server_flags"]["model_path"]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("model_path" in e for e in errors))

    def test_reject_vllm_tp_above_single_card(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["vllm_ascend"]["base_server_flags"][
            "tensor_parallel_size"
        ] = 2
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("tensor_parallel_size" in e for e in errors))

    def test_reject_sglang_tp_above_single_card(self) -> None:
        cfg = minimal_config()
        cfg["frameworks"]["sglang_ascend"]["search_space"]["tp_size"] = [1, 2]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("tp_size" in e for e in errors))

    def test_reject_multi_node_hardware(self) -> None:
        cfg = minimal_config()
        cfg["hardware"]["multi_node"] = True
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("multi_node" in e for e in errors))

    def test_reject_scenario_names_length_mismatch(self) -> None:
        cfg = minimal_config()
        cfg["dataset"]["scenario_names"] = ["chat"]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("scenario_names" in e for e in errors))

    def test_reject_zero_num_prompts(self) -> None:
        cfg = minimal_config()
        cfg["dataset"]["num_prompts"] = 0
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("num_prompts" in e for e in errors))

    def test_reject_unknown_candidate_generation(self) -> None:
        cfg = minimal_config()
        cfg["search"]["candidate_generation"] = "full_cartesian"
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("candidate_generation" in e for e in errors))

    def test_reject_missing_benchmark_output_dir(self) -> None:
        cfg = minimal_config()
        del cfg["benchmark"]["output_dir"]
        path = self.write_tmp(cfg)
        errors = self.mod.validate_config(path)
        self.assertTrue(any("output_dir" in e for e in errors))

    def test_baseline_is_first_candidate_and_limit_is_bounded(self) -> None:
        cfg = minimal_config()
        server = cfg["frameworks"]["vllm_ascend"]
        render = lambda flags: self.mod.render_command("vllm_ascend", cfg, flags)
        candidates = self.mod._candidate_dicts(
            server["base_server_flags"],
            server["search_space"],
            4,
            command_for=render,
        )
        self.assertEqual(len(candidates), 4)
        self.assertEqual(candidates[0], server["base_server_flags"])
        commands = [render(candidate) for candidate in candidates]
        self.assertEqual(len(set(commands)), 4)

    def test_help_flags_require_snapshot_for_enabled_framework(self) -> None:
        path = self.write_tmp(minimal_config())
        errors = self.mod.validate_config(path, help_flags={})
        self.assertTrue(any("help" in e for e in errors))

    def test_help_flags_accept_known_flags_and_reject_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            help_dir = Path(tmp)
            names = {
                "mindie": "mindie_help.txt",
                "vllm_ascend": "vllm_serve_help.txt",
                "sglang_ascend": "sglang_launch_help.txt",
            }
            for framework, filename in names.items():
                flags = "\n".join(
                    f"--{key.replace('_', '-')}"
                    for key in self.mod.STATIC_SERVER_FLAGS[framework]
                )
                (help_dir / filename).write_text(
                    f"usage: {framework} [options]\n{flags}\n",
                    encoding="utf-8",
                )
            path = self.write_tmp(minimal_config())
            help_flags = self.mod.load_help_flags(help_dir)
            self.assertEqual(self.mod.validate_config(path, help_flags), [])

            vllm_help = help_dir / names["vllm_ascend"]
            vllm_help.write_text(
                vllm_help.read_text(encoding="utf-8").replace(
                    "--max-num-seqs", "--max-num-seqs-v2"
                ),
                encoding="utf-8",
            )
            drifted = self.mod.load_help_flags(help_dir)
            errors = self.mod.validate_config(path, drifted)
            self.assertTrue(any("max_num_seqs" in e for e in errors))

    def test_help_snapshot_requires_usage_header(self) -> None:
        cfg = minimal_config()
        path = self.write_tmp(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            help_dir = Path(tmp)
            for framework, filename in {
                "mindie": "mindie_help.txt",
                "vllm_ascend": "vllm_serve_help.txt",
                "sglang_ascend": "sglang_launch_help.txt",
            }.items():
                flags = "\n".join(
                    f"--{key.replace('_', '-')}"
                    for key in self.mod.STATIC_SERVER_FLAGS[framework]
                )
                (help_dir / filename).write_text(flags, encoding="utf-8")
            self.assertEqual(self.mod.load_help_flags(help_dir), {})
            errors = self.mod.validate_config(
                path, self.mod.load_help_flags(help_dir)
            )
            self.assertTrue(any("--help snapshot" in e for e in errors))

    def test_help_snapshot_accepts_usage_header_and_all_flags(self) -> None:
        cfg = minimal_config()
        path = self.write_tmp(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            help_dir = Path(tmp)
            for framework, filename in {
                "mindie": "mindie_help.txt",
                "vllm_ascend": "vllm_serve_help.txt",
                "sglang_ascend": "sglang_launch_help.txt",
            }.items():
                flags = "\n".join(
                    f"--{key.replace('_', '-')}"
                    for key in self.mod.STATIC_SERVER_FLAGS[framework]
                )
                (help_dir / filename).write_text(
                    f"usage: {framework} [options]\n{flags}\n",
                    encoding="utf-8",
                )
            self.assertEqual(
                self.mod.validate_config(path, self.mod.load_help_flags(help_dir)),
                [],
            )


class NpuCookbookConfigsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_validator()

    def config_paths(self) -> list[Path]:
        return sorted(CONFIG_ROOT.glob("*.yaml"))

    def load_config(self, path: Path) -> dict:
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_expected_cookbook_files_exist(self) -> None:
        names = {p.name for p in self.config_paths()}
        self.assertEqual(
            names,
            {
                "qwen2.5-7b-instruct.yaml",
                "llama-3.1-8b-instruct.yaml",
                "qwen2.5-14b-instruct.yaml",
                "qwen3.5-9b.yaml",
            },
        )

    def test_all_cookbook_configs_validate(self) -> None:
        for path in self.config_paths():
            with self.subTest(path=path.name):
                self.assertEqual(self.mod.validate_config(path), [])

    def test_every_config_has_three_enabled_frameworks(self) -> None:
        for path in self.config_paths():
            if path.name == "qwen3.5-9b.yaml":
                continue
            with self.subTest(path=path.name):
                config = self.load_config(path)
                self.assertEqual(
                    set(config["frameworks"]),
                    {"mindie", "vllm_ascend", "sglang_ascend"},
                )
                self.assertEqual(config["hardware"]["npu_count"], 1)
                self.assertEqual(config["source"]["kind"], "npu_llm_serving_cookbook")
                for name, section in config["frameworks"].items():
                    self.assertTrue(section["enabled"], name)
                    cmd = self.mod.render_command(
                        name, config, section["base_server_flags"]
                    )
                    self.assertTrue(cmd)
                    if name == "mindie":
                        overrides = self.mod.render_config_overrides(
                            name, section["base_server_flags"]
                        )
                        self.assertIn(
                            config["model"]["name"], json.dumps(overrides)
                        )
                    else:
                        self.assertIn(config["model"]["name"], cmd)

    def test_qwen35_9b_vllm_only_search_cookbook(self) -> None:
        path = CONFIG_ROOT / "qwen3.5-9b.yaml"
        config = self.load_config(path)
        self.assertEqual(config["model"]["name"], "Qwen/Qwen3.5-9B")
        self.assertEqual(
            set(config["frameworks"]),
            {"mindie", "vllm_ascend", "sglang_ascend"},
        )
        for name in ("mindie", "sglang_ascend"):
            section = config["frameworks"][name]
            self.assertFalse(section["enabled"], name)
            self.assertEqual(section["support_status"], "user_excluded")
        vllm = config["frameworks"]["vllm_ascend"]
        self.assertTrue(vllm["enabled"])
        cmd = self.mod.render_command("vllm_ascend", config, vllm["base_server_flags"])
        self.assertIn("Qwen/Qwen3.5-9B", cmd)
        self.assertIn("--max-num-seqs 64", cmd)
        self.assertIn("--max-num-batched-tokens 4096", cmd)
        limit = int(config["search"]["max_candidates_per_framework"])
        candidates = self.mod._candidate_dicts(
            vllm["base_server_flags"],
            vllm["search_space"],
            limit,
            command_for=lambda flags: self.mod.render_command(
                "vllm_ascend", config, flags
            ),
        )
        self.assertEqual(len(candidates), 6)

    def test_cookbook_fairness_contract(self) -> None:
        for path in self.config_paths():
            with self.subTest(path=path.name):
                config = self.load_config(path)
                self.assertEqual(config["model"]["precision"], "bfloat16")
                self.assertEqual(
                    config["benchmark"]["backend"], "openai-chat"
                )
                self.assertEqual(
                    config["benchmark"]["endpoint"], "/v1/chat/completions"
                )
                mindie = config["frameworks"]["mindie"]
                self.assertTrue(mindie["config_file"].endswith("config.json"))
                self.assertEqual(
                    mindie["base_server_flags"]["model_weight_path"],
                    config["model"]["name"],
                )
                sglang = config["frameworks"]["sglang_ascend"]
                self.assertEqual(
                    sglang["base_server_flags"]["attention_backend"], "ascend"
                )
                for framework in ("vllm_ascend", "sglang_ascend"):
                    self.assertEqual(
                        config["frameworks"][framework]["base_server_flags"][
                            "dtype"
                        ],
                        "bfloat16",
                    )

    def test_cli_print_candidates_smoke(self) -> None:
        import subprocess
        import sys

        proc = subprocess.run(
            [
                sys.executable,
                str(VALIDATOR),
                "--print-candidates",
                str(CONFIG_ROOT / "qwen2.5-7b-instruct.yaml"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("vllm_ascend", proc.stdout)
        self.assertIn("mindie", proc.stdout)
        self.assertIn("sglang_ascend", proc.stdout)
        self.assertIn("# config_overrides:", proc.stdout)


class NpuValidatorCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_validator()

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(VALIDATOR), *args],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_print_commands_smoke(self) -> None:
        proc = self.run_cli(
            "--print-commands", str(CONFIG_ROOT / "qwen2.5-7b-instruct.yaml")
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for framework in ("mindie", "vllm_ascend", "sglang_ascend"):
            self.assertIn(framework, proc.stdout)
        headers = [
            line
            for line in proc.stdout.splitlines()
            if line.startswith("# ")
            and len(line.split()) >= 3
            and line.split()[2]
            in ("mindie", "vllm_ascend", "sglang_ascend")
        ]
        self.assertEqual(len(headers), 3)
        self.assertIn("# config_overrides:", proc.stdout)

    def test_help_dir_missing_directory_fails(self) -> None:
        proc = self.run_cli(
            "--help-dir",
            "/tmp/definitely-missing-help-dir-xyz",
            str(CONFIG_ROOT / "qwen2.5-7b-instruct.yaml"),
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("help-dir", proc.stdout + proc.stderr)

    def test_help_dir_roundtrip_cookbook_pass_then_drift_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            help_dir = Path(tmp)
            names = {
                "mindie": "mindie_help.txt",
                "vllm_ascend": "vllm_serve_help.txt",
                "sglang_ascend": "sglang_launch_help.txt",
            }
            for framework, filename in names.items():
                flags = "\n".join(
                    f"--{key.replace('_', '-')}"
                    for key in self.mod.STATIC_SERVER_FLAGS[framework]
                )
                (help_dir / filename).write_text(
                    f"usage: {framework} [options]\n{flags}\n",
                    encoding="utf-8",
                )
            config = str(CONFIG_ROOT / "qwen2.5-7b-instruct.yaml")
            ok = self.run_cli("--help-dir", str(help_dir), config)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            vllm_help = help_dir / names["vllm_ascend"]
            vllm_help.write_text(
                vllm_help.read_text(encoding="utf-8").replace(
                    "--max-num-seqs", "--max-num-seqs-v2"
                ),
                encoding="utf-8",
            )
            drift = self.run_cli("--help-dir", str(help_dir), config)
            self.assertNotEqual(drift.returncode, 0)
            self.assertIn("max_num_seqs", drift.stdout + drift.stderr)


class NpuSkillDocTest(unittest.TestCase):
    def test_skill_md_covers_three_stacks_and_validator(self) -> None:
        text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
        for needle in (
            "mindie",
            "vllm_ascend",
            "sglang_ascend",
            "validate_cookbook_configs.py",
            "npu_count",
            "cookbook-npu",
            "user_excluded",
        ):
            self.assertIn(needle, text)
        for banned in ("tensorrt_llm", "tokenspeed", "trtllm-serve"):
            self.assertNotIn(banned, text)

    def test_skill_md_references_resolve(self) -> None:
        text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("example-plan.yaml", text)
        self.assertIn("--print-commands", text)
        self.assertIn("--help-dir", text)
        for name in re.findall(r"`((?:references|configs|scripts)/[A-Za-z0-9_./-]+)`", text):
            self.assertTrue((SKILL_ROOT / name).exists(), name)

    def test_preflight_docs_use_vllm_help_all(self) -> None:
        for rel in (
            "SKILL.md",
            "../../README.md",
            "configs/cookbook-npu/README.md",
            "references/framework-reference.md",
        ):
            path = SKILL_ROOT / rel
            text = path.read_text(encoding="utf-8")
            self.assertIn("vllm serve --help=all", text, path)
            self.assertNotIn("vllm serve --help >", text, path)

    def test_skill_md_documents_verification_levels(self) -> None:
        text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
        for marker in ("L0", "L1", "L2", "L3", "Verification Levels"):
            self.assertIn(marker, text)

    def test_skill_docs_document_unified_benchmark_client(self) -> None:
        for rel in ("SKILL.md", "references/framework-reference.md"):
            text = (SKILL_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("openai-chat", text, rel)
            self.assertIn("/v1/chat/completions", text, rel)

    def test_benchmark_docs_use_root_base_url_and_endpoint_flag(self) -> None:
        for rel in ("SKILL.md", "references/framework-reference.md"):
            text = (SKILL_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("vllm bench serve --help=all", text, rel)
            self.assertIn("--endpoint /v1/chat/completions", text, rel)
            self.assertNotIn("--base-url http://127.0.0.1:8000/v1", text, rel)


if __name__ == "__main__":
    unittest.main()
