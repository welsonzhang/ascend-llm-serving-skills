from __future__ import annotations

import importlib.util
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
            "precision": "auto",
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
            "endpoint": "/v1/completions",
            "backend": "openai-compatible",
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
                "base_server_flags": {
                    "model_name": "Qwen/Qwen2.5-7B-Instruct",
                    "npu_device_ids": "0",
                    "max_seq_len": 12288,
                    "max_iter_times": 512,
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
                    "dtype": "auto",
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
                    "tp_size": 1,
                    "context_length": 12288,
                    "mem_fraction_static": 0.8,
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
        self.assertIn("mindie_llm_server", mindie)
        self.assertIn("--model-name Qwen/Qwen2.5-7B-Instruct", mindie)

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
                (help_dir / filename).write_text(flags, encoding="utf-8")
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
            },
        )

    def test_all_cookbook_configs_validate(self) -> None:
        for path in self.config_paths():
            with self.subTest(path=path.name):
                self.assertEqual(self.mod.validate_config(path), [])

    def test_every_config_has_three_enabled_frameworks(self) -> None:
        for path in self.config_paths():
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
                    self.assertIn(config["model"]["name"], cmd)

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
        self.assertEqual(proc.stdout.count("# "), 3)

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
                (help_dir / filename).write_text(flags, encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
