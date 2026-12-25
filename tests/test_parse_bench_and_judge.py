import json
import tempfile
import unittest
from pathlib import Path

# Prefer importing via importlib from file path to avoid package layout issues:
import importlib.util

SPEC = Path("skills/npu-llm-serving-auto-benchmark/scripts/parse_bench_and_judge.py")


def _load():
    spec = importlib.util.spec_from_file_location("parse_bench_and_judge", SPEC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE = """
Successful requests:                     160
Benchmark duration (s):                  232.10
Request throughput (req/s):              0.69
Output token throughput (tok/s):         176.47
Total Token throughput (tok/s):          700.00
Mean TTFT (ms):                          2842.81
Median TTFT (ms):                        2050.95
P99 TTFT (ms):                           8966.88
Mean TPOT (ms):                          79.78
Median TPOT (ms):                        78.63
P99 TPOT (ms):                           109.11
Mean ITL (ms):                           79.78
Median ITL (ms):                         49.38
P99 ITL (ms):                            689.31
"""

SLA = {"max_p50_ttft_ms": 1500, "max_p50_tpot_ms": 40, "min_success_rate": 0.99}


class ParseBenchTests(unittest.TestCase):
    def test_parse_medians_as_p50(self):
        m = _load()
        metrics = m.parse_bench_log(SAMPLE)
        self.assertEqual(metrics["successful_requests"], 160.0)
        self.assertEqual(metrics["p50_ttft_ms"], 2050.95)
        self.assertEqual(metrics["p50_tpot_ms"], 78.63)
        self.assertEqual(metrics["output_token_throughput"], 176.47)

    def test_sla_fails_when_over_limits(self):
        m = _load()
        metrics = m.parse_bench_log(SAMPLE)
        passed, rate = m.judge_sla(metrics, SLA, num_prompts=160)
        self.assertFalse(passed)
        self.assertAlmostEqual(rate, 1.0)

    def test_sla_passes_fast_metrics(self):
        m = _load()
        metrics = {
            "successful_requests": 160.0,
            "p50_ttft_ms": 400.0,
            "p50_tpot_ms": 22.0,
            "output_token_throughput": 200.0,
        }
        passed, rate = m.judge_sla(metrics, SLA, num_prompts=160)
        self.assertTrue(passed)
        self.assertAlmostEqual(rate, 1.0)

    def test_summarize_picks_highest_throughput_passer(self):
        m = _load()
        rows = [
            {"status": "ok", "sla": {"passed": True}, "metrics": {"output_token_throughput": 100.0, "p50_ttft_ms": 1, "p50_tpot_ms": 1}, "candidate_id": "a"},
            {"status": "ok", "sla": {"passed": True}, "metrics": {"output_token_throughput": 200.0, "p50_ttft_ms": 1, "p50_tpot_ms": 1}, "candidate_id": "b"},
            {"status": "ok", "sla": {"passed": False}, "metrics": {"output_token_throughput": 900.0, "p50_ttft_ms": 9000, "p50_tpot_ms": 90}, "candidate_id": "c"},
        ]
        summary = m.summarize(rows, SLA)
        self.assertEqual(summary["winner"]["candidate_id"], "b")
        self.assertEqual(len(summary["passers"]), 2)

    def test_append_jsonl(self):
        m = _load()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "results.jsonl"
            m.append_result_row(path, {"candidate_id": "x", "status": "ok"})
            m.append_result_row(path, {"candidate_id": "y", "status": "failed"})
            lines = path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["candidate_id"], "x")

    def test_cli_records_summarization_lengths_and_timeout(self):
        m = _load()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "results.jsonl"
            rc = m.main(
                [
                    "--results-jsonl",
                    str(path),
                    "--candidate-id",
                    "vllm-seqs64-bat4096",
                    "--phase",
                    "cookbook",
                    "--scenario",
                    "summarization",
                    "--input-len",
                    "8000",
                    "--output-len",
                    "1000",
                    "--sla-json",
                    json.dumps(SLA),
                    "--num-prompts",
                    "160",
                    "--status",
                    "timeout",
                    "--failure-reason",
                    "vllm bench serve timed out after 2700s",
                    "--benchmark-command",
                    "vllm bench serve --temperature 0 --random-input-len 8000",
                ]
            )
            self.assertEqual(rc, 0)
            row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["status"], "timeout")
            self.assertEqual(row["workload"]["scenario"], "summarization")
            self.assertEqual(row["workload"]["input_len"], 8000)
            self.assertEqual(row["workload"]["output_len"], 1000)
            self.assertIn("--temperature 0", row["benchmark_command"])


if __name__ == "__main__":
    unittest.main()
