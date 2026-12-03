#!/usr/bin/env python3
"""Unit tests for Orion M4 MacBook Air benchmark harness, plotting, and committed results."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(RESULTS_DIR))

import benchmark_v2
import generate_plots


SAMPLE_ORION_OUTPUT = """
Loading tokenizer...
Prompt: "Write a Python function..." → 19 tokens, mode: ANE full
=== Inference Benchmark (GPT-2 124M, 256 tokens, ANE full) ===
  Prefill:     18.2 ms (19 tokens)
  Decode p50:  9.08 ms
  Decode p90:  9.42 ms
  Decode avg:  9.11 ms
  Throughput:  110 tok/s
  Generated:   256 tokens
  RSS:         298 MB
"""


class TestParseOrionOutput(unittest.TestCase):
    def test_parses_generated_tokens_not_prefill(self):
        parsed = benchmark_v2.parse_orion_output(SAMPLE_ORION_OUTPUT)
        self.assertEqual(parsed["n_tokens"], 256)
        self.assertAlmostEqual(parsed["p50_latency_ms"], 9.08, places=2)
        self.assertAlmostEqual(parsed["p90_latency_ms"], 9.42, places=2)
        self.assertAlmostEqual(parsed["decode_tok_s"], 1000.0 / 9.08, places=4)
        self.assertEqual(parsed["notes"], [])

    def test_missing_generated_flags_parse_error(self):
        no_gen = """
          Prefill:     18.2 ms (19 tokens)
          Decode p50:  9.08 ms
        """
        parsed = benchmark_v2.parse_orion_output(no_gen)
        self.assertEqual(parsed["n_tokens"], 0)
        self.assertTrue(any("Generated" in note for note in parsed["notes"]))


class TestThroughputStatistics(unittest.TestCase):
    def test_compute_statistics_separates_decode_and_e2e(self):
        records = [
            benchmark_v2.RunRecord(
                run=1,
                elapsed_sec=5.0,
                tok_s=50.0,
                n_tokens=250,
                timestamp=100.0,
                decode_tok_s=55.0,
                e2e_tok_s=50.0,
                p50_latency_ms=18.18,
            ),
            benchmark_v2.RunRecord(
                run=2,
                elapsed_sec=5.0,
                tok_s=52.0,
                n_tokens=260,
                timestamp=106.0,
                decode_tok_s=57.0,
                e2e_tok_s=52.0,
                p50_latency_ms=17.54,
            ),
        ]
        stats = benchmark_v2.compute_statistics(records)
        self.assertAlmostEqual(stats["mean_tok_s"], 51.0)
        self.assertAlmostEqual(stats["mean_e2e_tok_s"], 51.0)
        self.assertAlmostEqual(stats["mean_decode_tok_s"], 56.0)


class TestScopedPreflight(unittest.TestCase):
    def test_orion_only_without_energy_ignores_mlx_llamacpp_and_powermetrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            orion_dir = Path(tmp)
            orion_bin = orion_dir / "orion"
            orion_bin.write_text("#!/bin/sh\n")
            (orion_dir / "model" / "blobs" / "gpt2_124m").mkdir(parents=True)
            tok_dir = orion_dir / "model" / "tokenizer" / "data"
            tok_dir.mkdir(parents=True)
            (tok_dir / "vocab.json").write_text("{}")

            with mock.patch.object(benchmark_v2, "which", return_value=None), \
                 mock.patch.dict(sys.modules, {"mlx_lm": None}):
                errors = benchmark_v2.preflight(
                    str(orion_bin),
                    backends=["orion"],
                    use_energy=False,
                )
            self.assertEqual(errors, [])

    def test_missing_orion_weights_still_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            orion_bin = Path(tmp) / "orion"
            orion_bin.write_text("#!/bin/sh\n")
            errors = benchmark_v2.preflight(
                str(orion_bin),
                backends=["orion"],
                use_energy=False,
            )
            self.assertTrue(any("GPT-2 weights" in e for e in errors))


class TestInterruptHandling(unittest.TestCase):
    def test_run_experiment_returns_interrupted_and_attaches_partial_energy(self):
        with mock.patch.object(benchmark_v2, "run_orion", side_effect=benchmark_v2.BenchmarkInterrupted("Ctrl+C")):
            res = benchmark_v2.run_experiment(
                backend="orion",
                model_key="gpt2-124m",
                prompt="hi",
                max_tokens=16,
                temperature=0.7,
                burst_iter=3,
                sustained_min=0,
                orion_bin="./orion",
                ane=True,
                use_energy=False,
            )
        self.assertTrue(res["interrupted"])
        self.assertEqual(res["runs"], [])

    def test_main_marks_interrupted_not_done_and_stops_outer_loops(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_run_experiment(backend, model_key, *args, **kwargs):
                calls.append((backend, model_key))
                return {
                    "interrupted": True,
                    "statistics": {"count": 1, "mean_tok_s": 100.0},
                    "energy_monitor": {},
                    "runs": [{"run": 1, "tok_s": 100.0}],
                }

            argv = [
                "benchmark_v2.py",
                "--output-dir", tmp,
                "--no-energy",
                "--skip-preflight",
                "--backends", "orion,mlx",
                "--sustained-min", "1",
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(sys.modules, {"mlx_lm": mock.MagicMock(__version__="0.0.0")}), \
                 mock.patch.object(benchmark_v2, "get_power_source", return_value="AC"), \
                 mock.patch.object(benchmark_v2, "run_experiment", side_effect=fake_run_experiment), \
                 mock.patch.object(benchmark_v2.time, "sleep") as mock_sleep:
                benchmark_v2.main()

            self.assertEqual(len(calls), 1)
            mock_sleep.assert_not_called()

            progress = json.loads((Path(tmp) / "progress.json").read_text())
            self.assertEqual(progress.get("burst_llama-3.2-3b_mlx_AC"), "interrupted")
            self.assertNotIn("done", progress.values())
            partial_files = list(Path(tmp).glob("*_partial_*.json"))
            self.assertEqual(len(partial_files), 1)


class TestPlotsAndCommittedMetadata(unittest.TestCase):
    def test_load_results_and_plot_generation(self):
        df = generate_plots.load_results(RESULTS_DIR)
        self.assertEqual(len(df), 12)
        self.assertEqual(
            sorted(df["Model"].unique().tolist()),
            ["gpt2-124m", "llama-3.2-3b", "phi-3-mini"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            thermal_out = Path(tmp) / "thermal.png"
            power_out = Path(tmp) / "power.png"
            generate_plots.plot_thermal_degradation(df, output_file=str(thermal_out))
            generate_plots.plot_power_efficiency(df, output_file=str(power_out))
            self.assertTrue(thermal_out.exists() and thermal_out.stat().st_size > 0)
            self.assertTrue(power_out.exists() and power_out.stat().st_size > 0)

    def test_thermal_plot_labels_match_sorted_model_order(self):
        df = generate_plots.load_results(RESULTS_DIR)
        captured_labels = []

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("matplotlib.axes.Axes.set_xticklabels", autospec=True,
                        side_effect=lambda ax, lbls, *a, **kw: captured_labels.extend(lbls)):
            generate_plots.plot_thermal_degradation(df, output_file=str(Path(tmp) / "t.png"))

        self.assertEqual(len(captured_labels), 3)
        self.assertIn("GPT-2-124M", captured_labels[0])
        self.assertIn("Llama-3.2-3B", captured_labels[1])
        self.assertIn("Phi-3-Mini", captured_labels[2])

    def test_readme_and_jsons_cleaned_and_16gb(self):
        readme_text = (BENCH_DIR / "README.md").read_text()
        self.assertIn("16GB", readme_text)
        self.assertNotIn("8GB", readme_text)
        self.assertNotIn("2× faster", readme_text)

        v2_text = (BENCH_DIR / "benchmark_v2.py").read_text()
        self.assertIn("16GB", v2_text)
        self.assertNotIn("8GB", v2_text)

        progress = json.loads((RESULTS_DIR / "progress.json").read_text())
        self.assertEqual(set(progress.values()), {"done"})

        summary = json.loads((RESULTS_DIR / "final_summary.json").read_text())
        self.assertEqual(set(summary["progress"].values()), {"done"})
        self.assertNotIn("/Users/", summary["environment"]["orion_path"])


if __name__ == "__main__":
    unittest.main()
