"""Smoke and integrity tests for the experimentation benchmark runner."""

import json
from pathlib import Path
import tempfile
import unittest

from src.experiments.run_benchmarks import run_selected_experiments


class TestRunBenchmarks(unittest.TestCase):
    def test_all_five_experiments_produce_valid_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            outputs = run_selected_experiments(
                episodes=2,
                out_dir=out_dir,
                selected=("exp1", "exp2", "exp3", "exp4", "exp5"),
            )

            self.assertTrue((out_dir / "summary_table.csv").exists())
            for key in ("exp1", "exp2", "exp3", "exp4", "exp5"):
                path = out_dir / f"{key}.json"
                self.assertTrue(path.exists())
                loaded = json.loads(path.read_text())
                self.assertEqual(set(loaded.keys()), set(outputs[key].keys()))

            # Verify Exp 1 structure includes all 6 decoders and full survival curves.
            decoders = outputs["exp1"]["strong_persistence"]["decoders"]
            self.assertEqual(
                set(decoders.keys()),
                {
                    "raw_bp",
                    "oneshot_bp",
                    "seq_bp_min_weight",
                    "seq_bp_osd0",
                    "exact_pomdp",
                    "oracle_ml",
                },
            )
            self.assertEqual(len(decoders["seq_bp_osd0"]["survival_curve"]), 200)

            # Verify Exp 2 belief dimensions match (horizon, 7).
            traj = outputs["exp2"]["trajectory"]
            self.assertEqual(len(traj["true_theta"]), 200)
            self.assertEqual(len(traj["seq_bp_belief"][0]), 7)
            self.assertEqual(len(traj["exact_pomdp_belief"][0]), 7)

            # Verify Exp 4 theoretical crossover is well-formed.
            crossover = outputs["exp4"]["contrast_sweep"]["theoretical_crossover_p_high"]
            self.assertGreater(crossover, 0.04)
            self.assertLess(crossover, 0.07)


if __name__ == "__main__":
    unittest.main()
