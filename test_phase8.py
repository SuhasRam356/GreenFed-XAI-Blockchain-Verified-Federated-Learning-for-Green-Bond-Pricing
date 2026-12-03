"""Unit tests for Phase 8 multi-seed aggregation, overhead measurement, and SVG plots."""
import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import phase8


class Phase8Tests(unittest.TestCase):
    def test_smoke_two_seeds_and_overhead(self):
        summary = phase8.run_phase8("smoke", seeds=(42, 7), rounds=5)
        self.assertEqual(summary["seeds"], [42, 7])
        self.assertIn("greenfed_xai_fixed_2noisy", summary["model_summary"])
        self.assertIn("2-fixed", summary["screening_summary"])
        self.assertLess(
            summary["screening_summary"]["2-fixed"]["rmse_bp"]["mean"],
            summary["screening_summary"]["2-plain"]["rmse_bp"]["mean"],
        )
        self.assertGreater(summary["ledger_overhead"]["storage"]["fabric_network_total"]["bytes"], 0)
        out_dir = PROJECT / "runs" / "phase8" / "smoke-2seeds"
        self.assertTrue((out_dir / "summary.json").exists())
        self.assertTrue((out_dir / "plots" / "model_comparison_5seed.svg").exists())
        parsed = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(parsed["plots"]), 3)


if __name__ == "__main__":
    unittest.main()

