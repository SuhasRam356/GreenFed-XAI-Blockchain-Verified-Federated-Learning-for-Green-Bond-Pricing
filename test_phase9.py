"""Unit tests for Phase 9 offline smoke reproduction and archived demo verification."""
import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import phase9


class Phase9Tests(unittest.TestCase):
    def test_smoke_and_offline_verification(self):
        out_dir = PROJECT / "runs" / "phase9"
        smoke = phase9.verify_smoke_reproduction(out_dir)
        self.assertEqual(smoke["unit_check_680_minus_600_bp"], 80.0)
        self.assertLess(smoke["smoke_replay_delta_bp"], 1e-8)

        offline = phase9.verify_offline_archived_demo()
        self.assertEqual(offline["phase5_commitments_verified"], 11)
        self.assertEqual(offline["phase6_fabric_rounds"], 100)
        self.assertLess(offline["reference_shap_gap_bp"], 1.0)

        manifest_path = phase9.build_release_manifest()
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertGreater(data["deliverables_present"], 10)


if __name__ == "__main__":
    unittest.main()

