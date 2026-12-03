"""Unit and integration tests for Phase 7 SHAP explanations, trace provenance, and API."""
import copy
import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
for extra in (PROJECT / "runtime" / "phase3_lib", PROJECT / "runtime" / "phase4_lib", PROJECT / "runtime" / "phase7_lib"):
    if extra.exists() and str(extra) not in sys.path:
        sys.path.append(str(extra))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np
import shap

import phase7
import phase7_api


class Phase7Tests(unittest.TestCase):
    def test_exact_shapley_matches_shap_library_and_additivity(self):
        trace = phase7.build_bond_trace("P009-B00", "fabric_2_fixed")
        exp = trace["explanation"]
        self.assertTrue(exp["within_tolerance"])
        self.assertLess(exp["additivity_error_bp"], 1e-4)
        self.assertTrue(trace["reading"]["crypto_check"]["signature_valid"])
        self.assertTrue(trace["reading"]["crypto_check"]["digest_valid"])
        self.assertIsNotNone(trace["ledger_receipts"]["phase5_reading_receipt"])

        # Cross-check against official shap.ExactExplainer on identical background
        ds = phase7.phase2_dataset()
        mdl = phase7.load_federated_model("fabric_2_fixed")
        x_row = np.array([[trace["inputs"][f] for f in phase7.FEATURES]], dtype=np.float64)
        explainer = shap.ExactExplainer(lambda arr: phase7.predict_raw_batch(mdl["net"], arr), ds["bg_matrix"])
        sv = explainer(x_row)
        self.assertAlmostEqual(float(sv.base_values[0]), exp["base_value_bp"], places=4)
        for i, item in enumerate(exp["contributions"]):
            self.assertAlmostEqual(float(sv.values[0, i]), item["shap_bp"], places=4)

    def test_tamper_detection_matches_fabric_commitment(self):
        audit = phase7.audit_payload()
        self.assertTrue(audit["verification"]["originalMatches"])
        self.assertFalse(audit["verification"]["alteredCopyMatches"])
        reading = next(r for r in audit["evidence_records"] if r["kind"] == "reading")
        self.assertTrue(reading["verified"])

        tampered = copy.deepcopy(reading["record"])
        tampered["payload"]["energy_micro_kwh"] += 1
        res = phase7.verify_tamper(reading["commitment"], tampered)
        self.assertFalse(res["matches"])

        ok = phase7.verify_tamper(reading["commitment"], reading["record"])
        self.assertTrue(ok["matches"])

    def test_api_routes_via_functions(self):
        health = phase7_api.api_health()
        self.assertEqual(health["status"], "ok")
        self.assertGreaterEqual(len(health["models"]), 3)

        bonds = phase7_api.api_bonds(split="test", bank="ALL", search="P009", missing_only=False, limit=10, offset=0)
        self.assertGreater(bonds["total"], 0)

        bench = phase7_api.api_benchmarks()
        self.assertIn("-0.8", bench["phase3_by_effect"])
        self.assertEqual(len(bench["global_shap"]["features"]), 5)

        screen = phase7_api.api_screening()
        self.assertIn("fabric-2-fixed", screen["experiments"])
        self.assertEqual(len(screen["experiments"]["fabric-2-fixed"]["rounds"]), 100)

        saved = phase7.save_phase7_evidence()
        self.assertTrue(saved.exists())
        data = json.loads(saved.read_text(encoding="utf-8"))
        self.assertTrue(data["within_tolerance"])


if __name__ == "__main__":
    unittest.main()

