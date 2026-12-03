import sys
import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo
import phase2
from oracle import Oracle, devices, make_payload, sign


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.t = demo.START
        self.registry, self.signers = devices({"P000", "P001"}, 42, self.t)
        self.oracle = Oracle(self.registry)

    def event(self, seq=0, minute=0, **fields):
        raw = dict(device_id="D000", project_id="P000", time_utc=(self.t + timedelta(minutes=minute)).isoformat(),
                   sequence=seq, energy_kwh=10, emissions_kgco2e=2)
        p = make_payload(raw, self.registry["D000"])
        p.update(fields)
        return sign(p, self.signers["D000"])

    def ingest(self, event, minute=0):
        return self.oracle.ingest(event, self.t + timedelta(minutes=minute))

    def lookup(self, minute):
        return self.oracle.lookup("P000", self.t + timedelta(minutes=minute))

    def test_valid_and_duplicate(self):
        event = self.event()
        self.assertEqual(self.ingest(event), "accepted")
        self.assertEqual(self.lookup(0).score, 60)
        self.assertEqual(self.ingest(event), "duplicate")

    def test_first_reading_checks(self):
        cases = [({"device_id":"D999"}, "unknown_identity"), ({"project_id":"P001"}, "unknown_identity"),
                 ({"energy_micro_kwh":0}, "invalid_measurement"), ({"units":"kW"}, "invalid_format"),
                 ({"emissions_micro_kg":6_000_000,"intensity_nano":600_000_000}, "out_of_range"),
                 ({"intensity_nano":7}, "inconsistent_intensity"), ({"sequence":True}, "invalid_format"),
                 ({"calibration_id":"wrong"}, "invalid_calibration")]
        for fields, reason in cases:
            with self.subTest(fields=fields):
                self.assertEqual(self.ingest(self.event(**fields)), reason)
                self.assertIsNone(self.lookup(0))

    def test_stale_and_future(self):
        self.assertEqual(self.ingest(self.event(minute=2)), "future")
        self.assertEqual(self.ingest(self.event(), 91), "stale")
        self.assertIsNone(self.lookup(91))

    def test_signature_and_registry_binding(self):
        event = self.event()
        event["payload"]["sequence"] = 1
        self.assertEqual(self.ingest(event), "bad_signature")
        swapped = sign(event["payload"], self.signers["D001"])
        self.assertEqual(self.ingest(swapped), "bad_signature")

    def test_expiry_at_receipt_and_at_join(self):
        self.registry["D000"]["valid_until"] = (self.t + timedelta(minutes=30)).isoformat()
        self.assertEqual(self.ingest(self.event()), "accepted")
        self.assertIsNone(self.lookup(30))
        self.assertEqual(self.ingest(self.event(1, 29), 30), "invalid_calibration")

    def test_jump_and_older_replay_do_not_replace_latest(self):
        self.assertEqual(self.ingest(self.event(2, 10), 10), "accepted")
        self.assertEqual(self.ingest(self.event(1, 0), 11), "out_of_order")
        jump = self.event(3, 60, emissions_micro_kg=500_000, intensity_nano=50_000_000)
        self.assertEqual(self.ingest(jump, 60), "sudden_jump")
        self.assertEqual(self.lookup(60).sequence, 2)
        self.assertEqual(self.ingest(self.event(4, 61), 61), "accepted")

    def test_asof_fallback_missing_and_no_future_receipt(self):
        self.ingest(self.event(), 10)
        self.ingest(self.event(1, 60), 80)
        self.assertIsNone(self.lookup(9))
        self.assertEqual(self.lookup(70).sequence, 0)
        self.assertEqual(self.lookup(80).sequence, 1)
        self.assertIsNotNone(self.lookup(150))
        self.assertIsNone(self.lookup(151))
        row = dict(project_id="P001", prediction_utc=self.t.isoformat(), carbon_score=77,
                   reading_sha256="raw", reading_age_minutes=30)
        joined = phase2.join_bond(row, self.oracle)
        self.assertTrue(joined["reading_missing"])
        self.assertIsNone(joined["carbon_score"])
        self.assertIsNone(joined["reading_sha256"])
        self.assertIsNone(joined["reading_age_minutes"])

    def test_steady_bias_can_pass(self):
        for h in range(3):
            event = self.event(h, 60*h, emissions_micro_kg=2_400_000, intensity_nano=240_000_000)
            self.assertEqual(self.ingest(event, 60*h), "accepted")
        self.assertAlmostEqual(self.lookup(120).score, 52)  # True intensity 0.20 implies score 60.

    def test_archived_evidence_replays(self):
        with TemporaryDirectory() as tmp:
            folder, summary = phase2.run("smoke", 42, -0.8, Path(tmp))
            registry = json.loads((folder/"registry.json").read_text())
            replay = Oracle(registry)
            for line in (folder/"evidence.jsonl").read_text().splitlines():
                event = json.loads(line)
                verdict = replay.ingest(event, phase2.timestamp(event["received_utc"]))
                self.assertEqual(verdict, event["verdict"])
            trace = json.loads((folder/"trace.json").read_text())
            self.assertEqual(phase2.join_bond(trace["bond"], replay), trace["bond"])
            self.assertEqual(sum(summary["verdicts"].values()), 960)
            self.assertEqual(summary["bias_evaluation"]["biased"]["devices"], 1)
            original, _ = demo.simulate("smoke", 42, -0.8)
            raw = next(r for r in original if r["bond_id"] == trace["bond"]["bond_id"])
            self.assertEqual(raw["spread_bp"], trace["bond"]["spread_bp"])


if __name__ == "__main__":
    unittest.main()
