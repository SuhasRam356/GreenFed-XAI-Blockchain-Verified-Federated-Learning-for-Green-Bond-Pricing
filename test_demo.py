import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo


class MilestoneTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(demo.spread_bp(6.80, 6.00), 80)

    def test_split_and_readings(self):
        rows, events = demo.simulate("smoke", 42, -0.8)
        splits = {}
        by_digest = {e["reading_sha256"]: e for e in events}
        for r in rows:
            self.assertEqual(splits.setdefault(r["project_id"], r["split"]), r["split"])
            event = by_digest[r["reading_sha256"]]
            self.assertEqual(event["project_id"], r["project_id"])
            age = datetime.fromisoformat(r["prediction_utc"]) - datetime.fromisoformat(event["time_utc"])
            self.assertEqual(age.total_seconds(), 1800)
            self.assertEqual(demo.digest({k:v for k,v in event.items() if k != "reading_sha256"}), r["reading_sha256"])
            self.assertAlmostEqual(r["carbon_score"], 100*(1-event["emissions_kgco2e"]/event["energy_kwh"]/demo.BASELINE), places=5)
        self.assertEqual([sum(r["split"] == s for r in rows) for s in ("train","validation","test")], [70,15,15])

    def test_linear_fit(self):
        rows, _ = demo.simulate("smoke", 10, 0)
        expected = [4, 1, -3, 0.2, 0, 0.5]
        for r in rows:
            r["spread_bp"] = demo.predict(expected, r)
        for actual, value in zip(demo.fit(rows), expected):
            self.assertAlmostEqual(actual, value, places=8)

    def test_replay(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            a, _, _ = demo.run("smoke", 42, -0.8, Path(first))
            b, _, _ = demo.run("smoke", 42, -0.8, Path(second))
            for file in a.iterdir():
                self.assertEqual(file.read_bytes(), (b/file.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
