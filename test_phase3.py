"""Regression tests for split isolation, missing carbon and percentage-error units."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3
from phase3 import np


class BaselineTests(unittest.TestCase):
    def test_metrics_include_small_spreads_in_absolute_errors(self):
        y = np.array([0., 0.5, -1., 100.])
        scores = phase3.metrics(y, y + 1.)
        self.assertEqual(scores["count"], 4)
        self.assertEqual(scores["rmse_bp"], 1.)
        self.assertEqual(scores["mae_bp"], 1.)
        self.assertEqual(scores["mape_count"], 2)
        self.assertEqual(scores["mape_pct"], 50.5)
        self.assertIsNone(phase3.metrics(y[:2], y[:2])["mape_pct"])

    def test_feature_allowlist_and_imputation(self):
        row = dict(rating_tier="1", years_to_maturity="3", coupon_pct="4", controversies="0",
                   carbon_score="", spread_bp="999", bond_yield_pct="999")
        a = phase3.matrix([row], phase3.FINANCIAL, 55.)
        self.assertEqual(a.tolist(), [[1,3,4]])
        b = phase3.matrix([row], phase3.FEATURE_SETS["all_five"], 55.)
        self.assertEqual(b.tolist(), [[1,3,4,55,0]])

    def test_project_overlap_and_duplicate_bonds(self):
        rows = [dict(bond_id=str(i), project_id=str(i), split=s) for i,s in enumerate(phase3.SPLITS)]
        self.assertEqual(len(phase3.partitions(rows)), 3)
        for field in ("project_id","bond_id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                phase3.partitions([rows[0], dict(rows[1], **{field:"0"}), rows[2]])

    def test_fitted_linear_prediction_in_bp(self):
        x = np.array([[1.],[3.],[7.]])
        coef = phase3.linear(x, np.array([8.,14.,26.]))
        np.testing.assert_allclose(coef, [5.,3.])


if __name__ == "__main__":
    unittest.main()
