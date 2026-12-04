"""
Unit and integration tests for src/local_k.py (Person D - Rawda Raafat).
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.local_k import (
    LocalKClassifier,
    determine_claim,
    mean_k_by_zone,
    prepare_chronological_features,
)

CANDIDATE_PATHS = [
    ROOT / "data" / "raw" / "CairoGo_pack_v17",
    ROOT / "data" / "raw",
]
RAW_PACK_DIR = next((p for p in CANDIDATE_PATHS if (p / "trips.csv").exists()), ROOT / "data" / "raw")


class TestLocalKUnit(unittest.TestCase):
    """Unit tests for LocalKClassifier and helper functions."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        n = 120
        # Clean region near (-2, -2) -> 0, clean region near (2, 2) -> 1, noisy region near (0, 0)
        X0 = rng.normal(-2.0, 0.35, size=(40, 2))
        y0 = np.zeros(40, dtype=int)
        X1 = rng.normal(2.0, 0.35, size=(40, 2))
        y1 = np.ones(40, dtype=int)
        Xn = rng.normal(0.0, 0.5, size=(40, 2))
        yn = rng.integers(0, 2, size=40)
        self.X = np.vstack([X0, X1, Xn])
        self.y = np.concatenate([y0, y1, yn])

    def test_fit_predict_proba_bounds_and_shape(self) -> None:
        clf = LocalKClassifier(k_grid=(3, 7, 15), neighborhood_size=10, n_query_neighbors=3, metric="euclidean")
        clf.fit(self.X, self.y)
        probs = clf.predict_proba(self.X[:10])
        self.assertEqual(probs.shape, (10, 2))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())
        self.assertTrue(set(clf.k_selected_).issubset({3, 7, 15}))

    def test_consensus_formula_exact(self) -> None:
        X = np.array([[0.0], [0.1], [0.2], [0.3], [10.0]])
        y = np.array([1, 1, 0, 1, 0])
        clf = LocalKClassifier(k_grid=(2,), neighborhood_size=2, n_query_neighbors=1, metric="euclidean").fit(X, y)
        # Point 0 (y=1): 2 nearest neighbors are [1, 2] -> y=[1, 0] -> sum=1 -> (2*1 + 1)/(2+2) = 0.75
        self.assertAlmostEqual(clf.consensus_labels_[0], 0.75, places=6)
        # Query at [0.0] matches point 0 -> p1 = 0.75
        self.assertAlmostEqual(clf.predict_proba(np.array([[0.0]]))[0, 1], 0.75, places=6)

    def test_predict_before_fit_raises(self) -> None:
        clf = LocalKClassifier()
        with self.assertRaises(ValueError):
            clf.predict_proba(self.X[:5])

    def test_determine_claim_two_std_rule(self) -> None:
        self.assertEqual(determine_claim(-0.05, 0.02), "improves")
        self.assertEqual(determine_claim(0.05, 0.02), "worse")
        self.assertEqual(determine_claim(0.03, 0.02), "no difference")
        self.assertEqual(determine_claim(-0.03, 0.02), "no difference")

    def test_mean_k_by_zone(self) -> None:
        res = mean_k_by_zone(np.array([3, 7, 15, 25]), ["downtown", "downtown", "new_city", "new_city"])
        self.assertEqual(res, {"downtown": 5.0, "new_city": 20.0})


@unittest.skipUnless(
    (RAW_PACK_DIR / "trips.csv").exists() and (RAW_PACK_DIR / "recent_labelled.csv").exists(),
    "Raw Pack v17 files not found.",
)
class TestLocalKIntegration(unittest.TestCase):
    """Integration test on shared chronological Pack v17 split."""

    def test_shared_split_runs_and_matches_expected_zone_ordering(self) -> None:
        trips = pd.read_csv(RAW_PACK_DIR / "trips.csv", parse_dates=["request_ts"])
        recent = pd.read_csv(RAW_PACK_DIR / "recent_labelled.csv", parse_dates=["request_ts"])
        cust = pd.read_csv(RAW_PACK_DIR / "customers.csv", parse_dates=["signup_date"])
        driv = pd.read_csv(RAW_PACK_DIR / "drivers.csv", parse_dates=["join_date"])
        zones = pd.read_csv(RAW_PACK_DIR / "zones.csv")

        X_tr, y_tr, X_va, y_va, tr_df, _ = prepare_chronological_features(trips, recent, cust, driv, zones)
        clf = LocalKClassifier(k_grid=(3, 7, 15, 25), neighborhood_size=15, n_query_neighbors=3, metric="manhattan")
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_va)[:, 1]

        self.assertEqual(len(probs), len(y_va))
        self.assertTrue(np.isfinite(probs).all())
        zk = mean_k_by_zone(clf.k_selected_, tr_df["pickup_zone_type"])
        self.assertEqual(max(zk, key=zk.get), "new_city")


if __name__ == "__main__":
    unittest.main()
