"""
Unit and integration tests for src/segmentation.py (Person D - Rawda Raafat).
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segmentation import (
    SEGMENT_FEATURES,
    build_customer_profiles,
    fit_customer_segments,
    sweep_kmeans,
)

CANDIDATE_PATHS = [
    ROOT / "data" / "raw" / "CairoGo_pack_v17",
    ROOT / "data" / "raw",
]
RAW_PACK_DIR = next((p for p in CANDIDATE_PATHS if (p / "trips.csv").exists()), ROOT / "data" / "raw")


class TestSegmentationUnit(unittest.TestCase):
    """Unit tests on synthetic customer trip logs."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        trip_id = 1
        # Create 3 distinct synthetic customer archetypes (30 customers total)
        for cid in range(1, 31):
            if cid <= 10:
                # Frequent daytime cash riders
                n_trips, fare_base, hours, pay, svc = 10, 60.0, [9, 13, 17], "cash", "economy"
            elif cid <= 20:
                # Night riders
                n_trips, fare_base, hours, pay, svc = 4, 80.0, [23, 0, 1, 2], "cash", "economy"
            else:
                # High-fare card premium riders
                n_trips, fare_base, hours, pay, svc = 3, 220.0, [10, 15, 19], "card", "premium"

            for j in range(n_trips):
                hr = hours[j % len(hours)]
                rows.append({
                    "trip_id": trip_id,
                    "customer_id": cid,
                    "request_ts": f"2026-06-{(j % 28) + 1:02d} {hr:02d}:15:00",
                    "est_fare": float(fare_base + rng.normal(0, 5)),
                    "distance_km": float(fare_base / 10.0),
                    "payment_method": pay,
                    "service_level": svc,
                    "request_failed": int((cid + j) % 5 == 0),
                })
                trip_id += 1
        self.trips_df = pd.DataFrame(rows)

    def test_build_customer_profiles_immutability_and_columns(self) -> None:
        original = self.trips_df.copy(deep=True)
        profiles = build_customer_profiles(self.trips_df)
        pd.testing.assert_frame_equal(self.trips_df, original)
        self.assertEqual(len(profiles), 30)
        for col in SEGMENT_FEATURES:
            self.assertIn(col, profiles.columns)
        self.assertTrue(profiles["customer_id"].is_monotonic_increasing)

    def test_fit_customer_segments_schema_and_determinism(self) -> None:
        seg1, _, diag1 = fit_customer_segments(self.trips_df, n_clusters=3, random_state=42)
        seg2, _, diag2 = fit_customer_segments(self.trips_df, n_clusters=3, random_state=42)
        pd.testing.assert_frame_equal(seg1, seg2)
        self.assertEqual(list(seg1.columns), ["customer_id", "cluster"])
        self.assertTrue(pd.api.types.is_integer_dtype(seg1["cluster"]))
        self.assertEqual(set(seg1["cluster"].unique()), {0, 1, 2})
        self.assertGreater(diag1["silhouette"], 0.5)
        self.assertGreaterEqual(diag1["stability_ari"], 0.99)
        self.assertEqual(diag1, diag2)

    def test_sweep_kmeans_returns_expected_rows(self) -> None:
        profiles = build_customer_profiles(self.trips_df)
        sweep = sweep_kmeans(profiles, k_range=range(2, 6))
        self.assertEqual(list(sweep["k"]), [2, 3, 4, 5])
        self.assertTrue((sweep["silhouette"] <= 1.0).all())

    def test_missing_columns_raises(self) -> None:
        bad_df = self.trips_df.drop(columns=["est_fare"])
        with self.assertRaises(ValueError):
            build_customer_profiles(bad_df)


@unittest.skipUnless(
    (RAW_PACK_DIR / "trips.csv").exists(),
    "Raw Pack v17 trips.csv file not found.",
)
class TestSegmentationIntegration(unittest.TestCase):
    """Integration tests on real Pack v17 trips.csv."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.trips = pd.read_csv(RAW_PACK_DIR / "trips.csv", parse_dates=["request_ts"])
        cls.segments, cls.summary, cls.diag = fit_customer_segments(cls.trips, n_clusters=5)

    def test_exact_customer_coverage(self) -> None:
        expected_customers = set(self.trips["customer_id"].astype(int).unique())
        actual_customers = set(self.segments["customer_id"].astype(int).unique())
        self.assertEqual(actual_customers, expected_customers)
        self.assertEqual(len(self.segments), len(expected_customers))

    def test_cluster_balance_and_stability(self) -> None:
        self.assertEqual(self.diag["k"], 5)
        self.assertGreaterEqual(self.diag["min_cluster_share"], 0.02)
        self.assertLessEqual(self.diag["max_cluster_share"], 0.80)
        self.assertGreater(self.diag["silhouette"], 0.25)
        self.assertGreater(self.diag["stability_ari"], 0.95)


if __name__ == "__main__":
    unittest.main()
