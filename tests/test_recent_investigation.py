"""Unit and integration tests for src/recent_investigation.py (Task 6)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recent_investigation import (
    EXPECTED_PACK_VERSION,
    diagnose_recent_changes,
    find_pack_dir,
    get_pack_version,
    run_recent_period_experiment,
    update_results_investigation,
)

try:
    PACK_DIR = find_pack_dir(ROOT)
    PACK_VERSION = get_pack_version(PACK_DIR)
except FileNotFoundError:
    PACK_DIR = ROOT / "data" / "raw" / "CairoGo_pack_v17"
    PACK_VERSION = None


def _make_synthetic_pack() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a synthetic pack exhibiting zone legacy names, est_fare x100 shift, and incentive drift."""
    rng = np.random.default_rng(42)

    zones = pd.DataFrame(
        {
            "zone_id": ["Z1", "Z2", "Z3", "Z4"],
            "zone_name": ["Dokki District", "New Cairo District", "Downtown", "Maadi"],
            "legacy_name": ["Dokki", "New Cairo", "Downtown", "Maadi"],
            "zone_type": ["midtown", "new_city", "downtown", "suburb"],
            "has_metro": [0, 0, 1, 1],
        }
    )

    n_cust = 60
    customers = pd.DataFrame(
        {
            "customer_id": np.arange(1, n_cust + 1),
            "signup_date": pd.to_datetime("2025-11-01") + pd.to_timedelta(rng.integers(0, 120, n_cust), unit="D"),
            "channel": rng.choice(["ios", "android", "web"], size=n_cust),
            "home_zone": rng.choice(zones["zone_name"], size=n_cust),
            "loyalty_tier": rng.choice(["bronze", "silver", "gold"], size=n_cust),
        }
    )

    n_driv = 30
    ratings = rng.uniform(3.9, 4.95, size=n_driv).round(2)
    ratings[:5] = np.nan
    drivers = pd.DataFrame(
        {
            "driver_id": np.arange(101, 101 + n_driv),
            "join_date": pd.to_datetime("2025-06-01") + pd.to_timedelta(rng.integers(0, 200, n_driv), unit="D"),
            "vehicle_type": rng.choice(["sedan", "suv", "hatchback"], size=n_driv),
            "experience_months": rng.integers(3, 48, size=n_driv),
            "home_zone": rng.choice(zones["zone_name"], size=n_driv),
            "rating_avg": ratings,
        }
    )

    def _build_trips(n: int, start_date: str, n_days: int, shifted: bool, incentive_shift: float) -> pd.DataFrame:
        dist = rng.uniform(2.0, 22.0, size=n).round(2)
        surge = rng.choice([1.0, 1.2, 1.5, 2.0], size=n, p=[0.6, 0.2, 0.12, 0.08])
        est_fare_egp = (15.0 + 8.5 * dist * surge + rng.normal(0, 5.0, size=n)).clip(min=20.0)
        eta = (3.0 + 0.6 * dist + rng.normal(0, 1.0, size=n)).clip(min=2.0)

        # Pick legacy zone names explicitly to mirror Task 1a
        pickup = rng.choice(["Dokki", "New Cairo", "Downtown", "Maadi"], size=n, p=[0.3, 0.3, 0.2, 0.2])
        dropoff = rng.choice(["Dokki", "New Cairo", "Downtown", "Maadi"], size=n)
        weather = rng.choice(np.array(["clear", "rain", None], dtype=object), size=n, p=[0.7, 0.2, 0.1])
        svc = rng.choice(["economy", "comfort", "premium"], size=n)
        pay = rng.choice(["cash", "card"], size=n)

        # Failure score strongly tied to clean EGP est_fare, legacy-mapped zone risk, & incentive shift
        zone_risk = np.where(np.isin(pickup, ["Dokki", "New Cairo"]), 2.2, -1.2)
        logit = (
            -2.4
            + 0.032 * (est_fare_egp - 90.0)
            + zone_risk
            + np.where(weather == "rain", 1.1, 0.0)
            + incentive_shift
        )
        probs = 1.0 / (1.0 + np.exp(-logit))
        failed = rng.binomial(1, probs)

        ts = pd.to_datetime(start_date) + pd.to_timedelta(rng.integers(0, n_days * 24 * 60, size=n), unit="m")
        est_fare_logged = est_fare_egp * 100.0 if shifted else est_fare_egp

        return pd.DataFrame(
            {
                "trip_id": np.arange(1, n + 1) + (50000 if shifted else 1000),
                "customer_id": rng.integers(1, n_cust + 1, size=n),
                "driver_id": rng.integers(101, 101 + n_driv, size=n),
                "request_ts": ts,
                "pickup_zone": pickup,
                "dropoff_zone": dropoff,
                "distance_km": dist,
                "surge_multiplier": surge,
                "est_fare": np.round(est_fare_logged, 2),
                "eta_estimate_min": np.round(eta, 2),
                "weather": weather,
                "payment_method": pay,
                "service_level": svc,
                "request_failed": failed,
                "actual_trip_time_min": np.where(failed == 1, np.nan, 5.0 + 1.5 * dist),
                "cancel_reason": pd.Series(np.where(failed == 1, "driver_cancelled", ""), dtype=object).replace("", np.nan),
                "driver_arrival_min": np.where(failed == 1, np.nan, 4.0),
                "support_ticket_flag": np.where(failed == 1, 1, 0),
            }
        )

    trips = _build_trips(800, "2026-06-01", 60, shifted=False, incentive_shift=0.0)
    recent = _build_trips(400, "2026-08-31", 14, shifted=True, incentive_shift=-0.45)
    return trips, recent, customers, drivers, zones


class TestRecentInvestigationUnit(unittest.TestCase):
    """Unit tests covering Task 6 diagnostics, before/after repair, predict.py parity, and JSON guard."""

    def setUp(self) -> None:
        self.trips, self.recent, self.customers, self.drivers, self.zones = _make_synthetic_pack()

    def test_diagnose_detects_unit_shift_zones_and_failure_rate_change(self) -> None:
        trips_orig = self.trips.copy(deep=True)
        recent_orig = self.recent.copy(deep=True)

        diag = diagnose_recent_changes(self.trips, self.recent, self.zones)
        pd.testing.assert_frame_equal(self.trips, trips_orig)
        pd.testing.assert_frame_equal(self.recent, recent_orig)

        self.assertEqual(diag["unit_shift"]["field"], "est_fare")
        self.assertEqual(diag["unit_shift"]["day_estimate"], "2026-08-31")
        self.assertEqual(diag["recent_unmatched_zones"], ["Dokki", "New Cairo"])
        self.assertGreater(diag["recent_unmatched_pickup_share"], 0.4)
        self.assertLess(diag["failure_rate_delta_pp"], 0.0)

    def test_repair_improves_recent_recall_and_matches_predict_py(self) -> None:
        res = run_recent_period_experiment(
            self.trips,
            self.recent,
            self.customers,
            self.drivers,
            self.zones,
            verify_predict_py=True,
        )
        inv = res["investigation"]
        self.assertGreater(inv["recall_after_fix"], inv["recall_before_fix"])
        self.assertTrue(res["predict_py_check"]["matches_repaired_hgb"])

    def test_update_results_guard_prevents_pack_version_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "results.json"
            p.write_text(json.dumps({"investigation": {"recall_before_fix": None, "recall_after_fix": None}}), encoding="utf-8")

            with self.assertRaises(ValueError):
                update_results_investigation(
                    p,
                    {"recall_before_fix": 0.4, "recall_after_fix": 0.78},
                    expected_pack_version=17,
                    actual_pack_version=12,
                    force=False,
                )

            updated = update_results_investigation(
                p,
                {"recall_before_fix": 0.4, "recall_after_fix": 0.7828},
                expected_pack_version=17,
                actual_pack_version=17,
                force=False,
            )
            self.assertEqual(updated, {"recall_before_fix": 0.4, "recall_after_fix": 0.7828})


@unittest.skipUnless(
    PACK_VERSION == EXPECTED_PACK_VERSION and (PACK_DIR / "trips.csv").exists(),
    "Official Pack v17 CSV files not present on this machine.",
)
class TestRecentInvestigationPackV17Integration(unittest.TestCase):
    """Integration tests on official Pack v17 files."""

    def test_pack_v17_task6_experiment_and_predict_parity(self) -> None:
        trips = pd.read_csv(PACK_DIR / "trips.csv", parse_dates=["request_ts"])
        recent = pd.read_csv(PACK_DIR / "recent_labelled.csv", parse_dates=["request_ts"])
        customers = pd.read_csv(PACK_DIR / "customers.csv", parse_dates=["signup_date"])
        drivers = pd.read_csv(PACK_DIR / "drivers.csv", parse_dates=["join_date"])
        zones = pd.read_csv(PACK_DIR / "zones.csv")

        out = run_recent_period_experiment(trips, recent, customers, drivers, zones)
        inv = out["investigation"]
        self.assertGreater(inv["recall_after_fix"], inv["recall_before_fix"])
        self.assertAlmostEqual(inv["recall_after_fix"], 0.7828, places=4)
        self.assertTrue(out["predict_py_check"]["matches_repaired_hgb"])


if __name__ == "__main__":
    unittest.main()
