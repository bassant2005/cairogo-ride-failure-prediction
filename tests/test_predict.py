"""Unit and integration tests for predict.py (Task 8 — PREDICT_CONTRACT.md)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict import score_dataframe
from src.evaluation import evaluate_binary_model


def _find_pack_dir() -> Path:
    for name in ("CairoGo_pack_v17", "cairogo_pack"):
        cand = ROOT / "data" / "raw" / name
        if (cand / "holdout_inputs.csv").exists():
            return cand
    return ROOT / "data" / "raw" / "cairogo_pack"


PACK_DIR = _find_pack_dir()
MODEL_READY = (ROOT / "models" / "final_model.joblib").exists()


class TestPredictContract(unittest.TestCase):
    """Verify predict.py edge-case safety, determinism, and contract compliance."""

    def test_predict_source_forbids_raw_packs_and_network(self) -> None:
        src = (ROOT / "predict.py").read_text(encoding="utf-8")
        for forbidden in ("trips.csv", "recent_labelled.csv", "holdout_inputs.csv", "reviews_labelled.csv", "urllib", "requests.get"):
            self.assertNotIn(forbidden, src)
        self.assertIn("--input", src)
        self.assertIn("--output", src)

    @unittest.skipUnless(MODEL_READY, "models/final_model.joblib not exported yet.")
    def test_adversarial_unseen_and_single_row_batches(self) -> None:
        adversarial = pd.DataFrame(
            [
                {
                    "trip_id": 900001,
                    "customer_id": 99999999,
                    "driver_id": 88888888,
                    "request_ts": "2026-10-01 23:15:00",
                    "pickup_zone": "Dokki",
                    "dropoff_zone": "Unseen Dropoff",
                    "distance_km": 14.5,
                    "surge_multiplier": 1.0,
                    "est_fare": 14500.0,  # piasters
                    "eta_estimate_min": 4.2,
                    "weather": np.nan,
                    "payment_method": "instapay",
                    "service_level": "economy",
                },
                {
                    "trip_id": 900002,
                    "customer_id": np.nan,
                    "driver_id": np.nan,
                    "request_ts": "not-a-timestamp",
                    "pickup_zone": "Brand New Zone",
                    "dropoff_zone": "New Cairo",
                    "distance_km": np.nan,
                    "surge_multiplier": np.nan,
                    "est_fare": 85.0,  # EGP
                    "eta_estimate_min": np.nan,
                    "weather": "hailstorm",
                    "payment_method": "cash",
                    "service_level": "helicopter",
                },
            ]
        )

        out = score_dataframe(adversarial)
        self.assertEqual(list(out.columns), ["trip_id", "p_fail"])
        self.assertEqual(out["trip_id"].tolist(), [900001, 900002])
        self.assertTrue(np.isfinite(out["p_fail"]).all())
        self.assertTrue(out["p_fail"].between(0.0, 1.0).all())

        # Single-row batch (as sent by service/app.py /predict)
        single = score_dataframe(adversarial.iloc[[0]])
        self.assertEqual(len(single), 1)
        self.assertAlmostEqual(float(single["p_fail"].iloc[0]), float(out["p_fail"].iloc[0]), places=6)

        # Empty batch
        empty = score_dataframe(adversarial.iloc[0:0])
        self.assertEqual(list(empty.columns), ["trip_id", "p_fail"])
        self.assertEqual(len(empty), 0)


@unittest.skipUnless(
    MODEL_READY and (PACK_DIR / "holdout_inputs.csv").exists() and (ROOT / "holdout_predictions.csv").exists(),
    "Holdout inputs or final_model.joblib not found.",
)
class TestPredictIntegration(unittest.TestCase):
    """Integration tests verifying CLI reproducibility and validation quality."""

    def test_cli_reproduces_holdout_predictions_within_mad(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "pred.csv"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "predict.py"),
                    "--input",
                    str(PACK_DIR / "holdout_inputs.csv"),
                    "--output",
                    str(out_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            got = pd.read_csv(out_path)
            expected = pd.read_csv(ROOT / "holdout_predictions.csv")
            self.assertEqual(list(got.columns), ["trip_id", "p_fail"])
            self.assertEqual(got["trip_id"].tolist(), expected["trip_id"].tolist())
            mad = float(np.mean(np.abs(got["p_fail"] - expected["p_fail"])))
            self.assertLessEqual(mad, 0.02)

            # Deterministic across repeated calls
            out_path2 = Path(td) / "pred2.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "predict.py"),
                    "--input",
                    str(PACK_DIR / "holdout_inputs.csv"),
                    "--output",
                    str(out_path2),
                ],
                cwd=ROOT,
                check=True,
            )
            got2 = pd.read_csv(out_path2)
            pd.testing.assert_frame_equal(got, got2)

    def test_raw_recent_labelled_ranking_quality(self) -> None:
        recent = pd.read_csv(PACK_DIR / "recent_labelled.csv")
        y_true = recent["request_failed"].astype(int).to_numpy()
        raw_inputs = recent.drop(
            columns=["request_failed", "actual_trip_time_min", "cancel_reason", "driver_arrival_min", "support_ticket_flag"]
        )
        preds = score_dataframe(raw_inputs)
        metrics = evaluate_binary_model(y_true, preds["p_fail"].to_numpy(), top_k=0.15, cost_threshold=0.2)
        self.assertGreaterEqual(metrics["auc"], 0.95)
        self.assertGreaterEqual(metrics["recall_at_15"], 0.77)


if __name__ == "__main__":
    unittest.main()
