"""
Unit and integration tests for src/target_validation.py (Person D - Rawda Raafat).
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Setup project root in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.target_validation import validate_target, drop_leakage_columns, LEAKAGE_COLUMNS

# Check possible locations for raw Pack v17 data
CANDIDATE_PATHS = [
    ROOT / "data" / "raw" / "CairoGo_pack_v17",
    ROOT / "data" / "raw",
]
RAW_PACK_DIR = next((p for p in CANDIDATE_PATHS if (p / "trips.csv").exists()), ROOT / "data" / "raw")


class TestTargetValidationUnit(unittest.TestCase):
    """Unit tests on synthetic data covering immutability, idempotency, edge cases, and errors."""

    def setUp(self) -> None:
        self.valid_df = pd.DataFrame({
            "trip_id": [101, 102, 103, 104],
            "customer_id": [1, 2, 3, 4],
            "distance_km": [5.2, 10.5, 3.1, 14.0],
            "actual_trip_time_min": [18.0, np.nan, 12.0, np.nan],
            "cancel_reason": [np.nan, "driver_cancelled", np.nan, "timeout"],
            "driver_arrival_min": [4.0, np.nan, 3.5, np.nan],
            "support_ticket_flag": [0, 1, 0, 0],
            "request_failed": [0, 1, 0, 1]
        })

    def test_validate_target_passes_on_valid_binary(self) -> None:
        """Valid target column with strictly 0 and 1 values passes."""
        result = validate_target(self.valid_df, col="request_failed")
        self.assertTrue(result)

    def test_validate_target_missing_column_raises_value_error(self) -> None:
        """Missing target column raises ValueError."""
        df_no_target = self.valid_df.drop(columns=["request_failed"])
        with self.assertRaises(ValueError) as ctx:
            validate_target(df_no_target, col="request_failed")
        self.assertIn("not found", str(ctx.exception))

    def test_validate_target_empty_dataframe_raises_value_error(self) -> None:
        """Empty dataframe raises ValueError."""
        empty_df = pd.DataFrame(columns=["request_failed"])
        with self.assertRaises(ValueError) as ctx:
            validate_target(empty_df, col="request_failed")
        self.assertIn("empty", str(ctx.exception))

    def test_validate_target_with_nan_raises_assertion_error(self) -> None:
        """Target containing NaN values raises AssertionError."""
        bad_df = self.valid_df.copy()
        bad_df.loc[0, "request_failed"] = np.nan
        with self.assertRaises(AssertionError) as ctx:
            validate_target(bad_df, col="request_failed")
        self.assertIn("missing", str(ctx.exception))

    def test_validate_target_with_non_binary_raises_assertion_error(self) -> None:
        """Target containing values outside {0, 1} raises AssertionError."""
        bad_df = self.valid_df.copy()
        bad_df.loc[1, "request_failed"] = 2
        with self.assertRaises(AssertionError) as ctx:
            validate_target(bad_df, col="request_failed")
        self.assertIn("non-binary", str(ctx.exception))

    def test_drop_leakage_columns_removes_all_forbidden(self) -> None:
        """All forbidden columns (leakage + trip_id) are successfully dropped."""
        cleaned_df = drop_leakage_columns(self.valid_df)

        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, cleaned_df.columns)

        expected_remaining = ["customer_id", "distance_km", "request_failed"]
        self.assertEqual(list(cleaned_df.columns), expected_remaining)

    def test_drop_leakage_columns_immutability(self) -> None:
        """Input dataframe is not modified in-place."""
        original_copy = self.valid_df.copy(deep=True)
        _ = drop_leakage_columns(self.valid_df)
        pd.testing.assert_frame_equal(self.valid_df, original_copy)

    def test_drop_leakage_columns_idempotency(self) -> None:
        """Calling drop_leakage_columns twice yields the same result."""
        once = drop_leakage_columns(self.valid_df)
        twice = drop_leakage_columns(once)
        pd.testing.assert_frame_equal(once, twice)

    def test_drop_leakage_columns_partial_missing(self) -> None:
        """Works cleanly if some leakage columns were already dropped earlier."""
        partial_df = self.valid_df.drop(columns=["cancel_reason", "trip_id"])
        cleaned = drop_leakage_columns(partial_df)
        self.assertNotIn("actual_trip_time_min", cleaned.columns)
        self.assertNotIn("driver_arrival_min", cleaned.columns)
        self.assertNotIn("support_ticket_flag", cleaned.columns)
        self.assertIn("request_failed", cleaned.columns)


@unittest.skipUnless(
    (RAW_PACK_DIR / "trips.csv").exists(),
    "Raw Pack v17 trips.csv file not found.",
)
class TestTargetValidationIntegration(unittest.TestCase):
    """Integration tests on actual CairoGo Pack v17 data."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_trips = pd.read_csv(RAW_PACK_DIR / "trips.csv")

    def test_real_target_is_valid_binary(self) -> None:
        """Validates real trips.csv target: strictly 0 and 1, 0 NaNs."""
        self.assertTrue(validate_target(self.raw_trips, col="request_failed"))

    def test_real_leakage_drop_preserves_shape_and_removes_leakage(self) -> None:
        """Verifies shape preservation (28,244 rows) and exact removal of 5 leakage columns."""
        cleaned_trips = drop_leakage_columns(self.raw_trips)

        # 1. Zero rows lost
        self.assertEqual(cleaned_trips.shape[0], self.raw_trips.shape[0])
        self.assertEqual(cleaned_trips.shape[0], 28244)

        # 2. Exactly 5 columns removed
        self.assertEqual(cleaned_trips.shape[1], self.raw_trips.shape[1] - 5)

        # 3. All leakage columns absent
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, cleaned_trips.columns)

        # 4. Target variable intact
        self.assertIn("request_failed", cleaned_trips.columns)
        self.assertEqual(cleaned_trips["request_failed"].sum(), 5023)


if __name__ == "__main__":
    unittest.main()
