"""
CairoGo — Unit & Integration Tests for missing_values.py
Phase 1.3: Shared Data Cleaning Pipeline
Author: Rahma Bahgat (Person B — ID: 20231056)

Run with:
    python -m unittest tests/test_missing_values.py -v
"""

import sys
import os
import unittest
import pathlib
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Path setup — make sure src/ is importable regardless of cwd
# ---------------------------------------------------------------------------
_HERE = pathlib.Path(__file__).resolve().parent          # tests/
_ROOT = _HERE.parent                                     # project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.missing_values import flag_missing, impute_missing, verify_missing  # noqa: E402

# ---------------------------------------------------------------------------
# Helper: locate raw data folder (handles both folder names)
# ---------------------------------------------------------------------------
_RAW = _ROOT / "data" / "raw"

def _find_pack_dir() -> pathlib.Path | None:
    for name in ("cairogo_pack", "CairoGo_pack_v17"):
        p = _RAW / name
        if p.is_dir():
            return p
    return None

_PACK = _find_pack_dir()
_TRIPS_CSV = _PACK / "trips.csv" if _PACK else None
_DATA_AVAILABLE = _TRIPS_CSV is not None and _TRIPS_CSV.exists()


# ===========================================================================
# Unit Tests — synthetic DataFrames
# ===========================================================================

class TestFlagMissingUnit(unittest.TestCase):
    """Tests for flag_missing()."""

    def _make_df(self):
        return pd.DataFrame({
            "weather":    [None, "clear", None, "rain"],
            "rating_avg": [4.5, None, 3.8, None],
            "distance":   [1.2, 3.4, 5.6, 7.8],      # no nulls
            "category":   ["A", "B", None, "A"],
        })

    def test_adds_indicator_for_null_columns(self):
        """Columns with nulls get a {col}_missing indicator."""
        df = self._make_df()
        out = flag_missing(df)
        self.assertIn("weather_missing", out.columns)
        self.assertIn("rating_avg_missing", out.columns)
        self.assertIn("category_missing", out.columns)

    def test_no_indicator_for_complete_columns(self):
        """Columns with no nulls do NOT get an indicator."""
        df = self._make_df()
        out = flag_missing(df)
        self.assertNotIn("distance_missing", out.columns)

    def test_indicator_values_correct(self):
        """Indicator is 1 where null, 0 where present."""
        df = self._make_df()
        out = flag_missing(df)
        expected_weather = [1, 0, 1, 0]
        self.assertEqual(list(out["weather_missing"]), expected_weather)

        expected_rating = [0, 1, 0, 1]
        self.assertEqual(list(out["rating_avg_missing"]), expected_rating)

    def test_indicator_dtype_is_int(self):
        """Indicator column dtype must be integer (not bool)."""
        df = self._make_df()
        out = flag_missing(df)
        self.assertTrue(pd.api.types.is_integer_dtype(out["weather_missing"]))

    def test_original_columns_unchanged(self):
        """Original column values are preserved — only new cols added."""
        df = self._make_df()
        out = flag_missing(df)
        # weather values should still contain NaN where they were
        self.assertTrue(out["weather"].isna().sum() == 2)

    def test_immutability(self):
        """Input DataFrame must not be mutated."""
        df = self._make_df()
        original_cols = list(df.columns)
        flag_missing(df)
        self.assertEqual(list(df.columns), original_cols)

    def test_df_with_no_nulls(self):
        """DataFrame with 0 nulls → no indicator columns added."""
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        out = flag_missing(df)
        new_cols = [c for c in out.columns if c.endswith("_missing")]
        self.assertEqual(new_cols, [])

    def test_structural_cols_not_flagged(self):
        """cancel_reason, actual_trip_time_min, driver_arrival_min are not flagged."""
        df = pd.DataFrame({
            "cancel_reason":        [None, None, None],
            "actual_trip_time_min": [None, 5.0, None],
            "driver_arrival_min":   [None, 2.0, None],
            "weather":              [None, "clear", "rain"],
        })
        out = flag_missing(df)
        self.assertNotIn("cancel_reason_missing", out.columns)
        self.assertNotIn("actual_trip_time_min_missing", out.columns)
        self.assertNotIn("driver_arrival_min_missing", out.columns)
        self.assertIn("weather_missing", out.columns)


class TestImputeMissingUnit(unittest.TestCase):
    """Tests for impute_missing()."""

    def _make_df(self):
        return pd.DataFrame({
            "weather":    [None, "clear", None, "rain", "dust"],
            "rating_avg": [4.5, None, 3.8, None, 4.0],
            "distance":   [1.0, None, 3.0, 4.0, 5.0],
            "category":   ["A", "B", None, "A", "B"],
        })

    def test_weather_filled_with_missing_string(self):
        """weather NaN → 'missing' (not mode, not median)."""
        df = self._make_df()
        out = impute_missing(df)
        self.assertEqual(out["weather"].isna().sum(), 0)
        self.assertIn("missing", out["weather"].values)

    def test_numeric_filled_with_median(self):
        """Numeric NaN → median of that column."""
        df = self._make_df()
        expected_median = pd.Series([4.5, 3.8, 4.0]).median()  # non-null values
        out = impute_missing(df)
        self.assertEqual(out["rating_avg"].isna().sum(), 0)
        # the filled values should equal median
        filled_positions = df["rating_avg"].isna()
        self.assertTrue((out.loc[filled_positions, "rating_avg"] == expected_median).all())

    def test_distance_filled_with_median(self):
        """Other numeric NaN → median."""
        df = self._make_df()
        out = impute_missing(df)
        self.assertEqual(out["distance"].isna().sum(), 0)

    def test_categorical_filled_with_mode(self):
        """Other categorical NaN → mode."""
        df = self._make_df()
        out = impute_missing(df)
        self.assertEqual(out["category"].isna().sum(), 0)
        # mode of ["A", "B", "A", "B"] is "A" (first alphabetically)
        filled_positions = df["category"].isna()
        self.assertTrue(out.loc[filled_positions, "category"].isin(["A", "B"]).all())

    def test_immutability(self):
        """Input DataFrame is not mutated."""
        df = self._make_df()
        null_counts_before = df.isnull().sum().to_dict()
        impute_missing(df)
        null_counts_after = df.isnull().sum().to_dict()
        self.assertEqual(null_counts_before, null_counts_after)

    def test_idempotency(self):
        """Running impute_missing twice gives same result as once."""
        df = self._make_df()
        once = impute_missing(df)
        twice = impute_missing(once)
        pd.testing.assert_frame_equal(once, twice)

    def test_no_nulls_df_unchanged_values(self):
        """DataFrame with 0 nulls → all values stay the same."""
        df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
        out = impute_missing(df)
        pd.testing.assert_frame_equal(df, out)

    def test_indicator_columns_not_imputed(self):
        """Indicator columns ending with _missing are skipped."""
        df = pd.DataFrame({
            "weather":         [None, "clear"],
            "weather_missing": [1, 0],       # already int, no nulls
        })
        out = impute_missing(df)
        # weather_missing should be unchanged
        self.assertEqual(list(out["weather_missing"]), [1, 0])

    def test_structural_cols_left_as_is(self):
        """cancel_reason etc. are not touched."""
        df = pd.DataFrame({
            "cancel_reason":  [None, None],
            "distance":       [1.0, None],
        })
        out = impute_missing(df)
        # cancel_reason still null
        self.assertEqual(out["cancel_reason"].isna().sum(), 2)
        # distance imputed
        self.assertEqual(out["distance"].isna().sum(), 0)


class TestVerifyMissingUnit(unittest.TestCase):
    """Tests for verify_missing()."""

    def test_passes_on_fully_clean_df(self):
        """No assertion raised when no nulls in non-indicator columns."""
        df = pd.DataFrame({
            "distance": [1.0, 2.0],
            "weather":  ["clear", "missing"],
        })
        # Should not raise
        verify_missing(df)

    def test_raises_when_nulls_remain(self):
        """AssertionError raised if a checked column has nulls."""
        df = pd.DataFrame({
            "distance": [1.0, None],
            "weather":  ["clear", "missing"],
        })
        with self.assertRaises(AssertionError) as ctx:
            verify_missing(df)
        self.assertIn("distance", str(ctx.exception))

    def test_explicit_cols_only(self):
        """When expected_zero_cols given, only those are checked."""
        df = pd.DataFrame({
            "distance": [1.0, None],     # has nulls but NOT in expected_zero_cols
            "weather":  ["clear", "rain"],
        })
        # Should NOT raise because distance is not in the list
        verify_missing(df, expected_zero_cols=["weather"])

    def test_explicit_cols_raises_on_null(self):
        """Raises when an explicit column has nulls."""
        df = pd.DataFrame({
            "distance": [1.0, None],
            "weather":  ["clear", "rain"],
        })
        with self.assertRaises(AssertionError):
            verify_missing(df, expected_zero_cols=["distance"])

    def test_indicator_cols_excluded_from_default_check(self):
        """Indicator columns (*_missing) are excluded from default check."""
        df = pd.DataFrame({
            "distance":        [1.0, 2.0],
            "weather_missing": pd.array([1, 0], dtype="Int64"),  # nullable int
        })
        # Should not raise (weather_missing is excluded)
        verify_missing(df)

    def test_structural_cols_excluded_from_default_check(self):
        """cancel_reason etc. are excluded from default check."""
        df = pd.DataFrame({
            "cancel_reason": [None, None],
            "distance":      [1.0, 2.0],
        })
        verify_missing(df)   # should NOT raise


# ===========================================================================
# Integration Tests — real trips.csv
# ===========================================================================

@unittest.skipUnless(_DATA_AVAILABLE, "Raw data not found — skipping integration tests")
class TestMissingValuesIntegration(unittest.TestCase):
    """Integration tests against the real trips.csv dataset."""

    @classmethod
    def setUpClass(cls):
        cls.df_original = pd.read_csv(_TRIPS_CSV)
        cls.df_flagged  = flag_missing(cls.df_original.copy())
        cls.df_imputed  = impute_missing(cls.df_flagged.copy())

    # --- flag_missing ---

    def test_weather_indicator_added(self):
        """weather_missing column should be created."""
        self.assertIn("weather_missing", self.df_flagged.columns)

    def test_weather_missing_indicator_count(self):
        """Sum of weather_missing indicator should equal number of original NaNs."""
        expected = int(self.df_original["weather"].isna().sum())
        actual   = int(self.df_flagged["weather_missing"].sum())
        self.assertEqual(actual, expected)

    def test_no_rows_lost_after_flag(self):
        """Row count must be unchanged after flag_missing."""
        self.assertEqual(len(self.df_flagged), len(self.df_original))

    def test_structural_cols_not_flagged_integration(self):
        """cancel_reason / actual_trip_time_min / driver_arrival_min not flagged."""
        for col in ("cancel_reason", "actual_trip_time_min", "driver_arrival_min"):
            self.assertNotIn(f"{col}_missing", self.df_flagged.columns)

    # --- impute_missing ---

    def test_weather_fully_imputed(self):
        """After impute_missing, weather should have 0 nulls."""
        self.assertEqual(self.df_imputed["weather"].isna().sum(), 0)

    def test_weather_missing_category_present(self):
        """'missing' string category should appear in weather after imputation."""
        self.assertIn("missing", self.df_imputed["weather"].values)

    def test_no_rows_lost_after_impute(self):
        """Row count must be unchanged after impute_missing."""
        self.assertEqual(len(self.df_imputed), len(self.df_original))

    def test_no_new_nulls_introduced(self):
        """Non-structural, non-indicator columns should have 0 nulls after imputation."""
        from src.missing_values import STRUCTURAL_MISSING_COLS
        for col in self.df_imputed.columns:
            if col.endswith("_missing") or col in STRUCTURAL_MISSING_COLS:
                continue
            remaining = self.df_imputed[col].isna().sum()
            self.assertEqual(
                remaining, 0,
                msg=f"Column '{col}' still has {remaining} null(s) after impute_missing."
            )

    # --- verify_missing ---

    def test_verify_missing_passes_on_trips(self):
        """verify_missing should not raise on the fully-imputed trips df."""
        try:
            verify_missing(self.df_imputed)
        except AssertionError as e:
            self.fail(f"verify_missing raised AssertionError: {e}")


class TestMissingValueCleanerUnit(unittest.TestCase):
    """Unit tests for train-only MissingValueCleaner."""

    def test_fit_transform_prevents_test_leakage_and_handles_single_row_nan(self):
        from src.missing_values import MissingValueCleaner

        train_df = pd.DataFrame({
            "weather": ["clear", "clear", np.nan],
            "rating_avg": [4.0, 4.4, np.nan],
        })
        test_single_row = pd.DataFrame({
            "weather": [np.nan],
            "rating_avg": [np.nan],
        })

        cleaner = MissingValueCleaner().fit(train_df)
        out = cleaner.transform(test_single_row)
        self.assertEqual(out["weather"].iloc[0], "missing")
        self.assertEqual(out["weather_missing"].iloc[0], 1)
        self.assertAlmostEqual(out["rating_avg"].iloc[0], 4.2)
        self.assertEqual(out["rating_avg_missing"].iloc[0], 1)

    def test_transform_before_fit_raises(self):
        from src.missing_values import MissingValueCleaner

        with self.assertRaises(ValueError):
            MissingValueCleaner().transform(pd.DataFrame({"weather": ["clear"]}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
