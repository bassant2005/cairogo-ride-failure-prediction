"""
CairoGo — Missing Values Cleaning Module
Phase 1.3: Shared Data Cleaning Pipeline
Author: Rahma Bahgat (Person B — ID: 20231056)

MNAR Findings from Phase 1 Audit (TASK2_MISSINGNESS_REPORT.md):
- weather: 1,279 missing (4.53%), MNAR, failure rate +4.06% when missing
  → fill NaN with 'missing' category + add weather_missing indicator (0/1)
- rating_avg: 264 drivers (3,103 trips, 10.99%), MNAR, failure rate +5.04%
  → fill NaN with median + add rating_avg_missing indicator (0/1)
  (only applied if column present — requires driver join upstream)
- cancel_reason / actual_trip_time_min / driver_arrival_min:
  structurally missing (post-event columns); not imputed, not flagged here.

API (function-based, matches team guide):
  flag_missing(df)                        -> df with {col}_missing indicators
  impute_missing(df)                      -> df with NaNs filled
  verify_missing(df, expected_zero_cols)  -> None (raises AssertionError if nulls remain)
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Constants — imputation strategy per column
# ---------------------------------------------------------------------------

# Categorical columns filled with a fixed constant (not mode)
CATEGORICAL_CONSTANT_FILL: dict[str, str] = {
    "weather": "missing",
}

# Columns that are *structurally* missing (post-event / target-related):
# we do NOT flag or impute them so they don't pollute the feature space.
STRUCTURAL_MISSING_COLS: set[str] = {
    "cancel_reason",
    "actual_trip_time_min",
    "driver_arrival_min",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def flag_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Add a {col}_missing indicator column (int 1/0) for every column that
    has at least one null, **excluding** structurally-missing columns.

    The original column values are not modified.
    The input DataFrame is not mutated — a copy is returned.

    Parameters
    ----------
    df : pd.DataFrame
        Working copy of the trips DataFrame (df_clean).

    Returns
    -------
    pd.DataFrame
        DataFrame with new indicator columns appended.
    """
    out = df.copy()
    for col in df.columns:
        if col in STRUCTURAL_MISSING_COLS:
            continue
        if df[col].isna().any():
            out[f"{col}_missing"] = df[col].isna().astype(int)
    return out


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN values using the agreed strategy per column type:

    - Columns in CATEGORICAL_CONSTANT_FILL  → constant string fill
      (e.g. weather → 'missing')
    - rating_avg (numeric, MNAR)            → column median
    - Other numeric columns                 → column median
    - Other categorical/object columns      → column mode (first mode if tie)
    - STRUCTURAL_MISSING_COLS               → skipped (left as-is)

    The input DataFrame is not mutated — a copy is returned.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after flag_missing has been applied.

    Returns
    -------
    pd.DataFrame
        DataFrame with NaNs filled (structural columns unchanged).
    """
    out = df.copy()

    for col in out.columns:
        # Skip indicator columns we just added
        if col.endswith("_missing"):
            continue
        # Skip structurally-missing columns
        if col in STRUCTURAL_MISSING_COLS:
            continue
        # Nothing to do if no nulls
        if out[col].isna().sum() == 0:
            continue

        # --- Categorical constant fill (e.g. weather) ---
        if col in CATEGORICAL_CONSTANT_FILL:
            out[col] = out[col].fillna(CATEGORICAL_CONSTANT_FILL[col])

        # --- Numeric: median imputation ---
        elif pd.api.types.is_numeric_dtype(out[col]):
            median_val = out[col].median()
            out[col] = out[col].fillna(median_val)

        # --- Categorical/object: mode imputation ---
        else:
            mode_series = out[col].mode()
            if len(mode_series) > 0:
                out[col] = out[col].fillna(mode_series.iloc[0])

    return out


def verify_missing(
    df: pd.DataFrame,
    expected_zero_cols: list[str] | None = None,
) -> None:
    """Assert that required columns have no remaining null values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after imputation.
    expected_zero_cols : list[str] | None
        Explicit list of columns to check.
        If None, all non-indicator, non-structural columns are checked.

    Raises
    ------
    AssertionError
        If any checked column still contains nulls, with a detailed message.
    """
    if expected_zero_cols is None:
        check_cols = [
            c
            for c in df.columns
            if not c.endswith("_missing") and c not in STRUCTURAL_MISSING_COLS
        ]
    else:
        check_cols = list(expected_zero_cols)

    remaining: dict[str, int] = {}
    for col in check_cols:
        if col in df.columns:
            n = int(df[col].isna().sum())
            if n > 0:
                remaining[col] = n

    assert len(remaining) == 0, (
        f"verify_missing FAILED — nulls still present: {remaining}"
    )

    print(
        f"✅ verify_missing passed: 0 nulls across {len(check_cols)} checked column(s)."
    )


class MissingValueCleaner:
    """Train-only fitted MNAR-aware missing-value flagger and imputer.

    Learns numeric medians and categorical modes strictly from training data so
    validation, holdout, and single-row /predict batches never leak or fail.
    """

    def __init__(self) -> None:
        self.fitted_: bool = False
        self.numeric_medians_: dict[str, float] = {}
        self.categorical_fills_: dict[str, str] = {}
        self.flagged_cols_: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> "MissingValueCleaner":
        """Learn medians, modes, and missingness-indicator columns from train_df only."""
        self.numeric_medians_ = {}
        self.categorical_fills_ = dict(CATEGORICAL_CONSTANT_FILL)
        self.flagged_cols_ = []

        for col in train_df.columns:
            if col.endswith("_missing") or col in STRUCTURAL_MISSING_COLS:
                continue
            if train_df[col].isna().any():
                self.flagged_cols_.append(col)
            if col in CATEGORICAL_CONSTANT_FILL:
                continue
            if pd.api.types.is_numeric_dtype(train_df[col]):
                med = train_df[col].median()
                if pd.notna(med):
                    self.numeric_medians_[col] = float(med)
            else:
                mode_s = train_df[col].mode()
                if len(mode_s) > 0:
                    self.categorical_fills_[col] = mode_s.iloc[0]

        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add missingness flags and fill nulls using train-fitted statistics."""
        if not self.fitted_:
            raise ValueError("MissingValueCleaner must be fitted before calling transform().")

        out = df.copy()
        # Add indicators for any column flagged during training OR missing in incoming batch
        for col in out.columns:
            if col.endswith("_missing") or col in STRUCTURAL_MISSING_COLS:
                continue
            if col in self.flagged_cols_ or out[col].isna().any():
                out[f"{col}_missing"] = out[col].isna().astype(int)

        for col, fill_val in self.categorical_fills_.items():
            if col in out.columns and out[col].isna().any():
                if isinstance(out[col].dtype, pd.CategoricalDtype):
                    if fill_val not in out[col].cat.categories:
                        out[col] = out[col].cat.add_categories([fill_val])
                    out[col] = out[col].fillna(fill_val)
                else:
                    out[col] = out[col].astype("object").fillna(fill_val)

        for col, med_val in self.numeric_medians_.items():
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(med_val)

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train_df and return transformed copy."""
        return self.fit(train_df).transform(train_df)

