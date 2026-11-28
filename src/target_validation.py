"""
CairoGo — Target Validation & Data Leakage Prevention Module
Phase 1.3: Shared Data Cleaning Pipeline
Author: Rawda Raafat Ramadan (Person D - Student ID: 20231067)

This module implements Section 5 of the CairoGo data cleaning pipeline:
1. validate_target(df, col='request_failed')
   - Asserts target values are strictly binary (0 = completed, 1 = failed).
   - Asserts no NaN / null values exist in the target column.
   - Computes and prints class counts and percentages.
   - Raises ValueError if the column is missing or non-binary.
2. drop_leakage_columns(df)
   - Removes columns unavailable at request time:
     ['actual_trip_time_min', 'cancel_reason', 'driver_arrival_min', 'support_ticket_flag', 'trip_id']
   - Preserves input immutability (does not modify input in-place).
   - Returns a cleaned DataFrame ready for downstream machine learning.
"""

from typing import List, Optional
import pandas as pd


LEAKAGE_COLUMNS: List[str] = [
    "actual_trip_time_min",
    "cancel_reason",
    "driver_arrival_min",
    "support_ticket_flag",
    "trip_id",
]


def validate_target(df: pd.DataFrame, col: str = "request_failed") -> bool:
    """
    Validates that the target column satisfies all binary classification criteria.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe containing the target column.
    col : str, default 'request_failed'
        Name of the target column to validate.
        
    Returns:
    --------
    bool
        True if all target assertions pass.
        
    Raises:
    -------
    ValueError: If column is missing or empty.
    AssertionError: If target contains NaNs or values outside {0, 1}.
    """
    if col not in df.columns:
        raise ValueError(f"Target column '{col}' not found in dataframe columns: {list(df.columns)}")

    if len(df) == 0:
        raise ValueError("Cannot validate target on an empty DataFrame.")

    target_series = df[col]

    # Check 1: No missing values
    num_missing = int(target_series.isna().sum())
    assert num_missing == 0, (
        f"Target column '{col}' contains {num_missing} missing (NaN) values! "
        "The target variable must be completely observed."
    )

    # Check 2: Strictly binary values {0, 1}
    unique_vals = set(target_series.dropna().unique())
    valid_binary_set = {0, 1}
    assert unique_vals.issubset(valid_binary_set), (
        f"Target column '{col}' contains unexpected non-binary values: {unique_vals}. "
        "Expected only binary labels {0: Successful/Completed, 1: Failed}."
    )

    # Print summary class distribution
    counts = target_series.value_counts(dropna=False)
    percentages = target_series.value_counts(normalize=True) * 100
    print(f"Target '{col}' validation passed successfully ✓")
    print(f"  Class 0 (Completed): {counts.get(0, 0):,} ({percentages.get(0, 0.0):.2f}%)")
    print(f"  Class 1 (Failed)   : {counts.get(1, 0):,} ({percentages.get(1, 0.0):.2f}%)")

    return True


def drop_leakage_columns(df: pd.DataFrame, 
                         leakage_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Removes columns that are unavailable at request time to prevent data leakage.
    
    Target columns dropped by default:
    - actual_trip_time_min: recorded only after completion (empty for failed trips).
    - cancel_reason: recorded after decision (empty for completed trips).
    - driver_arrival_min: recorded after acceptance/completion.
    - support_ticket_flag: recorded after customer support interaction.
    - trip_id: primary key identifier, carries no predictive signal.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The input dataframe (remains unmodified).
    leakage_cols : Optional[List[str]]
        Custom list of leakage columns to drop. If None, uses default LEAKAGE_COLUMNS.
        
    Returns:
    --------
    pd.DataFrame
        New copy of dataframe with leakage columns removed.
    """
    if leakage_cols is None:
        leakage_cols = LEAKAGE_COLUMNS

    cols_to_drop = [c for c in leakage_cols if c in df.columns]
    df_clean = df.drop(columns=cols_to_drop)

    return df_clean
