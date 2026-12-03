"""
CairoGo — Shared Feature Pipeline
Phase 2.1 / 2.2 — All team members import from here

Functions:
  drop_leakage(df)                           → Remove post-request columns
  apply_joins(df, cust, driv, zones)         → Left-join customers, drivers, zones
  engineer_features(df)                      → Add time + tenure + missingness indicator cols
  apply_missing_imputation(df, rating_med)   → Fill NaN using MNAR-informed strategy
  frequency_encode_zones(train, *others)     → Fit freq map on train, apply to all dfs
  build_feature_sets(train, val, holdout)    → Full pipeline returning X/y splits
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Constants

LEAKAGE_COLS: List[str] = [
    "actual_trip_time_min",
    "cancel_reason",
    "driver_arrival_min",
    "support_ticket_flag",
]

ZONE_COLS: List[str] = ["pickup_zone", "dropoff_zone"]

NUMERICAL_COLS: List[str] = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "experience_months",
    "rating_avg",
    "hour",
    "day_of_week",
    "month",
    "customer_tenure_days",
    "driver_tenure_days",
    "pickup_zone_freq",
    "dropoff_zone_freq",
]

CATEGORICAL_COLS: List[str] = [
    "weather",
    "payment_method",
    "service_level",
    "channel",
    "loyalty_tier",
    "vehicle_type",
    "pickup_zone_type",
]

BINARY_COLS: List[str] = [
    "pickup_has_metro",
    "weather_missing",
    "rating_avg_missing",
]

FEATURE_COLS: List[str] = NUMERICAL_COLS + CATEGORICAL_COLS + BINARY_COLS

TARGET_COL: str = "request_failed"


# Step 1 — Drop leakage columns

def drop_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Remove all post-request columns that cause data leakage.

    Columns removed (from data_dictionary.md):
      - actual_trip_time_min  (AUC = 1.0, known after completion)
      - cancel_reason         (AUC = 1.0, known after decision)
      - driver_arrival_min    (AUC = 1.0, known after acceptance)
      - support_ticket_flag   (AUC = 0.61, absent from holdout)
    """
    return df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])


# Step 2 — Join customers, drivers, zones

def apply_joins(
    df: pd.DataFrame,
    cust: pd.DataFrame,
    driv: pd.DataFrame,
    zones: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join customers, drivers, and pickup zone metadata onto trips.

    All joins are LEFT so no rows are lost.
    Zone join uses pickup_zone only (dropoff is frequency-encoded, not joined).
    Assumes zone names have already been standardised (legacy → official names).
    """
    df = df.copy()

    # Customers: signup_date, channel, loyalty_tier
    cust_sel = (
        cust[["customer_id", "signup_date", "channel", "loyalty_tier"]]
        .drop_duplicates("customer_id")
    )
    df = df.merge(cust_sel, on="customer_id", how="left")

    # Drivers: join_date, vehicle_type, experience_months, rating_avg
    driv_sel = (
        driv[["driver_id", "join_date", "vehicle_type", "experience_months", "rating_avg"]]
        .drop_duplicates("driver_id")
    )
    df = df.merge(driv_sel, on="driver_id", how="left")

    # Zones: zone_type → pickup_zone_type, has_metro → pickup_has_metro
    zone_sel = (
        zones[["zone_name", "zone_type", "has_metro"]]
        .drop_duplicates("zone_name")
    )
    df = df.merge(zone_sel, left_on="pickup_zone", right_on="zone_name", how="left")
    df = df.rename(columns={"zone_type": "pickup_zone_type", "has_metro": "pickup_has_metro"})
    df = df.drop(columns=["zone_name"], errors="ignore")

    return df


# Step 3 — Feature engineering

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive time, tenure, and MNAR indicator features.

    New columns added:
      hour, day_of_week, month           ← from request_ts
      customer_tenure_days               ← request_ts - signup_date
      driver_tenure_days                 ← request_ts - join_date
      weather_missing                    ← MNAR indicator (diff = +4.06%)
      rating_avg_missing                 ← MNAR indicator (diff = +5.04%)

    Does NOT scale or encode — that is done per-model inside each model notebook.
    """
    df = df.copy()
    df["hour"] = df["request_ts"].dt.hour
    df["day_of_week"] = df["request_ts"].dt.day_of_week
    df["month"] = df["request_ts"].dt.month
    df["customer_tenure_days"] = (
        (df["request_ts"] - df["signup_date"]).dt.days.clip(lower=0)
    )
    df["driver_tenure_days"] = (
        (df["request_ts"] - df["join_date"]).dt.days.clip(lower=0)
    )
    # MNAR indicators (must be computed BEFORE imputation)
    df["weather_missing"] = df["weather"].isna().astype(int)
    df["rating_avg_missing"] = df["rating_avg"].isna().astype(int)
    return df


# Step 4 — Missing value imputation

def apply_missing_imputation(
    df: pd.DataFrame,
    rating_median: float,
) -> pd.DataFrame:
    """Fill NaN values using the MNAR-informed strategy agreed in Phase 1.

    Strategy:
      weather           → fill with 'missing' (new category, MNAR-safe)
      rating_avg        → fill with train-set median  (MNAR, keep indicator)
      customer_tenure_days → fill with 0 (new customer)
      driver_tenure_days   → fill with 0
      pickup_zone_type  → fill with 'unknown' (unmatched zone after join)
      pickup_has_metro  → fill with 0

    IMPORTANT: rating_median must be computed on training data only and
               passed in — never compute it inside val/holdout transforms.
    """
    df = df.copy()
    df["weather"] = df["weather"].fillna("missing")
    df["rating_avg"] = df["rating_avg"].fillna(rating_median)
    df["customer_tenure_days"] = df["customer_tenure_days"].fillna(0)
    df["driver_tenure_days"] = df["driver_tenure_days"].fillna(0)
    df["pickup_zone_type"] = df["pickup_zone_type"].fillna("unknown")
    df["pickup_has_metro"] = df["pickup_has_metro"].fillna(0).astype(int)
    return df


# Step 5 — Frequency encoding for high-cardinality zone columns

def frequency_encode_zones(
    train: pd.DataFrame,
    *others: pd.DataFrame,
    zone_cols: List[str] = ZONE_COLS,
) -> Tuple[pd.DataFrame, ...]:
    """Fit frequency map on train, apply to train + all other DataFrames.

    Returns a tuple: (train_encoded, *others_encoded, freq_encoders_dict)
    The last element is always the dict of freq maps (for saving to disk).

    Usage:
        train, val, holdout, freq_enc = frequency_encode_zones(train, val, holdout)
    """
    freq_encoders: Dict[str, Dict] = {}
    result_train = train.copy()
    result_others = [df.copy() for df in others]

    for col in zone_cols:
        if col not in train.columns:
            continue
        freq_map = train[col].value_counts(normalize=True).to_dict()
        freq_encoders[col] = freq_map
        default_freq = float(np.mean(list(freq_map.values())))
        new_col = col + "_freq"

        result_train[new_col] = result_train[col].map(freq_map).fillna(default_freq)
        for df in result_others:
            if col in df.columns:
                df[new_col] = df[col].map(freq_map).fillna(default_freq)

    return (result_train, *result_others, freq_encoders)


# Root detection (portable — works on every team member's machine)

def find_project_root(marker: str = "requirements.txt") -> Path:
    """Walk up from the current working directory to find the project root.

    Looks for a marker file (default: requirements.txt).
    Falls back to cwd() if marker is never found.
    """
    p = Path.cwd()
    for _ in range(10):               # max 10 levels up
        if (p / marker).exists():
            return p
        if p == p.parent:
            break
        p = p.parent
    return Path.cwd()
