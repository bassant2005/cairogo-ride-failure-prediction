"""
CairoGo V4 — Reproducible Prediction CLI (Task 8)
Contract: PREDICT_CONTRACT.md

Usage:
    python predict.py --input in.csv --output out.csv

Reads only saved model and lightweight lookup artifacts under `models/`
(no raw trips/holdout/reviews CSVs, no network access, deterministic).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "final_model.joblib"
ARTIFACTS_DIR = HERE / "models" / "predict_artifacts"


def _load_artifacts() -> Dict[str, Any]:
    """Load serialized model, lookup tables, and train-only config."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run `python -m src.export_predict_artifacts` first."
        )
    if not ARTIFACTS_DIR.exists():
        raise FileNotFoundError(
            f"Prediction artifacts directory not found at {ARTIFACTS_DIR}."
        )

    model = joblib.load(MODEL_PATH)
    config = json.loads((ARTIFACTS_DIR / "predict_config.json").read_text(encoding="utf-8"))
    customers = pd.read_csv(ARTIFACTS_DIR / "lookup_customers.csv", parse_dates=["signup_date"])
    drivers = pd.read_csv(ARTIFACTS_DIR / "lookup_drivers.csv", parse_dates=["join_date"])
    zones = pd.read_csv(ARTIFACTS_DIR / "lookup_zones.csv")
    return {
        "model": model,
        "config": config,
        "customers": customers,
        "drivers": drivers,
        "zones": zones,
    }


def _normalize_id_key(series: pd.Series) -> pd.Series:
    """Normalize ID join keys consistently (handles int, float with NaN, or string)."""
    num = pd.to_numeric(series, errors="coerce")
    out = series.astype("string").str.strip()
    valid_num = num.notna()
    out.loc[valid_num] = num.loc[valid_num].astype("Int64").astype("string")
    return out


def _fix_zones(df: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Remap legacy zone names in pickup_zone and dropoff_zone."""
    out = df.copy()
    if "legacy_name" in zones.columns and "zone_name" in zones.columns:
        mapping = (
            zones.dropna(subset=["legacy_name", "zone_name"])
            .set_index("legacy_name")["zone_name"]
            .to_dict()
        )
        for col in ("pickup_zone", "dropoff_zone"):
            if col in out.columns:
                out[col] = out[col].replace(mapping)
    return out


def _fix_est_fare_units(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Normalize post-2026-08-31 piaster est_fare values (x100) back to EGP."""
    out = df.copy()
    if "est_fare" not in out.columns:
        out["est_fare"] = np.nan

    out["est_fare"] = pd.to_numeric(out["est_fare"], errors="coerce").astype("float64")
    threshold = float(config["fare_per_km_threshold"])
    fallback = float(config["fallback_fare_threshold"])
    scale_factor = float(config["scale_factor"])

    if "distance_km" in out.columns:
        dist = pd.to_numeric(out["distance_km"], errors="coerce").astype("float64")
        valid = (dist > 0) & dist.notna() & out["est_fare"].notna()
        fpk = pd.Series(np.nan, index=out.index, dtype="float64")
        fpk.loc[valid] = out.loc[valid, "est_fare"] / dist.loc[valid]
        shifted = (fpk > threshold).fillna(False) | (fpk.isna() & (out["est_fare"] > fallback))
    else:
        shifted = out["est_fare"] > fallback

    shifted = shifted.fillna(False)
    out.loc[shifted, "est_fare"] = out.loc[shifted, "est_fare"] / scale_factor
    return out


def prepare_features(raw_df: pd.DataFrame, artifacts: Dict[str, Any]) -> pd.DataFrame:
    """Transform raw request rows into the exact 23-feature matrix expected by final_model."""
    config = artifacts["config"]
    customers = artifacts["customers"].copy()
    drivers = artifacts["drivers"].copy()
    zones = artifacts["zones"].copy()

    df = raw_df.copy()

    # 1. Zone name repair (Task 1a)
    df = _fix_zones(df, zones)

    # 2. Unit shift repair (Task 1b)
    df = _fix_est_fare_units(df, config)

    # 3. Parse timestamps safely
    df["request_ts"] = pd.to_datetime(df.get("request_ts"), errors="coerce")

    # 4. Left-join customers, drivers, and pickup zone metadata using normalized keys
    df["_cust_key"] = _normalize_id_key(df["customer_id"]) if "customer_id" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    customers["_cust_key"] = _normalize_id_key(customers["customer_id"])
    cust_sel = customers[["_cust_key", "signup_date", "channel", "loyalty_tier"]].drop_duplicates("_cust_key")
    df = df.merge(cust_sel, on="_cust_key", how="left")

    df["_driv_key"] = _normalize_id_key(df["driver_id"]) if "driver_id" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    drivers["_driv_key"] = _normalize_id_key(drivers["driver_id"])
    driv_sel = drivers[["_driv_key", "join_date", "vehicle_type", "experience_months", "rating_avg"]].drop_duplicates("_driv_key")
    df = df.merge(driv_sel, on="_driv_key", how="left")

    zone_sel = zones[["zone_name", "zone_type", "has_metro"]].drop_duplicates("zone_name")
    if "pickup_zone" not in df.columns:
        df["pickup_zone"] = "unknown"
    if "dropoff_zone" not in df.columns:
        df["dropoff_zone"] = "unknown"
    df = df.merge(zone_sel, left_on="pickup_zone", right_on="zone_name", how="left")
    df = df.rename(columns={"zone_type": "pickup_zone_type", "has_metro": "pickup_has_metro"})
    df = df.drop(columns=["_cust_key", "_driv_key", "zone_name"], errors="ignore")

    # 5. Feature engineering (time, tenure, MNAR indicators BEFORE imputation)
    df["hour"] = df["request_ts"].dt.hour
    df["day_of_week"] = df["request_ts"].dt.day_of_week
    df["month"] = df["request_ts"].dt.month
    df["customer_tenure_days"] = (df["request_ts"] - df["signup_date"]).dt.days.clip(lower=0)
    df["driver_tenure_days"] = (df["request_ts"] - df["join_date"]).dt.days.clip(lower=0)

    if "weather" not in df.columns:
        df["weather"] = np.nan
    df["weather_missing"] = df["weather"].isna().astype(int)
    df["rating_avg_missing"] = df["rating_avg"].isna().astype(int)

    # 6. MNAR-informed & edge-case imputation (train-only statistics)
    rating_median = float(config["rating_median"])
    experience_median = float(config["experience_median"])
    numeric_fallbacks: Dict[str, float] = config["numeric_fallbacks"]

    df["weather"] = df["weather"].fillna("missing")
    df["rating_avg"] = pd.to_numeric(df["rating_avg"], errors="coerce").fillna(rating_median)
    df["experience_months"] = pd.to_numeric(df["experience_months"], errors="coerce").fillna(experience_median)
    df["customer_tenure_days"] = pd.to_numeric(df["customer_tenure_days"], errors="coerce").fillna(0.0)
    df["driver_tenure_days"] = pd.to_numeric(df["driver_tenure_days"], errors="coerce").fillna(0.0)
    df["pickup_zone_type"] = df["pickup_zone_type"].fillna("unknown")
    df["pickup_has_metro"] = pd.to_numeric(df["pickup_has_metro"], errors="coerce").fillna(0).astype(int)

    for col in ("payment_method", "service_level", "channel", "loyalty_tier", "vehicle_type"):
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown").astype(str)
    for col in ("weather", "pickup_zone_type"):
        df[col] = df[col].astype(str)

    for col, fallback_val in numeric_fallbacks.items():
        if col not in df.columns:
            df[col] = float(fallback_val)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(float(fallback_val))

    # 7. Frequency encoding for pickup_zone and dropoff_zone (train-only maps)
    freq_encoders = config["freq_encoders"]
    freq_defaults = config["freq_defaults"]
    for col in ("pickup_zone", "dropoff_zone"):
        fmap = freq_encoders.get(col, {})
        default_f = float(freq_defaults.get(col, 0.0))
        df[f"{col}_freq"] = df[col].map(fmap).fillna(default_f).astype(float)

    return df[config["feature_cols"]]


def score_dataframe(raw_df: pd.DataFrame, artifacts: Dict[str, Any] | None = None) -> pd.DataFrame:
    """Return DataFrame with exact columns `trip_id,p_fail` for any raw request batch."""
    if len(raw_df) == 0:
        return pd.DataFrame(columns=["trip_id", "p_fail"])

    if artifacts is None:
        artifacts = _load_artifacts()

    trip_ids = raw_df["trip_id"] if "trip_id" in raw_df.columns else pd.Series(range(len(raw_df)))
    X = prepare_features(raw_df, artifacts)
    proba = artifacts["model"].predict_proba(X)[:, 1].astype(float)
    proba = np.clip(np.nan_to_num(proba, nan=0.1778, posinf=1.0, neginf=0.0), 0.0, 1.0)

    return pd.DataFrame({"trip_id": trip_ids.values, "p_fail": np.round(proba, 6)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CairoGo ride requests with probability of failure.")
    parser.add_argument("--input", required=True, help="Path to input CSV (13 at_request columns).")
    parser.add_argument("--output", required=True, help="Path to output CSV (trip_id,p_fail).")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    out_df = score_dataframe(raw_df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
