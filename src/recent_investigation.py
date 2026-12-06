"""
CairoGo — Recent Period Investigation & Repair Module (Task 6)
Phase 2.4 | Owner: All / Shared Pipeline

Diagnoses and quantifies the two real distribution changes starting 2026-08-31
in `recent_labelled.csv`:
  1. Technical / Schema drift: `est_fare` shifted x100 from EGP to piasters
     (Task 1b) and legacy zone names (`Badr City`, `Dokki`, `New Cairo`)
     require remapping via `zones.csv` (Task 1a).
  2. Business / Policy shift: A driver incentive programme reduced overall
     failure rate from ~17.78% (`trips.csv`) to ~14.46% (`recent_labelled.csv`).

Runs the exact Task 6 before/after repair experiment with the final model
(`hgb`, plus `logreg` comparison), verifies that `predict.py` embeds both
repairs identically, and updates `results.json -> investigation` safely.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_corrections import fix_zone_names
from src.evaluation import evaluate_binary_model
from src.feature_pipeline import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    FEATURE_COLS,
    NUMERICAL_COLS,
    TARGET_COL,
    ZONE_COLS,
    apply_joins,
    apply_missing_imputation,
    drop_leakage,
    engineer_features,
    frequency_encode_zones,
)
from src.unit_shift_cleaning import (
    UNIT_SHIFT_DATE,
    UnitShiftAndConfounderCleaner,
    _compute_fare_per_km,
    detect_unit_shift_onset,
)

RANDOM_STATE: int = 42
EXPECTED_PACK_VERSION: int = 17
FILL_UNKNOWN_CAT_COLS: Tuple[str, ...] = (
    "channel",
    "loyalty_tier",
    "vehicle_type",
    "payment_method",
    "service_level",
)


def find_pack_dir(root: Path = ROOT) -> Path:
    """Locate the raw CairoGo dataset pack directory (env override or data/raw)."""
    env_pack = os.environ.get("CAIROGO_PACK")
    candidates = [Path(env_pack)] if env_pack else []
    candidates.extend([
        root / "data" / "raw" / "CairoGo_pack_v17",
        root / "data" / "raw" / "cairogo_pack",
        root / "data" / "raw",
    ])
    for cand in candidates:
        if (cand / "trips.csv").exists() and (cand / "recent_labelled.csv").exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate trips.csv and recent_labelled.csv under {root / 'data' / 'raw'}"
    )


def get_pack_version(pack_dir: Path) -> Optional[int]:
    """Read PACK_VERSION.json if present and return the integer pack version."""
    version_file = pack_dir / "PACK_VERSION.json"
    if not version_file.exists():
        return None
    data = json.loads(version_file.read_text(encoding="utf-8"))
    ver = data.get("version")
    return int(ver) if ver is not None else None


def diagnose_recent_changes(
    trips_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    shift_date: str = UNIT_SHIFT_DATE,
) -> Dict[str, Any]:
    """Quantify failure-rate drift, est_fare unit shift, and legacy zone loss."""
    trips = trips_df.copy()
    recent = recent_df.copy()
    trips["request_ts"] = pd.to_datetime(trips["request_ts"], errors="coerce")
    recent["request_ts"] = pd.to_datetime(recent["request_ts"], errors="coerce")

    valid_zones = set(zones_df["zone_name"].dropna())
    unmatched_pickup = ~recent["pickup_zone"].isin(valid_zones)
    unmatched_dropoff = ~recent["dropoff_zone"].isin(valid_zones)
    unmatched_names = sorted(
        set(recent.loc[unmatched_pickup, "pickup_zone"].dropna().astype(str)).union(
            set(recent.loc[unmatched_dropoff, "dropoff_zone"].dropna().astype(str))
        )
    )

    combined = pd.concat([trips, recent], ignore_index=True)
    cutoff = pd.Timestamp(shift_date)
    pre = combined[combined["request_ts"] < cutoff]
    post = combined[combined["request_ts"] >= cutoff]

    train_fail = float(trips[TARGET_COL].mean())
    recent_fail = float(recent[TARGET_COL].mean())
    pre_fail = float(pre[TARGET_COL].mean()) if len(pre) > 0 else train_fail
    post_fail = float(post[TARGET_COL].mean()) if len(post) > 0 else recent_fail

    shift_info = detect_unit_shift_onset(trips, recent)

    return {
        "train_rows": int(len(trips)),
        "recent_rows": int(len(recent)),
        "train_failure_rate": round(train_fail, 4),
        "recent_failure_rate": round(recent_fail, 4),
        "failure_rate_delta_pp": round((recent_fail - train_fail) * 100.0, 2),
        "shift_date": shift_date,
        "pre_shift_rows": int(len(pre)),
        "post_shift_rows": int(len(post)),
        "pre_shift_failure_rate": round(pre_fail, 4),
        "post_shift_failure_rate": round(post_fail, 4),
        "pre_shift_est_fare_median": round(float(pre["est_fare"].median()), 2) if len(pre) > 0 else None,
        "post_shift_est_fare_median": round(float(post["est_fare"].median()), 2) if len(post) > 0 else None,
        "pre_shift_fpk_median": round(float(_compute_fare_per_km(pre).median()), 4) if len(pre) > 0 else None,
        "post_shift_fpk_median": round(float(_compute_fare_per_km(post).median()), 4) if len(post) > 0 else None,
        "unit_shift": shift_info,
        "recent_unmatched_pickup_share": round(float(unmatched_pickup.mean()), 4),
        "recent_unmatched_dropoff_share": round(float(unmatched_dropoff.mean()), 4),
        "recent_unmatched_zones": unmatched_names,
    }


def _finalize_categorical_and_numeric_defaults(
    df: pd.DataFrame,
    experience_median: float,
    numeric_fallbacks: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Fill secondary joined categorical/numeric nulls using train-only defaults."""
    out = df.copy()
    out["experience_months"] = pd.to_numeric(
        out["experience_months"], errors="coerce"
    ).fillna(experience_median)
    for col in FILL_UNKNOWN_CAT_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("unknown").astype(str)
    for col in ("weather", "pickup_zone_type"):
        if col in out.columns:
            out[col] = out[col].astype(str)
    if numeric_fallbacks:
        for col, fallback_val in numeric_fallbacks.items():
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(float(fallback_val))
    return out


def prepare_training_artifacts(
    trips_raw: pd.DataFrame,
    customers_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    zones_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Build train feature matrix X_train, y_train, and train-fitted preprocessing state."""
    trips = fix_zone_names(trips_raw, zones_df)
    trips = drop_leakage(trips)
    unit_cleaner = UnitShiftAndConfounderCleaner().fit(trips)
    trips = unit_cleaner.transform(trips, zones_df=None, add_temporal=False)

    trips = apply_joins(trips, customers_df, drivers_df, zones_df)
    trips = engineer_features(trips)

    rating_median = float(trips["rating_avg"].median())
    experience_median = float(trips["experience_months"].median())
    numeric_fallbacks: Dict[str, float] = {
        col: float(pd.to_numeric(trips[col], errors="coerce").median())
        for col in NUMERICAL_COLS
        if col not in ("pickup_zone_freq", "dropoff_zone_freq")
    }

    trips = apply_missing_imputation(trips, rating_median=rating_median)
    trips = _finalize_categorical_and_numeric_defaults(
        trips, experience_median=experience_median, numeric_fallbacks=numeric_fallbacks
    )

    trips_enc, freq_encoders = frequency_encode_zones(trips, zone_cols=ZONE_COLS)
    freq_defaults: Dict[str, float] = {
        col: float(np.mean(list(mapping.values()))) if mapping else 0.0
        for col, mapping in freq_encoders.items()
    }

    X_train = trips_enc[FEATURE_COLS].copy()
    y_train = trips_enc[TARGET_COL].astype(int).copy()

    state = {
        "unit_cleaner": unit_cleaner,
        "rating_median": rating_median,
        "experience_median": experience_median,
        "numeric_fallbacks": numeric_fallbacks,
        "freq_encoders": freq_encoders,
        "freq_defaults": freq_defaults,
    }
    return X_train, y_train, state


def prepare_recent_features(
    recent_raw: pd.DataFrame,
    customers_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    state: Dict[str, Any],
    apply_zone_fix: bool = True,
    apply_unit_fix: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare evaluation matrix on `recent_labelled` with optional zone/unit repairs."""
    df = recent_raw.copy()
    if apply_zone_fix:
        df = fix_zone_names(df, zones_df)

    df = drop_leakage(df)
    if apply_unit_fix:
        df = state["unit_cleaner"].transform(df, zones_df=None, add_temporal=False)
    else:
        # Parse timestamps and numeric dtypes without normalizing piasters -> EGP
        df["request_ts"] = pd.to_datetime(df["request_ts"], errors="coerce")
        for col in ("distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    df = apply_joins(df, customers_df, drivers_df, zones_df)
    df = engineer_features(df)
    df = apply_missing_imputation(df, rating_median=float(state["rating_median"]))
    df = _finalize_categorical_and_numeric_defaults(
        df,
        experience_median=float(state["experience_median"]),
        numeric_fallbacks=state["numeric_fallbacks"],
    )

    for col in ZONE_COLS:
        fmap = state["freq_encoders"].get(col, {})
        default_f = float(state["freq_defaults"].get(col, 0.0))
        df[f"{col}_freq"] = df[col].map(fmap).fillna(default_f).astype(float)

    return df[FEATURE_COLS].copy(), df[TARGET_COL].astype(int).copy()


def build_hgb_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit the canonical Task 3b HistGradientBoostingClassifier pipeline on train data."""
    num_cols = [c for c in NUMERICAL_COLS if c in X_train.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in X_train.columns]
    bin_cols = [c for c in BINARY_COLS if c in X_train.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                cat_cols,
            ),
            ("bin", "passthrough", bin_cols),
        ],
        remainder="drop",
    )

    pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=30,
                    l2_regularization=1.0,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def build_logreg_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit the Task 3 L1 LogisticRegression comparison pipeline on train data."""
    num_cols = [c for c in NUMERICAL_COLS if c in X_train.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in X_train.columns]
    bin_cols = [c for c in BINARY_COLS if c in X_train.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
            ("bin", "passthrough", bin_cols),
        ],
        remainder="drop",
    )

    sig = inspect.signature(LogisticRegression.__init__).parameters
    lr_kwargs: Dict[str, Any] = {
        "C": 0.1,
        "solver": "liblinear",
        "max_iter": 1000,
        "random_state": random_state,
    }
    if "l1_ratio" in sig and "penalty" not in sig:
        lr_kwargs["l1_ratio"] = 1.0
    elif "l1_ratio" in sig:
        lr_kwargs["l1_ratio"] = 1.0
    else:
        lr_kwargs["penalty"] = "l1"

    pipe = Pipeline([("pre", preprocessor), ("clf", LogisticRegression(**lr_kwargs))])
    pipe.fit(X_train, y_train)
    return pipe


def build_in_memory_predict_artifacts(
    model: Pipeline,
    customers_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Construct an in-memory artifacts bundle compatible with predict.score_dataframe()."""
    unit_cleaner: UnitShiftAndConfounderCleaner = state["unit_cleaner"]
    config = {
        "feature_cols": FEATURE_COLS,
        "numerical_cols": [c for c in NUMERICAL_COLS],
        "categorical_cols": [c for c in CATEGORICAL_COLS],
        "binary_cols": [c for c in BINARY_COLS],
        "fare_per_km_threshold": unit_cleaner.stats_["fare_per_km_threshold"],
        "fallback_fare_threshold": unit_cleaner.stats_["fallback_fare_threshold"],
        "scale_factor": unit_cleaner.stats_["scale_factor"],
        "rating_median": state["rating_median"],
        "experience_median": state["experience_median"],
        "numeric_fallbacks": state["numeric_fallbacks"],
        "freq_encoders": state["freq_encoders"],
        "freq_defaults": state["freq_defaults"],
    }
    return {
        "model": model,
        "config": config,
        "customers": customers_df[["customer_id", "signup_date", "channel", "loyalty_tier"]].drop_duplicates("customer_id"),
        "drivers": drivers_df[["driver_id", "join_date", "vehicle_type", "experience_months", "rating_avg"]].drop_duplicates("driver_id"),
        "zones": zones_df[["zone_id", "zone_name", "legacy_name", "zone_type", "has_metro"]].copy(),
    }


def run_recent_period_experiment(
    trips_raw: pd.DataFrame,
    recent_raw: pd.DataFrame,
    customers_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    verify_predict_py: bool = True,
) -> Dict[str, Any]:
    """Run the full Task 6 recent-period investigation and repair benchmark."""
    diagnostics = diagnose_recent_changes(trips_raw, recent_raw, zones_df)
    X_train, y_train, state = prepare_training_artifacts(
        trips_raw, customers_df, drivers_df, zones_df
    )

    hgb_pipe = build_hgb_pipeline(X_train, y_train, random_state=random_state)
    logreg_pipe = build_logreg_pipeline(X_train, y_train, random_state=random_state)
    models = {"hgb": hgb_pipe, "logistic": logreg_pipe}

    regimes = [
        ("unrepaired", False, False),
        ("zone_fix_only", True, False),
        ("unit_shift_fix_only", False, True),
        ("full_repair", True, True),
    ]

    rows = []
    for regime_name, z_fix, u_fix in regimes:
        X_rec, y_rec = prepare_recent_features(
            recent_raw,
            customers_df,
            drivers_df,
            zones_df,
            state,
            apply_zone_fix=z_fix,
            apply_unit_fix=u_fix,
        )
        for model_name, model in models.items():
            proba = model.predict_proba(X_rec)[:, 1]
            metrics = evaluate_binary_model(y_rec, proba, top_k=0.15, cost_threshold=0.2)
            rows.append(
                {
                    "model": model_name,
                    "regime": regime_name,
                    "zone_fix": z_fix,
                    "unit_fix": u_fix,
                    **metrics,
                    "mean_p_fail": round(float(np.mean(proba)), 4),
                    "obs_fail_rate": round(float(y_rec.mean()), 4),
                }
            )

    regime_df = pd.DataFrame(rows)

    hgb_before = regime_df[(regime_df["model"] == "hgb") & (regime_df["regime"] == "unrepaired")].iloc[0]
    hgb_after = regime_df[(regime_df["model"] == "hgb") & (regime_df["regime"] == "full_repair")].iloc[0]

    diagnostics["hgb_mean_p_fail_repaired"] = float(hgb_after["mean_p_fail"])
    diagnostics["calibration_gap_pp"] = round(
        (float(hgb_after["mean_p_fail"]) - float(hgb_after["obs_fail_rate"])) * 100.0,
        2,
    )

    investigation = {
        "recall_before_fix": round(float(hgb_before["recall_at_15"]), 4),
        "recall_after_fix": round(float(hgb_after["recall_at_15"]), 4),
    }

    predict_check: Dict[str, Any] = {}
    if verify_predict_py:
        from predict import score_dataframe

        artifacts = build_in_memory_predict_artifacts(
            hgb_pipe, customers_df, drivers_df, zones_df, state
        )
        raw_inputs = recent_raw.drop(
            columns=[
                "request_failed",
                "actual_trip_time_min",
                "cancel_reason",
                "driver_arrival_min",
                "support_ticket_flag",
            ],
            errors="ignore",
        )
        pred_df = score_dataframe(raw_inputs, artifacts=artifacts)
        pred_metrics = evaluate_binary_model(
            recent_raw[TARGET_COL].astype(int).to_numpy(),
            pred_df["p_fail"].to_numpy(),
            top_k=0.15,
            cost_threshold=0.2,
        )
        predict_check = {
            **pred_metrics,
            "matches_repaired_hgb": pred_metrics["recall_at_15"] == investigation["recall_after_fix"],
        }

    return {
        "diagnostics": diagnostics,
        "regime_table": regime_df,
        "investigation": investigation,
        "predict_py_check": predict_check,
        "state": state,
        "hgb_pipeline": hgb_pipe,
        "logreg_pipeline": logreg_pipe,
    }


def update_results_investigation(
    results_path: Path,
    investigation: Dict[str, float],
    expected_pack_version: Optional[int] = EXPECTED_PACK_VERSION,
    actual_pack_version: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Write `investigation.{recall_before_fix, recall_after_fix}` into results.json safely."""
    if (
        not force
        and expected_pack_version is not None
        and actual_pack_version is not None
        and actual_pack_version != expected_pack_version
    ):
        raise ValueError(
            f"Refusing to overwrite {results_path}: expected Pack v{expected_pack_version}, "
            f"but found Pack v{actual_pack_version}. Replace the raw pack or pass force=True."
        )

    res = json.loads(results_path.read_text(encoding="utf-8"))
    res["investigation"] = {
        "recall_before_fix": round(float(investigation["recall_before_fix"]), 4),
        "recall_after_fix": round(float(investigation["recall_after_fix"]), 4),
    }
    results_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res["investigation"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Task 6 recent-period investigation & repair benchmark."
    )
    parser.add_argument(
        "--update-results",
        action="store_true",
        help="Update results.json -> investigation (requires Pack v17 unless --force).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow updating results.json even if PACK_VERSION.json != 17.",
    )
    args = parser.parse_args()

    pack_dir = find_pack_dir(ROOT)
    pack_ver = get_pack_version(pack_dir)
    trips = pd.read_csv(pack_dir / "trips.csv", parse_dates=["request_ts"])
    recent = pd.read_csv(pack_dir / "recent_labelled.csv", parse_dates=["request_ts"])
    customers = pd.read_csv(pack_dir / "customers.csv", parse_dates=["signup_date"])
    drivers = pd.read_csv(pack_dir / "drivers.csv", parse_dates=["join_date"])
    zones = pd.read_csv(pack_dir / "zones.csv")

    out = run_recent_period_experiment(trips, recent, customers, drivers, zones)
    diag = out["diagnostics"]
    inv = out["investigation"]

    print(f"Pack directory: {pack_dir} (PACK_VERSION={pack_ver})")
    print(
        f"Failure rate drift (incentive programme): "
        f"{diag['train_failure_rate']:.4f} -> {diag['recent_failure_rate']:.4f} "
        f"({diag['failure_rate_delta_pp']:+.2f} pp)"
    )
    print(
        f"Est. fare median pre/post {diag['shift_date']}: "
        f"{diag['pre_shift_est_fare_median']} -> {diag['post_shift_est_fare_median']} | "
        f"Unit shift detected: {diag['unit_shift']}"
    )
    print(
        f"Recent unmatched zones: {diag['recent_unmatched_pickup_share']:.4f} pickup share "
        f"({diag['recent_unmatched_zones']})"
    )
    print("\nBefore/After Repair Benchmark on recent_labelled.csv:")
    print(out["regime_table"].to_string(index=False))
    print("\ninvestigation block:", inv)
    print("predict.py parity check:", out["predict_py_check"])

    if args.update_results:
        updated = update_results_investigation(
            ROOT / "results.json",
            inv,
            expected_pack_version=EXPECTED_PACK_VERSION,
            actual_pack_version=pack_ver,
            force=args.force,
        )
        print("Updated results.json -> investigation:", updated)


if __name__ == "__main__":
    main()
