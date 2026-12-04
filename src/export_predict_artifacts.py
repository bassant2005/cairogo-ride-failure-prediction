"""
CairoGo — Export Final Model & Lightweight Prediction Artifacts (Task 8)
Owner: Rahma Bahgat (Person B — ID: 20231056)

Trains the winning HistGradientBoostingClassifier (`hgb`) pipeline strictly on
`trips.csv` using the shared Phase 2 feature pipeline (`src/feature_pipeline.py`)
and exports:
  - models/final_model.joblib
  - models/predict_artifacts/lookup_customers.csv
  - models/predict_artifacts/lookup_drivers.csv
  - models/predict_artifacts/lookup_zones.csv
  - models/predict_artifacts/predict_config.json

Run this script inside the target deployment/grader environment (Python 3.13 +
scikit-learn==1.8.0) before final submission so joblib serialization matches
the grader runtime.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_corrections import fix_zone_names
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
from src.unit_shift_cleaning import UnitShiftAndConfounderCleaner

RANDOM_STATE: int = 42


def find_pack_dir(root: Path = ROOT) -> Path:
    """Locate Pack v17 raw CSV directory."""
    for name in ("CairoGo_pack_v17", "cairogo_pack"):
        candidate = root / "data" / "raw" / name
        if (candidate / "trips.csv").exists():
            return candidate
    raise FileNotFoundError(f"Could not locate Pack v17 CSV directory under {root / 'data' / 'raw'}")


def build_and_export(root: Path = ROOT) -> Path:
    """Fit HGB pipeline on trips.csv and export all artifacts required by predict.py."""
    pack_dir = find_pack_dir(root)
    models_dir = root / "models"
    artifacts_dir = models_dir / "predict_artifacts"
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    trips_raw = pd.read_csv(pack_dir / "trips.csv", parse_dates=["request_ts"])
    customers = pd.read_csv(pack_dir / "customers.csv", parse_dates=["signup_date"])
    drivers = pd.read_csv(pack_dir / "drivers.csv", parse_dates=["join_date"])
    zones = pd.read_csv(pack_dir / "zones.csv")

    # 1. Task 1a + Task 1c + Task 1b (fit strictly on trips_raw)
    trips = fix_zone_names(trips_raw, zones)
    trips = drop_leakage(trips)
    unit_cleaner = UnitShiftAndConfounderCleaner().fit(trips)
    trips = unit_cleaner.transform(trips, zones_df=None, add_temporal=False)

    # 2. Joins + Feature engineering (matching NB07)
    trips = apply_joins(trips, customers, drivers, zones)
    trips = engineer_features(trips)

    rating_median = float(trips["rating_avg"].median())
    experience_median = float(trips["experience_months"].median())
    numeric_fallbacks: Dict[str, float] = {
        col: float(pd.to_numeric(trips[col], errors="coerce").median())
        for col in NUMERICAL_COLS
        if col not in ("pickup_zone_freq", "dropoff_zone_freq")
    }

    trips = apply_missing_imputation(trips, rating_median=rating_median)
    trips["experience_months"] = trips["experience_months"].fillna(experience_median)
    for col in ("channel", "loyalty_tier", "vehicle_type", "payment_method", "service_level"):
        if col in trips.columns:
            trips[col] = trips[col].fillna("unknown")

    trips_enc, freq_encoders = frequency_encode_zones(trips, zone_cols=ZONE_COLS)
    freq_defaults: Dict[str, float] = {
        col: float(np.mean(list(mapping.values())))
        for col, mapping in freq_encoders.items()
    }

    X_train = trips_enc[FEATURE_COLS]
    y_train = trips_enc[TARGET_COL].astype(int)

    # 3. Exact winning HGB pipeline from NB08_B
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

    hgb_pipe = Pipeline(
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
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    hgb_pipe.fit(X_train, y_train)

    # 4. Save model + lightweight lookup tables (never raw trips/holdout/reviews)
    model_path = models_dir / "final_model.joblib"
    joblib.dump(hgb_pipe, model_path)

    customers[["customer_id", "signup_date", "channel", "loyalty_tier"]].drop_duplicates(
        "customer_id"
    ).to_csv(artifacts_dir / "lookup_customers.csv", index=False)

    drivers[
        ["driver_id", "join_date", "vehicle_type", "experience_months", "rating_avg"]
    ].drop_duplicates("driver_id").to_csv(artifacts_dir / "lookup_drivers.csv", index=False)

    zones[["zone_id", "zone_name", "legacy_name", "zone_type", "has_metro"]].to_csv(
        artifacts_dir / "lookup_zones.csv", index=False
    )

    config = {
        "feature_cols": FEATURE_COLS,
        "numerical_cols": num_cols,
        "categorical_cols": cat_cols,
        "binary_cols": bin_cols,
        "fare_per_km_threshold": unit_cleaner.stats_["fare_per_km_threshold"],
        "fallback_fare_threshold": unit_cleaner.stats_["fallback_fare_threshold"],
        "scale_factor": unit_cleaner.stats_["scale_factor"],
        "rating_median": rating_median,
        "experience_median": experience_median,
        "numeric_fallbacks": numeric_fallbacks,
        "freq_encoders": freq_encoders,
        "freq_defaults": freq_defaults,
    }
    (artifacts_dir / "predict_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Exported model -> {model_path}")
    print(f"Exported lookup tables & config -> {artifacts_dir}")
    return model_path


if __name__ == "__main__":
    build_and_export()
