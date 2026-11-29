"""Fix Cell 7 (fix_est_fare docstring), Cell 11 (day_of_week), Cell 13 (imputation zones)."""
import json, pathlib

nb_path = pathlib.Path(r'c:\Users\H P\cairogo-ride-failure-prediction\notebooks\07_feature_pipeline.ipynb')
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

code_indices = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
print('Code cell nb-indices:', code_indices)

# ---- fix Cell 7 (fix_est_fare) ----
fix_fare_src = [
    'SHIFT_DATE = pd.Timestamp("2026-08-31")\n',
    '\n',
    'def fix_est_fare(df):\n',
    '    """Divide est_fare by 100 for rows where request_ts >= SHIFT_DATE."""\n',
    '    if "est_fare" not in df.columns:\n',
    '        return df\n',
    '    df = df.copy()\n',
    '    mask = df["request_ts"] >= SHIFT_DATE\n',
    '    df.loc[mask, "est_fare"] = df.loc[mask, "est_fare"] / 100\n',
    '    return df\n',
    '\n',
    'trips   = fix_est_fare(trips)\n',
    'val_raw = fix_est_fare(val_raw)\n',
    'hold    = fix_est_fare(hold)\n',
    '\n',
    'print("est_fare after fix -- train median:", trips["est_fare"].median().round(2))\n',
    'print("est_fare after fix -- val   median:", val_raw["est_fare"].median().round(2))\n',
]
nb['cells'][code_indices[3]]['source'] = fix_fare_src

# ---- fix Cell 11 (day_of_week deprecation) ----
feat_eng_src = [
    'def engineer_features(df):\n',
    '    df = df.copy()\n',
    '    # Time features\n',
    '    df["hour"]        = df["request_ts"].dt.hour\n',
    '    df["day_of_week"] = df["request_ts"].dt.day_of_week\n',
    '    df["month"]       = df["request_ts"].dt.month\n',
    '    # Tenure features\n',
    '    df["customer_tenure_days"] = (df["request_ts"] - df["signup_date"]).dt.days.clip(lower=0)\n',
    '    df["driver_tenure_days"]   = (df["request_ts"] - df["join_date"]).dt.days.clip(lower=0)\n',
    '    # MNAR indicators (before imputation)\n',
    '    df["weather_missing"]    = df["weather"].isna().astype(int)\n',
    '    df["rating_avg_missing"] = df["rating_avg"].isna().astype(int)\n',
    '    return df\n',
    '\n',
    'trips   = engineer_features(trips)\n',
    'val_raw = engineer_features(val_raw)\n',
    'hold    = engineer_features(hold)\n',
    'print("Feature cols:", [c for c in trips.columns if c not in ["request_ts","signup_date","join_date"]])\n',
]
nb['cells'][code_indices[5]]['source'] = feat_eng_src

# ---- fix Cell 13 (imputation — add zone columns) ----
impute_src = [
    '# --- weather: fill NaN with missing category ---\n',
    'trips["weather"]   = trips["weather"].fillna("missing")\n',
    'val_raw["weather"] = val_raw["weather"].fillna("missing")\n',
    'hold["weather"]    = hold["weather"].fillna("missing")\n',
    '\n',
    '# --- rating_avg: fill NaN with TRAIN median ---\n',
    'rating_median = trips["rating_avg"].median()\n',
    'print(f"rating_avg train median: {rating_median:.4f}")\n',
    'trips["rating_avg"]   = trips["rating_avg"].fillna(rating_median)\n',
    'val_raw["rating_avg"] = val_raw["rating_avg"].fillna(rating_median)\n',
    'hold["rating_avg"]    = hold["rating_avg"].fillna(rating_median)\n',
    '\n',
    '# --- tenure: fill NaN with 0 ---\n',
    'for col in ["customer_tenure_days", "driver_tenure_days"]:\n',
    '    trips[col]   = trips[col].fillna(0)\n',
    '    val_raw[col] = val_raw[col].fillna(0)\n',
    '    hold[col]    = hold[col].fillna(0)\n',
    '\n',
    '# --- pickup_zone_type: zones that did not match -> unknown ---\n',
    'trips["pickup_zone_type"]   = trips["pickup_zone_type"].fillna("unknown")\n',
    'val_raw["pickup_zone_type"] = val_raw["pickup_zone_type"].fillna("unknown")\n',
    'hold["pickup_zone_type"]    = hold["pickup_zone_type"].fillna("unknown")\n',
    '\n',
    '# --- pickup_has_metro: unmatched zones -> 0 ---\n',
    'trips["pickup_has_metro"]   = trips["pickup_has_metro"].fillna(0).astype(int)\n',
    'val_raw["pickup_has_metro"] = val_raw["pickup_has_metro"].fillna(0).astype(int)\n',
    'hold["pickup_has_metro"]    = hold["pickup_has_metro"].fillna(0).astype(int)\n',
    '\n',
    'print("Missing after imputation:")\n',
    'print(trips[["weather","rating_avg","customer_tenure_days","driver_tenure_days","pickup_zone_type","pickup_has_metro"]].isna().sum())\n',
]
nb['cells'][code_indices[6]]['source'] = impute_src

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook fixed and saved.")
