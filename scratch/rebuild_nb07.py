"""Rebuild 07_feature_pipeline.ipynb from the validated standalone script."""
import json, pathlib

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")

def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src}
def md(src):   return {"cell_type":"markdown","metadata":{},"source":src}

cells = [
    md("# 07 — Shared Feature Pipeline\n\n"
       "**Phase 2.1 / 2.2** — All 4 members run this notebook first.\n\n"
       "Outputs saved to `data/processed/`:\n"
       "- `X_train.csv`, `y_train.csv`\n"
       "- `X_val.csv`, `y_val.csv`\n"
       "- `X_holdout.csv`\n"
       "- `feature_names.json`, `freq_encoders.pkl`"),

    code("import os, sys, json, pickle, pathlib\nimport pandas as pd\nimport numpy as np\n\n"
         "ROOT = pathlib.Path(r'c:\\Users\\H P\\cairogo-ride-failure-prediction')\nsys.path.insert(0, str(ROOT))\nprint('ROOT:', ROOT)\n"),

    md("## Step 1 — Paths & Data Loading"),

    code("raw = ROOT / 'data' / 'raw'\n"
         "pack_candidates = ['CairoGo_pack_v17', 'cairogo_pack', 'cairogo_pack_v12']\n"
         "PACK = next((raw / c for c in pack_candidates if (raw / c).exists()), sorted(raw.iterdir())[0])\n"
         "print('Pack:', PACK)\n\n"
         "PROC = ROOT / 'data' / 'processed'\nPROC.mkdir(parents=True, exist_ok=True)\n\n"
         "trips   = pd.read_csv(PACK / 'trips.csv',           parse_dates=['request_ts'])\n"
         "val_raw = pd.read_csv(PACK / 'recent_labelled.csv', parse_dates=['request_ts'])\n"
         "hold    = pd.read_csv(PACK / 'holdout_inputs.csv',  parse_dates=['request_ts'])\n"
         "cust    = pd.read_csv(PACK / 'customers.csv',       parse_dates=['signup_date'])\n"
         "driv    = pd.read_csv(PACK / 'drivers.csv',         parse_dates=['join_date'])\n"
         "zones   = pd.read_csv(PACK / 'zones.csv')\n"
         "print(f'trips:{trips.shape}  val:{val_raw.shape}  hold:{hold.shape}')\n"
         "print(f'cust:{cust.shape}  driv:{driv.shape}  zones:{zones.shape}')\n"),

    md("## Step 2 — Drop Leakage Columns\n\n"
       "These 4 columns are only known **after** the ride outcome — never use as features:\n"
       "- `actual_trip_time_min` (AUC=1.0)\n- `cancel_reason` (AUC=1.0)\n"
       "- `driver_arrival_min` (AUC=1.0)\n- `support_ticket_flag` (AUC=0.61, absent from holdout)"),

    code("LEAKAGE_COLS = ['actual_trip_time_min', 'cancel_reason',\n"
         "                'driver_arrival_min', 'support_ticket_flag']\n\n"
         "def drop_leakage(df):\n"
         "    return df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])\n\n"
         "trips   = drop_leakage(trips)\n"
         "val_raw = drop_leakage(val_raw)\n"
         "hold    = drop_leakage(hold)\n"
         "print('After leakage drop:', trips.columns.tolist())\n"),

    md("## Step 3 — est_fare Unit-Shift Fix\n\n"
       "Starting 2026-08-31 `est_fare` switched from EGP to piasters (x100). "
       "Val and Holdout are entirely post-shift."),

    code("SHIFT_DATE = pd.Timestamp('2026-08-31')\n\n"
         "def fix_est_fare(df):\n"
         "    df = df.copy()\n"
         "    if 'est_fare' not in df.columns:\n"
         "        return df\n"
         "    mask = df['request_ts'] >= SHIFT_DATE\n"
         "    df.loc[mask, 'est_fare'] = df.loc[mask, 'est_fare'] / 100\n"
         "    return df\n\n"
         "trips   = fix_est_fare(trips)\n"
         "val_raw = fix_est_fare(val_raw)\n"
         "hold    = fix_est_fare(hold)\n"
         "print(f'est_fare median -- train:{trips[\"est_fare\"].median():.2f}  val:{val_raw[\"est_fare\"].median():.2f}')\n"),

    md("## Step 4 — Join Customers, Drivers, Zones"),

    code("def apply_joins(df, cust, driv, zones):\n"
         "    df = df.copy()\n"
         "    cust_sel = cust[['customer_id','signup_date','channel','loyalty_tier']].drop_duplicates('customer_id')\n"
         "    df = df.merge(cust_sel, on='customer_id', how='left')\n"
         "    driv_sel = driv[['driver_id','join_date','vehicle_type','experience_months','rating_avg']].drop_duplicates('driver_id')\n"
         "    df = df.merge(driv_sel, on='driver_id', how='left')\n"
         "    zone_sel = zones[['zone_name','zone_type','has_metro']].drop_duplicates('zone_name')\n"
         "    df = df.merge(zone_sel, left_on='pickup_zone', right_on='zone_name', how='left')\n"
         "    df = df.rename(columns={'zone_type':'pickup_zone_type','has_metro':'pickup_has_metro'})\n"
         "    df = df.drop(columns=['zone_name'], errors='ignore')\n"
         "    return df\n\n"
         "trips   = apply_joins(trips, cust, driv, zones)\n"
         "val_raw = apply_joins(val_raw, cust, driv, zones)\n"
         "hold    = apply_joins(hold, cust, driv, zones)\n"
         "print(f'After joins -- trips:{trips.shape}  val:{val_raw.shape}  hold:{hold.shape}')\n"),

    md("## Step 5 — Feature Engineering"),

    code("def engineer_features(df):\n"
         "    df = df.copy()\n"
         "    df['hour']        = df['request_ts'].dt.hour\n"
         "    df['day_of_week'] = df['request_ts'].dt.day_of_week\n"
         "    df['month']       = df['request_ts'].dt.month\n"
         "    df['customer_tenure_days'] = (df['request_ts'] - df['signup_date']).dt.days.clip(lower=0)\n"
         "    df['driver_tenure_days']   = (df['request_ts'] - df['join_date']).dt.days.clip(lower=0)\n"
         "    df['weather_missing']    = df['weather'].isna().astype(int)\n"
         "    df['rating_avg_missing'] = df['rating_avg'].isna().astype(int)\n"
         "    return df\n\n"
         "trips   = engineer_features(trips)\n"
         "val_raw = engineer_features(val_raw)\n"
         "hold    = engineer_features(hold)\n"
         "print('New feature columns added: hour, day_of_week, month, customer_tenure_days, driver_tenure_days, weather_missing, rating_avg_missing')\n"),

    md("## Step 6 — Imputation (fit on train only)\n\n"
       "> Impute from **train statistics** only. Apply same values to val & holdout."),

    code("# weather -> 'missing' category (MNAR)\n"
         "trips['weather']   = trips['weather'].fillna('missing')\n"
         "val_raw['weather'] = val_raw['weather'].fillna('missing')\n"
         "hold['weather']    = hold['weather'].fillna('missing')\n\n"
         "# rating_avg -> train median (MNAR, keep indicator)\n"
         "rating_median = trips['rating_avg'].median()\n"
         "print(f'rating_avg train median: {rating_median:.4f}')\n"
         "trips['rating_avg']   = trips['rating_avg'].fillna(rating_median)\n"
         "val_raw['rating_avg'] = val_raw['rating_avg'].fillna(rating_median)\n"
         "hold['rating_avg']    = hold['rating_avg'].fillna(rating_median)\n\n"
         "# tenure -> 0 (new customer/driver)\n"
         "for col in ['customer_tenure_days', 'driver_tenure_days']:\n"
         "    trips[col]   = trips[col].fillna(0)\n"
         "    val_raw[col] = val_raw[col].fillna(0)\n"
         "    hold[col]    = hold[col].fillna(0)\n\n"
         "# pickup_zone_type / pickup_has_metro (unmatched zones)\n"
         "trips['pickup_zone_type']   = trips['pickup_zone_type'].fillna('unknown')\n"
         "val_raw['pickup_zone_type'] = val_raw['pickup_zone_type'].fillna('unknown')\n"
         "hold['pickup_zone_type']    = hold['pickup_zone_type'].fillna('unknown')\n\n"
         "trips['pickup_has_metro']   = trips['pickup_has_metro'].fillna(0).astype(int)\n"
         "val_raw['pickup_has_metro'] = val_raw['pickup_has_metro'].fillna(0).astype(int)\n"
         "hold['pickup_has_metro']    = hold['pickup_has_metro'].fillna(0).astype(int)\n\n"
         "print('Missing after imputation:')\n"
         "check_cols = ['weather','rating_avg','customer_tenure_days','driver_tenure_days',\n"
         "              'pickup_zone_type','pickup_has_metro']\n"
         "print(trips[check_cols].isna().sum())\n"),

    md("## Step 7 — Frequency Encoding for Zone Columns\n\n"
       "High-cardinality zones (24 unique) → frequency encoding fitted on train."),

    code("ZONE_COLS = ['pickup_zone', 'dropoff_zone']\nfreq_encoders = {}\n\n"
         "for col in ZONE_COLS:\n"
         "    freq_map = trips[col].value_counts(normalize=True).to_dict()\n"
         "    freq_encoders[col] = freq_map\n"
         "    default = float(np.mean(list(freq_map.values())))\n"
         "    new_col = col + '_freq'\n"
         "    trips[new_col]   = trips[col].map(freq_map).fillna(default)\n"
         "    val_raw[new_col] = val_raw[col].map(freq_map).fillna(default)\n"
         "    hold[new_col]    = hold[col].map(freq_map).fillna(default)\n"
         "    print(f'{col} -> {new_col}  |  unique: {len(freq_map)}')\n\n"
         "with open(PROC / 'freq_encoders.pkl', 'wb') as f:\n"
         "    pickle.dump(freq_encoders, f)\n"
         "print('Saved freq_encoders.pkl')\n"),

    md("## Step 8 — Final Feature List"),

    code("NUMERICAL_COLS = [\n"
         "    'distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min',\n"
         "    'experience_months', 'rating_avg',\n"
         "    'hour', 'day_of_week', 'month',\n"
         "    'customer_tenure_days', 'driver_tenure_days',\n"
         "    'pickup_zone_freq', 'dropoff_zone_freq',\n"
         "]\n"
         "CATEGORICAL_COLS = [\n"
         "    'weather', 'payment_method', 'service_level',\n"
         "    'channel', 'loyalty_tier', 'vehicle_type', 'pickup_zone_type',\n"
         "]\n"
         "BINARY_COLS = ['pickup_has_metro', 'weather_missing', 'rating_avg_missing']\n"
         "FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS + BINARY_COLS\n\n"
         "missing_feats = [c for c in FEATURE_COLS if c not in trips.columns]\n"
         "if missing_feats:\n"
         "    print('WARNING -- missing in train:', missing_feats)\n"
         "else:\n"
         "    print(f'All {len(FEATURE_COLS)} features present in train ✅')\n\n"
         "print('\\nNumerical :', NUMERICAL_COLS)\n"
         "print('Categorical:', CATEGORICAL_COLS)\n"
         "print('Binary     :', BINARY_COLS)\n"),

    md("## Step 9 — Build X / y Splits"),

    code("TARGET = 'request_failed'\n\n"
         "X_train = trips[FEATURE_COLS].copy()\n"
         "y_train = trips[TARGET].copy()\n"
         "X_val   = val_raw[FEATURE_COLS].copy()\n"
         "y_val   = val_raw[TARGET].copy()\n\n"
         "hold_feat_cols = [c for c in FEATURE_COLS if c in hold.columns]\n"
         "X_holdout = hold[hold_feat_cols].copy()\n\n"
         "print(f'X_train:{X_train.shape}  y_train:{y_train.shape}')\n"
         "print(f'X_val:  {X_val.shape}    y_val:  {y_val.shape}')\n"
         "print(f'X_holdout:{X_holdout.shape}')\n"
         "print(f'\\nFailure rate -- train:{y_train.mean():.3f}  val:{y_val.mean():.3f}')\n"
         "print('\\nTrain class distribution:\\n', y_train.value_counts())\n"),

    md("## Step 10 — Missing Value Check"),

    code("for name, df in [('X_train', X_train), ('X_val', X_val), ('X_holdout', X_holdout)]:\n"
         "    m = df.isna().sum()\n"
         "    if m.sum() == 0:\n"
         "        print(f'{name}: no missing values ✅')\n"
         "    else:\n"
         "        print(f'{name}: MISSING -- {m[m>0].to_dict()}')\n"),

    md("## Step 11 — Save Processed Files"),

    code("X_train.to_csv(PROC / 'X_train.csv', index=False)\n"
         "y_train.to_csv(PROC / 'y_train.csv', index=False)\n"
         "X_val.to_csv(PROC / 'X_val.csv', index=False)\n"
         "y_val.to_csv(PROC / 'y_val.csv', index=False)\n"
         "X_holdout.to_csv(PROC / 'X_holdout.csv', index=False)\n\n"
         "feature_meta = {\n"
         "    'feature_cols': FEATURE_COLS,\n"
         "    'numerical_cols': NUMERICAL_COLS,\n"
         "    'categorical_cols': CATEGORICAL_COLS,\n"
         "    'binary_cols': BINARY_COLS,\n"
         "    'rating_avg_median_train': float(rating_median),\n"
         "}\n"
         "with open(PROC / 'feature_names.json', 'w') as f:\n"
         "    json.dump(feature_meta, f, indent=2)\n\n"
         "print('Saved to data/processed/:')\n"
         "for p in sorted(PROC.iterdir()):\n"
         "    print(f'  {p.name}  ({p.stat().st_size/1024:.1f} KB)')\n"
         "print('\\n=== Feature Pipeline Complete ✅ ===')\n"),

    md("## ✅ Done — Next Steps\n\n"
       "Each person loads from `data/processed/` and trains their own model:\n\n"
       "| Notebook | Person | Model |\n"
       "|---|---|---|\n"
       "| `08_model_A_logreg.ipynb` | Mariam | Logistic Regression |\n"
       "| `08_model_B_hgb.ipynb` | Rahma | HistGradientBoosting |\n"
       "| `08_model_C_knn.ipynb` | Bassant | kNN |\n"
       "| `08_model_D_mlp.ipynb` | Rawda | MLPClassifier |\n\n"
       "> **Scaling / Encoding** is done inside each model notebook — this notebook outputs raw (but clean, joined, imputed) features."),
]

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"}
    },
    "cells": cells
}

out = ROOT / 'notebooks' / '07_feature_pipeline.ipynb'
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"Written: {out}")
