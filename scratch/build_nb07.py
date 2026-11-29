"""Build notebooks/07_feature_pipeline.ipynb — shared Phase 2 feature engineering."""
import json, os

cells = []

def code(src, **kw):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src}

def md(src):
    return {"cell_type":"markdown","metadata":{},"source":src}

# ── Cell 0: title ──────────────────────────────────────────────────────────────
cells.append(md("# 07 — Shared Feature Pipeline\n\n"
                "**Phase 2.1 / 2.2** — All 4 members run this notebook first.\n\n"
                "Outputs saved to `data/processed/`:\n"
                "- `X_train.csv`, `y_train.csv`\n"
                "- `X_val.csv`, `y_val.csv`\n"
                "- `X_holdout.csv` (no target)\n"
                "- `feature_names.json`\n"
                "- `freq_encoders.pkl` (frequency maps for zone columns)"))

# ── Cell 1: imports ────────────────────────────────────────────────────────────
cells.append(code("""\
import os, sys, json, pickle
import pandas as pd
import numpy as np

# make src importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath('.')), 'cairogo-ride-failure-prediction'))
sys.path.insert(0, os.path.join(os.getcwd(), '..'))
sys.path.insert(0, os.getcwd())

ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.getcwd().endswith('notebooks') else os.getcwd()
print("ROOT:", ROOT)
"""))

# ── Cell 2: paths ──────────────────────────────────────────────────────────────
cells.append(code("""\
import pathlib

# Auto-detect pack folder
raw = pathlib.Path(ROOT) / 'data' / 'raw'
pack_candidates = ['CairoGo_pack_v17', 'cairogo_pack', 'cairogo_pack_v12']
PACK = None
for c in pack_candidates:
    if (raw / c).exists():
        PACK = raw / c
        break
if PACK is None:
    PACK = sorted(raw.iterdir())[0]   # fallback: first folder
print("Pack folder:", PACK)

TRIPS_PATH     = PACK / 'trips.csv'
VAL_PATH       = PACK / 'recent_labelled.csv'
HOLDOUT_PATH   = PACK / 'holdout_inputs.csv'
CUST_PATH      = PACK / 'customers.csv'
DRIV_PATH      = PACK / 'drivers.csv'
ZONE_PATH      = PACK / 'zones.csv'

PROC = pathlib.Path(ROOT) / 'data' / 'processed'
PROC.mkdir(parents=True, exist_ok=True)
"""))

# ── Cell 3: load raw ───────────────────────────────────────────────────────────
cells.append(code("""\
trips   = pd.read_csv(TRIPS_PATH, parse_dates=['request_ts'])
val_raw = pd.read_csv(VAL_PATH,   parse_dates=['request_ts'])
hold    = pd.read_csv(HOLDOUT_PATH, parse_dates=['request_ts'])
cust    = pd.read_csv(CUST_PATH,  parse_dates=['signup_date'])
driv    = pd.read_csv(DRIV_PATH,  parse_dates=['join_date'])
zones   = pd.read_csv(ZONE_PATH)

print(f"trips:   {trips.shape}")
print(f"val:     {val_raw.shape}")
print(f"holdout: {hold.shape}")
print(f"customers:{cust.shape}, drivers:{driv.shape}, zones:{zones.shape}")
"""))

# ── Cell 4: leakage columns ────────────────────────────────────────────────────
cells.append(md("## Step 1 — Drop Leakage Columns"))
cells.append(code("""\
LEAKAGE_COLS = ['actual_trip_time_min', 'cancel_reason',
                'driver_arrival_min', 'support_ticket_flag']
DROP_IDS     = ['trip_id', 'customer_id', 'driver_id']

def drop_leakage(df):
    cols = [c for c in LEAKAGE_COLS if c in df.columns]
    return df.drop(columns=cols)

trips   = drop_leakage(trips)
val_raw = drop_leakage(val_raw)
hold    = drop_leakage(hold)
print("After leakage drop — trips cols:", list(trips.columns))
"""))

# ── Cell 5: unit shift fix ─────────────────────────────────────────────────────
cells.append(md("## Step 2 — est_fare Unit-Shift Fix\n\n"
                "Starting 2026-08-31 `est_fare` was recorded in piasters (×100). "
                "Val and Holdout are entirely post-shift → divide by 100."))
cells.append(code("""\
SHIFT_DATE = pd.Timestamp('2026-08-31')

def fix_est_fare(df):
    \"\"\"Divide est_fare by 100 for rows where request_ts >= SHIFT_DATE.\"\"\"\
    if 'est_fare' not in df.columns:
        return df
    df = df.copy()
    mask = df['request_ts'] >= SHIFT_DATE
    df.loc[mask, 'est_fare'] = df.loc[mask, 'est_fare'] / 100
    return df

trips   = fix_est_fare(trips)
val_raw = fix_est_fare(val_raw)
hold    = fix_est_fare(hold)

print("est_fare after fix — train median:", trips['est_fare'].median().round(2))
print("est_fare after fix — val   median:", val_raw['est_fare'].median().round(2))
"""))

# ── Cell 6: joins ──────────────────────────────────────────────────────────────
cells.append(md("## Step 3 — Join Customers, Drivers, Zones"))
cells.append(code("""\
def apply_joins(df, cust, driv, zones):
    df = df.copy()
    # --- customers join ---
    cust_cols = ['customer_id', 'signup_date', 'channel', 'loyalty_tier']
    cust_sel  = cust[cust_cols].drop_duplicates('customer_id')
    df = df.merge(cust_sel, on='customer_id', how='left')

    # --- drivers join ---
    driv_cols = ['driver_id', 'join_date', 'vehicle_type', 'experience_months', 'rating_avg']
    driv_sel  = driv[driv_cols].drop_duplicates('driver_id')
    df = df.merge(driv_sel, on='driver_id', how='left')

    # --- zones join (pickup_zone) ---
    zone_cols = ['zone_name', 'zone_type', 'has_metro']
    zone_sel  = zones[zone_cols].drop_duplicates('zone_name')
    df = df.merge(zone_sel, left_on='pickup_zone', right_on='zone_name', how='left')
    df = df.rename(columns={'zone_type': 'pickup_zone_type',
                             'has_metro': 'pickup_has_metro'})
    df = df.drop(columns=['zone_name'], errors='ignore')

    return df

trips   = apply_joins(trips, cust, driv, zones)
val_raw = apply_joins(val_raw, cust, driv, zones)
hold    = apply_joins(hold, cust, driv, zones)
print("After joins — trips shape:", trips.shape)
print("After joins — val   shape:", val_raw.shape)
"""))

# ── Cell 7: feature engineering ───────────────────────────────────────────────
cells.append(md("## Step 4 — Feature Engineering"))
cells.append(code("""\
def engineer_features(df):
    df = df.copy()

    # Time features
    df['hour']        = df['request_ts'].dt.hour
    df['day_of_week'] = df['request_ts'].dt.dayofweek
    df['month']       = df['request_ts'].dt.month

    # Tenure features
    df['customer_tenure_days'] = (df['request_ts'] - df['signup_date']).dt.days.clip(lower=0)
    df['driver_tenure_days']   = (df['request_ts'] - df['join_date']).dt.days.clip(lower=0)

    # MNAR indicators (before imputation)
    df['weather_missing']    = df['weather'].isna().astype(int)
    df['rating_avg_missing'] = df['rating_avg'].isna().astype(int)

    return df

trips   = engineer_features(trips)
val_raw = engineer_features(val_raw)
hold    = engineer_features(hold)
print("Feature cols:", [c for c in trips.columns if c not in ['request_ts','signup_date','join_date']])
"""))

# ── Cell 8: imputation ─────────────────────────────────────────────────────────
cells.append(md("## Step 5 — Imputation (fit on train only)"))
cells.append(code("""\
# --- weather: fill NaN with 'missing' category ---
trips['weather']   = trips['weather'].fillna('missing')
val_raw['weather'] = val_raw['weather'].fillna('missing')
hold['weather']    = hold['weather'].fillna('missing')

# --- rating_avg: fill NaN with TRAIN median ---
rating_median = trips['rating_avg'].median()
print(f"rating_avg train median: {rating_median:.4f}")
trips['rating_avg']   = trips['rating_avg'].fillna(rating_median)
val_raw['rating_avg'] = val_raw['rating_avg'].fillna(rating_median)
hold['rating_avg']    = hold['rating_avg'].fillna(rating_median)

# --- tenure: fill NaN with 0 (new customer/driver) ---
for col in ['customer_tenure_days', 'driver_tenure_days']:
    trips[col]   = trips[col].fillna(0)
    val_raw[col] = val_raw[col].fillna(0)
    hold[col]    = hold[col].fillna(0)

print("Missing after imputation:")
print(trips[['weather','rating_avg','customer_tenure_days','driver_tenure_days']].isna().sum())
"""))

# ── Cell 9: frequency encoding for zone columns ────────────────────────────────
cells.append(md("## Step 6 — Frequency Encoding for High-Cardinality Zone Columns\n\n"
                "Fit frequency maps on **train only**, apply to val/holdout. "
                "Unknown zones get the global mean frequency (smoothed)."))
cells.append(code("""\
ZONE_COLS = ['pickup_zone', 'dropoff_zone']

freq_encoders = {}

def build_freq_map(series):
    freq = series.value_counts(normalize=True)
    return freq.to_dict()

def apply_freq_map(series, freq_map, default=None):
    if default is None:
        default = np.mean(list(freq_map.values()))
    return series.map(freq_map).fillna(default)

for col in ZONE_COLS:
    if col not in trips.columns:
        print(f"WARNING: {col} not in trips — skipping")
        continue
    freq_map = build_freq_map(trips[col])
    freq_encoders[col] = freq_map
    new_col = col + '_freq'
    trips[new_col]   = apply_freq_map(trips[col],   freq_map)
    val_raw[new_col] = apply_freq_map(val_raw[col], freq_map)
    hold[new_col]    = apply_freq_map(hold[col],    freq_map)
    print(f"{col} → {new_col}  |  unique in train: {len(freq_map)}")

# Save freq encoders
with open(PROC / 'freq_encoders.pkl', 'wb') as f:
    pickle.dump(freq_encoders, f)
print("Saved freq_encoders.pkl")
"""))

# ── Cell 10: define final feature set ─────────────────────────────────────────
cells.append(md("## Step 7 — Define Final Feature Set"))
cells.append(code("""\
# Columns to drop from final X (IDs, raw timestamps, raw zone strings, target)
EXCLUDE_FROM_X = [
    'trip_id', 'customer_id', 'driver_id',
    'request_ts', 'signup_date', 'join_date',
    'pickup_zone', 'dropoff_zone',   # replaced by freq-encoded versions
    'request_failed',                 # target
]

NUMERICAL_COLS = [
    'distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min',
    'experience_months', 'rating_avg',
    'hour', 'day_of_week', 'month',
    'customer_tenure_days', 'driver_tenure_days',
    'pickup_zone_freq', 'dropoff_zone_freq',
]

CATEGORICAL_COLS = [
    'weather', 'payment_method', 'service_level',
    'channel', 'loyalty_tier', 'vehicle_type', 'pickup_zone_type',
]

BINARY_COLS = [
    'pickup_has_metro', 'weather_missing', 'rating_avg_missing',
]

FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS + BINARY_COLS

# Verify all features exist in train
missing_feats = [c for c in FEATURE_COLS if c not in trips.columns]
if missing_feats:
    print("WARNING — missing features in train:", missing_feats)
else:
    print(f"All {len(FEATURE_COLS)} features present in train ✅")

print("\\nNumerical :", NUMERICAL_COLS)
print("Categorical:", CATEGORICAL_COLS)
print("Binary     :", BINARY_COLS)
"""))

# ── Cell 11: build X/y ────────────────────────────────────────────────────────
cells.append(md("## Step 8 — Build X / y Splits"))
cells.append(code("""\
TARGET = 'request_failed'

X_train = trips[FEATURE_COLS].copy()
y_train = trips[TARGET].copy()

X_val   = val_raw[FEATURE_COLS].copy()
y_val   = val_raw[TARGET].copy()

# Holdout — target not available
hold_feat_cols = [c for c in FEATURE_COLS if c in hold.columns]
X_holdout = hold[hold_feat_cols].copy()

# Check shapes
print(f"X_train:   {X_train.shape},  y_train: {y_train.shape}")
print(f"X_val:     {X_val.shape},    y_val:   {y_val.shape}")
print(f"X_holdout: {X_holdout.shape}")

# Class balance in train
print(f"\\nTrain target distribution:\\n{y_train.value_counts()}")
print(f"Failure rate (train): {y_train.mean():.3f}")
print(f"Failure rate (val):   {y_val.mean():.3f}")
"""))

# ── Cell 12: check missing ────────────────────────────────────────────────────
cells.append(md("## Step 9 — Final Missing-Value Check"))
cells.append(code("""\
def check_missing(df, name):
    m = df.isna().sum()
    if m.sum() == 0:
        print(f"{name}: no missing values ✅")
    else:
        print(f"{name}: MISSING VALUES FOUND:")
        print(m[m > 0])

check_missing(X_train, "X_train")
check_missing(X_val,   "X_val")
check_missing(X_holdout, "X_holdout")
"""))

# ── Cell 13: save outputs ─────────────────────────────────────────────────────
cells.append(md("## Step 10 — Save Processed Files"))
cells.append(code("""\
X_train.to_csv(PROC / 'X_train.csv', index=False)
y_train.to_csv(PROC / 'y_train.csv', index=False)
X_val.to_csv(PROC / 'X_val.csv', index=False)
y_val.to_csv(PROC / 'y_val.csv', index=False)
X_holdout.to_csv(PROC / 'X_holdout.csv', index=False)

feature_meta = {
    'feature_cols':     FEATURE_COLS,
    'numerical_cols':   NUMERICAL_COLS,
    'categorical_cols': CATEGORICAL_COLS,
    'binary_cols':      BINARY_COLS,
    'rating_avg_median_train': float(rating_median),
}
with open(PROC / 'feature_names.json', 'w') as f:
    json.dump(feature_meta, f, indent=2)

print("Saved to data/processed/:")
for p in sorted(PROC.iterdir()):
    print(f"  {p.name}  ({p.stat().st_size/1024:.1f} KB)")
"""))

# ── Cell 14: summary ──────────────────────────────────────────────────────────
cells.append(md("## ✅ Pipeline Complete\n\n"
                "| File | Contents |\n"
                "|---|---|\n"
                "| `X_train.csv` | Train features (27k+ rows) |\n"
                "| `y_train.csv` | Train labels |\n"
                "| `X_val.csv` | Validation features |\n"
                "| `y_val.csv` | Validation labels |\n"
                "| `X_holdout.csv` | Holdout features (no target) |\n"
                "| `feature_names.json` | Feature lists + train stats |\n"
                "| `freq_encoders.pkl` | Zone frequency maps |\n\n"
                "> **Next step:** Each person loads `X_train`, `y_train`, `X_val`, `y_val` "
                "from `data/processed/` and builds their own model notebook."))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"}
    },
    "cells": cells
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '..', 'notebooks', '07_feature_pipeline.ipynb')
out = os.path.normpath(out)
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"Written: {out}")
