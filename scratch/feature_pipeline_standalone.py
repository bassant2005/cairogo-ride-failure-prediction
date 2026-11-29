"""
Standalone feature pipeline — equivalent to 07_feature_pipeline.ipynb.
Run this to verify the pipeline logic, then embed outputs in the notebook.
"""
import os, sys, json, pickle, pathlib
import pandas as pd
import numpy as np

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
sys.path.insert(0, str(ROOT))

# ── 1. Paths ─────────────────────────────────────────────────────────────────
raw = ROOT / 'data' / 'raw'
pack_candidates = ['CairoGo_pack_v17', 'cairogo_pack', 'cairogo_pack_v12']
PACK = None
for c in pack_candidates:
    if (raw / c).exists():
        PACK = raw / c
        break
if PACK is None:
    PACK = sorted(raw.iterdir())[0]
print("Pack:", PACK)

TRIPS_PATH   = PACK / 'trips.csv'
VAL_PATH     = PACK / 'recent_labelled.csv'
HOLDOUT_PATH = PACK / 'holdout_inputs.csv'
CUST_PATH    = PACK / 'customers.csv'
DRIV_PATH    = PACK / 'drivers.csv'
ZONE_PATH    = PACK / 'zones.csv'

PROC = ROOT / 'data' / 'processed'
PROC.mkdir(parents=True, exist_ok=True)

# ── 2. Load ───────────────────────────────────────────────────────────────────
trips   = pd.read_csv(TRIPS_PATH,   parse_dates=['request_ts'])
val_raw = pd.read_csv(VAL_PATH,     parse_dates=['request_ts'])
hold    = pd.read_csv(HOLDOUT_PATH, parse_dates=['request_ts'])
cust    = pd.read_csv(CUST_PATH,    parse_dates=['signup_date'])
driv    = pd.read_csv(DRIV_PATH,    parse_dates=['join_date'])
zones   = pd.read_csv(ZONE_PATH)
print(f"trips:{trips.shape}  val:{val_raw.shape}  hold:{hold.shape}")
print(f"cust:{cust.shape}  driv:{driv.shape}  zones:{zones.shape}")

# ── 3. Drop leakage columns ───────────────────────────────────────────────────
LEAKAGE_COLS = ['actual_trip_time_min', 'cancel_reason',
                'driver_arrival_min', 'support_ticket_flag']

def drop_leakage(df):
    return df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])

trips   = drop_leakage(trips)
val_raw = drop_leakage(val_raw)
hold    = drop_leakage(hold)
print("After leakage drop:", trips.columns.tolist())

# ── 4. Unit-shift fix (est_fare) ──────────────────────────────────────────────
SHIFT_DATE = pd.Timestamp('2026-08-31')

def fix_est_fare(df):
    df = df.copy()
    if 'est_fare' not in df.columns:
        return df
    mask = df['request_ts'] >= SHIFT_DATE
    df.loc[mask, 'est_fare'] = df.loc[mask, 'est_fare'] / 100
    return df

trips   = fix_est_fare(trips)
val_raw = fix_est_fare(val_raw)
hold    = fix_est_fare(hold)
print(f"est_fare median — train:{trips['est_fare'].median():.2f}  val:{val_raw['est_fare'].median():.2f}")

# ── 5. Join customers, drivers, zones ─────────────────────────────────────────
def apply_joins(df, cust, driv, zones):
    df = df.copy()
    cust_sel = cust[['customer_id','signup_date','channel','loyalty_tier']].drop_duplicates('customer_id')
    df = df.merge(cust_sel, on='customer_id', how='left')
    driv_sel = driv[['driver_id','join_date','vehicle_type','experience_months','rating_avg']].drop_duplicates('driver_id')
    df = df.merge(driv_sel, on='driver_id', how='left')
    zone_sel = zones[['zone_name','zone_type','has_metro']].drop_duplicates('zone_name')
    df = df.merge(zone_sel, left_on='pickup_zone', right_on='zone_name', how='left')
    df = df.rename(columns={'zone_type':'pickup_zone_type','has_metro':'pickup_has_metro'})
    df = df.drop(columns=['zone_name'], errors='ignore')
    return df

trips   = apply_joins(trips, cust, driv, zones)
val_raw = apply_joins(val_raw, cust, driv, zones)
hold    = apply_joins(hold, cust, driv, zones)
print(f"After joins — trips:{trips.shape}  val:{val_raw.shape}  hold:{hold.shape}")

# ── 6. Feature engineering ────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    df['hour']        = df['request_ts'].dt.hour
    df['day_of_week'] = df['request_ts'].dt.day_of_week
    df['month']       = df['request_ts'].dt.month
    df['customer_tenure_days'] = (df['request_ts'] - df['signup_date']).dt.days.clip(lower=0)
    df['driver_tenure_days']   = (df['request_ts'] - df['join_date']).dt.days.clip(lower=0)
    df['weather_missing']    = df['weather'].isna().astype(int)
    df['rating_avg_missing'] = df['rating_avg'].isna().astype(int)
    return df

trips   = engineer_features(trips)
val_raw = engineer_features(val_raw)
hold    = engineer_features(hold)
print("Engineered. trips cols:", trips.columns.tolist())

# ── 7. Imputation (fit on train) ──────────────────────────────────────────────
# weather
trips['weather']   = trips['weather'].fillna('missing')
val_raw['weather'] = val_raw['weather'].fillna('missing')
hold['weather']    = hold['weather'].fillna('missing')

# rating_avg
rating_median = trips['rating_avg'].median()
print(f"rating_avg train median: {rating_median:.4f}")
trips['rating_avg']   = trips['rating_avg'].fillna(rating_median)
val_raw['rating_avg'] = val_raw['rating_avg'].fillna(rating_median)
hold['rating_avg']    = hold['rating_avg'].fillna(rating_median)

# tenure
for col in ['customer_tenure_days', 'driver_tenure_days']:
    trips[col]   = trips[col].fillna(0)
    val_raw[col] = val_raw[col].fillna(0)
    hold[col]    = hold[col].fillna(0)

# zone (unmatched → unknown / 0)
trips['pickup_zone_type']   = trips['pickup_zone_type'].fillna('unknown')
val_raw['pickup_zone_type'] = val_raw['pickup_zone_type'].fillna('unknown')
hold['pickup_zone_type']    = hold['pickup_zone_type'].fillna('unknown')

trips['pickup_has_metro']   = trips['pickup_has_metro'].fillna(0).astype(int)
val_raw['pickup_has_metro'] = val_raw['pickup_has_metro'].fillna(0).astype(int)
hold['pickup_has_metro']    = hold['pickup_has_metro'].fillna(0).astype(int)

print("Missing after imputation:")
check_cols = ['weather','rating_avg','customer_tenure_days','driver_tenure_days',
              'pickup_zone_type','pickup_has_metro']
print(trips[check_cols].isna().sum())

# ── 8. Frequency encoding for zone columns ─────────────────────────────────────
ZONE_COLS = ['pickup_zone', 'dropoff_zone']
freq_encoders = {}

for col in ZONE_COLS:
    freq_map = trips[col].value_counts(normalize=True).to_dict()
    freq_encoders[col] = freq_map
    default = float(np.mean(list(freq_map.values())))
    new_col = col + '_freq'
    trips[new_col]   = trips[col].map(freq_map).fillna(default)
    val_raw[new_col] = val_raw[col].map(freq_map).fillna(default)
    hold[new_col]    = hold[col].map(freq_map).fillna(default)
    print(f"{col} → {new_col}  |  unique: {len(freq_map)}")

with open(PROC / 'freq_encoders.pkl', 'wb') as f:
    pickle.dump(freq_encoders, f)
print("Saved freq_encoders.pkl")

# ── 9. Define final feature set ────────────────────────────────────────────────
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
BINARY_COLS = ['pickup_has_metro', 'weather_missing', 'rating_avg_missing']
FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS + BINARY_COLS

missing_feats = [c for c in FEATURE_COLS if c not in trips.columns]
if missing_feats:
    print("WARNING — missing in train:", missing_feats)
else:
    print(f"All {len(FEATURE_COLS)} features present ✅")

# ── 10. Build X / y ───────────────────────────────────────────────────────────
TARGET = 'request_failed'
X_train = trips[FEATURE_COLS].copy()
y_train = trips[TARGET].copy()
X_val   = val_raw[FEATURE_COLS].copy()
y_val   = val_raw[TARGET].copy()

hold_feat_cols = [c for c in FEATURE_COLS if c in hold.columns]
X_holdout = hold[hold_feat_cols].copy()

print(f"\nX_train:{X_train.shape}  y_train:{y_train.shape}")
print(f"X_val:  {X_val.shape}    y_val:  {y_val.shape}")
print(f"X_holdout:{X_holdout.shape}")
print(f"\nFailure rate — train:{y_train.mean():.3f}  val:{y_val.mean():.3f}")

# ── 11. Final missing check ───────────────────────────────────────────────────
for name, df in [('X_train', X_train), ('X_val', X_val), ('X_holdout', X_holdout)]:
    m = df.isna().sum()
    if m.sum() == 0:
        print(f"{name}: no missing values ✅")
    else:
        print(f"{name}: MISSING — {m[m>0].to_dict()}")

# ── 12. Save ──────────────────────────────────────────────────────────────────
X_train.to_csv(PROC / 'X_train.csv', index=False)
y_train.to_csv(PROC / 'y_train.csv', index=False)
X_val.to_csv(PROC / 'X_val.csv', index=False)
y_val.to_csv(PROC / 'y_val.csv', index=False)
X_holdout.to_csv(PROC / 'X_holdout.csv', index=False)

feature_meta = {
    'feature_cols': FEATURE_COLS,
    'numerical_cols': NUMERICAL_COLS,
    'categorical_cols': CATEGORICAL_COLS,
    'binary_cols': BINARY_COLS,
    'rating_avg_median_train': float(rating_median),
}
with open(PROC / 'feature_names.json', 'w') as f:
    json.dump(feature_meta, f, indent=2)

print("\nSaved to data/processed/:")
for p in sorted(PROC.iterdir()):
    print(f"  {p.name}  ({p.stat().st_size/1024:.1f} KB)")

print("\n=== Feature Pipeline Complete ✅ ===")
