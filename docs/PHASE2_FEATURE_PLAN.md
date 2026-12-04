# Phase 2 — Feature Engineering & Modeling Plan
> **CairoGo Ride Failure Prediction** | Shared baseline — all 4 members must follow exactly

---

## 2.1 — Feature Engineering (Shared)

### A. Columns to Exclude Permanently

| Column | Reason |
|---|---|
| `trip_id` | Identifier — no predictive value |
| `customer_id` | Identifier — use joined features instead |
| `driver_id` | Identifier — use joined features instead |
| `request_ts` | Used only to derive time features; drop raw timestamp |
| `actual_trip_time_min` | **Data leakage** — AUC=1.0, known only after completion |
| `cancel_reason` | **Data leakage** — AUC=1.0, known only after decision |
| `driver_arrival_min` | **Data leakage** — AUC=1.0, known only after acceptance |
| `support_ticket_flag` | **Data leakage** — AUC=0.61, known only after completion; absent from holdout |

> [!CAUTION]
> Never pass any of the 4 leakage columns to a model — even as a "just to test" experiment.

---

### B. Join Strategy (before feature engineering)

```
trips
  LEFT JOIN customers ON customer_id
  LEFT JOIN drivers   ON driver_id
  LEFT JOIN zones     ON pickup_zone = zone_name   → adds pickup_zone_type, pickup_has_metro
```

All joins are **left** so no rows are lost. Zone join uses `pickup_zone` only (dropoff not joined).

---

### C. Derived / Engineered Features

| New Feature | Source | Formula |
|---|---|---|
| `hour` | `request_ts` | `request_ts.dt.hour` |
| `day_of_week` | `request_ts` | `request_ts.dt.dayofweek` (0=Mon) |
| `month` | `request_ts` | `request_ts.dt.month` |
| `customer_tenure_days` | `request_ts`, `signup_date` | `(request_ts - signup_date).dt.days` |
| `driver_tenure_days` | `request_ts`, `join_date` | `(request_ts - join_date).dt.days` |
| `pickup_zone_type` | zones join | `zone_type` from zones table |
| `pickup_has_metro` | zones join | `has_metro` from zones table |
| `weather_missing` | `weather` | `1` if `weather` is NaN, else `0` (MNAR indicator) |
| `rating_avg_missing` | `rating_avg` | `1` if `rating_avg` is NaN, else `0` (MNAR indicator) |

> These 9 features are already computed in `notebooks/06_data_cleaning.ipynb`. The pipeline in `notebooks/07_feature_pipeline.ipynb` applies them consistently to train, val, and holdout.

---

### D. Missing Value Strategy

| Column | Strategy | Notes |
|---|---|---|
| `weather` | Fill NaN → `'missing'` (new category) | MNAR — missingness is informative |
| `rating_avg` | Fill NaN → train-set **median** | MNAR — keep `rating_avg_missing` indicator |
| `customer_tenure_days` | Fill NaN → `0` (new customer) | Only if signup_date missing |
| `driver_tenure_days` | Fill NaN → `0` | Only if join_date missing |
| All others | Expected complete after cleaning | Assert in pipeline |

> [!IMPORTANT]
> Fit all imputers **on training data only**. Apply (transform) to validation and holdout.

---

### E. Feature Inventory

#### Numerical Features — need `StandardScaler` for LR, kNN, MLP (not for HGB)

| Feature | Range / Notes |
|---|---|
| `distance_km` | Continuous, right-skewed |
| `surge_multiplier` | Typically 1.0–3.0 |
| `est_fare` | EGP — apply unit-shift fix first (÷100 for Aug-31+) |
| `eta_estimate_min` | Minutes |
| `experience_months` | Driver experience |
| `rating_avg` | 1–5, after imputation |
| `hour` | 0–23 (treat as numeric; cyclic encoding optional) |
| `day_of_week` | 0–6 |
| `month` | 5–9 |
| `customer_tenure_days` | Days since signup |
| `driver_tenure_days` | Days since driver joined |

#### Categorical Features — need `OneHotEncoder` (or `OrdinalEncoder` for HGB)

| Feature | Unique values | Notes |
|---|---|---|
| `weather` | ~5 + 'missing' | Low cardinality — OHE safe |
| `payment_method` | ~4 | OHE safe |
| `service_level` | ~3 | OHE safe |
| `channel` | ~4 | From customers join |
| `loyalty_tier` | ~4 | From customers join |
| `vehicle_type` | ~4 | From drivers join |
| `pickup_zone_type` | ~3 | From zones join |
| `pickup_zone` | ~20 | High cardinality — use frequency encoding |
| `dropoff_zone` | ~20 | High cardinality — use frequency encoding |

#### Binary / Integer Features — no transformation needed

| Feature | Values |
|---|---|
| `pickup_has_metro` | 0 / 1 |
| `weather_missing` | 0 / 1 |
| `rating_avg_missing` | 0 / 1 |

---

### F. Per-Model Preprocessing Differences

| Model | Person | Scaling | Encoding |
|---|---|---|---|
| Logistic Regression | Mariam (A) | `StandardScaler` on numerics | `OneHotEncoder(drop='first')` |
| HistGradientBoosting | Mariam (A) | **None** (HGB handles internally) | `OrdinalEncoder` for cats |
| kNN | Bassant (C) | `StandardScaler` on numerics | `OneHotEncoder(drop='first')` |
| MLPClassifier | Mariam (A) | `StandardScaler` on numerics | `OneHotEncoder(drop='first')` |

> Each person builds their own `Pipeline` / `ColumnTransformer` inside their model notebook. The **shared pipeline in 07** provides the clean, joined, feature-engineered DataFrame — not yet scaled/encoded.

---

## 2.2 — Train / Validation / Holdout Split

### Pre-defined by Assignment (time-based, no random splitting)

| Set | File | Rows | Date range | Has target? |
|---|---|---|---|---|
| **Train** | `trips.csv` | 28,244 | 2026-05-01 → 2026-08-30 | ✅ `request_failed` |
| **Validation** | `recent_labelled.csv` | 3,533 | 2026-08-31 → 2026-09-13 | ✅ `request_failed` |
| **Holdout** | `holdout_inputs.csv` | 2,767 | 2026-09-14 → 2026-09-27 | ❌ predict only |

> [!IMPORTANT]
> Never call `train_test_split` on `trips.csv`. The split is temporal and pre-defined.

### Unit-Shift Fix (est_fare)

`est_fare` switched from EGP to piasters (×100) starting **2026-08-31**.

- **Train (`trips.csv`):** values up to 2026-08-27 — no fix needed.
- **Validation & Holdout:** apply `est_fare = est_fare / 100` after loading.

The `UnitShiftAndConfounderCleaner` in `src/unit_shift_cleaning.py` handles this automatically using a train-calibrated threshold.

### Fit / Transform Rule

```
Fit  → on TRAIN only  (trips.csv after joins + feature engineering)
Transform → apply same fitted object to VAL and HOLDOUT
```

This applies to: imputers, frequency encoders, scalers, OHE, ordinal encoders.

---

## 2.3 — Required Metrics per Model

Each person must report these on the **validation set**:

| Metric | Why |
|---|---|
| **ROC AUC** | Overall discrimination |
| **Recall@15%** (top-15% threshold) | Business: catch most failures with limited review capacity |
| **Brier Score** | Calibration |
| **Cost Metric** | Business cost = `(4 × FN + FP) / n` at threshold `0.2` (missed failure costs ~4× an unnecessary review, per `policy_notes.md` & `LOCAL_K_NOTES.md`) |

---

## 2.4 — Notebooks Plan

| Notebook | Owner | Purpose |
|---|---|---|
| `07_feature_pipeline.ipynb` | **Shared / Mariam (A)** | Joins, derive features, impute, save `X_train / y_train / X_val / y_val / X_holdout` |
| `08_model_A_logreg.ipynb` | Mariam (A) | Logistic Regression — scale + OHE + train + eval |
| `08_model_B_hgb.ipynb` | Mariam (A) | HistGradientBoosting — ordinal enc + train + eval |
| `08_model_C_knn.ipynb` | Bassant (C) | kNN — scale + OHE + tune k + train + eval |
| `08_model_D_mlp.ipynb` | Mariam (A) | MLPClassifier — scale + OHE + train + eval |

---

*Last updated: 2026-11-29 | Agreed baseline — all changes must be discussed with the team*
