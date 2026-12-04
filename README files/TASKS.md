# CairoGo — Project Task Tracker

> **Deadline:** 10 December 2026 — 23:59 Cairo Time
> **Pack Version:** v17 | **Leader ID:** 20231067
> **Repository:** `bassant2005/cairogo-ride-failure-prediction`

---

## Team Roster

| Member | Person | Student ID | GitHub |
|---|---|---|---|
| **Rawda Raafat Ramadan** (Leader) | Person D | 20231067 | `rawdaraafat` |
| **Mariam Ehab Hassan** | Person A | 20231160 | `Marria-m` |
| **Rahma Bahgat** | Person B | 20231056 | `RahmaBahgat` |
| **Bassant Tarek** | Person C | 20231037 | `bassant2005` |

---

## Phase 0 — Environment Setup & Initial Ingestion

| Task | Owner | Status | Notes |
|---|---|---|---|
| Initialize private GitHub repository | Bassant | ✅ Done | `bassant2005/cairogo-ride-failure-prediction` |
| Project directory structure setup | Bassant | ✅ Done | `data`, `docs`, `notebooks`, `src`, `models`, `reports` |
| Python environment & dependencies | Team | ✅ Done | Python 3.11, `requirements.txt` |
| Review project brief & starter notebooks | Team | ✅ Done | `CairoGo_Assignment_V4.pdf`, starters, contracts |
| Extract Pack v17 & common assets | Team | ✅ Done | `data/raw/CairoGo_pack_v17/` and `data/raw/common/` |
| Data Dictionary (`docs/DATA_DICTIONARY.md`) | Team | ✅ Done | |
| Project Decisions Log (`docs/PROJECT_DECISIONS.md`) | Team | ✅ Done | |
| Task Tracker (`TASKS.md`) | Team | ✅ Done | This file |
| Team roster in `README.md` | Team | ✅ Done | |

---

## Phase 1 — Data Understanding & Audit
**Goal:** Identify and document all data quality problems before modelling. Parallel work, 5–6 days.

### Task 1a — Join Loss & Zone Mapping (Person A: Mariam)

| Step | Status | Branch | Notes |
|---|---|---|---|
| Identify unmatched `pickup_zone` values vs `zones.csv` | ✅ Done | `phase1/data-joins` | 3 legacy zones found |
| Quantify fraction of affected records | ✅ Done | `phase1/data-joins` | `join.unmatched_before = 0.1148` |
| Build `legacy_name → zone_name` mapping | ✅ Done | `phase1/data-joins` | From `zones.csv` |
| Apply fix to `pickup_zone` and `dropoff_zone` | ✅ Done | `phase1/data-joins` | 0 unmatched remaining |
| Full merge: trips + zones + customers + drivers | ✅ Done | `phase1/data-joins` | Shape `(28244, 29)` |
| Export `data/processed/trips_cleaned.csv` | ✅ Done | `phase1/data-joins` | |
| Audit report (`docs/TASK_1A_REPORT.md` + `.html`) | ✅ Done | `phase1/data-joins` | |
| Reusable functions (`src/data_corrections.py`) | ✅ Done | `phase1/data-joins` | `fix_zone_names`, `build_legacy_zone_mapping` |
| Notebook (`notebooks/02_data_audit.ipynb`) | ✅ Done | `phase1/data-joins` | |

**Results:**
- `join.unmatched_before`: `0.1148`
- `join.unmatched_zones`: `['Badr City', 'Dokki', 'New Cairo']`
- `join.fix`: Replaced via `legacy_name → zone_name` mapping from `zones.csv`

---

### Task 1b — Unit Shift & Confounding (Person B: Rahma)

| Step | Status | Branch | Notes |
|---|---|---|---|
| Identify which field changed its unit (`est_fare` or `distance_km`) | ✅ Done | `phase1/Pb-unit-shift-cleaning` | `shift.field = "est_fare"` (EGP → piasters ×100) |
| Detect the date of the app version change | ✅ Done | `phase1/Pb-unit-shift-cleaning` | `shift.day_estimate = "2026-08-31"` (`recent_labelled` & `holdout_inputs`) |
| Compute global slope: minutes per km (all completed trips) | ✅ Done | `phase1/Pb-missing-values` | `confounding.global_slope = -0.1856` |
| Find the confounder variable driving both distance and trip time | ✅ Done | `phase1/Pb-missing-values` | `confounding.confounder = "pickup_zone_type"` |
| Compute within-group slopes to compare vs global | ✅ Done | `phase1/Pb-missing-values` | `confounding.within_slope = 0.5067` (all 5 zone types positive) |
| Document impact on modelling and populate `results.json` blocks | ✅ Done | `phase1/Pb-missing-values` | Verified in `04_unit_shift_confounding.ipynb` & `PHASE_1_PERSON_B_REPORT.md` |

---

### Task 1c — Target Leakage Analysis (Person C: Bassant)

| Step | Status | Branch | Notes |
|---|---|---|---|
| Identify all post-request columns (from `data_dictionary.md`) | ✅ Done | `phase1/C-leakage` | All 4 post-request columns identified |
| Confirm which columns are unavailable at request time | ✅ Done | `phase1/C-leakage` | `actual_trip_time_min`, `cancel_reason`, `driver_arrival_min`, `support_ticket_flag` |
| Compute single-feature AUC for each leaking column | ✅ Done | `phase1/C-leakage` | **Single-feature AUC:** `1.0`, `1.0`, `1.0`, `0.6140` |
| Verify no valid request-time feature is mistakenly removed | ✅ Done | `phase1/C-leakage` | Verified against `data_dictionary.md` and `holdout_inputs.csv` |
| Populate `leakage.columns_removed` and `leakage.single_feature_auc` in `results.json` | ✅ Done | `phase1/C-leakage` | Saved to `results.json` via `05_data_leakage_analysis.ipynb` |

---

### Task 2 — Missingness Analysis / MNAR (Person D: Rawda)

| Step | Status | Branch | Notes |
|---|---|---|---|
| Compute missing share for `weather` and `driver.rating_avg` | ✅ Done | `phase1/D-missingness` | `weather = 4.53%`, `rating_avg = 17.60%` (drivers) / `10.99%` (trips) |
| Compare failure rate: rows with vs without `weather` value | ✅ Done | `phase1/D-missingness` | `mnar.weather_diff = 0.0406` (+4.06%) |
| Compare failure rate: rows with vs without `rating_avg` | ✅ Done | `phase1/D-missingness` | `mnar.driver_rating_diff = 0.0504` (+5.04%) |
| Decide: MNAR (informative) or MCAR (random) for each field | ✅ Done | `phase1/D-missingness` | Both `informative` (MNAR) |
| Propose handling strategy for each missing field | ✅ Done | `phase1/D-missingness` | `weather = 'missing'` category; `rating_avg` median + indicator flag |
| Populate `mnar.*` block in `results.json` | ✅ Done | `phase1/D-missingness` | Merged into `results.json` (`03_missingness_analysis.ipynb` + `TASK2_MISSINGNESS_REPORT.md`) |

---

### Phase 1 Review & Merge Meeting (All)

| Step | Status | Notes |
|---|---|---|
| All four members open Pull Requests for review | ✅ Done | Each on their own branch |
| Team meeting: cross-check findings (leakage vs features, zone fix vs other columns) | ✅ Done | Documented in `docs/PROJECT_DECISIONS.md` |
| Agree on final Data Preparation Strategy before Phase 2 | ✅ Done | All strategies agreed in `docs/PROJECT_DECISIONS.md` |
| Merge all Phase 1 branches into `main` | ✅ Done | Integrated into `notebooks/06_data_cleaning.ipynb` and `src/` |

---

### Phase 1.3 — Shared Data Cleaning Pipeline (`phase1/data-cleaning`)

| Step | Owner | Status | Branch | Notes |
|---|---|---|---|---|
| Initialize shared pipeline `notebooks/06_data_cleaning.ipynb` | Team | ✅ Done | `phase1/data-cleaning` | Base pipeline template for all 4 members |
| Fix Audit Issues (`src/data_corrections.py` + Section 2) | Mariam (A) | ✅ Done | `phase1/A-data-corrections` | Zone mapping fix & audit corrections integrated |
| Handle Missing Values (`src/missing_values.py` + Section 3a) | Rahma (B) | ✅ Done | `phase1/Pb-missing-values` | MNAR imputation & missingness flags + unit tests |
| Unit Shift Repair & Confounder Prep (`src/unit_shift_cleaning.py` + Section 3b) | Rahma (B) | ✅ Done | `phase1/Pb-missing-values` | Train-only `est_fare` `/ 100.0` fix, temporal & zone confounders + unit tests |
| Fix Data Types & Duplicates (`src/data_type_duplicate.py` + Section 4) | Bassant (C) | ✅ Done | `phase1/C-data-validation` | Datetime, numeric types, duplicate checks integrated in `src/data_type_duplicate.py` + `tests/test_data_type_duplicate.py` |
| Validate Target (`src/target_validation.py` + Section 5) | Rawda (D) | ✅ Done | `phase1/D-target-validation` | Binary 0/1 check & leakage exclusion integrated + `tests/test_target_validation.py` |
| Final validation & export `trips_model_ready.csv` (Section 6) | All | ✅ Done | `phase1/data-cleaning` | Exported `trips_cleaned.csv` and `trips_model_ready.csv` |

---

## Phase 2 — Feature Engineering & Model Training
**Goal:** Build a leakage-free feature pipeline and train all required models on a shared time-based split. Parallel experiments, 7–8 days.

### 2.1 — Shared Feature Engineering (All Members)

| Step | Status | Branch | Notes |
|---|---|---|---|
| Agree on final feature set (numerical, categorical, time, location) | ✅ Done | `phase2/Main-models-training` | Documented in `docs/PHASE2_FEATURE_PLAN.md` |
| Define encoding and scaling strategy | ✅ Done | `phase2/Main-models-training` | `src/feature_pipeline.py` |
| Agree on missing value imputation strategy | ✅ Done | `phase2/Main-models-training` | Train-only `rating_median` + `'missing'` (`MissingValueCleaner`) |
| Build shared `ColumnTransformer` pipeline (fit on train only) | ✅ Done | `phase2/Main-models-training` | Verified in `notebooks/07_feature_pipeline.ipynb` |

### 2.2 — Time-Based Train / Validation Split (All Members)

| Step | Status | Notes |
|---|---|---|
| Define time-ordered split using `request_ts` | ✅ Done | `trips.csv` (28,244) = train; `recent_labelled.csv` (3,533) = val |
| Confirm all models use the same split | ✅ Done | Same processed files + `src/evaluation.py` |

### 2.3 — Model Training (Parallel)

| Task | Owner | Status | Branch | Notes |
|---|---|---|---|---|
| **Logistic Regression** (baseline) | Mariam (A) | ✅ Done | `phase2/Main-models-training` | `AUC = 0.8730`, `Recall@15% = 0.4971`, `Brier = 0.0931`, `Cost = 0.2896` |
| **Gradient Boosted Trees** (`hgb`) | Mariam (A) | ✅ Done | `phase2/Main-models-training` | `HistGradientBoostingClassifier`: `AUC = 0.9603`, `Recall@15% = 0.7828`, `Brier = 0.0521`, `Cost = 0.1653` |
| **kNN** (scaled and unscaled) | Bassant (C) | ✅ Done | `phase2/Main-models-training` | `k = 31` (`scaled`): `AUC = 0.8743`, `Recall@15% = 0.5616`, `Brier = 0.0908`, `Cost = 0.3309` |
| **MLPClassifier** (early stopping) | Mariam (A) | ✅ Done | `phase2/Main-models-training` | `[64, 32]`: `AUC = 0.9520` (`unscaled = 0.9161`), `Recall@15% = 0.7417`, `nn_decision = do_not_deploy` |

### 2.4 — Additional Required Tasks (All)

| Task | Owner | Status | Branch | Notes |
|---|---|---|---|---|
| **Local-k Research** | Rawda (D) | ✅ Done | `phase2/Pd-segmentation-local-k` | `src/local_k.py`, `11_local_k_task5.ipynb`, 5 forward splits, `claim = worse` (`+0.0587 ± 0.0229`), `validation.local_k` & `local_k.*` |
| **Customer Segmentation** (K-Means) | Rawda (D) | ✅ Done | `phase2/Pd-segmentation-local-k` | `src/segmentation.py`, `10_customer_segmentation_task4.ipynb`, `k = 5`, `segments.csv` (5,397 rows), `segmentation.*` & `segment_interpretations.*` |
| **Model Benchmarking** | Mariam (A) & Bassant (C) | ✅ Done | `phase2/Main-models-training` | Populated `validation.*` (Logistic/HGB/MLP by Mariam, kNN by Bassant) |
| **Holdout Predictions** (Task 3b) | Mariam (A) | ✅ Done | `phase2/Main-models-training` | Generated `holdout_predictions.csv` (2,767 rows via `hgb`) & `self_reported_holdout_recall = 0.7828` |
| **Reviews NLP** (Task 7) | Rahma (B) | ✅ Done | `phase2/Pb-reviews-nlp` | `src/reviews_nlp.py`, `12_reviews_nlp_task7.ipynb`, NB vs LinearSVC; `review_disagreements.*` populated |
| **Recent Period Repair** (Task 6) | All | ✅ Done | `phase2/recent-fix` | `src/recent_investigation.py`, `tests/test_recent_investigation.py`, `13_recent_investigation_task6.ipynb`, `team_analysis.ipynb` Sec. 6; `recall_before_fix = 0.6908` → `recall_after_fix = 0.7828` |
| **Reproducible `predict.py`** (Task 8) | Rahma (B) | ✅ Done | `phase3/Pb-predict` | `predict.py`, `src/export_predict_artifacts.py`, `tests/test_predict.py` (re-export `.joblib` in Python 3.13 / `sklearn==1.8.0` before final ZIP) |

---

## Phase 3 — Decision Layer & Business Optimization
**Goal:** Convert predictions into actionable decisions within capacity (15%) and budget (3 EGP/request). 3 days.

### 3.1 — All Members Review

| Task | Status |
|---|---|
| Read `DECISION_NOTES.md`, `DECISION_RULES.json`, `policy.py` starter, `build_history.py` | ⬜ TODO |

### 3.2 — Task Distribution (Parallel)

| Task | Owner | Status | Branch | Notes |
|---|---|---|---|---|
| **Policy Implementation** — `policy.py` TODOs, benefit formula, action selection | Mariam (A) | ⬜ TODO | `phase3/A-policy` | |
| **Policy Baselines** — no-action, top-15% contact, cost-aware | Rahma (B) | ⬜ TODO | `phase3/B-baselines` | |
| **Segment-Informed Decisions** — compare segment vs segment-free | Bassant (C) | ⬜ TODO | `phase3/C-segments` | `decision.segments_analysis.*` |
| **Decision Evaluation** — calibration, uncertainty, zone-type miss rate | Rawda (D) | ⬜ TODO | `phase3/D-evaluation` | `decision.calibration.*`, `decision.uncertainty.*`, `decision.error_by_group.*` |

### 3.3 — Integration & Validation (All)

| Task | Status | Notes |
|---|---|---|
| Run `build_history.py` → produce `customer_history.csv` | ⬜ TODO | |
| Run `policy.py` on holdout predictions → produce `decisions.csv` | ⬜ TODO | |
| Verify capacity (≤ 15%) and budget (≤ 3 EGP × n) | ⬜ TODO | |
| Populate `decision.*` block in `results.json` | ⬜ TODO | |

---

## Phase 4 — Service, Dashboard & Final Submission
**Goal:** Package the finished model into a working API, Docker container, and dashboard. 4 days + 2 days for review.

### 4.1 — Part 3: FastAPI & Docker (Team)

| Task | Owner | Status | Branch | Notes |
|---|---|---|---|---|
| **FastAPI Integration** — `service/app.py`, `/predict`, `/decide` endpoints | Mariam (A) | ⬜ TODO | `phase4/A-fastapi` | Per `SERVICE_NOTES.md` |
| **Docker & Testing** — `Dockerfile`, build & run, `test_request.py` | Rahma (B) | ⬜ TODO | `phase4/B-docker` | |
| **Streamlit Dashboard** — risk view, actions, budget, segments | Bassant (C) | ⬜ TODO | `phase4/C-dashboard` | Per starter in `dashboard_starter/` |
| **Dashboard Validation** — `summary.json`, screenshot, `README_SERVICE.md` | Rawda (D) | ⬜ TODO | `phase4/D-docs` | `dashboard.png` required |

### 4.2 — Part 4: Personal Decision Memo (Individual — Each Alone)

| Member | Memo File | Data Slice | Status |
|---|---|---|---|
| Mariam Ehab (A) — ID 20231160 | `memo_2.md` (1160 % 6 = 2) | 1 ((1160 // 6) % 4 = 1) | ⬜ TODO |
| Rahma Bahgat (B) — ID 20231056 | `memo_0.md` (1056 % 6 = 0) | 0 ((1056 // 6) % 4 = 0) | ⬜ TODO |
| Bassant Tarek (C) — ID 20231037 | `memo_5.md` (1037 % 6 = 5) | 0 ((1037 // 6) % 4 = 0) | ⬜ TODO |
| Rawda Raafat (D) — ID 20231067 | `memo_5.md` (1067 % 6 = 5) | 1 ((1067 // 6) % 4 = 1) | ⬜ TODO |

> Each member opens their own `memo_k.md`, extracts 3 numeric findings, identifies the flaw, and writes decision in `memo.yaml`. **No sharing.**

---

## Final Submission Checklist

### Individual ZIP: `I_<studentID>.zip` (each member separately)

| File | Required | Status |
|---|---|---|
| `foundation.ipynb` | ✅ | ⬜ TODO |
| `foundation_answers.json` | ✅ | ⬜ TODO |
| `memo.yaml` | ✅ | ⬜ TODO |

### Team ZIP: `T_20231067.zip` (Rawda uploads once)

| File / Folder | Required | Status |
|---|---|---|
| `results.json` | ✅ | 🔄 In Progress (Part 1 Tasks 1–8 complete: audit, `mnar`, `validation.*`, `self_reported_holdout_recall`, `investigation`, `segmentation`, `segment_interpretations`, `local_k`, `review_disagreements`; `decision.*` pending) |
| `team_analysis.ipynb` | ✅ | 🔄 In Progress (Sections 1–7 populated & executed; Section 8 pending) |
| `holdout_predictions.csv` | ✅ | ✅ Done (2,767 rows via `hgb`) |
| `segments.csv` | ✅ | ✅ Done (5,397 customers, `k = 5` clusters) |
| `team.csv` | ✅ | ✅ Done |
| `predict.py` + model files | ✅ Done (`predict.py` + `export_predict_artifacts.py`; re-export `.joblib` in `sklearn==1.8.0` for ZIP) |
| `README.md` | ✅ Done |
| `decisions.csv` | ⬜ TODO |
| `policy.py` | ⬜ TODO |
| `DECISION_RULES.json` (unchanged) | ⬜ TODO |
| `customer_history.csv` | ⬜ TODO |
| `service/app.py` | ⬜ TODO |
| `service/Dockerfile` | ⬜ TODO |
| `service/requirements.txt` | ⬜ TODO |
| `service/test_request.py` | ⬜ TODO |
| `service/README_SERVICE.md` | ⬜ TODO |
| `dashboard/app.py` or `index.html` | ⬜ TODO |
| `dashboard/summary.json` | ⬜ TODO |
| `dashboard/dashboard.png` |⬜ TODO |
| Run `check_submission.py` → OK | ⬜ TODO |
| Upload by **10 Dec 2026 at 23:59** | ⬜ TODO |
