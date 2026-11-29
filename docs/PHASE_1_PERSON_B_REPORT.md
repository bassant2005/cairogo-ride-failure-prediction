# Phase 1 — Person B Audit Report
## Unit Shift, Distribution Drift, Feature–Target Relationships & Confounder Analysis

**Project:** CairoGo Ride Failure Prediction  
**Phase:** Phase 1 — Data Understanding & Audit (Task 1b: Unit Shift & Task 1d: Confounding)  
**Role:** Person B (Numeric Analysis, Unit Shift, Distribution Drift & Confounding)  
**Assigned Student:** Rahma Bahgat (Student ID: 20231056)  
**Branches:** `phase1/Pb-unit-shift-confounding`, `phase1/Pb-unit-shift-cleaning`, `phase1/Pb-missing-values`  
**Date:** November 2026  
**Primary Datasets:** `trips.csv` (28,244 rows), `recent_labelled.csv` (3,533 rows), `holdout_inputs.csv` (2,767 rows), `zones.csv` (24 zones) — Pack v17

---

## 1. Executive Summary

As part of **Phase 1: Data Understanding & Audit**, Person B audited the numerical integrity of the CairoGo operations datasets before feature engineering and modeling:
1. **Task 1b — Unit Shift Detection:** Checked daily and weekly scales across `trips.csv`, `recent_labelled.csv`, and `holdout_inputs.csv`. Detected a **100× unit shift in `est_fare` starting on `2026-08-31`** (from **EGP** in `trips.csv` to **piasters/qirsh** in `recent_labelled.csv` and `holdout_inputs.csv`).
2. **Distribution Drift:** Evaluated monthly stability inside `trips.csv` using Kolmogorov–Smirnov tests and effect sizes (practically minor: $D \le 0.0365$).
3. **Feature–Target Relationships:** Quantified non-linear risk patterns in `distance_km`, `surge_multiplier`, `eta_estimate_min`, and `est_fare`.
4. **Task 1d & Failure-Risk Confounding:**
   - **Task 1d (Simpson's Paradox on completed trips):** `actual_trip_time_min ~ distance_km` has a misleading **global slope of `-0.1856` min/km**, whereas controlling for **`pickup_zone_type`** yields a positive **within-group slope of `+0.5067` min/km**.
   - **Failure-Risk Confounding:** Proven via Change-in-Estimate Logistic Regression for `service_level` ($+28.47\%$), `hour` ($+15.30\%$), and `pickup_zone` ($-19.29\%$).

All analyses are reproducible in [`notebooks/04_unit_shift_confounding.ipynb`](../notebooks/04_unit_shift_confounding.ipynb) and repaired in [`src/unit_shift_cleaning.py`](../src/unit_shift_cleaning.py).

---

## 2. Dataset Scope & Safety Boundaries

The audit strictly adheres to the project's **Zero-Leakage Policy** for modeling:
* **Included modeling features:** Only columns with `recorded_at = 'at_request'` (`distance_km`, `surge_multiplier`, `est_fare`, `eta_estimate_min`, `service_level`, `pickup_zone`, and temporal extractions from `request_ts`).
* **Excluded leakage columns:** `actual_trip_time_min`, `cancel_reason`, `driver_arrival_min`, and `support_ticket_flag` are never used as model predictors. (`actual_trip_time_min` is used **strictly on completed training trips** for the Task 1d audit as specified by `CairoGo_Assignment_V4.pdf`.)
* **Observation periods:**
  * `trips.csv`: May 1, 2026 to August 30, 2026 ($N = 28,244$; failed = $17.78\%$).
  * `recent_labelled.csv`: August 31, 2026 to September 13, 2026 ($N = 3,533$).
  * `holdout_inputs.csv`: September 14, 2026 to September 27, 2026 ($N = 2,767$).

---

## 3. Task 1b: Unit Shift Detection

### 3.1 Objective
A **unit shift** occurs when a measurement field changes its scale or unit starting on a specific release day (`est_fare` or `distance_km`).

### 3.2 Methodology
* **Within-`trips.csv` Check:** Weekly medians across May–August 2026 and weekly `est_fare / distance_km` ratio.
* **Cross-Period Daily Check (`trips.csv` → `recent_labelled.csv` → `holdout_inputs.csv`):** Daily medians and `fare_per_km` ratio across all 150 calendar days (May 1 – September 27, 2026), automated in `detect_unit_shift_onset()`.

### 3.3 Findings
* **Inside `trips.csv` (May 1 – August 30, 2026):**
  * `distance_km`: median `9.02 km` (weekly range `8.66 – 9.43 km`).
  * `est_fare`: median `90.10 EGP` (max `708.50 EGP`, `fare_per_km` median `9.3294 EGP/km`, $CV = 0.038$).
* **Cross-Period Shift on `2026-08-31`:**
  * Starting **`2026-08-31`** (the first day of `recent_labelled.csv`, continuing throughout `holdout_inputs.csv`), **`est_fare` jumped by ~100×** (recorded in **piasters/qirsh** instead of **EGP**):
    * `2026-08-30` (`trips.csv`): median `est_fare = 88.40 EGP`, median `fare/km = 9.11 EGP/km`.
    * `2026-08-31` (`recent_labelled.csv`): median `est_fare = 9,160.00`, median `fare/km = 887.13 /km`.
    * `recent_labelled.csv` overall: median `est_fare = 9,090.00`, median `fare/km = 925.18 /km` (scale factor `99.17×`).
    * `holdout_inputs.csv` overall: median `est_fare = 9,190.00`, median `fare/km = 938.46 /km`.
  * `distance_km` (median `9.02` → `9.22` → `9.23 km`), `eta_estimate_min` (`8.3` → `8.4` → `8.2 min`), and `surge_multiplier` (`1.10×`) remained completely invariant.

### 3.4 Conclusion & Repair
✅ **Confirmed Unit Shift:** `shift.field = "est_fare"`, `shift.day_estimate = "2026-08-31"`.  
Implemented train-only calibrated repair in `src/unit_shift_cleaning.py` (`UnitShiftAndConfounderCleaner`), dividing shifted rows (`fare_per_km > threshold`) by `100.0` idempotently. This fix must also be embedded inside `predict.py` (Tasks 6 & 8).

---

## 4. Task 2: Distribution Changes & Drift (Statistical vs. Practical)

### 4.1 Objective
Detect whether feature distributions drifted over time. A critical focus was evaluating whether observed differences are **statistically significant** versus **practically meaningful**.

### 4.2 Methodology
1. **Monthly Box Plots:** Visual inspection of medians, interquartile ranges (IQR), and extreme outliers across May, June, July, and August.
2. **Two-Sample Kolmogorov–Smirnov (K-S) Tests:**
   * **Endpoint Test:** May ($N = 6,639$) vs. August ($N = 7,451$).
   * **Consecutive Month Tests:** May vs. Jun, Jun vs. Jul, and Jul vs. Aug to audit non-monotonic fluctuations.
3. **Effect Size Evaluation:** Distinguished between the test $p$-value and the **K-S Statistic ($D$)**, representing the maximum vertical distance between two empirical cumulative distribution functions (CDFs):
   * $D < 0.05$: Negligible / practically minor drift ($< 5\%$ maximum CDF divergence).
   * $0.05 \le D < 0.10$: Moderate drift.
   * $D \ge 0.10$: Substantial drift requiring retraining or domain adaptation.

### 4.3 Results & Statistical Proof

#### A. Endpoint Test (May vs. August)
| Feature | K-S Stat ($D$) | $p$-value | Statistical Verdict | Practical Effect Size |
|---|---|---|---|---|
| `distance_km` | **0.0098** | **0.8823** | $p \ge 0.05$ (Same) | **Identical** ($D < 0.01$) |
| `surge_multiplier` | **0.0277** | **0.0089** | $p < 0.05$ (Diff) | **Negligible** ($D = 2.8\%$) |
| `est_fare` | **0.0242** | **0.0317** | $p < 0.05$ (Diff) | **Negligible** ($D = 2.4\%$) |
| `eta_estimate_min` | **0.0308** | **0.0025** | $p < 0.05$ (Diff) | **Negligible** ($D = 3.1\%$) |

#### B. Consecutive Month Dynamics
* **`distance_km`:**
  * May vs Jun: $D = 0.0132, p = 0.5928$
  * Jun vs Jul: $D = 0.0116, p = 0.7244$
  * Jul vs Aug: $D = 0.0113, p = 0.7230$
* **`surge_multiplier`:**
  * May vs Jun: $D = 0.0239, p = 0.0417$
  * Jun vs Jul: $D = 0.0225, p = 0.0543$
  * Jul vs Aug: $D = 0.0298, p = 0.0027$
* **`est_fare`:**
  * May vs Jun: $D = 0.0126, p = 0.6494$
  * Jun vs Jul: $D = 0.0315, p = 0.0017$
  * Jul vs Aug: $D = 0.0365, p = 0.0001$
* **`eta_estimate_min`:**
  * May vs Jun: $D = 0.0341, p = 0.0008$
  * Jun vs Jul: $D = 0.0219, p = 0.0658$
  * Jul vs Aug: $D = 0.0263, p = 0.0116$

### 4.4 Resolving the Statistical Contradiction
* **Why did the K-S test reject $H_0$ ($p < 0.05$) for 3 features?**
  Because the sample size is very large ($N \approx 7,000$ per month), the statistical power of the test approaches $1.0$. Consequently, tiny fluctuations in summer traffic and fuel price adjustments are detected as statistically significant.
* **Is this drift practically dangerous for machine learning?**
  **No.** The maximum CDF divergence across all features never exceeds $D = 0.036$ ($3.6\%$). The distributions are **substantively stable**. 
* **Conclusion:** `distance_km` is fully invariant. Minor practical shifts in `est_fare` and `eta` will be cleanly controlled by incorporating temporal features (`hour`, `day_of_week`).

---

## 5. Task 3: Feature–Target Relationships

### 5.1 Overview
Every numerical feature was evaluated against `request_failed` using non-parametric **Mann-Whitney U tests**, **Kernel Density Estimation (KDE)**, and **quantile-based failure rate binning**.

### 5.2 Key Numerical Insights

| Feature | Correlation ($r$) | Mann-Whitney $p$-value | Mean (Completed) | Mean (Failed) | Dominant Behavior |
|---|---|---|---|---|---|
| `distance_km` | **+0.2697** | $< 0.0001$ | 9.84 km | **14.51 km** | Strong positive non-linear |
| `surge_multiplier` | **-0.2780** | $< 0.0001$ | 1.305x | **1.060x** | Counter-intuitive negative |
| `eta_estimate_min` | **-0.2728** | $< 0.0001$ | 9.66 min | **6.77 min** | Counter-intuitive negative |
| `est_fare` | **-0.0784** | $< 0.0001$ | 104.76 EGP | **93.08 EGP** | Weak, redundant predictor |

### 5.3 Non-Linearity & Segment Patterns

1. **`distance_km` (Driver Rejection on Long Trips):**
   * $0 - 3\text{ km}$: Failure rate = **0.1%** ($n = 2,544$).
   * $3 - 7\text{ km}$: Failure rate = **4.0%** ($n = 8,197$).
   * $7 - 15\text{ km}$: Failure rate = **26.1%** ($n = 11,273$).
   * $> 30\text{ km}$: Failure rate = **53.0%** ($n = 413$).
   * *Interpretation:* A sharp inflection point occurs at $7\text{ km}$. Drivers frequently reject requests exceeding $15-30\text{ km}$ due to unprofitable return trips.

2. **`surge_multiplier` (Incentive Effect):**
   * Baseline $1.0\times$: Failure rate = **29.5%** ($n = 11,171$).
   * $1.0 - 1.5\times$: Failure rate = **14.8%** ($n = 10,240$).
   * $1.5 - 2.0\times$: Failure rate = **0.7%** ($n = 5,147$).
   * $> 2.0\times$: Failure rate = **0.6%** ($n = 1,686$).
   * *Interpretation:* Higher surge pricing dramatically suppresses ride failures because drivers eagerly accept high-margin rides.

3. **`eta_estimate_min` (Urban Congestion Discrepancy):**
   * $< 5\text{ min}$: Failure rate = **33.7%** ($n = 4,204$).
   * $5 - 10\text{ min}$: Failure rate = **22.6%** ($n = 15,221$).
   * $15 - 20\text{ min}$: Failure rate = **1.6%** ($n = 1,940$).
   * *Interpretation:* Counter-intuitive on the surface (short ETA fails more). This discrepancy directly pointed to geographical and temporal confounding.

---

## 6. Task 4: Formal Confounder Analysis

### 6.1 Methodological Framework
To move beyond descriptive correlation, we applied the formal **Change-in-Estimate Criterion** from epidemiology and causal inference:
1. Fit a crude Logistic Regression: $\text{logit}(P(Y=1)) = \beta_0 + \beta_{\text{crude}} X$
2. Fit an adjusted Logistic Regression: $\text{logit}(P(Y=1)) = \beta_0 + \beta_{\text{adj}} X + \sum \gamma_k Z_k$
3. Compute relative parameter shift:
   $$\Delta \beta = \frac{\beta_{\text{adj}} - \beta_{\text{crude}}}{\beta_{\text{crude}}} \times 100\%$$
   **Criterion:** $|\Delta \beta| \ge 10\%$ confirms a **True Confounder**.

### 6.2 Empirical Proofs

#### Test A: `service_level` confounds `distance_km`
* **Crude Model:** $\beta_{\text{crude}} = 0.0945$ ($\text{Odds Ratio} = 1.0991$).
* **Adjusted Model:** $\beta_{\text{adj}} = 0.1214$ ($\text{Odds Ratio} = 1.1291$).
* **Relative Shift:** **$\Delta \beta = +28.47\%$** ($|\Delta| \gg 10\%$).
* **Proof:** In the crude model, the true negative effect of distance was masked by Premium rides (which naturally travel longer distances with different completion dynamics). Controlling for service tier reveals a **$28.5\%$ stronger penalty** for trip distance.
* **Verdict:** ✅ **CONFIRMED CONFOUNDER**.

#### Test B: `hour` of day confounds `surge_multiplier`
* **Crude Model:** $\beta_{\text{crude}} = -4.8917$ ($\text{Odds Ratio} = 0.0075$).
* **Adjusted Model:** $\beta_{\text{adj}} = -5.6403$ ($\text{Odds Ratio} = 0.0036$).
* **Relative Shift:** **$\Delta \beta = +15.30\%$** ($|\Delta| \ge 10\%$).
* **Proof:** During late off-peak hours (e.g., 2:00 AM – 5:00 AM), surge pricing remains at $1.0\times$ despite driver scarcity. This temporal misalignment artificially inflated the failure rate of $1.0\times$ trips. Controlling for the 24 hours shifts the coefficient by $15.3\%$.
* **Verdict:** ✅ **CONFIRMED CONFOUNDER**.

#### Test C: `pickup_zone` confounds `eta_estimate_min`
* **Crude Model:** $\beta_{\text{crude}} = -0.2441$ ($\text{Odds Ratio} = 0.7834$).
* **Adjusted Model:** $\beta_{\text{adj}} = -0.1970$ ($\text{Odds Ratio} = 0.8212$).
* **Relative Shift:** **$\Delta \beta = -19.29\%$** ($|\Delta| \ge 10\%$).
* **Proof:** High-density zones (e.g., Downtown, Zamalek) report very short estimated arrival times because drivers are geographically close, but intense competition and traffic lead to frequent cancellation. Controlling for the 24 pickup zones absorbs **$19.3\%$** of the apparent ETA effect.
* **Verdict:** ✅ **CONFIRMED CONFOUNDER**.

### 6.3 Confounding Synthesis Table (Failure Risk)

| Feature (Exposure) | Suspected Confounder | Crude $\beta$ | Adjusted $\beta$ | Relative Shift ($\Delta \beta$) | Odds Ratio Shift | Confounder Status |
|---|---|---|---|---|---|---|
| `distance_km` | `service_level` | $+0.0945$ | $+0.1214$ | **$+28.47\%$** | $1.099 \to 1.129$ | **CONFIRMED** |
| `surge_multiplier` | `hour` (24h) | $-4.8917$ | $-5.6403$ | **$+15.30\%$** | $0.0075 \to 0.0036$ | **CONFIRMED** |
| `eta_estimate_min` | `pickup_zone` (24 zones) | $-0.2441$ | $-0.1970$ | **$-19.29\%$** | $0.783 \to 0.821$ | **CONFIRMED** |

### 6.4 Task 1d: Simpson's Paradox (`actual_trip_time_min ~ distance_km`)

On completed trips of `trips.csv` ($N = 23,221$ where `request_failed == 0`), the overall OLS slope between `distance_km` and `actual_trip_time_min` is **negative** (`-0.1856 min/km`) — falsely implying longer trips take less time. Stratifying by **`pickup_zone_type`** (from `zones.csv`) reveals true positive slopes in every single zone type (pooled within-group OLS slope = **`+0.5067 min/km`**):

| `pickup_zone_type` | Completed Trips ($n$) | Mean `distance_km` | Mean `actual_trip_time_min` | Within-Group Slope (min/km) |
|---|---|---|---|---|
| `airport` | 659 | 18.78 km | 26.83 min | **+0.5962** |
| `downtown` | 7,679 | 7.15 km | 40.32 min | **+0.5609** |
| `midtown` | 8,575 | 8.06 km | 31.09 min | **+0.5092** |
| `new_city` | 4,162 | 13.90 km | 23.87 min | **+0.4302** |
| `suburb` | 2,146 | 15.92 km | 22.29 min | **+0.4210** |
| **Global (Unadjusted)** | **23,221** | **9.84 km** | **31.91 min** | **-0.1856** |
| **Pooled Within-Group** | **23,221** | — | — | **+0.5067** |

**Explanation:** Congested `downtown` zones generate short trips (`7.15 km`) with long durations (`40.32 min`), whereas `airport` and `suburb` trips are long (`15.9–18.8 km`) on faster roads (`22.3–26.8 min`). Pooling them reverses the sign of the slope (Simpson's Paradox).

---

## 7. Official `results.json` Payload (Person B: `shift` & `confounding`)

```json
{
  "shift": {
    "field": "est_fare",
    "day_estimate": "2026-08-31",
    "detail": {
      "scale_factor": 100,
      "description": "est_fare shifted from EGP to piasters (x100) starting 2026-08-31 in recent_labelled.csv and holdout_inputs.csv",
      "baseline_fare_per_km_median": 9.3294,
      "shifted_fare_per_km_median": 925.1841
    }
  },
  "confounding": {
    "global_slope": -0.1856,
    "within_slope": 0.5067,
    "confounder": "pickup_zone_type"
  }
}
```

---

## 8. Concrete Implications for Cleaning & Phase 2 Modeling

1. **Mandatory Unit Shift Repair (`src/unit_shift_cleaning.py` + `predict.py`):**
   * Normalize post-`2026-08-31` `est_fare` values from piasters back to EGP (`/ 100.0`) using a train-only calibrated `fare_per_km` threshold (`UnitShiftAndConfounderCleaner`).
2. **Essential Control Features:**
   * Extract `hour`, `day_of_week`, and `month` from `request_ts` and attach `pickup_zone_type` / `pickup_has_metro` from `zones.csv` to control for temporal and geographic confounding.
3. **Model Architecture Selection:**
   * Due to strong non-linear threshold effects (step-changes at $7\text{ km}$ distance and $1.5\times$ surge) and complex interactions, **`HistGradientBoostingClassifier`** (Person B's Phase 2 model) is well-suited to capture these boundaries.

---

## 9. Summary of Generated Figures & Artifacts

All supporting figures have been exported to [`reports/figures/`](../reports/figures/):

| Figure File | Description |
|---|---|
| `unit_shift_weekly_medians.png` | 18-week median stability inside `trips.csv` |
| `unit_shift_fare_per_km.png` | Within-`trips.csv` Fare-per-Km ratio ($CV = 0.038$) |
| `unit_shift_onset_detection.png` | Cross-period daily jump (`est_fare` ×100 on `2026-08-31`) |
| `distribution_monthly_boxplots.png` | Month-by-month box plot distributions across May–August |
| `feature_target_kde.png` | Density plots of features split by completion vs. failure |
| `failure_rate_by_feature_bucket.png` | Failure rates across distance, surge, fare, and ETA buckets |
| `confounder_hour_surge_failure.png` | Temporal confounding between hour, surge, and failure rate |
| `confounder_zone_eta_failure.png` | Geographical confounding between pickup zones, ETA, and failure |
| `confounding_simpsons_paradox.png` | Task 1d Simpson's Paradox (`actual_trip_time_min ~ distance_km`) |
| `correlation_matrix.png` | Full correlation heatmap including one-hot encoded categorical controls |

---

*Report prepared and validated for CairoGo ML Assignment — Phase 1 (Person B: Rahma Bahgat, 20231056).*
