# Notebooks

## Naming convention
Numbered notebooks (`NN_name.ipynb`) follow the project pipeline order.
Shared/exploratory notebooks that belong to a specific sub-task but don't occupy a main pipeline slot are kept without a number.

## Current notebooks

| File | Phase | Owner | Description |
|---|---|---|---|
| `01_data_overview.ipynb` | Phase 0 | Team | Initial data overview and shape inspection |
| `02_data_audit.ipynb` | Phase 1 — Task 1a | Person A (Mariam) | Zone mapping audit and join-loss analysis |
| `03_missingness_analysis.ipynb` | Phase 1 — Task 2 | Person D (Rawda) | MNAR missingness analysis for `weather` and `driver_rating_avg` |
| `04_unit_shift_confounding.ipynb` | Phase 1 — Task 1b | Person B (Rahma) | Unit shift detection and confounding variable analysis |
| `05_data_leakage_analysis.ipynb` | Phase 1 — Task 1c | Person C (Bassant) | Target leakage identification and single-feature AUC |
| `06_data_cleaning.ipynb` | Phase 1.3 | All (shared pipeline) | Shared data cleaning pipeline — Sections 2–6 |
| `07_feature_pipeline.ipynb` | Phase 2.1–2.2 | Shared / Person A (Mariam) | Joins, feature engineering, MNAR imputation, train-only freq encoding |
| `08_model_A_logreg.ipynb` | Phase 2.3 — Task 3 | Person A (Mariam) | Logistic Regression baseline and regularization sweep |
| `08_model_B_hgb.ipynb` | Phase 2.3 — Task 3 | Person A (Mariam) | HistGradientBoostingClassifier (`hgb`) with train CV tuning |
| `08_model_C_knn.ipynb` | Phase 2.3 — Task 3 | Person C (Bassant) | kNN (`knn_fixed`) with train CV tuning & scaled vs unscaled comparison |
| `08_model_D_mlp.ipynb` | Phase 2.3 — Task 3 | Person A (Mariam) | MLPClassifier (`nn`) with early stopping & scaled vs unscaled comparison |
| `09_holdout_ranking_task3b.ipynb` | Phase 2.4 — Task 3b | Person A (Mariam) | Final model selection (`hgb`), `holdout_predictions.csv`, and `self_reported_holdout_recall` |
| `10_customer_segmentation_task4.ipynb` | Phase 2.4 — Task 4 | Person D (Rawda) | K-means customer segmentation (`k=5`), `k=2..10` sweep, stability ARI, `segments.csv` |
| `11_local_k_task5.ipynb` | Phase 2.4 — Task 5 | Person D (Rawda) | Adaptive Local-k vs fixed-k over 5 forward-in-time resamples, zone diagnostics, and failure cases |
| `12_reviews_nlp_task7.ipynb` | Phase 2.4 — Task 7 | Person B (Rahma) | Naive Bayes vs balanced LinearSVC on `reviews_labelled.csv` and 5 grounded disagreements |
| `13_recent_investigation_task6.ipynb` | Phase 2.4 — Task 6 | All (Shared) | Recent-period `est_fare` shift + incentive-rate diagnostics, before/after repair benchmark, and `results.json -> investigation` update |