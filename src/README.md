# Source code

Put reusable Python modules here. Keep exploratory work in `notebooks/`.

## Modules
- `data_corrections.py` — Zone name standardization (Task 1a, Mariam)
- `data_type_duplicate.py` — Dtype and duplicate validation (Phase 1.3, Bassant)
- `missing_values.py` — MNAR-aware missingness flagging and train-only imputation (Task 2 / Phase 1.3, Rahma)
- `unit_shift_cleaning.py` — Train-calibrated `est_fare` unit-shift repair and confounder helpers (Task 1b / 1d, Rahma)
- `target_validation.py` — Binary target validation and leakage column removal (Phase 1.3, Rawda)
- `feature_pipeline.py` — Shared 23-feature pipeline (Phase 2.1, Shared / Mariam)
- `evaluation.py` — Official ROC AUC, Recall@15%, Brier, and Cost metrics (Phase 2.3, Shared)
- `segmentation.py` — Customer profile aggregation, K-means sweep, and ARI stability checks (Task 4, Rawda)
- `local_k.py` — From-scratch adaptive Local-k classifier and forward-in-time resample evaluator (Task 5, Rawda)
- `recent_investigation.py` — Recent-period drift diagnostics, before/after repair benchmark (`hgb` & `logistic`), and `predict.py` repair parity checks (Task 6, Shared)
- `reviews_nlp.py` — Naive Bayes vs LinearSVC text classification pipeline and disagreement extractor (Task 7, Rahma)
- `export_predict_artifacts.py` — Train-only HGB model and lightweight lookup exporter for `predict.py` (Task 8, Rahma)
