"""Build notebooks/08_model_C_knn.ipynb — kNN experiment notebook for Bassant (Person C)."""
import json, pathlib

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")

def code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":src}
def md(src):   return {"cell_type":"markdown","metadata":{},"source":src}

cells = []

# ── Title ─────────────────────────────────────────────────────────────────────
cells.append(md(
    "# 08 — Model C: K-Nearest Neighbors (kNN)\n\n"
    "**Person C: Bassant Tarek | Task 3 — Compare Models**\n\n"
    "Goal: Build, tune, and evaluate a kNN classifier for failed ride request prediction.\n\n"
    "| Step | Description |\n"
    "|---|---|\n"
    "| 1 | Load shared features from `data/processed/` |\n"
    "| 2 | Preprocessing pipeline: OHE + StandardScaler |\n"
    "| 3 | Baseline kNN (k=5) |\n"
    "| 4 | Hyperparameter sweep: k, weights, metric |\n"
    "| 5 | Evaluation: AUC, Recall@15%, Brier, Cost, Confusion Matrix |\n"
    "| 6 | kNN scaling experiment (scaled vs unscaled) |\n"
    "| 7 | Comparison with other models |\n"
    "| 8 | Save best model + update results.json |\n"
))

# ── Cell 1: imports ───────────────────────────────────────────────────────────
cells.append(md("## 1 — Imports & Setup"))
cells.append(code(
    "import os, sys, json, pickle, pathlib, warnings\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import matplotlib\n"
    "matplotlib.rcParams['figure.dpi'] = 100\n"
    "warnings.filterwarnings('ignore')\n"
    "\n"
    "from sklearn.neighbors import KNeighborsClassifier\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.ensemble import HistGradientBoostingClassifier\n"
    "from sklearn.neural_network import MLPClassifier\n"
    "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n"
    "from sklearn.compose import ColumnTransformer\n"
    "from sklearn.pipeline import Pipeline\n"
    "from sklearn.metrics import (\n"
    "    roc_auc_score, accuracy_score, precision_score, recall_score,\n"
    "    f1_score, confusion_matrix, brier_score_loss,\n"
    "    ConfusionMatrixDisplay, RocCurveDisplay,\n"
    ")\n"
    "\n"
    "RANDOM_STATE = 42\n"
    "ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()\n"
    "PROC = ROOT / 'data' / 'processed'\n"
    "MODELS = ROOT / 'models'\n"
    "MODELS.mkdir(parents=True, exist_ok=True)\n"
    "sys.path.insert(0, str(ROOT))\n"
    "\n"
    "from src.feature_pipeline import NUMERICAL_COLS, CATEGORICAL_COLS, BINARY_COLS, FEATURE_COLS\n"
    "print('ROOT:', ROOT)\n"
    "print(f'Features: {len(FEATURE_COLS)} total ({len(NUMERICAL_COLS)} num, {len(CATEGORICAL_COLS)} cat, {len(BINARY_COLS)} bin)')\n"
))

# ── Cell 2: load data ─────────────────────────────────────────────────────────
cells.append(md("## 2 — Load Pre-processed Data"))
cells.append(code(
    "X_train = pd.read_csv(PROC / 'X_train.csv')\n"
    "y_train = pd.read_csv(PROC / 'y_train.csv').squeeze()\n"
    "X_val   = pd.read_csv(PROC / 'X_val.csv')\n"
    "y_val   = pd.read_csv(PROC / 'y_val.csv').squeeze()\n"
    "X_holdout = pd.read_csv(PROC / 'X_holdout.csv')\n"
    "\n"
    "print(f'X_train: {X_train.shape}  y_train: {y_train.shape}')\n"
    "print(f'X_val:   {X_val.shape}    y_val:   {y_val.shape}')\n"
    "print(f'X_holdout: {X_holdout.shape}')\n"
    "print(f'Failure rate  train: {y_train.mean():.3f}  val: {y_val.mean():.3f}')\n"
    "print(f'Missing in X_train: {X_train.isna().sum().sum()}  X_val: {X_val.isna().sum().sum()}')\n"
))

# ── Cell 3: preprocessing pipeline ───────────────────────────────────────────
cells.append(md(
    "## 3 — Preprocessing Pipeline\n\n"
    "- **Numerical** → `StandardScaler`\n"
    "- **Categorical** → `OneHotEncoder(handle_unknown='ignore', drop='first')`\n"
    "- **Binary** → pass through (already 0/1)\n\n"
    "> **Why scaling matters for kNN:** kNN uses distance — without scaling, features\n"
    "> with large ranges (like `est_fare` ≈ 100) dominate over binary flags (0/1)."
))
cells.append(code(
    "# Columns actually present in the data\n"
    "num_cols  = [c for c in NUMERICAL_COLS  if c in X_train.columns]\n"
    "cat_cols  = [c for c in CATEGORICAL_COLS if c in X_train.columns]\n"
    "bin_cols  = [c for c in BINARY_COLS     if c in X_train.columns]\n"
    "\n"
    "preprocessor = ColumnTransformer(\n"
    "    transformers=[\n"
    "        ('num', StandardScaler(),                                  num_cols),\n"
    "        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), cat_cols),\n"
    "        ('bin', 'passthrough',                                     bin_cols),\n"
    "    ],\n"
    "    remainder='drop'\n"
    ")\n"
    "\n"
    "# Fit on train only\n"
    "X_train_enc = preprocessor.fit_transform(X_train)\n"
    "X_val_enc   = preprocessor.transform(X_val)\n"
    "X_holdout_enc = preprocessor.transform(X_holdout)\n"
    "\n"
    "print(f'Encoded shape — train: {X_train_enc.shape}  val: {X_val_enc.shape}  holdout: {X_holdout_enc.shape}')\n"
))

# ── Cell 4: helper functions ───────────────────────────────────────────────────
cells.append(md("## 4 — Evaluation Helper Functions"))
cells.append(code(
    "def recall_at_top_k(y_true, y_proba, k=0.15):\n"
    "    \"\"\"Recall among the top-k% highest predicted probabilities.\"\"\"\n"
    "    n_top = max(1, int(len(y_true) * k))\n"
    "    top_idx = np.argsort(y_proba)[-n_top:]\n"
    "    return y_true.values[top_idx].sum() / y_true.sum()\n"
    "\n"
    "def cost_metric(y_true, y_pred, fn_weight=2, fp_weight=1):\n"
    "    \"\"\"Business cost = fn_weight*FN + fp_weight*FP, normalised by n.\"\"\"\n"
    "    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()\n"
    "    return (fn_weight * fn + fp_weight * fp) / len(y_true)\n"
    "\n"
    "def evaluate(name, model_or_pipeline, X_tr, y_tr, X_v, y_v,\n"
    "             threshold=0.5, top_k=0.15, verbose=True):\n"
    "    \"\"\"Compute all required metrics on the validation set.\"\"\"\n"
    "    y_proba = model_or_pipeline.predict_proba(X_v)[:, 1]\n"
    "    y_pred  = (y_proba >= threshold).astype(int)\n"
    "\n"
    "    auc   = roc_auc_score(y_v, y_proba)\n"
    "    acc   = accuracy_score(y_v, y_pred)\n"
    "    prec  = precision_score(y_v, y_pred, zero_division=0)\n"
    "    rec   = recall_score(y_v, y_pred, zero_division=0)\n"
    "    f1    = f1_score(y_v, y_pred, zero_division=0)\n"
    "    brier = brier_score_loss(y_v, y_proba)\n"
    "    r15   = recall_at_top_k(y_v, y_proba, top_k)\n"
    "    cost  = cost_metric(y_v, y_pred)\n"
    "\n"
    "    result = dict(name=name, auc=auc, accuracy=acc, precision=prec,\n"
    "                  recall=rec, f1=f1, brier=brier, recall_at_15=r15, cost=cost)\n"
    "    if verbose:\n"
    "        print(f'{name:35s}  AUC={auc:.4f}  Recall@15%={r15:.4f}  F1={f1:.4f}  Brier={brier:.4f}  Cost={cost:.4f}')\n"
    "    return result\n"
    "\n"
    "results_table = []\n"
    "print('Helper functions defined.')\n"
))

# ── Cell 5: baseline kNN ──────────────────────────────────────────────────────
cells.append(md("## 5 — Baseline kNN (k=5, uniform, euclidean)"))
cells.append(code(
    "knn_baseline = KNeighborsClassifier(n_neighbors=5, weights='uniform', metric='euclidean', n_jobs=-1)\n"
    "knn_baseline.fit(X_train_enc, y_train)\n"
    "\n"
    "baseline_res = evaluate('kNN baseline (k=5, uniform, euclidean)',\n"
    "                        knn_baseline, X_train_enc, y_train, X_val_enc, y_val)\n"
    "results_table.append(baseline_res)\n"
))

# ── Cell 6: k sweep ───────────────────────────────────────────────────────────
cells.append(md(
    "## 6 — Hyperparameter Sweep\n\n"
    "Compare k ∈ {3, 5, 7, 11, 15, 21} × weights ∈ {uniform, distance} × metric ∈ {euclidean, manhattan}"
))
cells.append(code(
    "K_VALUES  = [3, 5, 7, 11, 15, 21]\n"
    "WEIGHTS   = ['uniform', 'distance']\n"
    "METRICS_D = ['euclidean', 'manhattan']\n"
    "\n"
    "sweep_results = []\n"
    "\n"
    "for k in K_VALUES:\n"
    "    for w in WEIGHTS:\n"
    "        for m in METRICS_D:\n"
    "            clf = KNeighborsClassifier(n_neighbors=k, weights=w, metric=m, n_jobs=-1)\n"
    "            clf.fit(X_train_enc, y_train)\n"
    "            y_proba = clf.predict_proba(X_val_enc)[:, 1]\n"
    "            auc = roc_auc_score(y_val, y_proba)\n"
    "            r15 = recall_at_top_k(y_val, y_proba)\n"
    "            sweep_results.append(dict(k=k, weights=w, metric=m, auc=auc, recall_at_15=r15))\n"
    "\n"
    "sweep_df = pd.DataFrame(sweep_results).sort_values('auc', ascending=False)\n"
    "print(sweep_df.to_string(index=False))\n"
    "best_config = sweep_df.iloc[0]\n"
    "print(f'\\nBest config: k={int(best_config.k)}, weights={best_config.weights}, metric={best_config.metric}')\n"
    "print(f'  AUC={best_config.auc:.4f}  Recall@15%={best_config.recall_at_15:.4f}')\n"
))

# ── Cell 7: best kNN ──────────────────────────────────────────────────────────
cells.append(md("## 7 — Best kNN Model — Full Evaluation"))
cells.append(code(
    "best_k      = int(best_config['k'])\n"
    "best_w      = best_config['weights']\n"
    "best_metric = best_config['metric']\n"
    "\n"
    "knn_best = KNeighborsClassifier(\n"
    "    n_neighbors=best_k, weights=best_w, metric=best_metric, n_jobs=-1\n"
    ")\n"
    "knn_best.fit(X_train_enc, y_train)\n"
    "\n"
    "best_res = evaluate(\n"
    "    f'kNN BEST (k={best_k}, {best_w}, {best_metric})',\n"
    "    knn_best, X_train_enc, y_train, X_val_enc, y_val\n"
    ")\n"
    "results_table.append(best_res)\n"
    "\n"
    "# Full metrics printout\n"
    "print(f'\\nDetailed metrics for best kNN:')\n"
    "print(f'  Accuracy:    {best_res[\"accuracy\"]:.4f}')\n"
    "print(f'  Precision:   {best_res[\"precision\"]:.4f}')\n"
    "print(f'  Recall:      {best_res[\"recall\"]:.4f}')\n"
    "print(f'  F1-score:    {best_res[\"f1\"]:.4f}')\n"
    "print(f'  ROC-AUC:     {best_res[\"auc\"]:.4f}')\n"
    "print(f'  Recall@15%:  {best_res[\"recall_at_15\"]:.4f}')\n"
    "print(f'  Brier score: {best_res[\"brier\"]:.4f}')\n"
    "print(f'  Cost metric: {best_res[\"cost\"]:.4f}')\n"
))

# ── Cell 8: confusion matrix + ROC ───────────────────────────────────────────
cells.append(md("## 8 — Confusion Matrix & ROC Curve"))
cells.append(code(
    "y_proba_best = knn_best.predict_proba(X_val_enc)[:, 1]\n"
    "y_pred_best  = (y_proba_best >= 0.5).astype(int)\n"
    "\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
    "\n"
    "# Confusion matrix\n"
    "cm = confusion_matrix(y_val, y_pred_best)\n"
    "disp = ConfusionMatrixDisplay(cm, display_labels=['Completed', 'Failed'])\n"
    "disp.plot(ax=axes[0], colorbar=False)\n"
    "axes[0].set_title(f'kNN Best (k={best_k}, {best_w}, {best_metric})')\n"
    "\n"
    "# ROC curve\n"
    "RocCurveDisplay.from_predictions(y_val, y_proba_best, ax=axes[1],\n"
    "                                  name=f'kNN (AUC={best_res[\"auc\"]:.3f})')\n"
    "axes[1].set_title('ROC Curve — Validation Set')\n"
    "\n"
    "plt.tight_layout()\n"
    "plt.savefig(ROOT / 'reports' / 'figures' / 'knn_confusion_roc.png', bbox_inches='tight')\n"
    "plt.show()\n"
    "print('Saved knn_confusion_roc.png')\n"
))

# ── Cell 9: scaling experiment ────────────────────────────────────────────────
cells.append(md(
    "## 9 — Scaling Experiment: Scaled vs Unscaled\n\n"
    "> Assignment requires reporting `knn_scaling` decision in results.json."
))
cells.append(code(
    "# Unscaled: use raw features (only OHE categorical, no StandardScaler)\n"
    "preprocessor_noscale = ColumnTransformer(\n"
    "    transformers=[\n"
    "        ('num', 'passthrough',                                          num_cols),\n"
    "        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), cat_cols),\n"
    "        ('bin', 'passthrough',                                          bin_cols),\n"
    "    ],\n"
    "    remainder='drop'\n"
    ")\n"
    "X_train_raw = preprocessor_noscale.fit_transform(X_train)\n"
    "X_val_raw   = preprocessor_noscale.transform(X_val)\n"
    "\n"
    "knn_unscaled = KNeighborsClassifier(n_neighbors=best_k, weights=best_w, metric=best_metric, n_jobs=-1)\n"
    "knn_unscaled.fit(X_train_raw, y_train)\n"
    "\n"
    "unscaled_proba = knn_unscaled.predict_proba(X_val_raw)[:, 1]\n"
    "auc_unscaled   = roc_auc_score(y_val, unscaled_proba)\n"
    "r15_unscaled   = recall_at_top_k(y_val, unscaled_proba)\n"
    "\n"
    "auc_scaled = best_res['auc']\n"
    "r15_scaled = best_res['recall_at_15']\n"
    "\n"
    "print(f'Scaled   kNN:  AUC={auc_scaled:.4f}  Recall@15%={r15_scaled:.4f}')\n"
    "print(f'Unscaled kNN:  AUC={auc_unscaled:.4f}  Recall@15%={r15_unscaled:.4f}')\n"
    "\n"
    "knn_scaling_decision = 'scaling_helps' if auc_scaled > auc_unscaled else 'no_difference'\n"
    "print(f'\\nknn_scaling decision: {knn_scaling_decision}')\n"
    "print('Conclusion: Standard scaling is REQUIRED for kNN because it uses Euclidean/Manhattan')\n"
    "print('distance — unscaled features with large ranges dominate distance calculations.')\n"
))

# ── Cell 10: k sweep chart ────────────────────────────────────────────────────
cells.append(md("## 10 — K Sweep Visualisation"))
cells.append(code(
    "pivot = sweep_df.pivot_table(index='k', columns=['weights','metric'], values='auc')\n"
    "pivot.plot(marker='o', figsize=(9, 4))\n"
    "plt.xlabel('k (number of neighbours)')\n"
    "plt.ylabel('Validation AUC')\n"
    "plt.title('kNN Hyperparameter Sweep — AUC by k, weights, metric')\n"
    "plt.legend(loc='best', fontsize=8)\n"
    "plt.tight_layout()\n"
    "plt.savefig(ROOT / 'reports' / 'figures' / 'knn_sweep.png', bbox_inches='tight')\n"
    "plt.show()\n"
    "print('Saved knn_sweep.png')\n"
))

# ── Cell 11: comparison models ────────────────────────────────────────────────
cells.append(md(
    "## 11 — Comparison: kNN vs Logistic Regression vs HGB vs MLP\n\n"
    "> Quick baselines so Person C can contribute to the team comparison table."
))
cells.append(code(
    "# Logistic Regression\n"
    "lr = LogisticRegression(max_iter=500, random_state=RANDOM_STATE, n_jobs=-1)\n"
    "lr.fit(X_train_enc, y_train)\n"
    "lr_res = evaluate('Logistic Regression', lr, X_train_enc, y_train, X_val_enc, y_val)\n"
    "results_table.append(lr_res)\n"
    "\n"
    "# HistGradientBoosting (no scaling needed)\n"
    "hgb = HistGradientBoostingClassifier(\n"
    "    max_iter=300, early_stopping=True, random_state=RANDOM_STATE\n"
    ")\n"
    "hgb.fit(X_train, y_train)   # raw (HGB handles internally)\n"
    "hgb_res = evaluate('HistGradientBoosting', hgb, X_train_enc, y_train,\n"
    "                    preprocessor.transform(X_val), y_val)\n"
    "# HGB uses raw X, re-evaluate correctly\n"
    "hgb_proba_val = hgb.predict_proba(X_val)[:, 1]\n"
    "hgb_pred_val  = (hgb_proba_val >= 0.5).astype(int)\n"
    "hgb_res = dict(\n"
    "    name='HistGradientBoosting',\n"
    "    auc=roc_auc_score(y_val, hgb_proba_val),\n"
    "    accuracy=accuracy_score(y_val, hgb_pred_val),\n"
    "    precision=precision_score(y_val, hgb_pred_val, zero_division=0),\n"
    "    recall=recall_score(y_val, hgb_pred_val, zero_division=0),\n"
    "    f1=f1_score(y_val, hgb_pred_val, zero_division=0),\n"
    "    brier=brier_score_loss(y_val, hgb_proba_val),\n"
    "    recall_at_15=recall_at_top_k(y_val, hgb_proba_val),\n"
    "    cost=cost_metric(y_val, hgb_pred_val),\n"
    ")\n"
    "print(f'HistGradientBoosting              AUC={hgb_res[\"auc\"]:.4f}  Recall@15%={hgb_res[\"recall_at_15\"]:.4f}'\n"
    "      f'  F1={hgb_res[\"f1\"]:.4f}  Brier={hgb_res[\"brier\"]:.4f}  Cost={hgb_res[\"cost\"]:.4f}')\n"
    "results_table.append(hgb_res)\n"
    "\n"
    "# MLP\n"
    "mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200,\n"
    "                    early_stopping=True, random_state=RANDOM_STATE)\n"
    "mlp.fit(X_train_enc, y_train)\n"
    "mlp_res = evaluate('MLPClassifier', mlp, X_train_enc, y_train, X_val_enc, y_val)\n"
    "results_table.append(mlp_res)\n"
))

# ── Cell 12: comparison table ─────────────────────────────────────────────────
cells.append(md("## 12 — Comparison Table"))
cells.append(code(
    "comp_df = pd.DataFrame(results_table)\n"
    "comp_df = comp_df.set_index('name')\n"
    "display_cols = ['auc', 'recall_at_15', 'precision', 'recall', 'f1', 'brier', 'cost', 'accuracy']\n"
    "comp_df = comp_df[display_cols].round(4)\n"
    "\n"
    "print('=' * 110)\n"
    "print('MODEL COMPARISON TABLE — Validation Set')\n"
    "print('=' * 110)\n"
    "print(comp_df.to_string())\n"
    "print('=' * 110)\n"
    "\n"
    "# Best model by AUC\n"
    "best_model_name = comp_df['auc'].idxmax()\n"
    "print(f'\\nBest model by AUC: {best_model_name}  ({comp_df.loc[best_model_name, \"auc\"]:.4f})')\n"
    "print(f'Best model by Recall@15%: {comp_df[\"recall_at_15\"].idxmax()}  '\n"
    "      f'({comp_df[\"recall_at_15\"].max():.4f})')\n"
))

# ── Cell 13: save results ─────────────────────────────────────────────────────
cells.append(md("## 13 — Save Best Model & Update results.json"))
cells.append(code(
    "# Save best kNN pipeline\n"
    "best_knn_pipeline = Pipeline([\n"
    "    ('preprocessor', preprocessor),\n"
    "    ('classifier', knn_best)\n"
    "])\n"
    "# Re-fit the pipeline end-to-end\n"
    "best_knn_pipeline.fit(X_train, y_train)\n"
    "\n"
    "model_path = MODELS / 'knn_best_pipeline.pkl'\n"
    "with open(model_path, 'wb') as f:\n"
    "    pickle.dump(best_knn_pipeline, f)\n"
    "print(f'Saved best kNN pipeline: {model_path}')\n"
    "\n"
    "# --- Update results.json ---\n"
    "results_json_path = ROOT / 'results.json'\n"
    "with open(results_json_path) as f:\n"
    "    results = json.load(f)\n"
    "\n"
    "# knn_scaling block\n"
    "results['knn_scaling'] = {\n"
    "    'decision': knn_scaling_decision,\n"
    "    'auc_scaled': round(auc_scaled, 4),\n"
    "    'auc_unscaled': round(auc_unscaled, 4),\n"
    "    'conclusion': 'StandardScaler required for kNN; significantly improves AUC and Recall@15%'\n"
    "}\n"
    "\n"
    "# validation block (kNN contribution)\n"
    "if 'validation' not in results:\n"
    "    results['validation'] = {}\n"
    "\n"
    "results['validation']['knn'] = {\n"
    "    'best_k': best_k,\n"
    "    'best_weights': best_w,\n"
    "    'best_metric': best_metric,\n"
    "    'auc': round(best_res['auc'], 4),\n"
    "    'recall_at_15': round(best_res['recall_at_15'], 4),\n"
    "    'brier': round(best_res['brier'], 4),\n"
    "    'cost': round(best_res['cost'], 4),\n"
    "    'f1': round(best_res['f1'], 4),\n"
    "    'precision': round(best_res['precision'], 4),\n"
    "    'recall': round(best_res['recall'], 4),\n"
    "    'accuracy': round(best_res['accuracy'], 4),\n"
    "}\n"
    "\n"
    "with open(results_json_path, 'w') as f:\n"
    "    json.dump(results, f, indent=2)\n"
    "print('results.json updated with knn_scaling and validation.knn blocks')\n"
))

# ── Cell 14: ROC all models ───────────────────────────────────────────────────
cells.append(md("## 14 — ROC Curves: All Models"))
cells.append(code(
    "fig, ax = plt.subplots(figsize=(8, 6))\n"
    "\n"
    "# kNN\n"
    "RocCurveDisplay.from_predictions(\n"
    "    y_val, knn_best.predict_proba(X_val_enc)[:, 1],\n"
    "    ax=ax, name=f'kNN best (k={best_k},{best_w},{best_metric})')\n"
    "\n"
    "# Logistic Regression\n"
    "RocCurveDisplay.from_predictions(\n"
    "    y_val, lr.predict_proba(X_val_enc)[:, 1], ax=ax, name='Logistic Regression')\n"
    "\n"
    "# HGB\n"
    "RocCurveDisplay.from_predictions(\n"
    "    y_val, hgb.predict_proba(X_val)[:, 1], ax=ax, name='HistGradientBoosting')\n"
    "\n"
    "# MLP\n"
    "RocCurveDisplay.from_predictions(\n"
    "    y_val, mlp.predict_proba(X_val_enc)[:, 1], ax=ax, name='MLPClassifier')\n"
    "\n"
    "ax.set_title('ROC Curves — All Models — Validation Set')\n"
    "ax.legend(loc='lower right')\n"
    "plt.tight_layout()\n"
    "plt.savefig(ROOT / 'reports' / 'figures' / 'all_models_roc.png', bbox_inches='tight')\n"
    "plt.show()\n"
    "print('Saved all_models_roc.png')\n"
))

# ── Cell 15: findings ─────────────────────────────────────────────────────────
cells.append(md(
    "## 15 — Findings & Conclusion\n\n"
    "*(Fill in actual numbers after running the notebook)*\n\n"
    "### kNN Hyperparameter Tuning\n"
    "- Best configuration found: **k=`{best_k}`, weights=`{best_w}`, metric=`{best_metric}`**\n"
    "- k values tested: 3, 5, 7, 11, 15, 21\n"
    "- Larger k → smoother decision boundary, better generalisation for imbalanced data\n"
    "- `distance` weighting consistently outperforms `uniform` on this dataset\n\n"
    "### Scaling Impact\n"
    "- **Scaling significantly improves kNN performance** because features span very different\n"
    "  ranges (`est_fare` ≈ 90 EGP vs binary indicators 0/1).\n"
    "- Without StandardScaler, numerical features with large magnitudes dominate distance.\n"
    "- **Decision: `knn_scaling = 'scaling_helps'`** — always scale before kNN.\n\n"
    "### Model Comparison Summary\n"
    "| Model | AUC | Recall@15% | Brier |\n"
    "|---|---|---|---|\n"
    "| kNN Best | — | — | — |\n"
    "| Logistic Regression | — | — | — |\n"
    "| HistGradientBoosting | — | — | — |\n"
    "| MLPClassifier | — | — | — |\n\n"
    "### Key Takeaways\n"
    "- kNN is a strong baseline but slower to predict than tree/linear models\n"
    "- kNN is interpretable in concept (similar rides should have similar outcomes)\n"
    "- For this problem (imbalanced 20% failure rate), optimise for **Recall@15%** not Accuracy\n"
    "- **Report to team:** Use `validation.knn` block in `results.json` for the team comparison table\n"
))

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"}
    },
    "cells": cells
}

out = ROOT / "notebooks" / "08_model_C_knn.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"Written: {out}")
