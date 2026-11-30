import json, pathlib

ROOT = pathlib.Path(r"c:\Users\H P\cairogo-ride-failure-prediction")
nb_path = ROOT / "notebooks" / "08_model_C_knn.ipynb"

with open(nb_path, encoding="utf-8") as f:
    nb = json.load(f)

# Cell 22: Comparison models
nb["cells"][22]["source"] = [
    "# Logistic Regression\n",
    "lr = LogisticRegression(max_iter=500, random_state=RANDOM_STATE)\n",
    "lr.fit(X_train_enc, y_train)\n",
    "lr_res = evaluate('Logistic Regression', lr, X_train_enc, y_train, X_val_enc, y_val)\n",
    "results_table.append(lr_res)\n",
    "\n",
    "# HistGradientBoosting — use OHE-encoded X (same as LR/kNN for fair comparison here)\n",
    "# Note: HGB's own notebook (08_model_B_hgb.ipynb) uses OrdinalEncoder for better performance\n",
    "hgb = HistGradientBoostingClassifier(\n",
    "    max_iter=300, early_stopping=True, random_state=RANDOM_STATE\n",
    ")\n",
    "hgb.fit(X_train_enc, y_train)\n",
    "\n",
    "hgb_proba_val = hgb.predict_proba(X_val_enc)[:, 1]\n",
    "hgb_pred_val  = (hgb_proba_val >= 0.5).astype(int)\n",
    "hgb_res = dict(\n",
    "    name='HistGradientBoosting',\n",
    "    auc=roc_auc_score(y_val, hgb_proba_val),\n",
    "    accuracy=accuracy_score(y_val, hgb_pred_val),\n",
    "    precision=precision_score(y_val, hgb_pred_val, zero_division=0),\n",
    "    recall=recall_score(y_val, hgb_pred_val, zero_division=0),\n",
    "    f1=f1_score(y_val, hgb_pred_val, zero_division=0),\n",
    "    brier=brier_score_loss(y_val, hgb_proba_val),\n",
    "    recall_at_15=recall_at_top_k(y_val, hgb_proba_val),\n",
    "    cost=cost_metric(y_val, hgb_pred_val),\n",
    ")\n",
    "print(f'HistGradientBoosting              AUC={hgb_res[\"auc\"]:.4f}  Recall@15%={hgb_res[\"recall_at_15\"]:.4f}'\n",
    "      f'  F1={hgb_res[\"f1\"]:.4f}  Brier={hgb_res[\"brier\"]:.4f}  Cost={hgb_res[\"cost\"]:.4f}')\n",
    "results_table.append(hgb_res)\n",
    "\n",
    "# MLP\n",
    "mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200,\n",
    "                    early_stopping=True, random_state=RANDOM_STATE)\n",
    "mlp.fit(X_train_enc, y_train)\n",
    "mlp_res = evaluate('MLPClassifier', mlp, X_train_enc, y_train, X_val_enc, y_val)\n",
    "results_table.append(mlp_res)\n"
]

# Cell 28: ROC curves
nb["cells"][28]["source"] = [
    "fig, ax = plt.subplots(figsize=(8, 6))\n",
    "\n",
    "# kNN\n",
    "RocCurveDisplay.from_predictions(\n",
    "    y_val, knn_best.predict_proba(X_val_enc)[:, 1],\n",
    "    ax=ax, name=f'kNN best (k={best_k},{best_w},{best_metric})')\n",
    "\n",
    "# Logistic Regression\n",
    "RocCurveDisplay.from_predictions(\n",
    "    y_val, lr.predict_proba(X_val_enc)[:, 1], ax=ax, name='Logistic Regression')\n",
    "\n",
    "# HGB — uses encoded X in this comparison notebook\n",
    "RocCurveDisplay.from_predictions(\n",
    "    y_val, hgb.predict_proba(X_val_enc)[:, 1], ax=ax, name='HistGradientBoosting')\n",
    "\n",
    "# MLP\n",
    "RocCurveDisplay.from_predictions(\n",
    "    y_val, mlp.predict_proba(X_val_enc)[:, 1], ax=ax, name='MLPClassifier')\n",
    "\n",
    "ax.set_title('ROC Curves — All Models — Validation Set')\n",
    "ax.legend(loc='lower right')\n",
    "plt.tight_layout()\n",
    "plt.savefig(ROOT / 'reports' / 'figures' / 'all_models_roc.png', bbox_inches='tight')\n",
    "plt.show()\n",
    "print('Saved all_models_roc.png')\n"
]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook patched successfully!")
