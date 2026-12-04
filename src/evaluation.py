"""
CairoGo — Shared Model Evaluation Metrics
Phase 2.3 / 2.4 — Used by all team members (A, B, C, D).

Metrics matching RESULTS_SCHEMA.md and LOCAL_K_NOTES.md:
  - ROC AUC
  - Recall@15% (top-k% highest predicted probabilities)
  - Brier Score
  - Cost Metric: (4 * FN + FP) / n
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def top_k_predictions(y_proba: np.ndarray, k: float = 0.15) -> np.ndarray:
    """Return binary predictions selecting the top-k fraction of requests by p_fail.

    Uses exact count floor(k * n) with deterministic tie-breaking by descending
    probability so capacity constraints are strictly satisfied.
    """
    probs = np.asarray(y_proba, dtype=float)
    n = len(probs)
    n_select = int(np.floor(k * n))
    y_pred = np.zeros(n, dtype=int)
    if n_select <= 0 or n == 0:
        return y_pred
    top_idx = np.argsort(-probs, kind="mergesort")[:n_select]
    y_pred[top_idx] = 1
    return y_pred


def recall_at_top_k(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    k: float = 0.15,
) -> float:
    """Recall among the top-k fraction of requests with highest predicted failure probability."""
    yt = np.asarray(y_true, dtype=int)
    yp = top_k_predictions(y_proba, k=k)
    positives = int((yt == 1).sum())
    if positives == 0:
        return 0.0
    tp = int(((yp == 1) & (yt == 1)).sum())
    return float(tp / positives)


def cost_metric(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: Optional[float] = 0.2,
    top_k: Optional[float] = None,
) -> float:
    """Compute business cost per request: (4 * FN + FP) / n.

    By default uses probability threshold 0.2 (matching LOCAL_K_NOTES.md).
    If `top_k` is provided (e.g., 0.15), evaluates at the top-k% selection cutoff instead.
    """
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_proba, dtype=float)
    n = len(yt)
    if n == 0:
        return 0.0

    if top_k is not None:
        yp = top_k_predictions(probs, k=top_k)
    else:
        cutoff = 0.2 if threshold is None else float(threshold)
        yp = (probs >= cutoff).astype(int)

    fn = int(((yp == 0) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    return float((4 * fn + fp) / n)


def evaluate_binary_model(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    top_k: float = 0.15,
    cost_threshold: float = 0.2,
) -> Dict[str, float]:
    """Return rounded dict of {auc, recall_at_15, brier, cost} for results.json."""
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_proba, dtype=float)
    return {
        "auc": round(float(roc_auc_score(yt, probs)), 4),
        "recall_at_15": round(recall_at_top_k(yt, probs, k=top_k), 4),
        "brier": round(float(brier_score_loss(yt, probs)), 4),
        "cost": round(cost_metric(yt, probs, threshold=cost_threshold), 4),
    }
