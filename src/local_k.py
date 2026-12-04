"""
CairoGo — Simplified Local-k Research Module (Task 5)
Author: Rawda Raafat Ramadan (Person D — Student ID: 20231067)

Implements the simplified adaptive Local-k algorithm (from LOCAL_K_NOTES.md /
Li et al., 2026) from scratch on top of exact nearest-neighbor search:
  1. On scaled training features (fit strictly on train), find each point's
     nearest training neighbors excluding itself.
  2. For each training point i, choose k_i from a small grid by minimizing
     leave-one-out (LOO) squared prediction error averaged over i's local
     neighborhood of m nearest training points.
  3. Store each training point's smoothed consensus label:
        c_i = (2 * y_i + sum_{j in N_{k_i}(i)} y_j) / (2 + k_i)
  4. Predict a query point x by averaging the consensus labels c_i of its
     r = 3 nearest training points.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_corrections import fix_zone_names
from src.evaluation import cost_metric, evaluate_binary_model
from src.feature_pipeline import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    NUMERICAL_COLS,
    TARGET_COL,
    apply_joins,
    apply_missing_imputation,
    drop_leakage,
    engineer_features,
    frequency_encode_zones,
)
from src.unit_shift_cleaning import UnitShiftAndConfounderCleaner

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

DEFAULT_K_GRID: Tuple[int, ...] = (3, 7, 15, 25)
DEFAULT_FORWARD_SPLITS: List[Tuple[str, str]] = [
    ("2026-07-01", "2026-07-15"),
    ("2026-07-15", "2026-07-29"),
    ("2026-07-29", "2026-08-12"),
    ("2026-08-12", "2026-08-31"),
    ("2026-08-31", "2026-09-14"),
]


class LocalKClassifier:
    """Adaptive Local-k nearest-neighbor probability estimator."""

    def __init__(
        self,
        k_grid: Sequence[int] = DEFAULT_K_GRID,
        neighborhood_size: int = 15,
        n_query_neighbors: int = 3,
        metric: str = "manhattan",
        n_jobs: int = -1,
    ) -> None:
        if not k_grid:
            raise ValueError("k_grid must contain at least one positive integer.")
        sorted_grid = sorted({int(k) for k in k_grid})
        if sorted_grid[0] < 1:
            raise ValueError("All k values in k_grid must be >= 1.")
        if neighborhood_size < 1:
            raise ValueError("neighborhood_size must be >= 1.")
        if n_query_neighbors < 1:
            raise ValueError("n_query_neighbors must be >= 1.")

        self.k_grid: Tuple[int, ...] = tuple(sorted_grid)
        self.neighborhood_size: int = int(neighborhood_size)
        self.n_query_neighbors: int = int(n_query_neighbors)
        self.metric: str = metric
        self.n_jobs: int = int(n_jobs)

        self.fitted_: bool = False
        self.k_selected_: np.ndarray = np.array([], dtype=int)
        self.consensus_labels_: np.ndarray = np.array([], dtype=float)
        self.best_fixed_k_: int = self.k_grid[-1]
        self.train_loo_brier_: Dict[int, float] = {}
        self._nn: Optional[NearestNeighbors] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LocalKClassifier":
        """Fit local k_i values and consensus labels strictly on training data."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()

        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
        if len(X_arr) != len(y_arr):
            raise ValueError(f"Mismatched lengths: X={len(X_arr)}, y={len(y_arr)}.")
        n_train = len(X_arr)
        if n_train < 2:
            raise ValueError("At least 2 training samples are required.")

        effective_grid = [k for k in self.k_grid if k < n_train]
        if not effective_grid:
            effective_grid = [n_train - 1]
        self._effective_grid = tuple(effective_grid)

        max_k = max(self._effective_grid)
        m_nb = min(self.neighborhood_size, n_train - 1)
        n_search = min(max(max_k, m_nb) + 1, n_train)

        self._nn = NearestNeighbors(
            n_neighbors=n_search,
            metric=self.metric,
            n_jobs=self.n_jobs,
        ).fit(X_arr)

        _, raw_idx = self._nn.kneighbors(X_arr, n_neighbors=n_search)
        # Exclude self; if duplicates exist at distance 0, ensure self index is removed
        row_ids = np.arange(n_train)[:, None]
        # Fast path when self is first column (true for distinct distances); fallback per row otherwise
        if np.array_equal(raw_idx[:, 0], np.arange(n_train)):
            nb_idx = raw_idx[:, 1:]
        else:
            nb_idx = np.empty((n_train, n_search - 1), dtype=int)
            for i in range(n_train):
                filtered = raw_idx[i][raw_idx[i] != i]
                nb_idx[i] = filtered[: n_search - 1]

        nb_y = y_arr[nb_idx]
        loo_err_by_k: Dict[int, np.ndarray] = {}
        self.train_loo_brier_ = {}
        for k in self._effective_grid:
            p_loo = nb_y[:, :k].mean(axis=1)
            err = (p_loo - y_arr) ** 2
            loo_err_by_k[k] = err
            self.train_loo_brier_[k] = float(err.mean())

        # Select global fixed-k strictly from train LOO error
        self.best_fixed_k_ = min(self._effective_grid, key=lambda k: self.train_loo_brier_[k])

        # Local neighborhood LOO error for each training point i over its m_nb neighbors
        local_neighbors = nb_idx[:, :m_nb]
        err_matrix = np.column_stack(
            [loo_err_by_k[k][local_neighbors].mean(axis=1) for k in self._effective_grid]
        )
        best_idx = np.argmin(err_matrix, axis=1)
        self.k_selected_ = np.array([self._effective_grid[j] for j in best_idx], dtype=int)

        # Consensus label: c_i = (2 * y_i + sum of k_i neighbors' y) / (2 + k_i)
        cum_y = np.cumsum(nb_y, axis=1)
        sum_k_neighbors = cum_y[np.arange(n_train), self.k_selected_ - 1]
        self.consensus_labels_ = (2.0 * y_arr + sum_k_neighbors) / (2.0 + self.k_selected_)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict failure probabilities by averaging consensus labels of r nearest train points."""
        if not self.fitted_ or self._nn is None:
            raise ValueError("LocalKClassifier must be fitted before predict_proba().")

        X_arr = np.asarray(X, dtype=float)
        r = min(self.n_query_neighbors, len(self.consensus_labels_))
        _, q_idx = self._nn.kneighbors(X_arr, n_neighbors=r)
        p1 = np.clip(self.consensus_labels_[q_idx].mean(axis=1), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.2) -> np.ndarray:
        """Return binary predictions at the given probability threshold."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= float(threshold)).astype(int)


def prepare_chronological_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    driv_df: pd.DataFrame,
    zones_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Build train-only scaled/OHE feature matrices matching Task 3's kNN pipeline."""
    tr = drop_leakage(fix_zone_names(train_df, zones_df))
    va = drop_leakage(fix_zone_names(val_df, zones_df))

    unit_cleaner = UnitShiftAndConfounderCleaner().fit(tr)
    tr = unit_cleaner.transform(tr, add_temporal=False)
    va = unit_cleaner.transform(va, add_temporal=False)

    tr = engineer_features(apply_joins(tr, cust_df, driv_df, zones_df))
    va = engineer_features(apply_joins(va, cust_df, driv_df, zones_df))

    rating_median = float(tr["rating_avg"].median())
    tr = apply_missing_imputation(tr, rating_median)
    va = apply_missing_imputation(va, rating_median)

    tr, va, _ = frequency_encode_zones(tr, va)

    num_cols = [c for c in NUMERICAL_COLS if c in tr.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in tr.columns]
    bin_cols = [c for c in BINARY_COLS if c in tr.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cat_cols),
            ("bin", "passthrough", bin_cols),
        ],
        remainder="drop",
    )

    X_tr = preprocessor.fit_transform(tr)
    X_va = preprocessor.transform(va)
    y_tr = tr[TARGET_COL].to_numpy(dtype=int)
    y_va = va[TARGET_COL].to_numpy(dtype=int)
    return X_tr, y_tr, X_va, y_va, tr, va


def mean_k_by_zone(k_selected: np.ndarray, zone_types: Iterable[Any]) -> Dict[str, float]:
    """Compute rounded mean selected k_i per pickup_zone_type."""
    df = pd.DataFrame({"zone_type": pd.Series(list(zone_types)).astype(str), "k_i": np.asarray(k_selected, dtype=float)})
    grouped = df.groupby("zone_type")["k_i"].mean().sort_index()
    return {str(k): round(float(v), 4) for k, v in grouped.items()}


def determine_claim(delta_cost_mean: float, delta_cost_std: float) -> str:
    """Apply the 2-standard-deviation rule: lower cost is better."""
    if delta_cost_mean < -2.0 * delta_cost_std:
        return "improves"
    if delta_cost_mean > 2.0 * delta_cost_std:
        return "worse"
    return "no difference"


def evaluate_forward_resamples(
    trips_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    driv_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    splits: Sequence[Tuple[str, str]] = DEFAULT_FORWARD_SPLITS,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    neighborhood_size: int = 15,
    n_query_neighbors: int = 3,
    metric: str = "manhattan",
    cost_threshold: float = 0.2,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compare Local-k against train-tuned fixed-k across forward-in-time resamples."""
    all_df = (
        pd.concat([trips_df, recent_df], ignore_index=True)
        .sort_values("request_ts")
        .reset_index(drop=True)
    )
    all_df["request_ts"] = pd.to_datetime(all_df["request_ts"], errors="coerce")

    rows: List[Dict[str, Any]] = []
    for idx, (va_start, va_end) in enumerate(splits, start=1):
        t_start = pd.Timestamp(va_start)
        t_end = pd.Timestamp(va_end)
        tr_slice = all_df[all_df["request_ts"] < t_start].copy()
        va_slice = all_df[(all_df["request_ts"] >= t_start) & (all_df["request_ts"] < t_end)].copy()

        X_tr, y_tr, X_va, y_va, _, _ = prepare_chronological_features(
            tr_slice, va_slice, cust_df, driv_df, zones_df
        )

        lk = LocalKClassifier(
            k_grid=k_grid,
            neighborhood_size=neighborhood_size,
            n_query_neighbors=n_query_neighbors,
            metric=metric,
        ).fit(X_tr, y_tr)
        p_local = lk.predict_proba(X_va)[:, 1]
        m_local = evaluate_binary_model(y_va, p_local, top_k=0.15, cost_threshold=cost_threshold)

        fixed_knn = KNeighborsClassifier(n_neighbors=lk.best_fixed_k_, metric=metric, n_jobs=-1).fit(X_tr, y_tr)
        p_fixed = fixed_knn.predict_proba(X_va)[:, 1]
        c_fixed = cost_metric(y_va, p_fixed, threshold=cost_threshold)

        rows.append(
            {
                "resample": idx,
                "val_start": va_start,
                "val_end": va_end,
                "n_train": int(len(tr_slice)),
                "n_val": int(len(va_slice)),
                "best_fixed_k": int(lk.best_fixed_k_),
                "cost_local": round(float(m_local["cost"]), 4),
                "cost_fixed": round(float(c_fixed), 4),
                "delta_cost": round(float(m_local["cost"] - c_fixed), 4),
                "auc_local": m_local["auc"],
                "recall_at_15_local": m_local["recall_at_15"],
            }
        )

    res_df = pd.DataFrame(rows)
    deltas = res_df["cost_local"].to_numpy(dtype=float) - res_df["cost_fixed"].to_numpy(dtype=float)
    mean_d = float(np.mean(deltas))
    std_d = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    summary = {
        "n_resamples": int(len(res_df)),
        "delta_cost_mean": round(mean_d, 4),
        "delta_cost_std": round(std_d, 4),
        "claim": determine_claim(mean_d, std_d),
    }
    return res_df, summary
