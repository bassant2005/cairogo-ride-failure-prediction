"""
CairoGo — Customer Segmentation Module (Task 4)
Author: Rawda Raafat Ramadan (Person D — Student ID: 20231067)

Builds customer-level behavioral profiles strictly from `trips.csv`, scales
features with StandardScaler, evaluates K-means across k in [2, 10] with
silhouette and multi-seed Adjusted Rand Index (ARI) stability checks, and
produces `segments.csv` (customer_id, cluster) plus interpretable summaries.
"""

from __future__ import annotations

import os
from itertools import combinations
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

SEGMENT_FEATURES: List[str] = [
    "log_trips",
    "mean_fare",
    "night_share",
    "cash_share",
]

NIGHT_HOURS: Tuple[int, ...] = (23, 0, 1, 2, 3, 4)


def build_customer_profiles(trips_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate historical ride requests in trips.csv into one row per customer.

    Parameters
    ----------
    trips_df : pd.DataFrame
        Historical training trips (`trips.csv`) with columns:
        `trip_id`, `customer_id`, `request_ts`, `est_fare`, `distance_km`,
        `payment_method`, `service_level`, `request_failed`.

    Returns
    -------
    pd.DataFrame
        Sorted by `customer_id`, containing behavioral features and
        descriptive columns for cluster profiling.
    """
    required = {
        "trip_id",
        "customer_id",
        "request_ts",
        "est_fare",
        "distance_km",
        "payment_method",
        "service_level",
        "request_failed",
    }
    missing = required - set(trips_df.columns)
    if missing:
        raise ValueError(f"trips_df missing required columns: {sorted(missing)}")
    if len(trips_df) == 0:
        raise ValueError("Cannot build customer profiles from an empty DataFrame.")

    work = trips_df.copy()
    work["request_ts"] = pd.to_datetime(work["request_ts"], errors="coerce")
    hours = work["request_ts"].dt.hour
    work["_is_night"] = hours.isin(NIGHT_HOURS).astype(float)
    work["_is_cash"] = (work["payment_method"] == "cash").astype(float)
    work["_is_premium"] = (work["service_level"] == "premium").astype(float)

    profiles = (
        work.groupby("customer_id", as_index=False)
        .agg(
            n_trips=("trip_id", "count"),
            fail_rate=("request_failed", "mean"),
            mean_fare=("est_fare", "mean"),
            mean_distance=("distance_km", "mean"),
            night_share=("_is_night", "mean"),
            cash_share=("_is_cash", "mean"),
            premium_share=("_is_premium", "mean"),
        )
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    profiles["customer_id"] = profiles["customer_id"].astype(int)
    profiles["log_trips"] = np.log1p(profiles["n_trips"].astype(float))
    return profiles


def compute_stability_ari(
    X_scaled: np.ndarray,
    n_clusters: int,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_init: int = 10,
) -> float:
    """Compute mean pairwise Adjusted Rand Index across multiple K-means seeds."""
    if len(seeds) < 2:
        raise ValueError("At least 2 seeds are required to compute pairwise ARI stability.")

    label_sets = [
        KMeans(n_clusters=n_clusters, n_init=n_init, random_state=int(seed)).fit_predict(X_scaled)
        for seed in seeds
    ]
    aris = [
        adjusted_rand_score(label_sets[i], label_sets[j])
        for i, j in combinations(range(len(label_sets)), 2)
    ]
    return float(np.mean(aris))


def sweep_kmeans(
    profiles_df: pd.DataFrame,
    features: Sequence[str] = SEGMENT_FEATURES,
    k_range: Iterable[int] = range(2, 11),
    random_state: int = 42,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_init: int = 10,
) -> pd.DataFrame:
    """Evaluate K-means for k in k_range on scaled customer features."""
    missing = [f for f in features if f not in profiles_df.columns]
    if missing:
        raise ValueError(f"profiles_df missing segmentation features: {missing}")

    X_scaled = StandardScaler().fit_transform(profiles_df[list(features)].to_numpy(dtype=float))
    rows: List[Dict[str, Any]] = []
    for k in k_range:
        km = KMeans(n_clusters=int(k), n_init=n_init, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        shares = pd.Series(labels).value_counts(normalize=True)
        min_share = float(shares.min())
        max_share = float(shares.max())
        sil = float(silhouette_score(X_scaled, labels))
        ari = compute_stability_ari(X_scaled, n_clusters=int(k), seeds=seeds, n_init=n_init)
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
                "stability_ari": round(ari, 4),
                "min_cluster_share": round(min_share, 4),
                "max_cluster_share": round(max_share, 4),
                "balanced_2_80": bool(0.02 <= min_share and max_share <= 0.80),
            }
        )
    return pd.DataFrame(rows)


def fit_customer_segments(
    trips_df: pd.DataFrame,
    n_clusters: int = 5,
    features: Sequence[str] = SEGMENT_FEATURES,
    random_state: int = 42,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_init: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full Task 4 segmentation pipeline and return assignments, profiles, and metadata.

    Returns
    -------
    segments_df : pd.DataFrame
        Columns [`customer_id`, `cluster`] with integer cluster IDs `0..k-1`.
    cluster_summary : pd.DataFrame
        Per-cluster counts, shares, and behavioral feature averages.
    diagnostics : dict
        Metrics ready for `results.json['segmentation']` and validation checks.
    """
    profiles = build_customer_profiles(trips_df)
    X_scaled = StandardScaler().fit_transform(profiles[list(features)].to_numpy(dtype=float))

    km = KMeans(n_clusters=int(n_clusters), n_init=n_init, random_state=random_state)
    labels = km.fit_predict(X_scaled).astype(int)
    profiles["cluster"] = labels

    sil = float(silhouette_score(X_scaled, labels))
    ari = compute_stability_ari(X_scaled, n_clusters=int(n_clusters), seeds=seeds, n_init=n_init)

    total_customers = len(profiles)
    cluster_summary = (
        profiles.groupby("cluster", as_index=False)
        .agg(
            n_customers=("customer_id", "count"),
            n_trips_mean=("n_trips", "mean"),
            fail_rate_mean=("fail_rate", "mean"),
            mean_fare_mean=("mean_fare", "mean"),
            mean_distance_mean=("mean_distance", "mean"),
            night_share_mean=("night_share", "mean"),
            cash_share_mean=("cash_share", "mean"),
            premium_share_mean=("premium_share", "mean"),
        )
        .sort_values("cluster")
        .reset_index(drop=True)
    )
    cluster_summary["share"] = cluster_summary["n_customers"] / float(total_customers)

    segments_df = profiles[["customer_id", "cluster"]].copy()
    diagnostics: Dict[str, Any] = {
        "method": "kmeans",
        "k": int(n_clusters),
        "features": list(features),
        "scaled": True,
        "silhouette": round(sil, 4),
        "stability_ari": round(ari, 4),
        "stability_method": "mean ARI between 5 random seeds",
        "n_customers": int(total_customers),
        "min_cluster_share": round(float(cluster_summary["share"].min()), 4),
        "max_cluster_share": round(float(cluster_summary["share"].max()), 4),
    }
    return segments_df, cluster_summary, diagnostics
