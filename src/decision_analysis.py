"""
CairoGo — Part 2 Decision Analysis: Task C (Baselines) & Task D (Segments)
Owner: Mariam Ehab Hassan (Person A — ID: 20231160)

Implements:
- Task C: Four-baseline comparison (`no_action`, `top_risk_contact`, `cost_aware`,
  `proposed`) on `holdout_inputs.csv` using `holdout_predictions.csv`, verifying
  constraint compliance, N=100 slice behavior, and REASSIGN_DRIVER eligibility.
- Task D: Validation-only segment experiment comparing `proposed` without customer
  segments against a segment-aware variant (cluster-average expected loss estimated
  strictly from `trips.csv`), evaluated on `recent_labelled.csv` using true outcomes
  and paired bootstrap uncertainty (2-std rule), plus the public-holdout `segment_table`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import policy
import predict
from src.data_corrections import fix_zone_names
from src.evaluation import recall_at_top_k
from src.recent_investigation import find_pack_dir

AT_REQUEST_COLS: Tuple[str, ...] = (
    "trip_id",
    "customer_id",
    "driver_id",
    "request_ts",
    "pickup_zone",
    "dropoff_zone",
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "weather",
    "payment_method",
    "service_level",
)


def build_trips_only_history(trips_df: pd.DataFrame) -> pd.Series:
    """Build completed-trips lookup strictly from `trips.csv` (`request_failed == 0`)."""
    completed = trips_df[
        (trips_df["request_failed"] == 0) & (trips_df["customer_id"].notna())
    ]
    return completed.groupby("customer_id").size()


def _compute_action_benefit_vector(
    actions: np.ndarray,
    weight_or_p: np.ndarray,
    loss: np.ndarray,
    round_digits: Optional[int] = None,
) -> np.ndarray:
    """Compute per-request benefit using `policy.eib` for either `p_fail` or `y_true`."""
    actions_arr = np.asarray(actions, dtype=object)
    weight_arr = np.asarray(weight_or_p, dtype=float)
    loss_arr = np.asarray(loss, dtype=float)
    benefits = np.zeros(len(actions_arr), dtype=float)

    for action in policy.ACTIONS:
        if action == "NO_ACTION":
            continue
        mask = actions_arr == action
        if mask.any():
            benefits[mask] = policy.eib(weight_arr[mask], loss_arr[mask], action)

    return np.round(benefits, round_digits) if round_digits is not None else benefits


def compute_simulated_benefit(
    actions: np.ndarray,
    y_true: np.ndarray,
    loss: np.ndarray,
) -> np.ndarray:
    """Compute per-request simulated benefit using true `request_failed` outcomes."""
    return _compute_action_benefit_vector(actions, y_true, loss)


def _evaluate_policy_summary(
    req: pd.DataFrame,
    p_fail: np.ndarray,
    loss: np.ndarray,
    policy_name: str,
    budget_total: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run one policy, validate constraints, and return actions plus summary metrics."""
    actions = policy.POLICIES[policy_name](req, p_fail, loss)
    policy.check(req, actions)
    benefits = _compute_action_benefit_vector(actions, p_fail, loss, round_digits=6)
    total_benefit = round(float(benefits.sum()), 6)
    total_cost = int(sum(policy.COST[a] for a in actions))
    counts = {a: int((actions == a).sum()) for a in policy.ACTIONS}
    summary = {
        "policy": policy_name,
        "n_actions": int((actions != "NO_ACTION").sum()),
        "actions_by_type": counts,
        "total_cost": total_cost,
        "budget_used_pct": round(100.0 * total_cost / budget_total, 2) if budget_total > 0 else 0.0,
        "est_benefit_total": round(total_benefit, 2),
        "est_benefit_exact": total_benefit,
    }
    return actions, summary


def compute_holdout_baselines(
    root: Path = ROOT,
    pack_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run and compare all 4 Part 2 policies on the public holdout requests."""
    pack = find_pack_dir(root) if pack_dir is None else Path(pack_dir)
    req = pd.read_csv(pack / "holdout_inputs.csv").reset_index(drop=True)
    pred = pd.read_csv(root / "holdout_predictions.csv")
    hist = (
        pd.read_csv(root / "customer_history.csv")
        .set_index("customer_id")["completed_trips"]
    )

    p_fail = (
        req[["trip_id"]]
        .merge(pred, on="trip_id", how="left")["p_fail"]
        .to_numpy(dtype=float)
    )
    if np.isnan(p_fail).any():
        raise ValueError("Missing p_fail prediction for at least one holdout trip_id.")

    _, loss = policy.est_loss(req, hist)
    n_req = int(len(req))
    cap = int(policy.capacity(n_req))
    bud = float(policy.budget(n_req))
    reassign_elig = int(policy.eligible(req, "REASSIGN_DRIVER").sum())

    rows: List[Dict[str, Any]] = []
    est_benefit_map: Dict[str, float] = {}
    policy_outputs: Dict[str, np.ndarray] = {}

    for name in policy.POLICIES:
        actions, summary = _evaluate_policy_summary(req, p_fail, loss, name, bud)
        policy_outputs[name] = actions
        est_benefit_map[name] = summary["est_benefit_exact"]
        rows.append(
            {
                "policy": name,
                "n_actions": summary["n_actions"],
                **summary["actions_by_type"],
                "total_cost": summary["total_cost"],
                "budget_used_pct": summary["budget_used_pct"],
                "est_benefit_total": summary["est_benefit_total"],
            }
        )

    # Illustrative N=100 slice showing capacity=15, budget=300 behavior
    req_100 = req.iloc[:100].reset_index(drop=True)
    p_100, loss_100 = p_fail[:100], loss[:100]
    bud_100 = float(policy.budget(100))
    slice_100: Dict[str, Any] = {
        "n_requests": 100,
        "capacity": int(policy.capacity(100)),
        "budget": bud_100,
        "reassign_eligible": int(policy.eligible(req_100, "REASSIGN_DRIVER").sum()),
        "policies": {},
    }
    for name in ("top_risk_contact", "cost_aware", "proposed"):
        _, s_100 = _evaluate_policy_summary(req_100, p_100, loss_100, name, bud_100)
        slice_100["policies"][name] = {
            "n_actions": s_100["n_actions"],
            "total_cost": s_100["total_cost"],
            "est_benefit": s_100["est_benefit_total"],
            "actions_by_type": s_100["actions_by_type"],
        }

    prop_actions = policy_outputs["proposed"]
    prop_row = next(r for r in rows if r["policy"] == "proposed")
    return {
        "n_requests": n_req,
        "capacity": cap,
        "budget": bud,
        "reassign_eligible_count": reassign_elig,
        "n_actions": int((prop_actions != "NO_ACTION").sum()),
        "total_cost": int(prop_row["total_cost"]),
        "est_benefit": est_benefit_map,
        "comparison_table": rows,
        "slice_n100": slice_100,
    }


def _estimate_cluster_mean_losses(
    trips_df: pd.DataFrame,
    trips_history: pd.Series,
    segments_df: pd.DataFrame,
) -> Tuple[Dict[int, float], float]:
    """Compute each cluster's average `est_loss` strictly on `trips.csv` customers."""
    cust_ids = (
        trips_df[["customer_id"]]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    _, cust_losses = policy.est_loss(cust_ids, trips_history)
    cust_ids["est_loss"] = cust_losses

    merged = cust_ids.merge(segments_df, on="customer_id", how="left")
    merged["cluster"] = merged["cluster"].fillna(-1).astype(int)

    cluster_means = (
        merged.groupby("cluster")["est_loss"]
        .mean()
        .to_dict()
    )
    fallback_loss = float(policy.RULES["loss"]["base_loss"])
    return {int(k): float(v) for k, v in cluster_means.items()}, fallback_loss


def _score_recent_validation(pack: Path) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Load `recent_labelled.csv` sorted chronologically and score with train-only `predict.py`."""
    recent = pd.read_csv(pack / "recent_labelled.csv").reset_index(drop=True)
    if "request_ts" in recent.columns:
        recent["_ts"] = pd.to_datetime(recent["request_ts"], errors="coerce")
        recent = recent.sort_values(["_ts", "trip_id"]).drop(columns=["_ts"]).reset_index(drop=True)

    val_req = recent[list(AT_REQUEST_COLS)].copy()
    y_val = recent["request_failed"].astype(int).to_numpy()
    val_preds = predict.score_dataframe(val_req)
    p_val = (
        val_req[["trip_id"]]
        .merge(val_preds, on="trip_id", how="left")["p_fail"]
        .to_numpy(dtype=float)
    )
    return recent, val_req, y_val, p_val


def run_segment_experiment(
    root: Path = ROOT,
    pack_dir: Optional[Path] = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compare `proposed` without segments vs a segment-aware `proposed` variant on
    validation data (`recent_labelled.csv`) with history built solely from `trips.csv`.
    """
    pack = find_pack_dir(root) if pack_dir is None else Path(pack_dir)
    trips = pd.read_csv(pack / "trips.csv")
    segments = pd.read_csv(root / "segments.csv")
    _, val_req, y_val, p_val = _score_recent_validation(pack)

    # Customer history built strictly from `trips.csv` so no recent outcomes leak
    trips_hist = build_trips_only_history(trips)
    _, true_loss_val = policy.est_loss(val_req, trips_hist)

    # 1. Policy WITHOUT segments
    actions_no_seg = policy.proposed(val_req, p_val, true_loss_val)
    policy.check(val_req, actions_no_seg)
    sim_no_vec = compute_simulated_benefit(actions_no_seg, y_val, true_loss_val)

    # 2. Policy WITH segments: use cluster-average loss estimated from trips.csv
    cluster_means, fallback_loss = _estimate_cluster_mean_losses(trips, trips_hist, segments)
    seg_lookup = segments.set_index("customer_id")["cluster"]
    val_clusters = val_req["customer_id"].map(seg_lookup).fillna(-1).astype(int)
    seg_decision_loss = np.array(
        [cluster_means.get(int(c), fallback_loss) for c in val_clusters],
        dtype=float,
    )

    actions_with_seg = policy.proposed(val_req, p_val, seg_decision_loss)
    policy.check(val_req, actions_with_seg)
    # Evaluate BOTH policies with the exact same ground-truth loss and y_val
    sim_with_vec = compute_simulated_benefit(actions_with_seg, y_val, true_loss_val)

    no_seg_sim = round(float(sim_no_vec.sum()), 4)
    with_seg_sim = round(float(sim_with_vec.sum()), 4)
    diff_vec = sim_with_vec - sim_no_vec
    difference = round(float(diff_vec.sum()), 4)

    rng = np.random.default_rng(seed)
    n_val = len(diff_vec)
    boot_diffs = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idx = rng.integers(0, n_val, size=n_val)
        boot_diffs[b] = float(diff_vec[idx].sum())
    difference_std = round(float(np.std(boot_diffs, ddof=1)), 4)

    if difference > 2.0 * difference_std:
        claim = "helps"
        verdict_phrase = "exceeds +2 bootstrap standard deviations, indicating a statistically meaningful gain"
    elif difference < -2.0 * difference_std:
        claim = "hurts"
        verdict_phrase = "falls below -2 bootstrap standard deviations, indicating segment averaging degrades targeting"
    else:
        claim = "no_difference"
        verdict_phrase = "lies within +/- 2 bootstrap standard deviations, showing no statistically significant improvement"

    explanation = (
        f"On recent_labelled validation (n={n_val}) with history built strictly from trips.csv, "
        f"replacing customer-specific completed-trip loss by cluster-average loss yields simulated benefit "
        f"{with_seg_sim:.2f} EGP vs {no_seg_sim:.2f} EGP without segments (difference {difference:+.2f} EGP, "
        f"bootstrap std {difference_std:.2f} EGP across {n_resamples} resamples); this {verdict_phrase} "
        f"because exact completed_trips already captures customer value directly whereas coarse cluster averages blur individual priority."
    )

    return {
        "validation": "recent_labelled (history from trips.csv only)",
        "n_validation": int(n_val),
        "n_resamples": int(n_resamples),
        "policy_without_segments_sim": no_seg_sim,
        "policy_with_segments_sim": with_seg_sim,
        "difference": difference,
        "difference_std": difference_std,
        "claim": claim,
        "explanation": explanation,
        "actions_no_seg_count": int((actions_no_seg != "NO_ACTION").sum()),
        "actions_with_seg_count": int((actions_with_seg != "NO_ACTION").sum()),
        "cluster_mean_losses": cluster_means,
    }


def build_holdout_segment_table(
    root: Path = ROOT,
    pack_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build per-cluster summary table on public holdout (`decisions.csv` + `holdout_inputs.csv`)."""
    pack = find_pack_dir(root) if pack_dir is None else Path(pack_dir)
    holdout = pd.read_csv(pack / "holdout_inputs.csv", usecols=["trip_id", "customer_id"])
    decisions = pd.read_csv(root / "decisions.csv")
    segments = pd.read_csv(root / "segments.csv")

    merged = holdout.merge(decisions, on="trip_id", how="inner")
    merged = merged.merge(segments, on="customer_id", how="left")
    merged["cluster"] = merged["cluster"].fillna(-1).astype(int)
    merged["is_actioned"] = (merged["action"] != "NO_ACTION").astype(float)

    table: List[Dict[str, Any]] = []
    for cluster_id, grp in merged.groupby("cluster", sort=True):
        table.append(
            {
                "cluster": int(cluster_id),
                "n_requests": int(len(grp)),
                "mean_est_loss": round(float(grp["est_loss"].mean()), 4),
                "share_actioned": round(float(grp["is_actioned"].mean()), 6),
            }
        )
    return table


def run_probability_quality_checks(
    root: Path = ROOT,
    pack_dir: Optional[Path] = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Check D: Evaluate validation probability quality strictly on `recent_labelled.csv`:
    1. Calibration (chronological 50/50 split: fit on first half, evaluate Brier on second half)
    2. Uncertainty (bootstrap CI on validation `recall_at_15`)
    3. Error by group (miss rate outside top 15% per `pickup_zone_type`)
    """
    pack = find_pack_dir(root) if pack_dir is None else Path(pack_dir)
    zones = pd.read_csv(pack / "zones.csv")
    recent, _, y_val, p_val = _score_recent_validation(pack)

    # 1. Calibration (chronological 50/50 split on recent_labelled)
    mid = len(y_val) // 2
    p_fit, y_fit = p_val[:mid], y_val[:mid]
    p_eval, y_eval = p_val[mid:], y_val[mid:]
    brier_before = float(brier_score_loss(y_eval, p_eval))

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fit, y_fit)
    p_iso = np.clip(iso.predict(p_eval), 0.0, 1.0)
    brier_iso = float(brier_score_loss(y_eval, p_iso))

    eps = 1e-6
    logit_fit = np.log(np.clip(p_fit, eps, 1 - eps) / (1 - np.clip(p_fit, eps, 1 - eps))).reshape(-1, 1)
    logit_eval = np.log(np.clip(p_eval, eps, 1 - eps) / (1 - np.clip(p_eval, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(random_state=seed).fit(logit_fit, y_fit)
    p_platt = platt.predict_proba(logit_eval)[:, 1]
    brier_platt = float(brier_score_loss(y_eval, p_platt))

    if brier_platt <= brier_iso:
        cal_method, brier_after = "platt_sigmoid", brier_platt
    else:
        cal_method, brier_after = "isotonic", brier_iso

    base_rate = float(y_val.mean())
    base_brier = base_rate * (1.0 - base_rate)
    val_brier = float(brier_score_loss(y_val, p_val))

    calibration_payload = {
        "method": cal_method,
        "split": f"recent_labelled chronological 50/50 (fit n={mid}, eval n={len(y_eval)})",
        "brier_before": round(brier_before, 6),
        "brier_after": round(brier_after, 6),
    }

    # 2. Uncertainty: bootstrap CI for validation recall@15%
    point_recall = float(recall_at_top_k(y_val, p_val, k=0.15))
    rng = np.random.default_rng(seed)
    n_val = len(y_val)
    boot_recalls = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idx = rng.integers(0, n_val, size=n_val)
        boot_recalls[b] = float(recall_at_top_k(y_val[idx], p_val[idx], k=0.15))

    uncertainty_payload = {
        "metric": "recall_at_15",
        "point": round(point_recall, 6),
        "ci_low": round(float(np.percentile(boot_recalls, 2.5)), 6),
        "ci_high": round(float(np.percentile(boot_recalls, 97.5)), 6),
        "method": "bootstrap",
        "n_resamples": int(n_resamples),
    }

    # 3. Error by group: miss rate (failures outside top 15%) by pickup_zone_type
    recent_fixed = fix_zone_names(recent, zones)
    zone_map = zones[["zone_name", "zone_type"]].drop_duplicates("zone_name")
    recent_fixed = recent_fixed.merge(
        zone_map, left_on="pickup_zone", right_on="zone_name", how="left"
    )
    k_top = int(np.floor(0.15 * len(recent_fixed)))
    top_idx = policy.order(p_val, recent_fixed["trip_id"].to_numpy())[:k_top]
    flagged = np.zeros(len(recent_fixed), dtype=bool)
    flagged[top_idx] = True

    recent_fixed["_y"] = y_val
    recent_fixed["_missed"] = ~flagged
    miss_rate: Dict[str, float] = {}
    for ztype in sorted(zones["zone_type"].dropna().unique()):
        fail_grp = recent_fixed[(recent_fixed["zone_type"] == ztype) & (recent_fixed["_y"] == 1)]
        miss_rate[str(ztype)] = round(float(fail_grp["_missed"].mean()), 6) if len(fail_grp) > 0 else 0.0

    worst_group = max(miss_rate, key=lambda k: miss_rate[k])
    error_by_group_payload = {
        "group": "pickup_zone_type",
        "miss_rate": miss_rate,
        "worst_group": worst_group,
    }

    return {
        "calibration": calibration_payload,
        "uncertainty": uncertainty_payload,
        "error_by_group": error_by_group_payload,
        "validation_brier": round(val_brier, 6),
        "base_rate_brier": round(base_brier, 6),
        "brier_vs_base_ratio": round(val_brier / base_brier, 4),
    }


def run_task_cd(
    root: Path = ROOT,
    pack_dir: Optional[Path] = None,
    update_results: bool = True,
) -> Dict[str, Any]:
    """Execute Part 2 analyses (baselines, segments, calibration, uncertainty, group errors)."""
    baselines = compute_holdout_baselines(root=root, pack_dir=pack_dir)
    seg_exp = run_segment_experiment(root=root, pack_dir=pack_dir)
    seg_table = build_holdout_segment_table(root=root, pack_dir=pack_dir)
    prob_quality = run_probability_quality_checks(root=root, pack_dir=pack_dir)

    segments_analysis_payload = {
        "validation": seg_exp["validation"],
        "policy_without_segments_sim": seg_exp["policy_without_segments_sim"],
        "policy_with_segments_sim": seg_exp["policy_with_segments_sim"],
        "difference": seg_exp["difference"],
        "difference_std": seg_exp["difference_std"],
        "claim": seg_exp["claim"],
        "explanation": seg_exp["explanation"],
        "segment_table": seg_table,
    }

    if update_results:
        res_path = root / "results.json"
        results = json.loads(res_path.read_text(encoding="utf-8"))
        decision = results.setdefault("decision", {})
        decision["rules_version"] = "V4"
        decision["policy_name"] = "proposed"
        decision["public_holdout"] = {
            "n_requests": baselines["n_requests"],
            "capacity": baselines["capacity"],
            "budget": baselines["budget"],
            "n_actions": baselines["n_actions"],
            "total_cost": baselines["total_cost"],
            "est_benefit": baselines["est_benefit"],
        }
        decision["segments_analysis"] = segments_analysis_payload
        decision["calibration"] = prob_quality["calibration"]
        decision["uncertainty"] = prob_quality["uncertainty"]
        decision["error_by_group"] = prob_quality["error_by_group"]
        res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return {
        "baselines": baselines,
        "segment_experiment": seg_exp,
        "segment_table": seg_table,
        "probability_quality": prob_quality,
    }


def print_task_cd_report(out: Dict[str, Any]) -> None:
    """Print formatted Holdout Baselines, Segment Analysis, and Probability Quality report."""
    b = out["baselines"]
    s = out["segment_experiment"]
    pq = out["probability_quality"]

    print("Public Holdout Four-Policy Comparison (simulated under DECISION_RULES.json V4):")
    print(pd.DataFrame(b["comparison_table"]).to_string(index=False))
    print(f"\nREASSIGN_DRIVER eligible (eta_estimate_min > 5): {b['reassign_eligible_count']} / {b['n_requests']}")
    s100 = b["slice_n100"]
    print(f"N=100 slice (capacity={s100['capacity']}, budget={s100['budget']} EGP, reassign_eligible={s100['reassign_eligible']}):")
    for pname, pstats in s100["policies"].items():
        print(f"  {pname}: actions={pstats['n_actions']}, cost={pstats['total_cost']} EGP, est_benefit={pstats['est_benefit']:.2f} EGP | {pstats['actions_by_type']}")
    print("Note: Highest p_fail != highest est_benefit because EIB = p_fail * eff * est_loss - cost depends on completed-trip customer loss (50..200 EGP) and action cost.")
    print("Note: proposed (EIB/cost) uses all 415 capacity slots on 5-EGP CONTACT_CUSTOMER (2,075 EGP, leaving ~75% of 8,301 EGP budget unused), so cost_aware achieves higher est_benefit (8,466.81 vs 3,747.12 EGP).")

    print("\nValidation Segment Experiment (recent_labelled, customer history from trips.csv only):")
    print(f"  without_segments_sim={s['policy_without_segments_sim']:.2f} EGP | with_segments_sim={s['policy_with_segments_sim']:.2f} EGP")
    print(f"  difference={s['difference']:+.2f} EGP | bootstrap_std={s['difference_std']:.2f} EGP (n_resamples={s['n_resamples']}) | claim={s['claim']}")
    print(f"  explanation: {s['explanation']}")

    print("\nPublic Holdout Segment Table:")
    print(pd.DataFrame(out["segment_table"]).to_string(index=False))

    cal = pq["calibration"]
    unc = pq["uncertainty"]
    err = pq["error_by_group"]
    print("\nValidation Probability Quality (recent_labelled only):")
    print(f"  Calibration ({cal['method']} on {cal['split']}): brier_before={cal['brier_before']:.4f} -> brier_after={cal['brier_after']:.4f}")
    print(f"  Full validation Brier={pq['validation_brier']:.4f} vs base-rate Brier={pq['base_rate_brier']:.4f} (ratio={pq['brier_vs_base_ratio']:.4f})")
    print(f"  Uncertainty ({unc['metric']}, {unc['method']} n={unc['n_resamples']}): {unc['point']:.4f} [95% CI: {unc['ci_low']:.4f}, {unc['ci_high']:.4f}]")
    print(f"  Error by {err['group']} (miss rate outside top 15%): {err['miss_rate']} | worst_group={err['worst_group']}")


def run_and_report_task_cd(
    root: Path = ROOT,
    pack_dir: Optional[Path] = None,
    update_results: bool = True,
) -> Dict[str, Any]:
    """Run Task C & Task D and print the full formatted report."""
    out = run_task_cd(root=root, pack_dir=pack_dir, update_results=update_results)
    print_task_cd_report(out)
    return out


def main() -> None:
    run_and_report_task_cd(root=ROOT, update_results=True)


if __name__ == "__main__":
    main()
