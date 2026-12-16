"""CairoGo Operations Dashboard (V4, Streamlit).

Run from the team folder:
    streamlit run dashboard/app.py

Reads only local team outputs (results.json, decisions.csv, segments.csv,
dashboard/summary.json) with zero external network calls.
"""

import json
import os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)

res = json.load(open(rd("results.json"), encoding="utf-8")) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(
    columns=["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"]
)
summ = json.load(open(rd("dashboard/summary.json"), encoding="utf-8")) if os.path.exists(rd("dashboard/summary.json")) else {}
seg = pd.read_csv(rd("segments.csv")) if os.path.exists(rd("segments.csv")) else pd.DataFrame(columns=["customer_id", "cluster"])

st.set_page_config(page_title="CairoGo Operations (Risk & Decisions)", layout="wide")
st.title("CairoGo Operations (Ride Failure Risk & Recommended Actions)")
st.warning(
    "SIMULATED ESTIMATES ONLY: All money figures (est_loss, est_benefit, budget impact) are "
    "estimates under published decision assumptions, simulated and not observed causal profit."
)

# Top KPI Summary
a, b, c, d = st.columns(4)
a.metric("Holdout Requests", f"{summ.get('n_requests', len(dec)):,}")
b.metric("Actions Used / Capacity", f"{summ.get('n_actions', 0):,} / {summ.get('capacity', '?')}")
c.metric("Budget Used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Simulated Est. Benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.2f}")

# 1. Failure-risk summary & model comparison
col_left, col_right = st.columns(2)

with col_left:
    st.header("1. Risk Summary & Model Comparison")
    v = res.get("validation", {})
    rows = [
        {
            "Model": k,
            "AUC": round(m["auc"], 4) if m.get("auc") is not None else None,
            "Recall@15%": round(m["recall_at_15"], 4) if m.get("recall_at_15") is not None else None,
            "Brier": round(m["brier"], 4) if m.get("brier") is not None else None,
            "Cost (@0.2)": round(m["cost"], 4) if m.get("cost") is not None else None,
        }
        for k, m in v.items()
        if isinstance(m, dict) and "auc" in m
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    cal = (res.get("decision", {}) or {}).get("calibration", {})
    if cal:
        st.caption(
            f"Final deployed model: **HistGradientBoosting (hgb)** | "
            f"Validation Recall@15% = **{res.get('self_reported_holdout_recall', 0):.4f}** | "
            f"Platt calibration Brier: **{cal.get('brier_before', 0):.4f} -> {cal.get('brier_after', 0):.4f}**"
        )

with col_right:
    st.header("2. Prioritized Requests to Act On First")
    if len(dec) > 0:
        priority_df = (
            dec[dec["action"] != "NO_ACTION"]
            .sort_values(["est_benefit", "trip_id"], ascending=[False, True])
            .head(8)
        )
        st.dataframe(priority_df, use_container_width=True, hide_index=True)

# 3. Recommended actions, budget & simulated baseline comparison
st.header("3. Recommended Actions, Budget & Simulated Baselines")
b_left, b_right = st.columns(2)

with b_left:
    st.subheader("Action Counts (Holdout Batch)")
    if len(dec) > 0:
        st.bar_chart(dec["action"].value_counts())

with b_right:
    st.subheader("Policy Baselines (Simulated Benefit, EGP)")
    eb = (res.get("decision", {}) or {}).get("public_holdout", {}).get("est_benefit", {})
    if eb:
        eb_df = pd.DataFrame(
            [{"Policy": k, "Simulated Benefit (EGP)": round(float(val), 2)} for k, val in eb.items()]
        )
        st.dataframe(eb_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Capacity used: {summ.get('n_actions', 0)}/{summ.get('capacity', 0)} (15.0%) | "
            f"Budget used: {summ.get('total_cost', 0):,.0f}/{summ.get('budget', 0):,.0f} EGP "
            f"({100.0 * summ.get('total_cost', 0) / max(summ.get('budget', 1), 1):.1f}%)"
        )

# 4. Customer Segments & Segment Impact
st.header("4. Customer Segments & Decision Impact")
seg_meta = res.get("segmentation", {})
seg_interp = res.get("segment_interpretations", {})
seg_analysis = (res.get("decision", {}) or {}).get("segments_analysis", {})
seg_table = seg_analysis.get("segment_table", [])

if seg_table:
    seg_sizes = seg["cluster"].value_counts().to_dict() if len(seg) > 0 else {}
    tbl_rows = []
    for row in seg_table:
        cid = int(row["cluster"])
        label = seg_interp.get(str(cid), "Unseen customer in holdout (not in trips.csv)")
        tbl_rows.append(
            {
                "Cluster": cid,
                "Holdout Requests": row["n_requests"],
                "Customers (trips.csv)": seg_sizes.get(cid, 0) if cid >= 0 else 0,
                "Mean Est. Loss (EGP)": round(float(row["mean_est_loss"]), 2),
                "Share Actioned": f"{100.0 * float(row['share_actioned']):.1f}%",
                "Profile": label,
            }
        )
    st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)
    st.info(
        f"K-means (k={seg_meta.get('k', '?')}, silhouette={seg_meta.get('silhouette', 0):.4f}, "
        f"ARI={seg_meta.get('stability_ari', 0):.4f}) | Validation segment test: "
        f"with segments = {seg_analysis.get('policy_with_segments_sim', 0):,.0f} EGP vs "
        f"without = {seg_analysis.get('policy_without_segments_sim', 0):,.0f} EGP "
        f"(diff = {seg_analysis.get('difference', 0):+.1f} ± {seg_analysis.get('difference_std', 0):.1f} EGP → "
        f"claim: **{seg_analysis.get('claim', 'no_difference')}**)."
    )

# 5. Operational Recommendation
st.header("5. Business Recommendation")
err_grp = (res.get("decision", {}) or {}).get("error_by_group", {})
worst_grp = err_grp.get("worst_group", "new_city")
worst_miss = err_grp.get("miss_rate", {}).get(worst_grp, 0.71)
st.success(
    f"Deploy the calibrated HGB model to prioritize all 415 capacity slots using CONTACT_CUSTOMER on the highest "
    f"expected-benefit requests (+3,807.08 EGP simulated benefit at 2,075 EGP cost, beating top-risk contact by +351.47 EGP), "
    f"test upgrading high-risk loyal riders (Cluster 1, mean loss 142.33 EGP) to REASSIGN_DRIVER / OFFER_INCENTIVE within the remaining "
    f"6,226 EGP budget headroom, and expand driver supply in '{worst_grp}' zones where the missed-failure rate is highest ({worst_miss:.1%})."
)
