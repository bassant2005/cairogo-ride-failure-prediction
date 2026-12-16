
"""
CairoGo V4 decision policy.

Usage:
    python policy.py --input requests.csv --predictions predictions.csv
                     --output decisions.csv [--policy proposed]
                     [--summary dashboard/summary.json]

Reads DECISION_RULES.json and customer_history.csv from this script's directory.
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd


HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "DECISION_RULES.json"), encoding="utf-8") as f:
    RULES = json.load(f)

ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


# ---------------------------------------------------------
# Official constraints: do not change
# ---------------------------------------------------------

def capacity(n):
    return int(math.floor(RULES["capacity_share"] * n + 1e-9))


def budget(n):
    return RULES["budget_per_request"] * n


def eligible(req, action):
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce")
        return (e.notna() & (e > 5)).to_numpy()

    return np.ones(len(req), dtype=bool)


def order(score, trip_id):
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


# ---------------------------------------------------------
# Estimated failure loss
# ---------------------------------------------------------

def est_loss(req, history):
    """
    Map customer IDs to completed trips and calculate estimated loss.
    Unknown customers have zero completed trips.
    """

    trips = (
        req["customer_id"]
        .map(history)
        .fillna(0)
        .to_numpy(dtype=int)
    )

    loss_rules = RULES["loss"]

    base_loss = loss_rules["base_loss"]
    per_trip = loss_rules["per_completed_trip"]
    trip_cap = loss_rules["trip_cap"]

    capped_trips = np.minimum(trips, trip_cap)

    loss = base_loss + per_trip * capped_trips

    return trips, loss.astype(float)


# ---------------------------------------------------------
# Estimated incremental benefit
# ---------------------------------------------------------

def eib(p, loss, action):
    """
    EIB = p_fail * effectiveness * estimated_loss - action_cost.
    """

    p = np.asarray(p, dtype=float)
    loss = np.asarray(loss, dtype=float)

    if action == "NO_ACTION":
        return np.zeros(len(p), dtype=float)

    return (
        p * EFF[action] * loss
        - COST[action]
    )


# ---------------------------------------------------------
# Baseline 1: No action
# ---------------------------------------------------------

def no_action(req, p, loss):
    return np.array(["NO_ACTION"] * len(req), dtype=object)


# ---------------------------------------------------------
# Baseline 2: Contact highest-risk requests
# ---------------------------------------------------------

def top_risk_contact(req, p, loss):
    """
    Contact the floor(15% * N) requests with highest failure probability.
    """

    actions = no_action(req, p, loss)

    max_actions = capacity(len(req))

    ranked = order(p, req.trip_id)

    selected = ranked[:max_actions]

    actions[selected] = "CONTACT_CUSTOMER"

    return actions


# ---------------------------------------------------------
# Find the best action for each request
# ---------------------------------------------------------

def best_action(req, p, loss, lam=0.0):
    """
    Select the eligible action with the highest positive
    adjusted benefit: EIB - lam * cost.

    NO_ACTION is selected when no suitable action exists.
    """

    n = len(req)

    actions = no_action(req, p, loss)

    best_score = np.zeros(n, dtype=float)

    for action in ACTIONS:

        if action == "NO_ACTION":
            continue

        benefit = eib(p, loss, action)

        adjusted_benefit = benefit - lam * COST[action]

        allowed = eligible(req, action)

        valid = (
            allowed
            & (benefit > 0)
            & (adjusted_benefit > 0)
            & (adjusted_benefit > best_score)
        )

        actions[valid] = action
        best_score[valid] = adjusted_benefit[valid]

    return actions


# ---------------------------------------------------------
# Baseline 3: Cost-aware
# ---------------------------------------------------------

def cost_aware(req, p, loss):
    """
    Choose each request's best positive-EIB action.

    Rank requests by EIB descending, with trip_id ascending
    for ties. Respect capacity and budget.

    Skip requests whose selected action does not fit the
    remaining budget. Do not downgrade their action.
    """

    n = len(req)

    actions = no_action(req, p, loss)

    best = best_action(req, p, loss, lam=0.0)

    benefits = np.zeros(n, dtype=float)

    for action in ACTIONS:

        if action == "NO_ACTION":
            continue

        mask = best == action

        if mask.any():
            benefits[mask] = eib(
                np.asarray(p)[mask],
                np.asarray(loss)[mask],
                action
            )

    ranked = order(benefits, req.trip_id)

    max_actions = capacity(n)
    remaining_budget = budget(n)

    selected_count = 0

    for i in ranked:

        action = best[i]

        if action == "NO_ACTION":
            continue

        action_cost = COST[action]

        if selected_count >= max_actions:
            break

        if action_cost > remaining_budget:
            continue

        actions[i] = action

        remaining_budget -= action_cost
        selected_count += 1

    return actions


# ---------------------------------------------------------
# Proposed policy: Greedy benefit per EGP
# ---------------------------------------------------------

def proposed(req, p, loss):
    """
    Proposed strategy:

    1. Generate every eligible request-action combination.
    2. Ignore combinations with non-positive EIB.
    3. Calculate EIB / action cost.
    4. Rank by benefit per EGP descending.
    5. Break ties by trip_id ascending, then action order.
    6. Select combinations while respecting capacity and budget.

    Each request can receive at most one action.
    """

    n = len(req)

    actions = no_action(req, p, loss)

    max_actions = capacity(n)
    remaining_budget = budget(n)

    candidates = []

    for action_index, action in enumerate(ACTIONS):

        if action == "NO_ACTION":
            continue

        action_cost = COST[action]

        allowed = eligible(req, action)

        benefits = eib(p, loss, action)

        for i in range(n):

            if not allowed[i]:
                continue

            if benefits[i] <= 0:
                continue

            ratio = benefits[i] / action_cost

            candidates.append(
                (
                    -ratio,
                    req.iloc[i]["trip_id"],
                    action_index,
                    i,
                    action,
                    action_cost
                )
            )

    # Deterministic sorting:
    # benefit per EGP descending,
    # trip_id ascending,
    # action order ascending.
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))

    selected_count = 0
    selected_requests = set()

    for candidate in candidates:

        _, trip_id, _, i, action, action_cost = candidate

        if i in selected_requests:
            continue

        if selected_count >= max_actions:
            break

        if action_cost > remaining_budget:
            continue

        actions[i] = action

        selected_requests.add(i)
        selected_count += 1

        remaining_budget -= action_cost

    return actions


# ---------------------------------------------------------
# Available policies
# ---------------------------------------------------------

POLICIES = {
    "no_action": no_action,
    "top_risk_contact": top_risk_contact,
    "cost_aware": cost_aware,
    "proposed": proposed
}


# ---------------------------------------------------------
# Constraint validation: do not change
# ---------------------------------------------------------

def check(req, actions):

    a = pd.Series(actions, dtype=object)

    bad = []

    if not a.isin(ACTIONS).all():
        bad.append("unknown action")

    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any():
            bad.append(f"{x} used on an ineligible request")

    if (a != "NO_ACTION").sum() > capacity(len(req)):
        bad.append("over capacity")

    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9:
        bad.append("over budget")

    if bad:
        raise SystemExit(
            "policy violates constraints: " + "; ".join(bad)
        )


# ---------------------------------------------------------
# Main execution
# ---------------------------------------------------------

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--input", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True)

    ap.add_argument(
        "--policy",
        default="proposed",
        choices=list(POLICIES)
    )

    ap.add_argument("--summary")

    x = ap.parse_args()

    req = pd.read_csv(x.input).reset_index(drop=True)
    pr = pd.read_csv(x.predictions)

    # Match predictions to requests using trip_id.
    p = (
        req[["trip_id"]]
        .merge(pr, on="trip_id", how="left")
        .p_fail
        .to_numpy(dtype=float)
    )

    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all():
        raise SystemExit(
            "predictions must give a p_fail in [0,1] for every request"
        )

    # Load customer history.
    history_path = os.path.join(HERE, "customer_history.csv")

    hist = (
        pd.read_csv(history_path)
        .set_index("customer_id")
        .completed_trips
    )

    # Calculate completed trips and estimated loss.
    trips, loss = est_loss(req, hist)

    # Run the requested policy.
    actions = POLICIES[x.policy](req, p, loss)

    # Validate all constraints.
    check(req, actions)

    # Calculate benefit for each selected action.
    benefits = np.array([
        0.0 if action == "NO_ACTION"
        else float(eib([p[i]], [loss[i]], action)[0])
        for i, action in enumerate(actions)
    ])

    # Create decisions output.
    out = pd.DataFrame({
        "trip_id": req.trip_id,
        "action": actions,
        "p_fail": p,
        "completed_trips": trips.astype(int),
        "est_loss": loss,
        "est_benefit": benefits.round(6)
    })

    out.to_csv(x.output, index=False)

    # Optional summary.
    if x.summary:

        summary = {
            "n_requests": int(len(out)),
            "capacity": capacity(len(out)),
            "budget": budget(len(out)),
            "n_actions": int(
                (out.action != "NO_ACTION").sum()
            ),
            "actions_by_type": {
                action: int((out.action == action).sum())
                for action in ACTIONS
            },
            "total_cost": float(
                sum(COST[action] for action in out.action)
            ),
            "est_benefit_total": round(
                float(out.est_benefit.sum()), 2
            ),
            "note": (
                "estimated benefit under published assumptions "
                "- simulated, not observed profit"
            )
        }

        summary_dir = os.path.dirname(x.summary)

        if summary_dir:
            os.makedirs(summary_dir, exist_ok=True)

        with open(x.summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)

        print("Summary saved:", x.summary)

    print("Policy:", x.policy)
    print("Requests:", len(out))
    print("Actions:", int((out.action != "NO_ACTION").sum()))
    print("Total cost:", sum(COST[a] for a in out.action))
    print("Estimated benefit:", round(float(out.est_benefit.sum()), 2))
    print("Decisions saved:", x.output)


if __name__ == "__main__":
    main()
