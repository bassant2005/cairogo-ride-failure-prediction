
"""
Build customer_history.csv for policy.py.

Usage:
    python build_history.py <CairoGo_pack_folder>

completed_trips:
    Number of requests for each customer where request_failed == 0,
    counted across trips.csv and recent_labelled.csv.
"""

import sys
from pathlib import Path

import pandas as pd


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python build_history.py <CairoGo_pack_folder>"
        )

    pack = Path(sys.argv[1])

    trips_path = pack / "trips.csv"
    recent_path = pack / "recent_labelled.csv"

    # Verify that both required files exist.
    for path in (trips_path, recent_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    # Read only the columns needed for customer history.
    trips = pd.read_csv(
        trips_path,
        usecols=["customer_id", "request_failed"]
    )

    recent = pd.read_csv(
        recent_path,
        usecols=["customer_id", "request_failed"]
    )

    # Combine both datasets.
    history_data = pd.concat(
        [trips, recent],
        ignore_index=True
    )

    # Keep only successfully completed trips.
    completed = history_data[
        (history_data["request_failed"] == 0)
        & (history_data["customer_id"].notna())
    ]

    # Count completed trips for each customer.
    customer_history = (
        completed
        .groupby("customer_id")
        .size()
        .reset_index(name="completed_trips")
    )

    # Save beside policy.py.
    output_path = Path(__file__).resolve().parent / "customer_history.csv"

    customer_history.to_csv(output_path, index=False)

    print(f"Successfully created: {output_path}")
    print(f"Customers: {len(customer_history)}")
    print(f"Total completed trips: {customer_history['completed_trips'].sum()}")


if __name__ == "__main__":
    main()
