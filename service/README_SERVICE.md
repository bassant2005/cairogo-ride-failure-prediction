# CairoGo Service

FastAPI inference and decision service wrapping root `predict.py` and `policy.py`.

## Prerequisites 

Keep these files at the repository / team ZIP root before starting the server or building Docker:
- `predict.py` and `models/final_model.joblib` + `models/predict_artifacts/`
- `policy.py`, `DECISION_RULES.json`, and `customer_history.csv`

## Run Locally

```bash
uvicorn service.app:app --port 8000
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

## Run Smoke Test

Checks `GET /health` and sends the first 5 rows of `holdout_inputs.csv` to `POST /predict`:

```bash
python service/test_request.py http://127.0.0.1:8000 <PATH_TO_PACK>/holdout_inputs.csv
```

## Build & Run with Docker

Run from the team submission root (where `predict.py`, `policy.py`, and `models/` reside):

```bash
docker build -f service/Dockerfile -t cairogo-team .
docker run --rm -p 8000:8000 cairogo-team
```

## API Endpoints & Sample Payloads

### `GET /health`

Response:
```json
{"status": "ok"}
```

### `POST /predict`

Runs `predict.py` on the submitted batch and returns failure probabilities (`trip_id`, `p_fail`).

Sample request:
```json
{
  "records": [
    {
      "trip_id": 100001,
      "customer_id": 101,
      "driver_id": 201,
      "request_ts": "2026-09-10 18:30:00",
      "pickup_zone": "Maadi",
      "dropoff_zone": "Zamalek",
      "distance_km": 12.5,
      "surge_multiplier": 1.4,
      "est_fare": 95.0,
      "eta_estimate_min": 8.0,
      "weather": "clear",
      "payment_method": "cash",
      "service_level": "standard"
    }
  ]
}
```

Sample response shape:
```json
{
  "predictions": [
    {"trip_id": 100001, "p_fail": 0.1423}
  ]
}
```

### `POST /decide`

Runs `predict.py` followed by `policy.py` (`proposed` policy under `DECISION_RULES.json` V4 rules) and returns per-trip decisions plus a batch summary.

> **Batch capacity & budget note:** Capacity is `floor(0.15 * N)` and budget is `3.0 * N` EGP for the batch of `N` records sent in the request. Sending `N = 1` row gives `capacity = 0`, so every row receives `NO_ACTION`. Send at least `7` records (e.g., `10–20` rows from `holdout_inputs.csv`) to exercise `CONTACT_CUSTOMER` / `REASSIGN_DRIVER`.

Sample response shape:
```json
{
  "decisions": [
    {
      "trip_id": 100001,
      "action": "NO_ACTION",
      "p_fail": 0.1423,
      "est_loss": 80.0,
      "est_benefit": 0.0
    }
  ],
  "summary": {
    "n_requests": 1,
    "capacity": 0,
    "budget": 3.0,
    "n_actions": 0,
    "actions_by_type": {
      "NO_ACTION": 1,
      "CONTACT_CUSTOMER": 0,
      "REASSIGN_DRIVER": 0,
      "OFFER_INCENTIVE": 0
    },
    "total_cost": 0.0,
    "est_benefit_total": 0.0,
    "note": "estimated benefit under published assumptions - simulated, not observed profit"
  }
}
```

## Dashboard

To launch the Streamlit dashboard from the team root:

```bash
streamlit run dashboard/app.py
```
