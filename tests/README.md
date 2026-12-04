# Tests

Unit and integration tests for reusable preprocessing, data-cleaning, and feature-engineering modules in `src/`.

## Running the tests

Run all tests in `tests/` using `pytest`

```bash
python -m pytest tests -v
```
## Expected output

Run `python -m pytest tests -v` to verify all unit and integration suites.

## Current test suites

- `tests/test_data_corrections.py` — Unit tests (`TestZoneCorrectionsUnit`) and Pack v17 dataset integration/invariant tests (`TestZoneCorrectionsIntegration`) for `src/data_corrections.py` (zone name standardization, immutability, idempotency, error handling, and 0% join loss with `zones.csv`).
- `tests/test_data_type_duplicate.py` — Unit tests (`TestDataValidationUnit`) and dataset integration tests (`TestDataValidationIntegration`) for `src/data_type_duplicate.py` (dtype standardization, duplicate removal, schema verification, primary key uniqueness, numeric range checks, immutability, and idempotency).
- `tests/test_missing_values.py` — Unit and integration tests for `src/missing_values.py`.
- `tests/test_target_validation.py` — Unit and integration tests for `src/target_validation.py` (Rawda).
- `tests/test_unit_shift_cleaning.py` — Unit and integration tests for `src/unit_shift_cleaning.py` (Rahma).
- `tests/test_segmentation.py` — Unit and integration tests for `src/segmentation.py` (Task 4, Rawda).
- `tests/test_local_k.py` — Unit and integration tests for `src/local_k.py` (Task 5, Rawda).
- `tests/test_recent_investigation.py` — Unit and Pack v17 integration tests for `src/recent_investigation.py` (Task 6, Shared).
- `tests/test_reviews_nlp.py` — Unit and integration tests for `src/reviews_nlp.py` (Task 7, Rahma).
- `tests/test_predict.py` — Contract, adversarial edge-case, and holdout reproducibility tests for `predict.py` (Task 8, Rahma).
