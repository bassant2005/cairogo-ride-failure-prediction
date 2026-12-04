# CairoGo — Ride Request Failure Prediction

A team machine-learning project focused on understanding and predicting failed ride requests.

> **Target variable:** `request_failed` (confirm the exact spelling and meaning against the supplied dataset/project brief before modeling).

## Project objectives
- Understand the business problem and prediction point.
- Audit and prepare the supplied dataset.
- Build and evaluate classification models.
- Compare model performance using metrics appropriate for failed-request detection.

## Repository structure

```text
cairogo-ride-failure-prediction/
├── data/
│   ├── raw/                 # Original data; do not commit private/large datasets
│   └── processed/           # Reproducible cleaned/intermediate data
├── docs/                    # Project brief, decisions, data dictionary
├── notebooks/               # Exploratory analysis and experiments
├── reports/
│   └── figures/             # Exported plots used in reports
├── models/                  # Saved model artifacts (usually not committed)
├── src/                     # Reusable project code
├── tests/                   # Tests for reusable code
├── .gitignore
├── CONTRIBUTING.md
└── requirements.txt
```

## Getting started

### 1. Clone the repository
```bash
git clone https://github.com/bassant2005/cairogo-ride-failure-prediction.git
cd cairogo-ride-failure-prediction
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset
Place the authorized project dataset in `../data/raw`. Keep the original file unchanged.
Do not commit private, restricted, or large dataset files unless the course/project rules explicitly permit it.

### 5. Start Jupyter
```bash
jupyter notebook
```

Open the notebooks in `../notebooks`.

## Team workflow
1. Pull the latest `main` branch before starting work.
2. Create a separate branch for each task, for example `phase1/person-a-data-audit`.
3. Make focused commits with clear messages.
4. Push the branch and open a Pull Request.
5. Ask another team member to review the changes.
6. Merge into `main` only after review and resolving conflicts.

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Reproducibility rules
- Use the same agreed train/validation/test split across model comparisons.
- Fit preprocessing steps on training data only; apply the fitted transformations to validation/test data.
- Prevent target leakage: only use information available at the intended prediction time.
- Record random seeds, data versions, parameters, and evaluation metrics.
- Never overwrite the original raw dataset.

## Team

| Person | Name | Student ID | GitHub | Responsibilities |
|---|---|---|---|---|
| **Leader / D** | Rawda Raafat Ramadan | 20231067 | `rawdaraafat` | Missingness Analysis (Task 2), Target Validation (`src/target_validation.py`), Customer Segmentation (Task 4), Local-k Research (Task 5), Decision Evaluation, Dashboard Validation |
| **A** | Mariam Ehab Hassan | 20231160 | `Marria-m` | Join Loss & Zone Mapping, Phase 1/2 Repairs & Common Starters, Logistic Regression, HGB, MLPClassifier, Holdout Predictions (Task 3b), Policy Implementation, FastAPI |
| **B** | Rahma Bahgat | 20231056 | `RahmaBahgat` | Unit Shift & Confounding, Missing Values Cleaning, Reviews NLP (Task 7), `predict.py` (Task 8), Policy Baselines, Docker |
| **C** | Bassant Tarek | 20231037 | `bassant2005` | Leakage Analysis, kNN (`08_model_C_knn.ipynb`), Segment-informed Decisions, Dashboard |

## Project status
- [x] Phase 0 — Repository, environment setup & dataset inspection
- [x] Phase 1 — Data understanding, audit & repairs (Task 1 & Task 2)
- [x] Phase 2.1 — Feature engineering plan agreed (`docs/PHASE2_FEATURE_PLAN.md`)
- [x] Phase 2.2 — Time-based train/val/holdout split strategy defined
- [x] Phase 2 shared pipeline — `notebooks/07_feature_pipeline.ipynb` (all 23 features)
- [x] Phase 2 Task 3 — `08_model_A_logreg` (Mariam), `08_model_B_hgb` (Mariam), `08_model_C_knn` (Bassant), `08_model_D_mlp` (Mariam)
- [x] Phase 2 Task 3b — Holdout predictions (`holdout_predictions.csv`, 2,767 rows via `hgb`) & validation recall estimate (`0.7828`) by Mariam (A)
- [x] Phase 2 Task 4 — Customer Segmentation (`segments.csv`, `k = 5`, `silhouette = 0.3261`, `ARI = 0.9995`, `src/segmentation.py`, `10_customer_segmentation_task4.ipynb`) by Rawda (D)
- [x] Phase 2 Task 5 — Simplified Local-k Research (`src/local_k.py`, `11_local_k_task5.ipynb`, 5 forward resamples, `claim = worse`, `AUC = 0.8180`) by Rawda (D)
- [x] Phase 2 Task 7 — Customer Reviews NLP (`src/reviews_nlp.py`, `12_reviews_nlp_task7.ipynb`, MultinomialNB vs balanced LinearSVC, 5 grounded disagreements) by Rahma (B)
