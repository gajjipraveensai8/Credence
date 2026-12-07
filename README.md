# Credence — credit-risk scoring and fairness diagnostics

Credence is a reproducible credit-default risk project built around the UCI **Default of Credit Card Clients** dataset (dataset ID 350). It downloads the dataset through the official `ucimlrepo` client, performs a stratified train/validation/test experiment, stores a fitted pipeline and measured evaluation artifacts, and serves scores through FastAPI and Streamlit.

> **Responsible use:** this research/demo system is not a lending decision engine. Validate data lineage, calibration, applicable regulations, adverse-action obligations, fairness, and operational controls before any consequential use. Reported group differences are descriptive, not legal conclusions.

## Project layout

```text
app/                 FastAPI schemas, service, and seven API routes
dashboard/           Streamlit overview and scoring/fairness/monitoring pages
src/                 Data access, preprocessing, features, modeling, evaluation
database/            Prediction logging (SQLAlchemy when installed; sqlite3 fallback)
data/raw/            Downloaded source data (not committed)
data/processed/      Cleaned data (not committed)
models/              Serialized fitted pipeline (not committed)
reports/             Training metrics, model info, fairness results, model documentation
notebooks/            Reproducible, source-controlled analysis notebook
scripts/              Training, API/dashboard launch, and database initialization
tests/                Focused unit tests
```

The source dataset contains 23 predictors. The four demographic fields (`sex`, `education`, `marriage`, `age`) are intentionally held out from model inputs and used only in the fairness report; the predictive pipeline receives the remaining 19 base fields plus engineered financial/repayment summaries. No demographic data is accepted by the scoring API.

## Setup (Windows PowerShell)

```powershell
cd C:\Users\Gowtham\Desktop\datascientist\credence
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, run commands using `.\.venv\Scripts\python.exe`.

## Train and evaluate

```powershell
python scripts\train.py
```

The loader uses `ucimlrepo.fetch_ucirepo(id=350)`. If the package cannot be imported, it downloads the official UCI Excel file instead. Existing cached CSV data is reused. Training uses a fixed random seed and a stratified 70/15/15 split. Stratified 5-fold cross-validation is performed on the training partition only; candidates include Dummy, Logistic Regression, Decision Tree, Random Forest, and XGBoost/LightGBM when those imports are available. The selected model maximizes validation ROC AUC, and the 15% test set is evaluated once after selection. Demographic fields are kept separate for held-out fairness diagnostics.

```powershell
python scripts\train.py --cv-folds 3
python scripts\train.py --smote
```

SMOTE is opt-in. When enabled it is an imbalanced-learn pipeline step, so resampling occurs only inside training folds and the final training fit. Default models use class weighting where supported. Threshold selection minimizes validation-set cost using explicit defaults (false-negative cost 5, false-positive cost 1); the assumptions and selected threshold are stored with results and should be replaced with institution-approved costs.

Training writes the actual fitted pipeline to `models\credit_risk_pipeline.joblib`, holdout/CV metrics to `reports\metrics.json`, model metadata to `reports\model_info.json`, fairness diagnostics to `reports\fairness.json`, and cleaned data to `data\processed\`. These generated files are intentionally excluded from version control. Metrics are not present until a real training run succeeds.

## Run the services

```powershell
python scripts\init_db.py
python scripts\run_api.py
# In another terminal:
python scripts\run_dashboard.py
```

FastAPI docs are at `http://localhost:8000/docs`; Streamlit opens at `http://localhost:8501`. Routes:

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Service and model availability |
| GET | `/model-info` | Selected artifact and threshold |
| GET | `/metrics` | Experiment results |
| POST | `/predict` | Score one validated application |
| POST | `/predict-batch` | Score up to 500 applications |
| POST | `/explain` | Prediction and global coefficient/importance context |
| GET | `/monitoring` | Logged scoring-volume and score summary |

`CreditApplication` accepts only the 19 model features. See `reports\data_dictionary.md` for definitions and accepted units. To run with Docker, create `.env` from `.env.example`, train locally first so the model artifact exists, then use `docker compose up --build`.

## Tests and notebook

```powershell
python -m pytest -q
```

`notebooks\01_credit_risk_experiment.ipynb` documents data loading, class balance, split construction, feature separation, and generated experiment artifacts. Execute it from the project root after installing the requirements.

## Artifacts and limits

- `reports\model_card.md`, `reports\data_dictionary.md`, and `reports\executive_summary.md` describe intended use, fields, and methodology.
- `report\resume_evidence.md` records only the training, test, API smoke, and generated-artifact evidence produced in this workspace.
- Training outputs are generated from the real UCI data and include CV mean/std, validation results, final holdout metrics, costs, and fairness group rates.
- The dashboard/API do not claim causal explanations, calibration guarantees, policy compliance, or population-representative fairness.
- Monitoring covers scoring counts and predicted-risk aggregates only. It does not claim input drift or delayed-label performance without production data and outcomes.
- SQLite persistence is intended for local demos. Secure access, retention, migrations, backups, audit policy, rate limiting, authentication, and production monitoring must be added before deployment.
