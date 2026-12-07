# Credence — resume evidence

Actual evidence from the 2026-12-06 run of the UCI Default of Credit Card Clients project:

- Trained and evaluated 6 classifiers on 30,000 records using a reproducible stratified 70/15/15 split (21,000/4,500/4,500).
- Evaluated 19 original financial inputs and 33 transformed/base features after the leakage-conscious feature engineering pipeline.
- Tuned XGBoost with 8-configuration randomized search; tuned 3-fold validation ROC-AUC was 0.7857.
- Compared 6 CV candidates: XGBoost achieved 0.7831 mean 3-fold ROC-AUC (0.0117 standard deviation); LightGBM was 0.7759 and the Dummy baseline was 0.5000.
- Improved holdout ROC-AUC over Dummy from 0.5000 to 0.7839 and validation ROC-AUC in a logistic ablation from 0.7289 to 0.7678 with engineered features.
- Measured holdout test ROC-AUC 0.7839, PR-AUC 0.5622, precision 0.3641, recall 0.7769, and F1 0.4958 at the validation-selected minimum-cost threshold of 0.1525.
- Reduced illustrative validation cost from 0.7309 per account at threshold 0.5 to 0.5340 at the minimum-cost threshold, a 26.9% reduction under the 5:1 missed-default to review-cost assumption.

Verified implementation evidence:

- 7 pytest tests passed.
- FastAPI exposes 7 routes: health, model-info, metrics, predict, predict-batch, explain, and monitoring.
- SQLite/MySQL-compatible database initialization and parameterized prediction logging were implemented.
- FastAPI, Streamlit, Docker, Docker Compose, training scripts, notebooks, model artifacts, fairness diagnostics, SHAP fallback/local contributions, and batch CSV scoring were implemented.
- Deployment status: runnable locally; Docker configuration provided. External production infrastructure was not claimed or deployed.
