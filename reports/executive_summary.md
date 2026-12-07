# Executive summary

Credence provides a reproducible experiment and local serving application for the UCI Default of Credit Card Clients dataset. The project is structured for source retrieval, schema checks, leakage-conscious feature engineering, model comparison, holdout evaluation, fairness diagnostics, persistence, API scoring, and a multi-page dashboard.

The experiment is designed around a stratified 70/15/15 split. Candidate estimators are compared with stratified cross-validation on training data and selected using validation ROC AUC. The selected pipeline is refit on train plus validation, then reported once on the untouched test split. Demographic columns are not model inputs. The validation threshold uses a documented illustrative cost matrix and can be changed to organization-approved values.

**Results are not embedded in this document.** Run `python scripts/train.py` to generate measured metrics and model artifacts from the actual downloaded dataset. Inspect `metrics.json`, `model_info.json`, and `fairness.json` before interpreting any performance result. The application is a research/demo project and is not ready for automated lending decisions.
