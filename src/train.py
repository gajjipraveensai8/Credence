"""Reproducible stratified model training and artifact generation."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV

from src.cost_optimization import optimize_threshold, threshold_comparison
from src.data_loader import load_uci_dataset
from src.evaluate import classification_metrics
from src.fairness import fairness_report
from src.feature_engineering import CreditFeatureEngineer
from src.preprocessing import DEMOGRAPHIC_COLUMNS, MODEL_BASE_FEATURES, TARGET, clean_dataset, split_dataset

SEED = 42


def _candidate_models(seed: int) -> dict:
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
        "decision_tree": DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=20, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed,
        ),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.85,
            colsample_bytree=0.85, eval_metric="logloss", n_jobs=-1,
            random_state=seed, verbosity=0,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(
            n_estimators=250, learning_rate=0.04, class_weight="balanced",
            verbosity=-1, n_jobs=-1, random_state=seed,
        )
    except ImportError:
        pass
    return models


def _pipeline(estimator, use_smote: bool):
    steps = [
        ("feature_engineering", CreditFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
            steps.append(("smote", SMOTE(random_state=SEED)))
            steps.append(("classifier", estimator))
            return ImbPipeline(steps)
        except ImportError as exc:
            raise RuntimeError("SMOTE was requested but imbalanced-learn is not installed.") from exc
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def train(data_path: Optional[str] = None, output_dir: str = ".", use_smote: bool = False,
          cv_folds: int = 5, random_state: int = SEED) -> dict:
    """Train candidates on 70%, select on 15%, and report once on a 15% holdout."""
    root = Path(output_dir)
    load_dotenv(root / ".env")
    model_dir, report_dir, processed_dir = root / "models", root / "reports", root / "data" / "processed"
    for folder in (model_dir, report_dir, processed_dir):
        folder.mkdir(parents=True, exist_ok=True)
    configured_data_path = os.getenv("CREDENCE_DATA_PATH")
    selected_data_path = Path(data_path or configured_data_path or "data/raw/default_of_credit_card_clients.csv")
    if not selected_data_path.is_absolute():
        selected_data_path = root / selected_data_path
    raw = load_uci_dataset(selected_data_path)
    data = clean_dataset(raw)
    data.to_csv(processed_dir / "cleaned_credit_default.csv", index=False)
    train_df, validation_df, test_df = split_dataset(data, random_state=random_state)
    features = MODEL_BASE_FEATURES
    X_train, y_train = train_df[features], train_df[TARGET]
    X_val, y_val = validation_df[features], validation_df[TARGET]
    X_test, y_test = test_df[features], test_df[TARGET]
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_results = {}
    validation_results = {}
    fitted = {}
    tuning_results = {}

    original_lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state)),
    ])
    engineered_lr = _pipeline(
        LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state),
        use_smote=False,
    )
    original_lr.fit(X_train, y_train)
    engineered_lr.fit(X_train, y_train)
    original_probability = original_lr.predict_proba(X_val)[:, 1]
    engineered_probability = engineered_lr.predict_proba(X_val)[:, 1]
    ablation = {
        "original_19_features": float(classification_metrics(y_val, original_probability)["roc_auc"]),
        "engineered_features": float(classification_metrics(y_val, engineered_probability)["roc_auc"]),
        "engineered_feature_count": int(len(CreditFeatureEngineer().get_feature_names_out(features))),
    }

    for name, estimator in _candidate_models(random_state).items():
        pipeline = _pipeline(estimator, use_smote)
        scoring = {"roc_auc": "roc_auc", "average_precision": "average_precision", "balanced_accuracy": "balanced_accuracy"}
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=scoring,
                                n_jobs=1, error_score="raise")
        if name == "xgboost":
            search = RandomizedSearchCV(
                pipeline,
                param_distributions={
                    "classifier__n_estimators": [150, 250, 350],
                    "classifier__max_depth": [3, 4, 6],
                    "classifier__learning_rate": [0.02, 0.04, 0.08],
                    "classifier__subsample": [0.75, 0.85, 1.0],
                    "classifier__colsample_bytree": [0.75, 0.85, 1.0],
                },
                n_iter=8, scoring="roc_auc", cv=folds, random_state=random_state,
                n_jobs=1, refit=True,
            )
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_
            tuning_results[name] = {
                "best_params": search.best_params_,
                "best_cv_roc_auc": float(search.best_score_),
            }
        pipeline.fit(X_train, y_train)
        val_probability = pipeline.predict_proba(X_val)[:, 1]
        cv_results[name] = {
            metric: {"mean": float(np.mean(scores[f"test_{metric}"])),
                     "std": float(np.std(scores[f"test_{metric}"], ddof=1))}
            for metric in scoring
        }
        validation_results[name] = classification_metrics(y_val, val_probability)
        fitted[name] = pipeline

    selected_name = max(validation_results, key=lambda model: validation_results[model]["roc_auc"])
    threshold_result = optimize_threshold(y_val, fitted[selected_name].predict_proba(X_val)[:, 1])
    threshold_comparison_result = threshold_comparison(
        y_val, fitted[selected_name].predict_proba(X_val)[:, 1],
    )
    threshold = threshold_result["threshold"]
    final_model = _pipeline(_candidate_models(random_state)[selected_name], use_smote)
    combined = pd.concat([train_df, validation_df], ignore_index=True)
    final_model.fit(combined[features], combined[TARGET])
    probabilities = final_model.predict_proba(X_test[features])[:, 1]
    test_metrics = classification_metrics(y_test, probabilities, threshold)
    fairness = fairness_report(test_df[DEMOGRAPHIC_COLUMNS], y_test, probabilities, threshold)

    model_path = model_dir / "credit_risk_pipeline.joblib"
    joblib.dump(final_model, model_path)
    summary = {
        "dataset": "UCI Default of Credit Card Clients (dataset id 350)",
        "rows_used": int(len(data)),
        "split_sizes": {"train": int(len(train_df)), "validation": int(len(validation_df)), "test": int(len(test_df))},
        "feature_columns": features,
        "excluded_demographic_columns": DEMOGRAPHIC_COLUMNS,
        "target": TARGET,
        "selected_model": selected_name,
        "selection_metric": "validation ROC AUC",
        "cross_validation": cv_results,
        "validation_metrics": validation_results,
        "test_metrics": test_metrics,
        "cost_threshold": threshold_result,
        "threshold_comparison": threshold_comparison_result,
        "hyperparameter_tuning": tuning_results,
        "feature_ablation": ablation,
        "fairness": fairness,
        "smote_enabled_in_training_cv_and_fit": bool(use_smote),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    model_info = {
        "model_name": selected_name,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "model_path": str(model_path),
        "target": TARGET,
        "features": features,
        "excluded_demographics": DEMOGRAPHIC_COLUMNS,
        "decision_threshold": float(threshold),
        "test_metrics": test_metrics,
        "dataset": summary["dataset"],
        "created_at": summary["created_at"],
    }
    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (report_dir / "model_info.json").write_text(json.dumps(model_info, indent=2, allow_nan=False), encoding="utf-8")
    (report_dir / "fairness.json").write_text(json.dumps(fairness, indent=2, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to previously downloaded CSV.")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--smote", action="store_true", help="Apply SMOTE only inside training folds.")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    result = train(args.data, args.output_dir, args.smote, args.cv_folds)
    print(json.dumps({"selected_model": result["selected_model"], "test_metrics": result["test_metrics"]}, indent=2))
