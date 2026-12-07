from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import train

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the Credence credit-risk pipeline.")
    parser.add_argument("--data", help="Path to previously downloaded CSV.")
    parser.add_argument("--smote", action="store_true", help="Enable SMOTE within training folds.")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    result = train(args.data, str(ROOT), args.smote, args.cv_folds)
    print(f"Selected {result['selected_model']}; holdout ROC AUC={result['test_metrics']['roc_auc']:.4f}")
