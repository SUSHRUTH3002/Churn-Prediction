"""Entrypoint script: full training run with MLflow experiment tracking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import structlog

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.data.ingestion import load_raw_data
from src.data.splitting import create_splits
from src.models.registry import promote_best_model
from src.models.train import run_training_experiment

log = structlog.get_logger()


def main() -> None:
    """Parse CLI arguments and execute the full training pipeline."""
    parser = argparse.ArgumentParser(description="Run churn model training pipeline")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(Path(settings.DATA_RAW_PATH) / "WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        help="Path to the raw CSV file.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="churn_prediction",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Number of Optuna trials per boosted model.",
    )
    parser.add_argument(
        "--skip-promote",
        action="store_true",
        help="Skip model promotion step.",
    )
    args = parser.parse_args()

    log.info("pipeline_start", data_path=args.data_path, experiment=args.experiment_name)

    # 1. Ingest
    df = load_raw_data(args.data_path)
    
    # 2. Split
    splits = create_splits(df)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    
    # 3. Train all models
    results = run_training_experiment(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        experiment_name=args.experiment_name,
        n_trials=args.n_trials,
    )
    
    # 4. Evaluate best model on test set
    X_test, y_test = splits["test"]
    best_name = max(results, key=lambda n: results[n][1].get("val_roc_auc", 0))
    best_pipeline = results[best_name][0]
    
    from src.models.evaluate import evaluate_model

    test_metrics = evaluate_model(best_pipeline, X_test, y_test, split_name="test")
    log.info("test_evaluation", model=best_name, **test_metrics)
    
    # 5. Promote
    if not args.skip_promote:
        version = promote_best_model(experiment_name=args.experiment_name)
        log.info("pipeline_complete", promoted_version=version)
    else:
        log.info("pipeline_complete", promotion="skipped")


if __name__ == "__main__":
    main()
