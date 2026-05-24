"""Model training: baseline + XGBoost + LightGBM with Optuna tuning and MLflow tracking."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import structlog
from sklearn.linear_model import LogisticRegression

from src.config import settings
from src.features.pipeline import build_pipeline
from src.models.evaluate import evaluate_model

log = structlog.get_logger()

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _log_model_to_mlflow(
    pipeline: object,
    X_sample: pd.DataFrame,
    metrics: dict[str, float],
    params: dict[str, object],
    artifacts_dir: str | Path = "artifacts",
) -> None:
    """Log parameters, metrics, artifacts, and sklearn model to the active MLflow run."""
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)

    artifacts_path = Path(artifacts_dir)
    if artifacts_path.exists():
        for artifact in artifacts_path.iterdir():
            if artifact.is_file():
                mlflow.log_artifact(str(artifact))

    input_example = X_sample.head(1)
    signature = mlflow.models.infer_signature(
        input_example, np.array([0.5])
    )
    try:
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )
        log.info("model_logged_successfully")
    except Exception as e:
        log.error("model_logging_failed", error=str(e), error_type=type(e).__name__)
        raise


def train_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    experiment_name: str,
) -> tuple[object, dict[str, float]]:
    """Train a logistic regression baseline.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        experiment_name: MLflow experiment name.

    Returns:
        Tuple of (fitted pipeline, validation metrics dict).
    """
    log.info("training_baseline")
    
    mlflow.set_experiment(experiment_name)
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    pipeline = build_pipeline(model=model)

    with mlflow.start_run(run_name="baseline_logistic_regression") as run:
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_val, y_val, split_name="val")

        _log_model_to_mlflow(
            pipeline=pipeline,
            X_sample=X_train,
            metrics=metrics,
            params={"model_type": "LogisticRegression", "class_weight": "balanced"},
        )
        log.info("baseline_trained", run_id=run.info.run_id, **metrics)

    return pipeline, metrics


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    experiment_name: str,
    n_trials: int = 30,
) -> tuple[object, dict[str, float]]:
    """Train an XGBoost classifier with Optuna hyperparameter tuning.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        experiment_name: MLflow experiment name.
        n_trials: Number of Optuna optimisation trials.

    Returns:
        Tuple of (best fitted pipeline, best validation metrics dict).
    """
    from xgboost import XGBClassifier

    log.info("training_xgboost", n_trials=n_trials)
    mlflow.set_experiment(experiment_name)

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    best_pipeline = None
    best_metrics: dict[str, float] = {}
    best_auc = 0.0
    
    with mlflow.start_run(run_name="xgboost_optuna") as parent_run:

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_pipeline, best_metrics, best_auc

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "scale_pos_weight": scale_pos_weight,
                "random_state": 42,
                "use_label_encoder": False,
                "eval_metric": "logloss",
            }

            model = XGBClassifier(**params)
            pipeline = build_pipeline(model=model)

            with mlflow.start_run(
                run_name=f"xgb_trial_{trial.number}", nested=True
            ):
                pipeline.fit(X_train, y_train)
                metrics = evaluate_model(pipeline, X_val, y_val, split_name="val")
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)

                auc = metrics["val_roc_auc"]
                if auc > best_auc:
                    best_auc = auc
                    best_pipeline = pipeline
                    best_metrics = metrics

            return auc

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # Log best model under the parent run
        if best_pipeline is not None:
            _log_model_to_mlflow(
                pipeline=best_pipeline,
                X_sample=X_train,
                metrics=best_metrics,
                params={
                    "model_type": "XGBClassifier",
                    "best_trial": study.best_trial.number,
                    **{f"best_{k}": v for k, v in study.best_params.items()},
                },
            )

        log.info(
            "xgboost_trained",
            run_id=parent_run.info.run_id,
            best_trial=study.best_trial.number,
            best_auc=best_auc,
        )

    return best_pipeline, best_metrics


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    experiment_name: str,
    n_trials: int = 30,
) -> tuple[object, dict[str, float]]:
    """Train a LightGBM classifier with Optuna hyperparameter tuning.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        experiment_name: MLflow experiment name.
        n_trials: Number of Optuna optimisation trials.

    Returns:
        Tuple of (best fitted pipeline, best validation metrics dict).
    """
    from lightgbm import LGBMClassifier

    log.info("training_lightgbm", n_trials=n_trials)
    mlflow.set_experiment(experiment_name)

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = int((y_train == 0).sum())

    best_pipeline = None
    best_metrics: dict[str, float] = {}
    best_auc = 0.0
    
    with mlflow.start_run(run_name="lightgbm_optuna") as parent_run:

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_pipeline, best_metrics, best_auc

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "scale_pos_weight": neg_count / pos_count,
                "random_state": 42,
                "verbose": -1,
            }

            model = LGBMClassifier(**params)
            pipeline = build_pipeline(model=model)

            with mlflow.start_run(
                run_name=f"lgbm_trial_{trial.number}", nested=True
            ):
                pipeline.fit(X_train, y_train)
                metrics = evaluate_model(pipeline, X_val, y_val, split_name="val")
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)

                auc = metrics["val_roc_auc"]
                if auc > best_auc:
                    best_auc = auc
                    best_pipeline = pipeline
                    best_metrics = metrics

            return auc

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        if best_pipeline is not None:
            _log_model_to_mlflow(
                pipeline=best_pipeline,
                X_sample=X_train,
                metrics=best_metrics,
                params={
                    "model_type": "LGBMClassifier",
                    "best_trial": study.best_trial.number,
                    **{f"best_{k}": v for k, v in study.best_params.items()},
                },
            )

        log.info(
            "lightgbm_trained",
            run_id=parent_run.info.run_id,
            best_trial=study.best_trial.number,
            best_auc=best_auc,
        )

    return best_pipeline, best_metrics


def run_training_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    experiment_name: str = "churn_prediction",
    n_trials: int = 30,
) -> dict[str, tuple[object, dict[str, float]]]:
    """Run the full training experiment: baseline + XGBoost + LightGBM.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        experiment_name: MLflow experiment name.
        n_trials: Number of Optuna trials per boosted model.

    Returns:
        Dictionary mapping model name to (pipeline, metrics) tuple.
    """
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

    log.info(
        "starting_training_experiment",
        experiment=experiment_name,
        train_size=len(X_train),
        val_size=len(X_val),
    )

    results: dict[str, tuple[object, dict[str, float]]] = {}

    # 1. Baseline
    pipeline, metrics = train_baseline(X_train, y_train, X_val, y_val, experiment_name)
    results["baseline"] = (pipeline, metrics)

    # 2. XGBoost
    pipeline, metrics = train_xgboost(
        X_train, y_train, X_val, y_val, experiment_name, n_trials
    )
    results["xgboost"] = (pipeline, metrics)

    # 3. LightGBM
    pipeline, metrics = train_lightgbm(
        X_train, y_train, X_val, y_val, experiment_name, n_trials
    )
    results["lightgbm"] = (pipeline, metrics)

    # Summary
    for name, (_, m) in results.items():
        log.info(f"model_summary_{name}", **{k: round(v, 4) for k, v in m.items()})

    best_name = max(results, key=lambda n: results[n][1].get("val_roc_auc", 0))
    log.info("best_model", model=best_name, auc=results[best_name][1]["val_roc_auc"])

    return results
