"""Weekly churn model retraining DAG.

Runs every Monday at 2:00 AM UTC. Ingests fresh data, creates splits,
trains all models with Optuna tuning, and promotes the best to production.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.trigger_rule import TriggerRule

default_args = {
    "owner": "churn-platform",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email_on_retry": False,
}


def _ingest_data(**kwargs):
    """Load and validate raw data."""
    import structlog

    from src.config import settings
    from src.data.ingestion import load_raw_data

    log = structlog.get_logger()
    data_path = f"{settings.DATA_RAW_PATH}/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    log.info("dag_ingest_start", path=data_path)
    df = load_raw_data(data_path)
    # Save to processed so downstream tasks can pick it up
    import os

    os.makedirs(settings.DATA_PROCESSED_PATH, exist_ok=True)
    interim_path = f"{settings.DATA_PROCESSED_PATH}/ingested.parquet"
    df.to_parquet(interim_path, index=False)
    kwargs["ti"].xcom_push(key="ingested_path", value=interim_path)
    log.info("dag_ingest_complete", rows=len(df))


def _create_splits(**kwargs):
    """Create stratified train/val/test splits."""
    import pandas as pd
    import structlog

    from src.data.splitting import create_splits

    log = structlog.get_logger()
    ingested_path = kwargs["ti"].xcom_pull(key="ingested_path", task_ids="ingest_data")
    df = pd.read_parquet(ingested_path)
    splits = create_splits(df)
    log.info(
        "dag_splits_created",
        train=len(splits["train"][0]),
        val=len(splits["val"][0]),
        test=len(splits["test"][0]),
    )


def _run_training(**kwargs):
    """Run the full training experiment."""
    import pandas as pd
    import structlog

    from src.config import settings
    from src.features.constants import TARGET_COL
    from src.models.train import run_training_experiment

    log = structlog.get_logger()

    train_df = pd.read_parquet(f"{settings.DATA_PROCESSED_PATH}/train.parquet")
    val_df = pd.read_parquet(f"{settings.DATA_PROCESSED_PATH}/val.parquet")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL]

    results = run_training_experiment(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        experiment_name="churn_prediction",
        n_trials=30,
    )

    best_name = max(results, key=lambda n: results[n][1].get("val_roc_auc", 0))
    best_auc = results[best_name][1]["val_roc_auc"]
    kwargs["ti"].xcom_push(key="best_model", value=best_name)
    kwargs["ti"].xcom_push(key="best_auc", value=best_auc)
    log.info("dag_training_complete", best_model=best_name, best_auc=round(best_auc, 4))


def _promote_model(**kwargs):
    """Promote the best model to production."""
    import structlog

    from src.models.registry import promote_best_model

    log = structlog.get_logger()
    version = promote_best_model(experiment_name="churn_prediction")
    log.info("dag_model_promoted", version=version)


def _notify_success(**kwargs):
    """Log a success notification (stub for Slack/email integration)."""
    import structlog

    log = structlog.get_logger()
    best_model = kwargs["ti"].xcom_pull(key="best_model", task_ids="run_training")
    best_auc = kwargs["ti"].xcom_pull(key="best_auc", task_ids="run_training")
    log.info(
        "retraining_pipeline_success",
        best_model=best_model,
        best_auc=best_auc,
        message="Weekly retraining completed successfully. Model promoted.",
    )


with DAG(
    dag_id="churn_weekly_retraining",
    default_args=default_args,
    description="Weekly churn model retraining pipeline",
    schedule="0 2 * * 1",  # Every Monday at 2:00 AM UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["churn", "ml", "retraining"],
) as dag:

    ingest = PythonOperator(
        task_id="ingest_data",
        python_callable=_ingest_data,
    )

    split = PythonOperator(
        task_id="create_splits",
        python_callable=_create_splits,
    )

    train = PythonOperator(
        task_id="run_training",
        python_callable=_run_training,
    )

    promote = PythonOperator(
        task_id="promote_model",
        python_callable=_promote_model,
        trigger_rule=TriggerRule.ALL_SUCCESS,
    )

    notify = PythonOperator(
        task_id="notify_success",
        python_callable=_notify_success,
        trigger_rule=TriggerRule.ALL_SUCCESS,
    )

    ingest >> split >> train >> promote >> notify
