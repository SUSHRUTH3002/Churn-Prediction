"""Daily data quality and drift detection DAG.

Runs daily at 6:00 AM UTC. Loads recent predictions, compares against the
training reference data, and triggers retraining if significant drift is detected.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

default_args = {
    "owner": "churn-platform",
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
    "email_on_failure": True,
}


def _load_recent_predictions(**kwargs):
    """Query the last 24 hours of predictions from the database."""
    import json
    from datetime import datetime, timedelta, timezone

    import pandas as pd
    import structlog
    from sqlalchemy import create_engine, text

    from src.config import settings

    log = structlog.get_logger()
    engine = create_engine(settings.DATABASE_URL)

    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)

    query = text(
        "SELECT features, churn_probability, will_churn, created_at "
        "FROM prediction_logs WHERE created_at >= :cutoff ORDER BY created_at DESC"
    )

    with engine.connect() as conn:
        result = conn.execute(query, {"cutoff": cutoff})
        rows = result.fetchall()

    if not rows:
        log.warning("no_recent_predictions", cutoff=str(cutoff))
        kwargs["ti"].xcom_push(key="has_data", value=False)
        return

    # Expand JSONB features into columns
    records = []
    for row in rows:
        features = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        features["churn_probability"] = row[1]
        features["will_churn"] = row[2]
        records.append(features)

    df = pd.DataFrame(records)
    current_path = f"{settings.DATA_PROCESSED_PATH}/current_predictions.parquet"
    df.to_parquet(current_path, index=False)

    kwargs["ti"].xcom_push(key="current_data_path", value=current_path)
    kwargs["ti"].xcom_push(key="has_data", value=True)
    kwargs["ti"].xcom_push(key="prediction_count", value=len(df))
    log.info("recent_predictions_loaded", count=len(df))

    engine.dispose()


def _run_drift_report(**kwargs):
    """Generate an Evidently drift report comparing current vs reference data."""
    import pandas as pd
    import structlog

    from src.config import settings

    log = structlog.get_logger()

    has_data = kwargs["ti"].xcom_pull(key="has_data", task_ids="load_recent_predictions")
    if not has_data:
        log.info("drift_check_skipped", reason="no recent predictions")
        kwargs["ti"].xcom_push(key="drift_detected", value=False)
        kwargs["ti"].xcom_push(key="drifted_columns_count", value=0)
        return

    current_path = kwargs["ti"].xcom_pull(
        key="current_data_path", task_ids="load_recent_predictions"
    )
    current_data = pd.read_parquet(current_path)

    # Load reference data (training set)
    reference_path = settings.EVIDENTLY_REFERENCE_PATH
    try:
        reference_data = pd.read_parquet(reference_path)
    except FileNotFoundError:
        # Fall back to train split
        reference_data = pd.read_parquet(f"{settings.DATA_PROCESSED_PATH}/train.parquet")

    # Only compare overlapping feature columns
    common_cols = [c for c in reference_data.columns if c in current_data.columns]
    reference_data = reference_data[common_cols]
    current_data = current_data[common_cols]

    try:
        from monitoring.evidently_report import generate_drift_report

        report_result = generate_drift_report(
            reference_data=reference_data,
            current_data=current_data,
            output_path="artifacts/drift_report.html",
        )
        drift_detected = report_result.get("dataset_drift", False)
        drifted_count = len(report_result.get("drifted_columns", []))
    except Exception as exc:
        log.warning("drift_report_failed", error=str(exc))
        drift_detected = False
        drifted_count = 0

    kwargs["ti"].xcom_push(key="drift_detected", value=drift_detected)
    kwargs["ti"].xcom_push(key="drifted_columns_count", value=drifted_count)
    log.info(
        "drift_report_complete",
        drift_detected=drift_detected,
        drifted_columns=drifted_count,
    )


def _check_drift_threshold(**kwargs):
    """Decide whether to trigger retraining based on drift severity."""
    import structlog

    log = structlog.get_logger()

    drift_detected = kwargs["ti"].xcom_pull(key="drift_detected", task_ids="run_drift_report")
    drifted_count = kwargs["ti"].xcom_pull(
        key="drifted_columns_count", task_ids="run_drift_report"
    )

    if drift_detected and drifted_count > 3:
        log.warning(
            "drift_threshold_exceeded",
            drifted_columns=drifted_count,
            action="triggering retraining",
        )
        return "trigger_retraining"

    log.info("drift_within_threshold", drifted_columns=drifted_count)
    return "skip_retraining"


def _skip_retraining(**kwargs):
    """No-op task when drift is within acceptable limits."""
    import structlog

    log = structlog.get_logger()
    log.info("retraining_not_needed")


with DAG(
    dag_id="churn_daily_drift_check",
    default_args=default_args,
    description="Daily data drift detection and conditional retraining trigger",
    schedule="0 6 * * *",  # Every day at 6:00 AM UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["churn", "monitoring", "drift"],
) as dag:

    load_predictions = PythonOperator(
        task_id="load_recent_predictions",
        python_callable=_load_recent_predictions,
    )

    drift_report = PythonOperator(
        task_id="run_drift_report",
        python_callable=_run_drift_report,
    )

    check_threshold = BranchPythonOperator(
        task_id="check_drift_threshold",
        python_callable=_check_drift_threshold,
    )

    trigger_retrain = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="churn_weekly_retraining",
        wait_for_completion=False,
    )

    skip_retrain = PythonOperator(
        task_id="skip_retraining",
        python_callable=_skip_retraining,
    )

    load_predictions >> drift_report >> check_threshold
    check_threshold >> [trigger_retrain, skip_retrain]
