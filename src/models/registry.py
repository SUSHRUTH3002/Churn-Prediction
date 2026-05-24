"""MLflow model registry: promote the best model to staging/production."""

from __future__ import annotations

import mlflow
from mlflow.tracking import MlflowClient
import structlog

from src.config import settings

log = structlog.get_logger()


def promote_best_model(
    experiment_name: str = "churn_prediction",
    model_name: str | None = None,
    metric_key: str = "val_roc_auc",
) -> str | None:
    """Select the best run and promote its model through the registry.

    Workflow:
        1. Query all runs in the experiment, sorted by the target metric.
        2. Find the best run that has a logged model artifact.
        3. Register the best run's model (if not already registered).
        4. Transition the new version to ``Staging``.
        5. If the staging AUC exceeds current ``Production`` AUC (or no production
           model exists), transition to ``Production``.

    Args:
        experiment_name: MLflow experiment name to search.
        model_name: Registered model name. Defaults to ``settings.MODEL_NAME``.
        metric_key: Metric to optimise when selecting the best run.

    Returns:
        The new model version string, or ``None`` if no valid runs found.
    """
    model_name = model_name or settings.MODEL_NAME
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    log.info("promoting_best_model", experiment=experiment_name, metric=metric_key)

    # Find the experiment
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        log.warning("experiment_not_found", experiment=experiment_name)
        return None

    # Query runs sorted by metric (descending) - get more candidates
    # to account for nested trial runs without models
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric_key} DESC"],
        max_results=50,
    )

    if not runs:
        log.warning("no_runs_found", experiment=experiment_name)
        return None

    # Find the best run that actually has a logged model artifact
    best_run = None
    best_auc = 0.0
    run_id = None
    
    for run in runs:
        current_run_id = run.info.run_id
        current_auc = run.data.metrics.get(metric_key, 0.0)
        
        # Check if this run has a model artifact
        try:
            artifacts = client.list_artifacts(current_run_id, path="model")
            if artifacts:  # Model artifact exists
                best_run = run
                best_auc = current_auc
                run_id = current_run_id
                log.info(
                    "best_run_with_model_found",
                    run_id=run_id,
                    auc=round(best_auc, 4),
                )
                break
        except Exception:
            # No model artifact in this run, continue to next
            continue
    
    if best_run is None or run_id is None:
        log.warning("no_runs_with_model_found", experiment=experiment_name)
        return None

    model_uri = f"runs:/{run_id}/model"

    # Register model
    result = mlflow.register_model(model_uri, model_name)
    new_version = result.version
    log.info("model_registered", model_name=model_name, version=new_version)

    # Transition to Staging
    client.transition_model_version_stage(
        name=model_name,
        version=new_version,
        stage="Staging",
    )
    log.info("model_staged", version=new_version)

    # Check whether to promote to Production
    production_versions = client.get_latest_versions(model_name, stages=["Production"])

    should_promote = True
    if production_versions:
        prod_version = production_versions[0]
        prod_run = client.get_run(prod_version.run_id)
        prod_auc = prod_run.data.metrics.get(metric_key, 0.0)
        log.info(
            "comparing_with_production",
            prod_version=prod_version.version,
            prod_auc=round(prod_auc, 4),
            new_auc=round(best_auc, 4),
        )
        should_promote = best_auc > prod_auc

    if should_promote:
        client.transition_model_version_stage(
            name=model_name,
            version=new_version,
            stage="Production",
        )
        log.info("model_promoted_to_production", version=new_version, auc=round(best_auc, 4))
    else:
        log.info(
            "promotion_skipped",
            reason="staging model does not beat production",
            version=new_version,
        )

    return new_version


if __name__ == "__main__":
    experiment_name = "churn_prediction"
    version = promote_best_model(experiment_name=experiment_name)