"""Load the production model from MLflow registry and run inference."""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import structlog

from src.config import settings
from src.exceptions import ModelNotLoadedError, PredictionError

log = structlog.get_logger()


def load_production_model(
    model_name: str | None = None,
    stage: str | None = None,
) -> object:
    """Load the latest production model from the MLflow registry.

    Args:
        model_name: Registered model name. Defaults to ``settings.MODEL_NAME``.
        stage: Model stage to load. Defaults to ``settings.MODEL_STAGE``.

    Returns:
        A fitted sklearn Pipeline loaded from MLflow.

    Raises:
        ModelNotLoadedError: If the model cannot be loaded.
    """
    model_name = model_name or settings.MODEL_NAME
    stage = stage or settings.MODEL_STAGE
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

    model_uri = f"models:/{model_name}/{stage}"
    log.info("loading_production_model", model_uri=model_uri)

    try:
        model = mlflow.sklearn.load_model(model_uri)
        log.info("production_model_loaded", model_uri=model_uri)
        return model
    except Exception as exc:
        raise ModelNotLoadedError(
            f"Failed to load model '{model_name}' at stage '{stage}': {exc}"
        ) from exc


def predict(
    model: object,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a batch of customer features.

    Args:
        model: Fitted sklearn-compatible Pipeline with ``predict_proba``.
        features: DataFrame of customer features (one row per customer).

    Returns:
        Tuple of (churn probabilities, binary predictions at threshold 0.5).

    Raises:
        PredictionError: If inference fails.
    """
    log.info("running_inference", batch_size=len(features))

    try:
        probabilities = model.predict_proba(features)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        log.info(
            "inference_complete",
            batch_size=len(features),
            mean_probability=round(float(np.mean(probabilities)), 4),
        )
        return probabilities, predictions
    except Exception as exc:
        raise PredictionError(f"Model inference failed: {exc}") from exc
