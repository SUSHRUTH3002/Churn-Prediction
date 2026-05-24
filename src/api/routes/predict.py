"""Prediction endpoints: single and batch churn predictions."""

from __future__ import annotations

import time
import uuid

import pandas as pd
import structlog
from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from src.api.dependencies import PredictionLog, get_db, get_model_service, ModelService
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ChurnPrediction,
    CustomerFeatures,
)

log = structlog.get_logger()

router = APIRouter(tags=["predictions"])


def _risk_tier(probability: float) -> str:
    """Map a churn probability to a risk tier.

    Args:
        probability: Predicted churn probability.

    Returns:
        One of ``"low"``, ``"medium"``, or ``"high"``.
    """
    if probability < 0.3:
        return "low"
    elif probability < 0.6:
        return "medium"
    return "high"


def _features_to_dataframe(customers: list[CustomerFeatures]) -> pd.DataFrame:
    """Convert a list of Pydantic customer models to a DataFrame.

    Args:
        customers: List of CustomerFeatures objects.

    Returns:
        DataFrame with one row per customer.
    """
    return pd.DataFrame([c.model_dump() for c in customers])


def _log_prediction(
    db: Session,
    prediction: ChurnPrediction,
    features: dict,
    request_id: str | None,
) -> None:
    """Persist a prediction record to the database.

    Args:
        db: SQLAlchemy session.
        prediction: The prediction result.
        features: Raw input features dict.
        request_id: Request ID from middleware.
    """
    try:
        record = PredictionLog(
            prediction_id=prediction.prediction_id,
            features=features,
            churn_probability=prediction.churn_probability,
            will_churn=prediction.will_churn,
            risk_tier=prediction.risk_tier,
            model_version=prediction.model_version,
            request_id=request_id,
        )
        db.add(record)
        db.commit()
    except Exception as exc:
        db.rollback()
        log.warning("prediction_log_failed", error=str(exc))


@router.post("/predict", response_model=ChurnPrediction)
def predict_single(
    customer: CustomerFeatures,
    request: Request,
    model_service: ModelService = Depends(get_model_service),
    db: Session = Depends(get_db),
) -> ChurnPrediction:
    """Predict churn probability for a single customer.

    Args:
        customer: Customer feature inputs.
        request: FastAPI request object.
        model_service: Injected model service.
        db: Injected database session.

    Returns:
        ChurnPrediction with probability, risk tier, and metadata.
    """
    request_id = getattr(request.state, "request_id", None)
    start = time.monotonic()

    features_df = _features_to_dataframe([customer])
    probabilities, _ = model_service.predict(features_df)

    prob = float(probabilities[0])
    prediction_id = str(uuid.uuid4())
    tier = _risk_tier(prob)

    result = ChurnPrediction(
        customer_id=None,
        churn_probability=round(prob, 6),
        will_churn=prob >= 0.5,
        risk_tier=tier,
        model_version=model_service.model_version or "unknown",
        prediction_id=prediction_id,
    )

    latency_ms = round((time.monotonic() - start) * 1000, 2)
    log.info(
        "prediction_complete",
        prediction_id=prediction_id,
        churn_probability=round(prob, 4),
        risk_tier=tier,
        latency_ms=latency_ms,
        request_id=request_id,
    )

    _log_prediction(db, result, customer.model_dump(), request_id)

    return result


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    batch: BatchPredictionRequest,
    request: Request,
    model_service: ModelService = Depends(get_model_service),
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    """Predict churn for a batch of customers.

    Runs a single ``predict_proba()`` call on the full batch for efficiency.

    Args:
        batch: Batch of customer features.
        request: FastAPI request object.
        model_service: Injected model service.
        db: Injected database session.

    Returns:
        BatchPredictionResponse with all predictions and metadata.
    """
    request_id = getattr(request.state, "request_id", None)
    start = time.monotonic()

    features_df = _features_to_dataframe(batch.customers)
    probabilities, _ = model_service.predict(features_df)

    predictions = []
    for i, prob in enumerate(probabilities):
        prob_val = float(prob)
        prediction_id = str(uuid.uuid4())
        tier = _risk_tier(prob_val)

        pred = ChurnPrediction(
            customer_id=None,
            churn_probability=round(prob_val, 6),
            will_churn=prob_val >= 0.5,
            risk_tier=tier,
            model_version=model_service.model_version or "unknown",
            prediction_id=prediction_id,
        )
        predictions.append(pred)

        _log_prediction(db, pred, batch.customers[i].model_dump(), request_id)

    latency_ms = round((time.monotonic() - start) * 1000, 2)
    log.info(
        "batch_prediction_complete",
        batch_size=len(predictions),
        latency_ms=latency_ms,
        request_id=request_id,
    )

    return BatchPredictionResponse(
        predictions=predictions,
        total=len(predictions),
        model_version=model_service.model_version or "unknown",
    )
