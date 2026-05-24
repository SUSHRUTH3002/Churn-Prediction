"""Health and readiness check endpoints."""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, Depends, Response

from src.api.dependencies import check_db_connection, get_model_service, ModelService
from src.api.schemas import HealthResponse

log = structlog.get_logger()

router = APIRouter(tags=["health"])

_startup_time: float = time.monotonic()


def set_startup_time() -> None:
    """Record the application startup time."""
    global _startup_time
    _startup_time = time.monotonic()


@router.get("/health", response_model=HealthResponse)
def health_check(
    response: Response,
    model_service: ModelService = Depends(get_model_service),
) -> HealthResponse:
    """Basic health check.

    Returns 200 if the model is loaded, 503 otherwise.

    Args:
        response: FastAPI Response for setting status codes.
        model_service: Injected model service.

    Returns:
        HealthResponse with status and model information.
    """
    uptime = time.monotonic() - _startup_time

    if model_service.is_loaded:
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version=model_service.model_version,
            uptime_seconds=round(uptime, 2),
        )

    response.status_code = 503
    return HealthResponse(
        status="unhealthy",
        model_loaded=False,
        model_version=None,
        uptime_seconds=round(uptime, 2),
    )


@router.get("/ready", response_model=HealthResponse)
def readiness_check(
    response: Response,
    model_service: ModelService = Depends(get_model_service),
) -> HealthResponse:
    """Readiness check: model loaded AND database connection alive.

    Returns 200 only when both conditions are met.

    Args:
        response: FastAPI Response for setting status codes.
        model_service: Injected model service.

    Returns:
        HealthResponse with status and model information.
    """
    uptime = time.monotonic() - _startup_time
    model_ok = model_service.is_loaded
    db_ok = check_db_connection()

    if model_ok and db_ok:
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version=model_service.model_version,
            uptime_seconds=round(uptime, 2),
        )

    status = "degraded" if model_ok or db_ok else "unhealthy"
    response.status_code = 503
    return HealthResponse(
        status=status,
        model_loaded=model_ok,
        model_version=model_service.model_version if model_ok else None,
        uptime_seconds=round(uptime, 2),
    )
