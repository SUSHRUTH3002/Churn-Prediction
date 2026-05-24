"""FastAPI application factory with lifespan management."""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.middleware import RequestIDMiddleware, RequestLoggingMiddleware
from src.api.routes import health, predict
from src.config import settings

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load model on startup, log on shutdown.

    Args:
        app: The FastAPI application instance.
    """
    log.info("app_starting", host=settings.API_HOST, port=settings.API_PORT)

    # Try to load the production model; continue degraded if unavailable
    try:
        from src.api.dependencies import init_model_service

        init_model_service()
        log.info("model_loaded_at_startup")
    except Exception as exc:
        log.warning(
            "model_load_skipped_at_startup",
            error=str(exc),
            message="API will start in degraded mode. /health will return 503.",
        )

    from src.api.routes.health import set_startup_time

    set_startup_time()

    yield

    log.info("app_shutting_down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI app with all routes and middleware.
    """
    app = FastAPI(
        title="Churn Prediction API",
        description=(
            "Production REST API for predicting customer churn probability. "
            "Supports single and batch predictions with MLflow model registry integration."
        ),
        version="1.0.0",
        contact={"name": "Churn Platform Team"},
        lifespan=lifespan,
    )

    # ── Middleware (order matters: outermost first) ──
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",  # Streamlit dashboard
            "http://streamlit:8501",
            "*",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ──
    app.include_router(predict.router)
    app.include_router(health.router)

    # ── Prometheus metrics ──
    try:
        from prometheus_fastapi_instrumentator import Instrumentator

        Instrumentator().instrument(app).expose(app, endpoint="/metrics")
        log.info("prometheus_metrics_enabled")
    except ImportError:
        log.warning("prometheus_fastapi_instrumentator_not_installed")

    return app


# Module-level app instance for uvicorn
app = create_app()
