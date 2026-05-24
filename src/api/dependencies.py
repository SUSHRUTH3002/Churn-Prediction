"""FastAPI dependencies: model service singleton and database session."""

from __future__ import annotations

import time
from typing import Generator

import pandas as pd
import structlog
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    String,
    create_engine,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.config import settings
from src.exceptions import ModelNotLoadedError
from src.models.predict import load_production_model, predict

log = structlog.get_logger()


# ── Database ORM ──────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy models."""


class PredictionLog(Base):
    """SQLAlchemy model for the prediction_logs table."""

    __tablename__ = "prediction_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    prediction_id = Column(UUID(as_uuid=True), nullable=False, unique=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    features = Column(JSONB, nullable=False)
    churn_probability = Column(Float, nullable=False)
    will_churn = Column(Boolean, nullable=False)
    risk_tier = Column(String(10), nullable=False)
    model_version = Column(String(50), nullable=False)
    actual_churn = Column(Boolean, nullable=True)
    request_id = Column(String(36), nullable=True)


Index("idx_prediction_logs_created_at", PredictionLog.created_at)
Index("idx_prediction_logs_model_version", PredictionLog.model_version)


# ── Database session factory ──────────────────────────────────────────────

_engine = None
_SessionLocal = None


def _get_engine():
    """Lazily create the database engine."""
    global _engine
    if _engine is None:
        _engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)
    return _engine


def _get_session_factory():
    """Lazily create the session factory."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=_get_engine(), autocommit=False, autoflush=False)
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session.

    Yields:
        SQLAlchemy Session that is automatically closed after the request.
    """
    session_factory = _get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def check_db_connection() -> bool:
    """Check if the database connection is alive.

    Returns:
        True if the connection is healthy, False otherwise.
    """
    try:
        engine = _get_engine()
        with engine.connect() as conn:
            conn.execute(func.now().select())
        return True
    except Exception:
        return False


# ── Model service singleton ───────────────────────────────────────────────


class ModelService:
    """Singleton service that manages the production model lifecycle.

    Loads the model once at startup and provides prediction methods.
    """

    def __init__(self) -> None:
        self._model = None
        self._model_version: str | None = None
        self._load_time: float | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether a model has been loaded."""
        return self._model is not None

    @property
    def model_version(self) -> str | None:
        """Current model version string."""
        return self._model_version

    @property
    def load_time(self) -> float | None:
        """Time taken to load the model in seconds."""
        return self._load_time

    def load_model(self) -> None:
        """Load the production model from the MLflow registry.

        Raises:
            ModelNotLoadedError: If the model cannot be loaded.
        """
        start = time.monotonic()
        log.info("model_service_loading")
        try:
            self._model = load_production_model()
            self._load_time = time.monotonic() - start
            self._model_version = f"{settings.MODEL_NAME}/{settings.MODEL_STAGE}"
            log.info(
                "model_service_loaded",
                version=self._model_version,
                load_time_s=round(self._load_time, 3),
            )
        except Exception as exc:
            log.error("model_service_load_failed", error=str(exc))
            raise

    def predict(self, features: pd.DataFrame) -> tuple:
        """Run inference using the loaded model.

        Args:
            features: DataFrame of customer features.

        Returns:
            Tuple of (probabilities array, predictions array).

        Raises:
            ModelNotLoadedError: If no model is loaded.
        """
        if not self.is_loaded:
            raise ModelNotLoadedError("No model loaded. Call load_model() first.")
        return predict(self._model, features)


# Module-level singleton
_model_service: ModelService | None = None


def get_model_service() -> ModelService:
    """FastAPI dependency that returns the model service singleton.

    Returns:
        The ModelService instance.

    Raises:
        ModelNotLoadedError: If the model has not been loaded yet.
    """
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service


def init_model_service() -> ModelService:
    """Initialise and load the model service (called at startup).

    Returns:
        The loaded ModelService instance.
    """
    global _model_service
    _model_service = ModelService()
    _model_service.load_model()
    return _model_service


def set_model_service(service: ModelService) -> None:
    """Override the model service singleton (useful for testing).

    Args:
        service: A ModelService instance to use.
    """
    global _model_service
    _model_service = service
