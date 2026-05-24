"""Initialise PostgreSQL tables for prediction logging."""

from __future__ import annotations

import sys
from pathlib import Path

import structlog
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings

log = structlog.get_logger()


class Base(DeclarativeBase):
    pass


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


def seed_database() -> None:
    """Create all tables in the configured PostgreSQL database."""
    log.info("seeding_database", url=settings.DATABASE_URL.split("@")[-1])
    engine = create_engine(settings.DATABASE_URL)
    Base.metadata.create_all(engine)
    log.info("database_seeded")
    engine.dispose()


if __name__ == "__main__":
    seed_database()
