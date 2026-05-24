"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the churn prediction platform.

    All values are loaded from environment variables or a `.env` file.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # MLflow
    MLFLOW_TRACKING_URI: str = "http://mlflow:5000"
    MODEL_NAME: str = "churn_model"
    MODEL_STAGE: str = "Production"

    # Database
    DATABASE_URL: str = "postgresql://churn_user:churn_pass@localhost:5432/churn"

    # Logging
    LOG_LEVEL: str = "INFO"

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Data paths
    DATA_RAW_PATH: str = "data/raw"
    DATA_PROCESSED_PATH: str = "data/processed"

    # Monitoring
    EVIDENTLY_REFERENCE_PATH: str = "data/processed/reference.parquet"


settings = Settings()
