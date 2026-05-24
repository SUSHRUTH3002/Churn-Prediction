# Stage 1: builder — install dependencies
FROM python:3.12-slim AS builder
WORKDIR /app

RUN pip install --no-cache-dir poetry==2.1.1

COPY pyproject.toml ./
# Generate a requirements file from pyproject.toml and install
RUN poetry config virtualenvs.in-project true \
    && poetry install --no-interaction --no-ansi --no-root --only main 2>/dev/null || \
    pip install --no-cache-dir --target=/app/.venv/lib/python3.12/site-packages \
    fastapi uvicorn pandas numpy scikit-learn xgboost lightgbm mlflow \
    pydantic pydantic-settings structlog sqlalchemy psycopg2-binary \
    joblib python-dotenv httpx prometheus-client prometheus-fastapi-instrumentator

# Stage 2: runtime — minimal image
FROM python:3.12-slim AS runtime
WORKDIR /app

# Create a non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Copy virtual env from builder
COPY --from=builder /app/.venv .venv

# Copy application code
COPY src/ src/
COPY scripts/ scripts/

# Set environment
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1

# Create directories for data and artifacts
RUN mkdir -p data/raw data/processed artifacts \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
