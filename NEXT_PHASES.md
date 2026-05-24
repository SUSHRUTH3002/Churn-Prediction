# Remaining Phases — Implementation Reference

> This file tracks what remains to be built after phases 1–3.
> Copilot should read this file to continue the build.

---

## PHASE 4 — FastAPI Serving Layer

### Files to create

| File | Purpose |
|------|---------|
| `src/api/schemas.py` | Pydantic v2 request/response models (`CustomerFeatures`, `ChurnPrediction`, `BatchPredictionRequest`, `BatchPredictionResponse`, `HealthResponse`) |
| `src/api/dependencies.py` | `ModelService` singleton, `get_model_service()` dependency, `get_db()` SQLAlchemy session dependency, SQLAlchemy `PredictionLog` ORM model |
| `src/api/routes/predict.py` | `POST /predict` (single) and `POST /predict/batch` (batch). Inject `ModelService`, log to DB, return `ChurnPrediction` / `BatchPredictionResponse` |
| `src/api/routes/health.py` | `GET /health` (model loaded → 200, else 503) and `GET /ready` (model + DB live → 200) |
| `src/api/middleware.py` | `X-Request-ID` header middleware, request logging middleware (method, path, status, latency, request_id) via structlog JSON |
| `src/api/main.py` | FastAPI app factory with `lifespan` (load model on startup), include routers, add middleware, `prometheus_fastapi_instrumentator`, CORS, OpenAPI metadata |

### Key details
- `CustomerFeatures`: 19 fields with `Literal` types, `Field()` with descriptions/examples.
- `ChurnPrediction`: `customer_id`, `churn_probability`, `will_churn`, `risk_tier` (low/medium/high based on <0.3 / 0.3–0.6 / >0.6), `model_version`, `prediction_id` (UUID4).
- `BatchPredictionRequest`: list of `CustomerFeatures`, min 1 max 1000.
- Prediction logging: insert to `prediction_logs` table with timestamp, features JSON, prediction, score, model_version.
- `ModelService`: loads Production model from MLflow at startup, exposes `.predict()`.

### Tests to create
| File | Tests |
|------|-------|
| `tests/unit/test_schemas.py` | Pydantic schema validation: valid input passes, invalid tenure/types rejected |
| `tests/integration/test_predict_endpoint.py` | POST /predict 200 valid, 422 invalid, batch count, batch <2s for 1000 items |
| `tests/integration/test_health_endpoint.py` | GET /health 200 when model loaded, response matches HealthResponse |

---

## PHASE 5 — Docker, Docker Compose & Airflow

### Files to create

| File | Purpose |
|------|---------|
| `Dockerfile` | Multi-stage: builder (poetry install) + runtime (non-root user, HEALTHCHECK) |
| `Dockerfile.airflow` | Extends `apache/airflow:2.8.1` with project deps |
| `docker-compose.yml` | 7 services: postgres, mlflow, api, airflow-webserver, airflow-scheduler, prometheus, grafana, streamlit |
| `docker-compose.override.yml` | Local dev overrides (volume mounts, debug ports) |
| `dags/churn_retraining_dag.py` | Weekly DAG: ingest → split → train → promote → notify |
| `dags/data_quality_dag.py` | Daily DAG: load predictions → drift report → check threshold → trigger retraining |

### Key details
- All services on `churn-network` bridge.
- Named volumes for postgres data, mlflow artifacts.
- Airflow `LocalExecutor`, PostgreSQL backend.
- Prometheus scrapes `api:8000/metrics` every 15s.
- Grafana auto-provisions dashboard from `monitoring/grafana/dashboard.json`.

---

## PHASE 6 — Monitoring, Drift Detection & Dashboard

### Files to create

| File | Purpose |
|------|---------|
| `monitoring/evidently_report.py` | `generate_drift_report(reference, current, output)` → HTML + JSON, return drift summary dict |
| `monitoring/prometheus_metrics.py` | Custom Prometheus counters/histograms/gauges |
| `monitoring/prometheus.yml` | Scrape config for churn-api |
| `monitoring/grafana/dashboard.json` | Importable Grafana dashboard |
| `dashboard/app.py` | Streamlit: header, live prediction form, model performance, drift status |

### Key details
- Evidently: `DataDriftPreset()` + `DataQualityPreset()`, PSI > 0.2 threshold.
- Prometheus metrics: `churn_predictions_total`, `churn_probability` histogram, `model_load_time_seconds`, `data_drift_detected`.
- Streamlit calls FastAPI `/predict`, shows plotly gauge, drift colour table.

---

## PHASE 7 — Additional Tests

- Already have unit tests for transformers and pipeline (phase 3).
- Phase 4 tests listed above.
- Ensure >80% coverage with `pytest --cov=src`.

---

## PHASE 8 — CI/CD

### Files to create

| File | Purpose |
|------|---------|
| `.github/workflows/ci-cd.yml` | 3 jobs: test (lint + pytest + coverage), build-and-push (Docker → GHCR), deploy (Railway webhook) |

### Key details
- Triggers: push to main/develop, PR to main.
- Build/push only on main.
- Uses `poetry==1.7.1`, Python 3.11.
- Coverage upload to Codecov.

---

## Final checklist (to verify when all phases complete)

- [ ] `make run` starts all 7 services
- [ ] `make test` >80% coverage
- [ ] `POST /predict` < 100ms
- [ ] MLflow UI at :5000
- [ ] Airflow UI at :8080
- [ ] Grafana at :3000
- [ ] Streamlit at :8501
- [ ] CI pipeline green
- [ ] Zero black/flake8 warnings
- [ ] No hardcoded values in `src/`
- [ ] No `print()` — all structlog
- [ ] Every public function typed + docstring
