# Churn Prediction Platform

Production-grade, end-to-end customer churn prediction system for telecom data.

```
┌────────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐
│  Raw Data  │───▶│  Feature Eng │───▶│  Training │───▶│  MLflow  │
│  (CSV)     │    │  (sklearn)   │    │  (Optuna) │    │ Registry │
└────────────┘    └──────────────┘    └───────────┘    └────┬─────┘
                                                            │
                  ┌──────────────┐    ┌───────────┐         │
                  │  Streamlit   │◀───│  FastAPI   │◀───────┘
                  │  Dashboard   │    │  Serving   │
                  └──────────────┘    └─────┬─────┘
                                            │
                  ┌──────────────┐    ┌─────▼─────┐    ┌───────────┐
                  │   Grafana    │◀───│Prometheus  │    │  Airflow   │
                  │  Dashboard   │    │  Metrics   │    │ Scheduling │
                  └──────────────┘    └───────────┘    └───────────┘
                                                       (weekly retrain
                                                        + daily drift)
```

---

## Quickstart

```bash
# 1. Clone and configure
git clone <repo-url> && cd churn-platform
cp .env.example .env

# 2a. Full platform (Docker — all 7 services)
make run

# 2b. Local development (Python only)
make install
make download-data
make test
make train
make api        # start API locally on :8000
```

---

## Services

| Service        | URL                          | Description                              |
|----------------|------------------------------|------------------------------------------|
| **FastAPI**    | http://localhost:8000        | REST API for churn predictions           |
| **API Docs**   | http://localhost:8000/docs   | Interactive Swagger UI                   |
| **MLflow**     | http://localhost:5000        | Experiment tracking & model registry     |
| **Airflow**    | http://localhost:8080        | DAG orchestration (admin/admin)          |
| **Grafana**    | http://localhost:3000        | Monitoring dashboards (admin/admin)      |
| **Prometheus** | http://localhost:9090        | Metrics collection                       |
| **Streamlit**  | http://localhost:8501        | Business-facing prediction dashboard     |

---

## Project Structure

```
churn-platform/
├── src/
│   ├── config.py                    # Pydantic Settings — env var config
│   ├── exceptions.py                # Custom exception types
│   ├── data/
│   │   ├── ingestion.py             # Load CSV, validate, clean
│   │   └── splitting.py             # Stratified train/val/test splits
│   ├── features/
│   │   ├── constants.py             # Column name constants
│   │   ├── transformers.py          # Custom sklearn transformers
│   │   └── pipeline.py              # sklearn Pipeline + ColumnTransformer
│   ├── models/
│   │   ├── train.py                 # Baseline + XGBoost + LightGBM
│   │   ├── evaluate.py              # Metrics, plots, SHAP
│   │   ├── registry.py              # MLflow model promotion
│   │   └── predict.py               # Load model & inference
│   └── api/
│       ├── main.py                  # FastAPI app factory
│       ├── schemas.py               # Pydantic request/response models
│       ├── dependencies.py          # Model service + DB session
│       ├── middleware.py            # Request ID + logging middleware
│       └── routes/
│           ├── predict.py           # POST /predict, /predict/batch
│           └── health.py            # GET /health, /ready
├── dags/
│   ├── churn_retraining_dag.py      # Weekly retraining pipeline
│   └── data_quality_dag.py          # Daily drift detection
├── monitoring/
│   ├── evidently_report.py          # Drift report generation
│   ├── prometheus_metrics.py        # Custom Prometheus metrics
│   ├── prometheus.yml               # Prometheus scrape config
│   └── grafana/                     # Dashboard + provisioning
├── dashboard/
│   └── app.py                       # Streamlit dashboard
├── tests/                           # Unit + integration tests
├── scripts/                         # CLI entrypoints
├── Dockerfile                       # Multi-stage API image
├── Dockerfile.airflow               # Airflow with project deps
├── docker-compose.yml               # All 7 services
├── .github/workflows/ci-cd.yml      # GitHub Actions pipeline
└── pyproject.toml                   # Poetry + tool config
```

---

## Make Commands

| Command              | Description                                |
|----------------------|--------------------------------------------|
| `make install`       | Install all dependencies via Poetry        |
| `make test`          | Run pytest suite                           |
| `make train`         | Run full training pipeline with MLflow     |
| `make api`           | Start FastAPI locally with hot-reload      |
| `make lint`          | Check code style (flake8 + black)          |
| `make format`        | Auto-format code (black + isort)           |
| `make download-data` | Download dataset from Kaggle               |
| `make seed-db`       | Create PostgreSQL tables                   |
| `make run`           | Start all Docker services                  |
| `make stop`          | Stop all Docker services                   |
| `make logs`          | Tail Docker Compose logs                   |

---

## API Endpoints

| Method | Endpoint          | Description                                |
|--------|-------------------|--------------------------------------------|
| POST   | `/predict`        | Single customer churn prediction           |
| POST   | `/predict/batch`  | Batch predictions (up to 1000 customers)   |
| GET    | `/health`         | Health check (model loaded?)               |
| GET    | `/ready`          | Readiness check (model + DB live?)         |
| GET    | `/metrics`        | Prometheus metrics endpoint                |
| GET    | `/docs`           | Interactive OpenAPI documentation           |

### Example: Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 24, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.85, "TotalCharges": 1889.5
  }'
```

---

## Production Decisions

### Why XGBoost / LightGBM over neural nets?
Gradient-boosted trees consistently outperform deep learning on tabular data with <100k rows. They are faster to train, easier to interpret (SHAP), and require less tuning.

### Why FastAPI over Flask?
Automatic OpenAPI docs, native Pydantic validation, async support, and dependency injection — all essential for a production ML API.

### Class imbalance handling
- `scale_pos_weight` in XGBoost/LightGBM (ratio of negative to positive class)
- `class_weight="balanced"` in logistic regression baseline
- Evaluated with AUC (threshold-independent) and F1 (threshold-dependent)

### Why MLflow?
Open-source, self-hostable experiment tracker with model registry, artifact storage, and seamless sklearn/XGBoost/LightGBM integration.

### Retraining strategy
- **Scheduled**: weekly Airflow DAG retrains on fresh data (Monday 2 AM UTC)
- **Drift-triggered**: daily Evidently drift check; if >3 features drift, retraining fires immediately

---

## Target Metrics

| Metric   | Target | Split |
|----------|--------|-------|
| ROC-AUC  | ≥ 0.85 | Test  |
| F1 Score | ≥ 0.60 | Test  |

---

## Skills Demonstrated

- End-to-end ML system design (not just a notebook)
- Reproducible feature engineering with sklearn Pipelines
- Hyperparameter tuning with Optuna + MLflow tracking
- Production REST API with FastAPI (schemas, middleware, health checks)
- Multi-stage Docker builds with non-root users
- Workflow orchestration with Apache Airflow
- Data drift monitoring with Evidently AI
- Observability stack: Prometheus + Grafana
- CI/CD with GitHub Actions (test → build → deploy)
