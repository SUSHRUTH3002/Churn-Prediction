# Complete Execution Guide: Churn Prediction Platform

## 📋 Table of Contents
1. [Overview](#overview)
2. [Prerequisites & External Dependencies](#prerequisites--external-dependencies)
3. [Main Execution Flows](#main-execution-flows)
4. [Detailed Step-by-Step Instructions](#detailed-step-by-step-instructions)
5. [Service Dependencies & Connection Flow](#service-dependencies--connection-flow)
6. [Troubleshooting](#troubleshooting)

---

## Overview

This is a **production-grade, end-to-end customer churn prediction platform** with 7 interconnected services:

```
┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────┐
│  Raw Data   │───▶│  Feature Eng │───▶│  Training  │───▶│  MLflow  │
│  (CSV)      │    │  (sklearn)   │    │  (Optuna)  │    │ Registry │
└─────────────┘    └──────────────┘    └────────────┘    └────┬─────┘
                                                               │
                   ┌──────────────┐    ┌────────────┐         │
                   │  Streamlit   │◀───│  FastAPI   │◀────────┘
                   │  Dashboard   │    │  Serving   │
                   └──────────────┘    └──────┬─────┘
                                              │
                   ┌──────────────┐    ┌──────▼─────┐    ┌───────────┐
                   │   Grafana    │◀───│Prometheus  │    │  Airflow  │
                   │  Dashboard   │    │  Metrics   │    │ Scheduler │
                   └──────────────┘    └────────────┘    └───────────┘
```

---

## Prerequisites & External Dependencies

### ✅ Required Tools (Must Install)

| Tool | Version | Purpose | Installation |
|------|---------|---------|--------------|
| **Python** | 3.12+ | Runtime environment | https://python.org/downloads |
| **Docker Desktop** | Latest | Container orchestration | https://docker.com/products/docker-desktop |
| **Poetry** | 2.1.1+ | Python dependency management | `pip install poetry` |
| **Git** | Latest | Version control | https://git-scm.com/downloads |

### 🔑 External API Keys (Optional but Recommended)

#### 1. **Kaggle API Key** (For Dataset Download)
- **Purpose**: Automated dataset download
- **How to get**:
  1. Create account at https://www.kaggle.com
  2. Go to Account Settings → API → "Create New API Token"
  3. Download `kaggle.json`
  4. Place it at:
     - **Windows**: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
     - **Mac/Linux**: `~/.kaggle/kaggle.json`
  5. Install Kaggle CLI: `pip install kaggle` or `pip install kagglehub`

- **Alternative**: Manual download from https://www.kaggle.com/datasets/blastchar/telco-customer-churn
  - Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
  - Place in `E:\Projects\churn-platform\data\raw\`

**Note**: You already have the dataset at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, so this is optional.

### 📦 Environment Configuration

The project uses a `.env` file (already exists) with these key configurations:

```env
# MLflow Connection
MLFLOW_TRACKING_URI=http://localhost:5000

# Database Connection  
DATABASE_URL=postgresql://churn_user:churn_pass@localhost:5432/churn

# Model Registry
MODEL_NAME=churn_model
MODEL_STAGE=Production
```

**No external database/cloud keys required** - everything runs locally!

---

## Main Execution Flows

### 🎯 Three Ways to Execute

| Method | Use Case | Services | Complexity |
|--------|----------|----------|------------|
| **A. Full Docker Stack** | Production simulation | All 7 services | ⭐ Easiest |
| **B. Local Development** | Code development/testing | Python only | ⭐⭐ Medium |
| **C. Hybrid** | API dev + Docker infra | Mix of both | ⭐⭐⭐ Advanced |

---

## Detailed Step-by-Step Instructions

### 🚀 Method A: Full Docker Stack (RECOMMENDED)

**Best for**: First-time setup, demonstrating the full platform

#### Step 1: Verify Prerequisites
```powershell
# Check Docker is running
docker --version
docker-compose --version

# Check if Docker Desktop is running (should return server info)
docker info
```

#### Step 2: Start All Services
```powershell
cd E:\Projects\churn-platform

# Start all 7 services (PostgreSQL, MLflow, API, Airflow, Prometheus, Grafana, Streamlit)
make run
# OR: docker-compose up --build
```

**What happens**:
- Builds 3 Docker images (API, Airflow, Streamlit)
- Pulls 4 pre-built images (PostgreSQL, MLflow, Prometheus, Grafana)
- Creates network and volumes
- Starts all containers with health checks

**Wait time**: 2-3 minutes for initial build + startup

#### Step 3: Verify Services
Open these URLs in your browser:

| Service | URL | Credentials | Status Check |
|---------|-----|-------------|--------------|
| **FastAPI Docs** | http://localhost:8000/docs | None | Should show Swagger UI |
| **API Health** | http://localhost:8000/health | None | Returns `{"status": "degraded"}` until model is trained |
| **MLflow UI** | http://localhost:5000 | None | Should show experiment tracker |
| **Airflow UI** | http://localhost:8080 | admin/admin | Should show DAGs |
| **Grafana** | http://localhost:3000 | admin/admin | Should show dashboard |
| **Prometheus** | http://localhost:9090 | None | Should show metrics |
| **Streamlit** | http://localhost:8501 | None | Customer prediction form |

#### Step 4: Train Your First Model

**Option 4a: Using Docker (Inside container)**
```powershell
# Enter the API container
docker-compose exec api bash

# Inside container, run training
python scripts/run_training.py

# Exit container
exit
```

**Option 4b: Using Local Python (Requires dependencies installed)**
```powershell
# Install dependencies first
make install

# Run training (connects to Docker MLflow)
make train
# OR: poetry run python scripts/run_training.py
```

**Training process** (takes ~5-10 minutes):
```
[1/8] Loading data... (7,043 rows)
[2/8] Creating train/val/test splits... (70%/15%/15%)
[3/8] Training Logistic Regression baseline... (AUC: ~0.84)
[4/8] Training XGBoost with Optuna (30 trials)... (Best AUC: ~0.86)
[5/8] Training LightGBM with Optuna (30 trials)... (Best AUC: ~0.85)
[6/8] Evaluating best model on test set...
[7/8] Saving plots (confusion matrix, ROC curve, SHAP)...
[8/8] Promoting best model to Production in MLflow...
✓ Training complete!
```

**Artifacts created**:
- MLflow experiments viewable at http://localhost:5000
- Model registered as `churn_model` version 1 (stage: Production)
- Plots saved in MLflow artifacts

#### Step 5: Make Predictions

**Via API (curl/PowerShell)**
```powershell
# Single prediction
curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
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

**Response**:
```json
{
  "churn_probability": 0.78,
  "will_churn": true,
  "risk_tier": "high",
  "prediction_id": "a1b2c3d4-...",
  "model_version": "churn_model/Production"
}
```

**Via Streamlit Dashboard**:
1. Go to http://localhost:8501
2. Fill in customer details in the form
3. Click "Predict Churn"
4. View probability gauge and risk assessment

#### Step 6: Monitor the System

1. **Grafana Dashboard** (http://localhost:3000):
   - Login: admin/admin
   - View pre-configured churn prediction metrics
   - Predictions per minute, response times, churn distribution

2. **Prometheus Metrics** (http://localhost:9090):
   - Raw metrics data
   - Query: `http_requests_total{endpoint="/predict"}`

3. **MLflow Experiments** (http://localhost:5000):
   - Compare model runs
   - View hyperparameters and metrics
   - Download model artifacts

#### Step 7: Set Up Automated Workflows (Airflow)

1. Go to http://localhost:8080 (admin/admin)
2. You'll see 2 DAGs:
   - `churn_retraining_dag`: Weekly model retraining (Mondays 2 AM UTC)
   - `data_quality_dag`: Daily drift detection (6 AM UTC)

3. **Enable DAGs**:
   - Toggle the switch on each DAG to "On"
   - Click on a DAG → Trigger manually (play button) to test

**Manual DAG trigger**:
```
churn_retraining_dag workflow:
  1. ingest_data → Load CSV
  2. create_splits → Train/val/test split
  3. run_training → Train 3 models with Optuna
  4. promote_model → Register best in MLflow
```

#### Step 8: Stop Services
```powershell
# Graceful shutdown (preserves data)
make stop
# OR: docker-compose down

# Full cleanup (WARNING: deletes all data/models)
docker-compose down -v
```

---

### 🔧 Method B: Local Development (Python Only)

**Best for**: Developing features, running tests, debugging

#### Step 1: Install Dependencies
```powershell
cd E:\Projects\churn-platform

# Install all Python packages
make install
# OR: poetry install

# Activate virtual environment (optional, but recommended)
poetry shell
```

#### Step 2: Start Required Services Locally

**Option 2a: Minimal Docker (Just PostgreSQL + MLflow)**
Create a minimal `docker-compose.local.yml`:
```yaml
version: "3.8"
services:
  postgres:
    image: postgres:16-alpine
    ports: ["5432:5432"]
    environment:
      POSTGRES_DB: churn
      POSTGRES_USER: churn_user
      POSTGRES_PASSWORD: churn_pass
  
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.21.3
    command: mlflow server --backend-store-uri postgresql://churn_user:churn_pass@postgres:5432/churn --default-artifact-root /mlflow/artifacts --host 0.0.0.0
    ports: ["5000:5000"]
    depends_on: [postgres]
    volumes: ["mlflow_data:/mlflow/artifacts"]

volumes:
  mlflow_data:
```

Start:
```powershell
docker-compose -f docker-compose.local.yml up -d
```

**Option 2b: Standalone MLflow (No Docker)**
```powershell
# Update .env
# MLFLOW_TRACKING_URI=http://localhost:5000

# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000 &
```

#### Step 3: Run Training Locally
```powershell
make train
# OR: poetry run python scripts/run_training.py

# With custom arguments
poetry run python scripts/run_training.py --n-trials 50 --experiment-name churn_exp_v2
```

#### Step 4: Run Tests
```powershell
# All tests
make test

# Specific test file
poetry run pytest tests/unit/test_transformers.py -v

# Integration tests (requires PostgreSQL)
poetry run pytest tests/integration/ -v
```

#### Step 5: Start API Locally
```powershell
# Hot-reload development server
make api
# OR: poetry run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Access at http://localhost:8000/docs
```

---

### ⚙️ Method C: Hybrid Approach

**Best for**: API development with full infrastructure

```powershell
# Start infrastructure (Postgres, MLflow, Airflow, monitoring)
docker-compose up postgres mlflow airflow-webserver airflow-scheduler prometheus grafana -d

# Run API locally with hot-reload
make api

# Run Streamlit locally
poetry run streamlit run dashboard/app.py
```

---

## Service Dependencies & Connection Flow

### 🔗 Dependency Graph

```
┌─────────────────┐
│   PostgreSQL    │ ◀── (foundation, starts first)
└────────┬────────┘
         │
    ┌────▼─────┬──────────────┬──────────────┐
    ▼          ▼              ▼              ▼
┌───────┐  ┌────────┐  ┌──────────┐  ┌──────────────┐
│MLflow │  │ API    │  │ Airflow  │  │ Airflow      │
│       │  │        │  │Webserver │  │ Scheduler    │
└───┬───┘  └───┬────┘  └────┬─────┘  └──────┬───────┘
    │          │            │                │
    │          │            └────────────────┘
    │          │                    │
    │      ┌───▼────────────────────▼───┐
    │      ▼                            ▼
    │  ┌────────────┐          ┌────────────┐
    └─▶│ Streamlit  │          │Prometheus  │
       └────────────┘          └──────┬─────┘
                                      │
                                 ┌────▼─────┐
                                 │ Grafana  │
                                 └──────────┘
```

### 📡 Port Mapping

| Service | Internal Port | External Port | Protocol |
|---------|--------------|---------------|----------|
| PostgreSQL | 5432 | 5432 | TCP |
| MLflow | 5000 | 5000 | HTTP |
| FastAPI | 8000 | 8000 | HTTP |
| Airflow Web | 8080 | 8080 | HTTP |
| Prometheus | 9090 | 9090 | HTTP |
| Grafana | 3000 | 3000 | HTTP |
| Streamlit | 8501 | 8501 | HTTP |

### 🔄 Data Flow for a Prediction Request

```
User → Streamlit (8501) 
         ↓
      POST /predict
         ↓
     FastAPI (8000)
         ↓
   [Middleware: Request ID, Logging]
         ↓
   [Pydantic Validation]
         ↓
   Load Model from MLflow (5000)
         ↓
   [Feature Engineering Pipeline]
         ↓
   [Model Prediction]
         ↓
   Log to PostgreSQL (5432)
         ↓
   Emit Prometheus Metrics → Prometheus (9090) → Grafana (3000)
         ↓
   Return JSON Response
         ↓
   Streamlit displays result
```

### 🕒 Training Flow (Scheduled via Airflow)

```
Airflow Scheduler (every Monday 2 AM)
         ↓
   Trigger churn_retraining_dag
         ↓
   [Task 1: ingest_data]
      - Load CSV from data/raw/
      - Validate and clean
         ↓
   [Task 2: create_splits]
      - Stratified split (70/15/15)
      - Save to data/processed/
         ↓
   [Task 3: run_training]
      - Train Logistic, XGBoost, LightGBM
      - Optuna hyperparameter tuning
      - Log to MLflow (5000)
         ↓
   [Task 4: promote_model]
      - Compare with previous Production model
      - Promote if better ROC-AUC
      - Update in MLflow Registry
         ↓
   API automatically uses new model on next request
```

---

## Troubleshooting

### ❌ Common Issues

#### 1. **Docker containers won't start**
```powershell
# Check Docker Desktop is running
docker info

# View logs
docker-compose logs api
docker-compose logs mlflow

# Restart from scratch
docker-compose down -v
docker-compose up --build
```

#### 2. **Port already in use**
```powershell
# Find process using port 8000
netstat -ano | findstr :8000

# Kill the process (replace PID)
taskkill /PID <PID> /F
```

#### 3. **API returns 503 "Model not found"**
**Cause**: No model trained yet.

**Fix**:
```powershell
# Train a model first
make train

# Verify in MLflow
# Go to http://localhost:5000 → Models → churn_model → Should show Production version
```

#### 4. **Training script fails with import errors**
```powershell
# Ensure you're in the virtual environment
poetry shell

# Reinstall dependencies
poetry install

# Set PYTHONPATH
$env:PYTHONPATH="E:\Projects\churn-platform"
```

#### 5. **Airflow DAG not appearing**
```powershell
# Check DAG syntax
docker-compose exec airflow-scheduler airflow dags list

# View DAG errors
docker-compose logs airflow-scheduler
```

#### 6. **Streamlit can't connect to API**
**If using Docker**: Should work automatically (internal network)

**If running Streamlit locally**:
```powershell
# Update dashboard/app.py
# API_URL = "http://localhost:8000"  (not http://api:8000)
```

#### 7. **PostgreSQL connection refused**
```powershell
# Check if PostgreSQL container is running
docker-compose ps postgres

# Check DATABASE_URL in .env matches credentials
# Default: postgresql://churn_user:churn_pass@localhost:5432/churn

# If using Docker API, use: @postgres:5432
# If using local API, use: @localhost:5432
```

---

## 🎯 Quick Reference Commands

### Essential Make Commands
```powershell
make install          # Install all dependencies
make test            # Run test suite
make train           # Train models
make api             # Start API locally
make run             # Start all Docker services
make stop            # Stop all Docker services
make logs            # View Docker logs
make download-data   # Download dataset from Kaggle
make seed-db         # Initialize PostgreSQL tables
make lint            # Check code style
make format          # Auto-format code
```

### Docker Commands
```powershell
docker-compose up -d              # Start all services in background
docker-compose down               # Stop services (keep data)
docker-compose down -v            # Stop and remove volumes (delete data)
docker-compose logs -f api        # Follow API logs
docker-compose exec api bash      # Enter API container shell
docker-compose restart api        # Restart API service
docker-compose ps                 # List running services
```

### Training Variants
```powershell
# Standard training (30 trials)
python scripts/run_training.py

# More thorough (100 trials, slower)
python scripts/run_training.py --n-trials 100

# Custom experiment name
python scripts/run_training.py --experiment-name churn_v2

# Skip model promotion
python scripts/run_training.py --skip-promote
```

---

## 📊 Expected Metrics

### Model Performance Targets
- **ROC-AUC**: ≥ 0.85 (test set)
- **F1 Score**: ≥ 0.60 (test set)
- **Training time**: 5-10 minutes (30 trials)
- **Prediction latency**: < 50ms (p95)

### System Health Indicators
- API response time: < 100ms average
- Docker services: All healthy (check with `docker-compose ps`)
- MLflow: Experiments logged successfully
- PostgreSQL: Predictions logged in `prediction_logs` table

---

## 🚀 Next Steps After Setup

1. **Explore the API**: http://localhost:8000/docs
   - Try the `/predict` endpoint with sample data
   - Check `/health` and `/ready` endpoints

2. **Review Model Performance**: http://localhost:5000
   - Compare different model runs
   - Download SHAP plots and confusion matrices

3. **Set Up Monitoring**: http://localhost:3000
   - Create custom Grafana dashboards
   - Set up alerts for drift or performance degradation

4. **Schedule Retraining**: http://localhost:8080
   - Enable the weekly retraining DAG
   - Configure drift detection thresholds

5. **Experiment with Features**:
   - Add new features in `src/features/transformers.py`
   - Retrain and compare performance

---

## 📚 Additional Resources

- **Full README**: `README.md`
- **Beginner's Guide**: `BEGINNER_GUIDE.md` (detailed explanations)
- **Dataset Info**: `data/README.md`
- **Project Structure**: See README.md "Project Structure" section

---

**Created**: 2026-05-09  
**Last Updated**: 2026-05-09  
**Maintainer**: churn-platform team

