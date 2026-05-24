# Beginner's Guide to the Churn Prediction Platform

A friendly, detailed walkthrough of what this project does, how it works, and how to run it — explained like you're new to ML engineering.

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [What Is Customer Churn?](#2-what-is-customer-churn)
3. [The Big Picture — How Everything Fits Together](#3-the-big-picture)
4. [Understanding Each Component](#4-understanding-each-component)
5. [How to Set Up and Run Everything](#5-how-to-set-up-and-run-everything)
6. [Step-by-Step: What Happens When You Train a Model](#6-what-happens-when-you-train)
7. [Step-by-Step: What Happens When You Make a Prediction](#7-what-happens-when-you-predict)
8. [How to Optimise Training](#8-how-to-optimise-training)
9. [External Tools You'll Need](#9-external-tools)
10. [Common Issues & Troubleshooting](#10-troubleshooting)
11. [Glossary](#11-glossary)

---

## 1. What Is This Project?

Imagine you work at a telecom company (like AT&T or Vodafone). Every month, some customers leave — they "churn." Losing customers costs the company money because it's much cheaper to keep existing customers than to find new ones.

**This project predicts which customers are likely to leave**, so the company can offer them discounts, better plans, or better support *before* they leave.

It's not just a simple script that runs once. It's a **full production system** that:
- Trains machine learning models automatically
- Serves predictions via a web API (like a website backend)
- Monitors itself for problems
- Retrains when the data changes
- Has a dashboard for business people to use

Think of it like building a factory, not just making one product.

---

## 2. What Is Customer Churn?

**Churn** = a customer stops using your service.

Our dataset has information about 7,043 telecom customers. For each customer, we know things like:

| Feature | What It Means | Example |
|---------|---------------|---------|
| `tenure` | How many months they've been a customer | 24 months |
| `MonthlyCharges` | What they pay per month | $79.85 |
| `Contract` | What type of contract they have | "Month-to-month" |
| `InternetService` | Their internet type | "Fiber optic" |
| `TechSupport` | Do they have tech support? | "No" |
| `Churn` | **Did they leave?** (this is what we predict) | "Yes" or "No" |

**The goal**: Given all the features about a customer (but NOT whether they churned), predict the probability they will churn.

### Real-World Example

```
Customer A:
  - Month-to-month contract ← risky! They can leave anytime
  - Fiber optic internet ← expensive
  - No tech support ← frustrated with issues?
  - Only 3 months tenure ← new customer
  → Model predicts: 78% chance of churning → HIGH RISK

Customer B:
  - Two-year contract ← locked in
  - DSL internet ← cheaper
  - Has tech support ← supported
  - 48 months tenure ← loyal customer
  → Model predicts: 12% chance of churning → LOW RISK
```

---

## 3. The Big Picture

Here's what happens end-to-end, in plain English:

```
STEP 1: DATA IN                STEP 2: CLEAN & TRANSFORM         STEP 3: TRAIN MODELS
┌──────────────────┐           ┌──────────────────────┐          ┌────────────────────┐
│ Raw CSV file with│──────────▶│ Fix missing values,  │─────────▶│ Try 3 different    │
│ 7,043 customers  │           │ create new features, │          │ algorithms, pick   │
│ and 21 columns   │           │ split into train/    │          │ the best one       │
└──────────────────┘           │ validation/test sets │          └─────────┬──────────┘
                               └──────────────────────┘                    │
                                                                           ▼
STEP 6: MONITOR               STEP 5: SERVE VIA API              STEP 4: SAVE MODEL
┌──────────────────┐          ┌──────────────────────┐          ┌────────────────────┐
│ Watch for data   │◀─────────│ REST API that anyone │◀─────────│ Register in MLflow │
│ drift, retrain   │          │ can call to get      │          │ model registry     │
│ if needed        │          │ predictions          │          │ (like a model      │
└──────────────────┘          └──────────────────────┘          │  filing cabinet)   │
                                                                └────────────────────┘
```

### Analogy: It's Like a Restaurant

| Restaurant | This Project |
|------------|-------------|
| Raw ingredients arrive | Raw CSV data arrives |
| Chef preps ingredients | Feature engineering cleans and transforms data |
| Chef tries recipes, picks the best | Training 3 models, picking best via ROC-AUC |
| Best recipe goes on the menu | Best model gets promoted to "Production" |
| Waiters take orders and serve food | FastAPI serves predictions to anyone who asks |
| Manager checks food quality daily | Evidently checks for data drift daily |
| If quality drops, chef creates new recipe | If drift detected, Airflow triggers retraining |

---

## 4. Understanding Each Component

### 4.1 Feature Engineering (the "prep kitchen")

**What**: Transforms raw data into features the model can use better.

**Where**: `src/features/`

**Example transformations**:

```
Raw data:                          Engineered features:
tenure = 24 months          →      tenure_group = "2-3yr"
MonthlyCharges = 80         →      charges_ratio = 80 / (1890 + 1) = 0.042
TotalCharges = 1890                avg_monthly_charges = 1890 / (24 + 1) = 75.6
PhoneService = Yes          →      total_services = 4
OnlineSecurity = Yes               (counts how many services they have)
OnlineBackup = Yes
TechSupport = Yes
```

**Why**: Raw numbers aren't always the best input. "tenure = 24" doesn't tell the model much, but "tenure_group = 2-3yr" creates useful categories. `charges_ratio` captures how front-loaded their payments are.

### 4.2 Model Training (the "recipe testing")

**What**: We train 3 different algorithms and compare them.

**Where**: `src/models/train.py`

| Model | What It Is | Analogy |
|-------|-----------|---------|
| Logistic Regression | Simple linear model | A ruler — straight and simple |
| XGBoost | Ensemble of decision trees | 500 experts voting together |
| LightGBM | Another tree ensemble (faster) | 500 experts, but they work faster |

For XGBoost and LightGBM, we use **Optuna** to try 30 different combinations of settings (like oven temperature, cooking time) and pick the best.

**How we pick the winner**: We use **ROC-AUC score** on the validation set. AUC = 1.0 is perfect, AUC = 0.5 is random guessing. We want ≥ 0.85.

### 4.3 MLflow (the "recipe book")

**What**: Tracks every experiment — which settings we tried, what scores we got, which model we saved.

**Where**: http://localhost:5000

**Think of it as**: A lab notebook for data science. Every time you train a model, MLflow records:
- What hyperparameters you used
- What metrics you got (AUC, F1, etc.)
- The actual model file (so you can load it later)
- Plots like confusion matrices and SHAP explanations

### 4.4 FastAPI (the "waiter")

**What**: A web server that listens for prediction requests and returns results.

**Where**: `src/api/`

**Example**:
```
You send:    POST http://localhost:8000/predict
             {customer data...}

You get back: {
                "churn_probability": 0.78,
                "will_churn": true,
                "risk_tier": "high",
                "model_version": "churn_model/Production"
              }
```

**Endpoints**:
- `POST /predict` — predict for one customer
- `POST /predict/batch` — predict for up to 1,000 customers at once
- `GET /health` — "is the API working?"
- `GET /ready` — "is the API AND database working?"
- `GET /docs` — interactive API documentation (try it in your browser!)

### 4.5 Docker (the "shipping container")

**What**: Packages everything (code + dependencies + config) into isolated containers that run anywhere.

**Why**: "It works on my machine" is the most common problem in software. Docker eliminates it. The same container runs on your laptop, on a server, or in the cloud.

**Our containers**:
1. `postgres` — database that stores prediction logs
2. `mlflow` — experiment tracking server
3. `api` — the FastAPI prediction service
4. `airflow-webserver` + `airflow-scheduler` — workflow automation
5. `prometheus` — collects metrics
6. `grafana` — visualises metrics as dashboards
7. `streamlit` — business-facing dashboard

### 4.6 Airflow (the "scheduler")

**What**: Runs tasks automatically on a schedule.

**Where**: `dags/`

**Two automated workflows**:

1. **Weekly Retraining** (every Monday 2 AM):
   ```
   Load fresh data → Split → Train all models → Promote best to Production
   ```

2. **Daily Drift Check** (every day 6 AM):
   ```
   Load recent predictions → Compare with training data → If drifted → Trigger retraining
   ```

### 4.7 Evidently (the "quality inspector")

**What**: Compares the data going into the model today vs. what it was trained on.

**Why**: Models degrade over time. If customer behaviour changes (e.g., new pricing plans), the model's training data no longer represents reality. This is called **data drift**.

**Example**: The model was trained when average MonthlyCharges = $65. Now it's $85 because of price increases. Evidently flags this drift so we can retrain.

### 4.8 Prometheus + Grafana (the "security cameras")

**What**: Prometheus collects numbers (metrics) from the API. Grafana displays them as pretty dashboards.

**Metrics tracked**:
- How many predictions per minute
- Average response time
- Distribution of churn probabilities
- Error rates
- Data drift status

### 4.9 Streamlit Dashboard (the "storefront")

**What**: A web app for non-technical users to interact with the model.

**Where**: http://localhost:8501

**Features**:
- Fill in a form with customer details → get a churn prediction with a gauge chart
- See current model version and health status
- View evaluation plots (confusion matrix, ROC curve)
- Check data drift status

---

## 5. How to Set Up and Run Everything

### Prerequisites

You need these tools installed on your computer:

| Tool | What It Is | How to Install |
|------|-----------|----------------|
| **Python 3.12+** | The programming language | https://python.org or `brew install python@3.12` |
| **Poetry** | Python package manager | `pip install poetry` |
| **Docker Desktop** | Runs containers | https://docker.com/products/docker-desktop |
| **Git** | Version control | `brew install git` (Mac) |
| **Make** | Runs Makefile commands | Pre-installed on Mac/Linux |

### Option A: Full Platform with Docker (recommended)

This starts ALL 7 services with one command:

```bash
# 1. Clone the repo
git clone <repo-url>
cd churn-platform

# 2. Create your environment file
cp .env.example .env

# 3. Make sure Docker Desktop is running, then:
make run

# 4. Wait 2-3 minutes for everything to start, then visit:
#    - API docs:    http://localhost:8000/docs
#    - MLflow:      http://localhost:5000
#    - Airflow:     http://localhost:8080  (username: admin, password: admin)
#    - Grafana:     http://localhost:3000  (username: admin, password: admin)
#    - Streamlit:   http://localhost:8501

# 5. To stop everything:
make stop
```

### Option B: Local Development (Python only, no Docker)

For working on the code without the full infrastructure:

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd churn-platform

# 2. Create your environment file
cp .env.example .env

# 3. Install Python dependencies
make install
# This runs: poetry install

# 4. Download the dataset
# Option A: Automatic (needs Kaggle API key — see https://www.kaggle.com/docs/api)
make download-data

# Option B: Manual
# Download from https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Place WA_Fn-UseC_-Telco-Customer-Churn.csv in data/raw/

# 5. Run the tests to make sure everything works
make test

# 6. Train models (needs MLflow — either Docker or local)
# For local MLflow:
mlflow server --host 0.0.0.0 --port 5000 &
# Edit .env: MLFLOW_TRACKING_URI=http://localhost:5000
make train

# 7. Start the API locally
make api
# Visit http://localhost:8000/docs
```

### Option C: pip (without Poetry)

```bash
pip install -r requirements.txt
pytest tests/ -v
python scripts/run_training.py
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 6. What Happens When You Train a Model

Here's the exact sequence when you run `make train`:

```
Step 1: Load raw CSV
         ↓
   "Loading 7,043 rows, 21 columns"
   "TotalCharges has 11 missing values → replaced with NaN"
   "Churn column: Yes→1, No→0 (26.5% churn rate)"
         ↓
Step 2: Split into 3 sets
         ↓
   Train: 4,930 rows (70%) — model learns from these
   Val:   1,056 rows (15%) — used to pick the best model
   Test:  1,057 rows (15%) — final evaluation (never seen during training)
         ↓
Step 3: Train Logistic Regression (baseline)
         ↓
   "Baseline AUC: 0.84, F1: 0.57"
         ↓
Step 4: Train XGBoost (30 Optuna trials)
         ↓
   Trial 1:  n_estimators=342, max_depth=5, lr=0.08  → AUC: 0.83
   Trial 2:  n_estimators=156, max_depth=7, lr=0.15  → AUC: 0.85
   ...
   Trial 17: n_estimators=289, max_depth=4, lr=0.05  → AUC: 0.86  ← best!
   ...
   Trial 30: n_estimators=401, max_depth=6, lr=0.02  → AUC: 0.84
         ↓
Step 5: Train LightGBM (30 Optuna trials) — same process
         ↓
Step 6: Pick the best model across all 3
         ↓
   "Best model: XGBoost (AUC: 0.86)"
         ↓
Step 7: Evaluate on test set (final, unbiased score)
         ↓
   "Test AUC: 0.85, Test F1: 0.62"
   Saved: confusion_matrix.png, roc_curve.png, shap_beeswarm.png
         ↓
Step 8: Register & promote in MLflow
         ↓
   "Model registered as churn_model version 3"
   "Version 3 promoted to Production (AUC 0.86 > previous 0.84)"
```

---

## 7. What Happens When You Make a Prediction

When someone sends a POST request to `/predict`:

```
Step 1: Request arrives at FastAPI
         ↓
   Middleware adds X-Request-ID header
   Middleware starts timing the request
         ↓
Step 2: Pydantic validates the input
         ↓
   "Is gender one of Male/Female? ✓"
   "Is tenure between 0-100? ✓"
   "Is MonthlyCharges between 0-200? ✓"
   If anything's wrong → immediate 422 error with details
         ↓
Step 3: Convert input to DataFrame
         ↓
   {json} → pd.DataFrame with 1 row, 19 columns
         ↓
Step 4: Run through the sklearn Pipeline
         ↓
   Feature Engineering:
     tenure=24 → tenure_group="1-2yr"
     charges_ratio = MonthlyCharges / (TotalCharges + 1) = 0.042
     avg_monthly_charges = TotalCharges / (tenure + 1) = 75.6
     total_services = count of "Yes" across services = 3
         ↓
   Preprocessing:
     Numeric cols → impute missing → scale to mean=0, std=1
     Categorical cols → impute missing → one-hot encode
         ↓
   Model prediction:
     XGBoost predicts: [0.22, 0.78]  (22% no churn, 78% churn)
         ↓
Step 5: Format response
         ↓
   probability = 0.78
   will_churn = True (>= 0.5 threshold)
   risk_tier = "high" (>= 0.6)
   prediction_id = "a1b2c3d4-..."
         ↓
Step 6: Log prediction to PostgreSQL
         ↓
   INSERT INTO prediction_logs (features, probability, risk_tier, ...)
         ↓
Step 7: Return JSON response
         ↓
   {"churn_probability": 0.78, "will_churn": true, "risk_tier": "high", ...}
   Total latency: ~15ms
```

---

## 8. How to Optimise Training

### 8.1 Improve Data Quality

The single biggest lever for better models:

```python
# Check for and handle data issues
df.isnull().sum()              # Find missing values
df.duplicated().sum()          # Find duplicate rows
df["TotalCharges"].describe()  # Check distributions
```

### 8.2 Tune Hyperparameters

We already use Optuna (30 trials), but you can increase:

```bash
# In scripts/run_training.py or via CLI:
python scripts/run_training.py --n-trials 100
```

More trials = more combinations tested = potentially better model (but slower).

**Key hyperparameters to focus on**:

| Parameter | What It Controls | Good Range |
|-----------|-----------------|------------|
| `n_estimators` | Number of trees | 100-1000 |
| `max_depth` | How deep each tree grows | 3-10 |
| `learning_rate` | Step size for each tree | 0.01-0.3 |
| `subsample` | Fraction of data per tree | 0.5-1.0 |
| `colsample_bytree` | Fraction of features per tree | 0.5-1.0 |

**Rule of thumb**: Lower learning rate + more estimators = better but slower.

### 8.3 Feature Engineering Ideas

Add new features in `src/features/transformers.py`:

```python
# Example: Customer lifetime value
class CLVTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        # Estimated customer lifetime value
        X["clv"] = X["MonthlyCharges"] * X["tenure"]
        # Is this a new customer? (first 6 months)
        X["is_new_customer"] = (X["tenure"] <= 6).astype(int)
        return X
```

Then add it to the pipeline in `src/features/pipeline.py`.

### 8.4 Handle Class Imbalance Better

Only 26.5% of customers churn (imbalanced). Options:

1. **Current approach** (already done): `scale_pos_weight` adjusts the model to pay more attention to churners
2. **SMOTE** (oversampling): Create synthetic churn examples
   ```python
   from imblearn.over_sampling import SMOTE
   smote = SMOTE(random_state=42)
   X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
   ```
3. **Threshold tuning**: Instead of 0.5, find the optimal threshold
   ```python
   # After training, find the threshold that maximises F1
   from sklearn.metrics import f1_score
   thresholds = [0.3, 0.35, 0.4, 0.45, 0.5]
   for t in thresholds:
       y_pred = (y_prob >= t).astype(int)
       print(f"Threshold {t}: F1 = {f1_score(y_val, y_pred):.4f}")
   ```

### 8.5 Try Additional Models

Add to `src/models/train.py`:

```python
# CatBoost (handles categoricals natively)
from catboost import CatBoostClassifier

# Random Forest (good baseline)
from sklearn.ensemble import RandomForestClassifier

# Stacking (combine multiple models)
from sklearn.ensemble import StackingClassifier
```

### 8.6 Cross-Validation

Instead of a single train/val split, use k-fold cross-validation:

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")
print(f"Mean AUC: {scores.mean():.4f} ± {scores.std():.4f}")
```

### 8.7 Performance Tips

| Tip | Impact | Difficulty |
|-----|--------|------------|
| Increase Optuna trials to 100 | Medium | Easy |
| Add SMOTE oversampling | Medium | Easy |
| Create interaction features | High | Medium |
| Use cross-validation | Medium | Medium |
| Try CatBoost | Medium | Easy |
| Ensemble (stack) top 2 models | High | Medium |
| Tune prediction threshold | Medium | Easy |
| Feature selection (drop noisy features) | Medium | Medium |

---

## 9. External Tools

### Required

| Tool | Purpose | Install |
|------|---------|---------|
| **Python 3.12+** | Runtime | https://python.org |
| **Poetry** | Dependency management | `pip install poetry` |
| **Docker Desktop** | Container runtime | https://docker.com/products/docker-desktop |
| **Git** | Version control | `brew install git` (Mac) or https://git-scm.com |

### Included via Docker (no separate install needed)

| Tool | Purpose | Access |
|------|---------|--------|
| **PostgreSQL 16** | Database for prediction logs and MLflow/Airflow | Port 5432 |
| **MLflow** | Experiment tracking and model registry | http://localhost:5000 |
| **Apache Airflow** | Workflow orchestration (retraining, drift checks) | http://localhost:8080 |
| **Prometheus** | Metrics collection | http://localhost:9090 |
| **Grafana** | Metrics visualisation dashboards | http://localhost:3000 |

### Optional

| Tool | Purpose | When You Need It |
|------|---------|------------------|
| **Kaggle CLI** | Download dataset programmatically | `pip install kaggle` + API key |
| **pre-commit** | Auto-format code on git commit | `pip install pre-commit && pre-commit install` |

---

## 10. Troubleshooting

### "Docker containers won't start"
```bash
# Check if Docker Desktop is running
docker info

# View logs for a specific service
docker-compose logs api
docker-compose logs mlflow

# Restart everything from scratch
make stop
docker-compose down -v   # WARNING: removes all data volumes
make run
```

### "Tests are failing"
```bash
# Run a specific test file for more detail
poetry run pytest tests/unit/test_transformers.py -v

# Run with full output
poetry run pytest tests/ -v --tb=long -s
```

### "Model won't load at API startup"
This is normal if you haven't trained a model yet. The API starts in "degraded" mode and `/health` returns 503. Train a model first:
```bash
make train
```

### "Import errors"
```bash
# Make sure you're in the virtual environment
poetry shell
# Or prefix commands with:
poetry run python ...
```

### "Port already in use"
```bash
# Find what's using the port
lsof -i :8000
# Kill it
kill -9 <PID>
```

---

## 11. Glossary

| Term | Simple Explanation |
|------|-------------------|
| **AUC (ROC-AUC)** | "How good is the model at distinguishing churners from non-churners?" 1.0 = perfect, 0.5 = random guessing |
| **F1 Score** | Balance between precision (accuracy of positive predictions) and recall (finding all positives). Range 0-1 |
| **Churn** | A customer leaving / cancelling their service |
| **Feature** | An input variable (e.g., tenure, MonthlyCharges) |
| **Feature Engineering** | Creating new, more useful features from raw data |
| **Hyperparameter** | A model setting you choose before training (like oven temperature) |
| **Optuna** | Software that automatically tries many hyperparameter combinations |
| **Pipeline** | A chain of steps (transform data → train model) that runs in sequence |
| **MLflow** | Tool that records your experiments so you can compare and reproduce them |
| **FastAPI** | A Python web framework for building APIs |
| **Docker** | Packages your app so it runs identically everywhere |
| **Docker Compose** | Runs multiple Docker containers together (our 7 services) |
| **Airflow** | Schedules and orchestrates workflows (like cron but smarter) |
| **DAG** | Directed Acyclic Graph — Airflow's way of defining task dependencies |
| **Evidently** | Library that detects when your data changes (drift) |
| **Data Drift** | When production data looks different from training data |
| **Prometheus** | Collects metrics (numbers) from your app over time |
| **Grafana** | Displays those metrics as visual dashboards |
| **Streamlit** | Turns Python scripts into interactive web apps |
| **SHAP** | Explains WHY a model made a specific prediction |
| **One-Hot Encoding** | Converting categories to binary columns (Male → [1,0], Female → [0,1]) |
| **Stratified Split** | Ensuring train/val/test sets have the same churn ratio (26.5%) |
| **CI/CD** | Continuous Integration / Continuous Deployment — automated testing and deployment |
| **Pydantic** | Library that validates data types and values (catches bad inputs) |

---

## Useful Links

- **Dataset**: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **FastAPI docs**: https://fastapi.tiangolo.com
- **MLflow docs**: https://mlflow.org/docs/latest
- **scikit-learn**: https://scikit-learn.org
- **XGBoost**: https://xgboost.readthedocs.io
- **Docker getting started**: https://docs.docker.com/get-started
- **Airflow tutorial**: https://airflow.apache.org/docs/apache-airflow/stable/tutorial
- **Evidently AI**: https://docs.evidentlyai.com
