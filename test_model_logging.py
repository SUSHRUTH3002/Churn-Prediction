"""Quick test to verify model logging works."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingestion import load_raw_data
from src.data.splitting import create_splits
from src.models.train import train_baseline
from src.config import settings
import mlflow

# Load data
df = load_raw_data(Path(settings.DATA_RAW_PATH) / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
splits = create_splits(df)
X_train, y_train = splits["train"]
X_val, y_val = splits["val"]

# Set tracking URI
mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

# Train baseline
print("Training baseline model...")
pipeline, metrics = train_baseline(
    X_train, y_train, X_val, y_val, 
    experiment_name="churn_prediction"
)

print(f"Training complete. Metrics: {metrics}")
print("Check MLflow UI to verify model was logged.")
