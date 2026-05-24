# Dataset Instructions

## Telco Customer Churn Dataset

This project uses the **Telco Customer Churn** dataset from IBM / Kaggle.

### Option 1: Kaggle CLI (recommended)

```bash
pip install kaggle
# Place your API token at ~/.kaggle/kaggle.json
python scripts/download_data.py
```

### Option 2: Manual download

1. Go to <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Place it in `data/raw/`

### Directory layout

```
data/
├── raw/                   # Original CSV (gitignored)
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── processed/             # Parquet splits (gitignored)
│   ├── train.parquet
│   ├── val.parquet
│   └── test.parquet
└── README.md              # This file
```
