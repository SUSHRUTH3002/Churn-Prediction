"""Streamlit dashboard for the Churn Prediction Platform.

Sections:
1. Header — model info and status
2. Live Prediction — input form + API call + probability gauge
3. Model Performance — metrics display
4. Drift Status — latest drift report summary
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Configuration ────────────────────────────────────────────────────────

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
)


# ── Helper functions ─────────────────────────────────────────────────────


def get_health() -> dict | None:
    """Fetch API health status."""
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


def predict_customer(features: dict) -> dict | None:
    """Call the /predict endpoint."""
    try:
        resp = httpx.post(f"{API_URL}/predict", json=features, timeout=10)
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error: {resp.status_code} — {resp.text}")
        return None
    except Exception as e:
        st.error(f"Connection error: {e}")
        return None


def create_gauge(probability: float) -> go.Figure:
    """Create a plotly gauge chart for churn probability."""
    color = "green" if probability < 0.3 else ("orange" if probability < 0.6 else "red")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "#d4edda"},
                    {"range": [30, 60], "color": "#fff3cd"},
                    {"range": [60, 100], "color": "#f8d7da"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(t=50, b=0, l=30, r=30))
    return fig


def load_drift_report() -> dict | None:
    """Load the latest drift report JSON from artifacts."""
    paths = [
        "artifacts/drift_report.json",
        "/app/artifacts/drift_report.json",
    ]
    for p in paths:
        if Path(p).exists():
            with open(p) as f:
                return json.load(f)
    return None


# ── Section 1: Header ────────────────────────────────────────────────────

st.title("📊 Churn Prediction Dashboard")
st.markdown("---")

health = get_health()

col1, col2, col3 = st.columns(3)

with col1:
    if health:
        status = health.get("status", "unknown")
        color = "🟢" if status == "healthy" else "🔴"
        st.metric("API Status", f"{color} {status.title()}")
    else:
        st.metric("API Status", "🔴 Offline")

with col2:
    if health and health.get("model_loaded"):
        st.metric("Model Version", health.get("model_version", "N/A"))
    else:
        st.metric("Model Version", "Not loaded")

with col3:
    if health:
        st.metric("Uptime", f"{health.get('uptime_seconds', 0):.0f}s")
    else:
        st.metric("Uptime", "N/A")


# ── Section 2: Live Prediction Tool ──────────────────────────────────────

st.markdown("---")
st.header("🔮 Live Churn Prediction")

with st.form("prediction_form"):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 24)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

    with col_b:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col_c:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 79.85)
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, 1889.50)

    submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

if submitted:
    features = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    with st.spinner("Running prediction..."):
        result = predict_customer(features)

    if result:
        prob = result["churn_probability"]
        tier = result["risk_tier"]

        res_col1, res_col2 = st.columns([2, 1])

        with res_col1:
            st.plotly_chart(create_gauge(prob), use_container_width=True)

        with res_col2:
            tier_colors = {"low": "🟢", "medium": "🟡", "high": "🔴"}
            st.markdown(f"### {tier_colors.get(tier, '⚪')} Risk: **{tier.upper()}**")
            st.markdown(f"**Probability:** {prob:.2%}")
            st.markdown(f"**Will Churn:** {'Yes' if result['will_churn'] else 'No'}")
            st.markdown(f"**Model:** {result['model_version']}")
            st.markdown(f"**Prediction ID:** `{result['prediction_id'][:8]}...`")


# ── Section 3: Model Performance ─────────────────────────────────────────

st.markdown("---")
st.header("📈 Model Performance")

st.info(
    "Model performance metrics are tracked in MLflow. "
    "Visit [MLflow UI](http://localhost:5000) for detailed experiment tracking, "
    "metric comparisons, and artifact exploration."
)

# Show artifact plots if available
artifacts_dir = Path("artifacts")
if artifacts_dir.exists():
    plots = sorted(artifacts_dir.glob("*.png"))
    if plots:
        cols = st.columns(2)
        for i, plot_path in enumerate(plots[:4]):
            with cols[i % 2]:
                st.image(str(plot_path), caption=plot_path.stem.replace("_", " ").title())
    else:
        st.caption("No evaluation artifacts found. Run training first: `make train`")
else:
    st.caption("No artifacts directory found. Run training first: `make train`")


# ── Section 4: Drift Status ──────────────────────────────────────────────

st.markdown("---")
st.header("🔍 Data Drift Status")

drift_report = load_drift_report()

if drift_report:
    drift_col1, drift_col2, drift_col3 = st.columns(3)

    with drift_col1:
        drift_status = "🔴 DRIFT DETECTED" if drift_report["dataset_drift"] else "🟢 No Drift"
        st.metric("Overall Status", drift_status)

    with drift_col2:
        st.metric("Drifted Columns", len(drift_report.get("drifted_columns", [])))

    with drift_col3:
        share = drift_report.get("share_of_drifted_columns", 0)
        st.metric("Drift Share", f"{share:.1%}")

    # Per-feature drift table
    drifted = set(drift_report.get("drifted_columns", []))
    total_checked = drift_report.get("total_columns_checked", 0)

    if total_checked > 0 or drifted:
        st.subheader("Feature Drift Status")
        from src.features.constants import ALL_FEATURE_COLS

        rows = []
        for col in ALL_FEATURE_COLS:
            status = "🔴 Drifted" if col in drifted else "🟢 Stable"
            rows.append({"Feature": col, "Status": status})

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info(
        "No drift report available yet. Drift detection runs daily via Airflow, "
        "or you can generate one manually."
    )

# ── Footer ────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Churn Prediction Platform | "
    "[API Docs](http://localhost:8000/docs) | "
    "[MLflow](http://localhost:5000) | "
    "[Grafana](http://localhost:3000)"
)
