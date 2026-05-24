"""Unit tests for the sklearn pipeline assembly."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.pipeline import build_pipeline, build_preprocessor


class TestBuildPipeline:
    """Tests for build_pipeline and build_preprocessor."""

    def test_returns_pipeline_object(self) -> None:
        """build_pipeline() should return a sklearn Pipeline."""
        pipeline = build_pipeline()
        assert isinstance(pipeline, Pipeline)

    def test_pipeline_with_model(self) -> None:
        """build_pipeline(model=...) should include the model as last step."""
        model = LogisticRegression()
        pipeline = build_pipeline(model=model)
        assert isinstance(pipeline, Pipeline)
        assert pipeline.steps[-1][0] == "model"

    def test_preprocessor_only_no_model_step(self) -> None:
        """build_pipeline() without model should not have a 'model' step."""
        pipeline = build_pipeline()
        step_names = [name for name, _ in pipeline.steps]
        assert "model" not in step_names

    def test_fits_on_sample_data(
        self, sample_features: pd.DataFrame, sample_target: pd.Series
    ) -> None:
        """Pipeline with model should fit without error on sample data."""
        model = LogisticRegression(max_iter=200, random_state=42)
        pipeline = build_pipeline(model=model)
        pipeline.fit(sample_features, sample_target)
        probs = pipeline.predict_proba(sample_features)
        assert probs.shape == (len(sample_features), 2)

    def test_preprocessor_output_shape(
        self, sample_features: pd.DataFrame, sample_target: pd.Series
    ) -> None:
        """Preprocessor-only pipeline should produce a 2-D numeric array."""
        preprocessor = build_preprocessor()
        transformed = preprocessor.fit_transform(sample_features, sample_target)
        assert transformed.ndim == 2
        assert transformed.shape[0] == len(sample_features)
        # Should have more columns than the original (due to one-hot encoding)
        assert transformed.shape[1] > len(sample_features.columns)

    def test_pipeline_serialisable(
        self, sample_features: pd.DataFrame, sample_target: pd.Series, tmp_path
    ) -> None:
        """Fitted pipeline should be serialisable with joblib."""
        model = LogisticRegression(max_iter=200, random_state=42)
        pipeline = build_pipeline(model=model)
        pipeline.fit(sample_features, sample_target)

        path = tmp_path / "pipeline.joblib"
        joblib.dump(pipeline, path)
        loaded = joblib.load(path)

        original_preds = pipeline.predict_proba(sample_features)
        loaded_preds = loaded.predict_proba(sample_features)
        np.testing.assert_array_almost_equal(original_preds, loaded_preds)

    def test_handles_missing_values(self) -> None:
        """Pipeline should handle NaN values via imputation."""
        df = pd.DataFrame(
            {
                "tenure": [12, np.nan],
                "MonthlyCharges": [50.0, 70.0],
                "TotalCharges": [600.0, np.nan],
                "SeniorCitizen": [0, 1],
                "gender": ["Male", "Female"],
                "Partner": ["Yes", "No"],
                "Dependents": ["No", "No"],
                "PhoneService": ["Yes", "Yes"],
                "MultipleLines": ["No", "Yes"],
                "InternetService": ["DSL", "Fiber optic"],
                "OnlineSecurity": ["Yes", "No"],
                "OnlineBackup": ["No", "Yes"],
                "DeviceProtection": ["No", "No"],
                "TechSupport": ["Yes", "No"],
                "StreamingTV": ["No", "Yes"],
                "StreamingMovies": ["No", "No"],
                "Contract": ["One year", "Month-to-month"],
                "PaperlessBilling": ["No", "Yes"],
                "PaymentMethod": ["Mailed check", "Electronic check"],
            }
        )
        y = pd.Series([0, 1])
        model = LogisticRegression(max_iter=200, random_state=42)
        pipeline = build_pipeline(model=model)
        # Should not raise
        pipeline.fit(df, y)
        probs = pipeline.predict_proba(df)
        assert probs.shape == (2, 2)
