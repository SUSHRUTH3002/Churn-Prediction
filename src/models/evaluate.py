"""Model evaluation: metrics, plots, and SHAP explanations."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import structlog
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

log = structlog.get_logger()

matplotlib.use("Agg")


def _precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: float = 0.10) -> float:
    """Compute precision in the top-*k* fraction by predicted probability.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities for the positive class.
        k: Fraction of the dataset to consider (top decile by default).

    Returns:
        Precision among the top-k predictions.
    """
    n = int(len(y_true) * k)
    if n == 0:
        return 0.0
    top_indices = np.argsort(y_prob)[::-1][:n]
    return float(np.mean(y_true[top_indices]))


def _save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path
) -> None:
    """Save a confusion matrix heatmap to disk."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def _save_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, output_path: Path
) -> None:
    """Save a ROC curve plot to disk."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def _save_calibration_curve(
    y_true: np.ndarray, y_prob: np.ndarray, output_path: Path
) -> None:
    """Save a calibration curve plot to disk."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, "s-", label="Model")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def _save_shap_plot(
    model: object,
    X: pd.DataFrame | np.ndarray,
    output_path: Path,
    max_samples: int = 200,
) -> None:
    """Save a SHAP beeswarm plot to disk.

    Falls back gracefully if SHAP computation fails (e.g. unsupported model).
    """
    try:
        import shap

        sample = X[:max_samples] if len(X) > max_samples else X
        explainer = shap.Explainer(model, sample)
        shap_values = explainer(sample)
        fig = plt.figure(figsize=(10, 7))
        shap.plots.beeswarm(shap_values, show=False)
        fig = plt.gcf()
        fig.tight_layout()
        fig.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        log.warning("shap_plot_failed", error=str(exc))


def evaluate_model(
    model: object,
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray | pd.Series,
    split_name: str = "val",
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, float]:
    """Evaluate a trained model and generate metric artifacts.

    Args:
        model: Fitted sklearn-compatible estimator (must have ``predict_proba``).
        X: Feature matrix.
        y: True labels.
        split_name: Label for the split (used in artifact filenames and metric keys).
        artifacts_dir: Directory to save plots.

    Returns:
        Flat dictionary of computed metrics.
    """
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    log.info("evaluating_model", split=split_name, samples=len(y))

    y_true = np.asarray(y)
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        f"{split_name}_roc_auc": roc_auc_score(y_true, y_prob),
        f"{split_name}_f1": f1_score(y_true, y_pred),
        f"{split_name}_precision": precision_score(y_true, y_pred),
        f"{split_name}_recall": recall_score(y_true, y_pred),
        f"{split_name}_avg_precision": average_precision_score(y_true, y_prob),
        f"{split_name}_precision_at_10pct": _precision_at_k(y_true, y_prob, k=0.10),
    }

    log.info("evaluation_metrics", **{k: round(v, 4) for k, v in metrics.items()})

    # Save plots
    _save_confusion_matrix(
        y_true, y_pred, artifacts_dir / f"{split_name}_confusion_matrix.png"
    )
    _save_roc_curve(y_true, y_prob, artifacts_dir / f"{split_name}_roc_curve.png")
    _save_calibration_curve(
        y_true, y_prob, artifacts_dir / f"{split_name}_calibration_curve.png"
    )
    _save_shap_plot(model, X, artifacts_dir / f"{split_name}_shap_beeswarm.png")

    log.info("evaluation_complete", split=split_name, artifacts_dir=str(artifacts_dir))
    return metrics
