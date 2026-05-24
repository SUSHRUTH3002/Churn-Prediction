"""Evidently AI drift detection: generate HTML and JSON drift reports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import structlog

log = structlog.get_logger()


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_path: str | Path = "artifacts/drift_report.html",
) -> dict:
    """Generate a data drift report comparing reference and current data.

    Uses Evidently AI's DataDriftPreset and DataQualityPreset to identify
    feature distributions that have shifted significantly.

    Args:
        reference_data: Training/reference dataset.
        current_data: Recent production data to compare against reference.
        output_path: File path to save the HTML report.

    Returns:
        Dictionary with keys:
        - ``dataset_drift`` (bool): True if overall dataset drift detected.
        - ``drifted_columns`` (list[str]): List of drifted column names.
        - ``share_of_drifted_columns`` (float): Fraction of columns that drifted.
    """
    from evidently import Report
    from evidently.presets import DataDriftPreset, DataQualityPreset

    log.info(
        "generating_drift_report",
        reference_rows=len(reference_data),
        current_rows=len(current_data),
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=reference_data, current_data=current_data)

    # Save HTML report
    report.save_html(str(output_path))
    log.info("drift_report_html_saved", path=str(output_path))

    # Extract JSON results
    report_dict = report.as_dict()

    # Parse drift results from the report
    drift_result = _parse_drift_results(report_dict)

    # Save JSON summary
    json_path = output_path.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(drift_result, f, indent=2, default=str)
    log.info("drift_report_json_saved", path=str(json_path))

    log.info(
        "drift_report_complete",
        dataset_drift=drift_result["dataset_drift"],
        drifted_columns=drift_result["drifted_columns"],
        share_drifted=round(drift_result["share_of_drifted_columns"], 4),
    )

    return drift_result


def _parse_drift_results(report_dict: dict) -> dict:
    """Extract drift summary from an Evidently report dictionary.

    Args:
        report_dict: Raw Evidently report as a dictionary.

    Returns:
        Parsed drift summary.
    """
    dataset_drift = False
    drifted_columns = []
    total_columns = 0

    try:
        metrics = report_dict.get("metrics", [])
        for metric in metrics:
            result = metric.get("result", {})

            # Check for dataset-level drift
            if "dataset_drift" in result:
                dataset_drift = result["dataset_drift"]

            # Check for per-column drift
            if "drift_by_columns" in result:
                drift_by_columns = result["drift_by_columns"]
                for col_name, col_info in drift_by_columns.items():
                    total_columns += 1
                    if col_info.get("drift_detected", False):
                        drifted_columns.append(col_name)

            # Alternative structure
            if "number_of_drifted_columns" in result:
                total_columns = result.get("number_of_columns", total_columns)
                if result.get("share_of_drifted_columns", 0) > 0:
                    dataset_drift = True

    except Exception as exc:
        log.warning("drift_result_parsing_error", error=str(exc))

    share = len(drifted_columns) / max(total_columns, 1)

    return {
        "dataset_drift": dataset_drift or len(drifted_columns) > 0,
        "drifted_columns": drifted_columns,
        "share_of_drifted_columns": share,
        "total_columns_checked": total_columns,
    }


def check_and_alert(report_result: dict) -> dict:
    """Check drift results and generate alert information.

    Args:
        report_result: Output from ``generate_drift_report()``.

    Returns:
        Alert dictionary with severity and message.
    """
    if not report_result["dataset_drift"]:
        log.info("no_drift_detected")
        return {
            "alert": False,
            "severity": "info",
            "message": "No data drift detected.",
        }

    drifted = report_result["drifted_columns"]
    share = report_result["share_of_drifted_columns"]

    if len(drifted) > 3 or share > 0.3:
        severity = "critical"
    else:
        severity = "warning"

    message = (
        f"Data drift detected in {len(drifted)} columns "
        f"({share:.1%} of features): {', '.join(drifted[:5])}"
    )

    log.warning(
        "drift_alert",
        severity=severity,
        drifted_columns=drifted,
        share=round(share, 4),
    )

    return {
        "alert": True,
        "severity": severity,
        "message": message,
        "drifted_columns": drifted,
    }
