
"""Read-only inspection of experimental evidence for RSI-Enzyme.

This module examines saved baseline artefacts, training history,
experiment provenance, and reported evaluation metrics.

It does not load model weights, execute training, or modify artefacts.
"""

from __future__ import annotations

import csv
import json
import math

from pathlib import Path
from typing import Any


EXPECTED_HISTORY_COLUMNS = {
    "epoch",
    "train_loss",
    "benchmark_a_macro_f1",
    "benchmark_b_macro_f1",
}

CONFIG_COMPARISON_FIELDS = (
    "epochs",
    "max_length",
    "batch_size",
    "model_name",
    "freeze_encoder",
    "max_train_samples",
    "max_valid_samples",
    "max_test_samples",
)


def _read_json(
    path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a JSON artefact and report structural or parsing errors."""

    if not path.is_file():
        return {}, [{
            "type": "missing_artifact",
            "artifact": path.name,
            "path": str(path),
            "status": "requires_review",
        }]

    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {}, [{
            "type": "invalid_json",
            "artifact": path.name,
            "path": str(path),
            "error": str(exc),
            "status": "requires_review",
        }]

    if not isinstance(value, dict):
        return {}, [{
            "type": "invalid_json_structure",
            "artifact": path.name,
            "path": str(path),
            "expected": "JSON object",
            "status": "requires_review",
        }]

    return value, []


def _read_training_history(
    path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Read training history and identify structural problems."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Training history not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as stream:

        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        rows = list(reader)

    findings = []

    missing_columns = sorted(
        EXPECTED_HISTORY_COLUMNS - columns
    )

    if missing_columns:
        findings.append({
            "type": "missing_history_columns",
            "fields": missing_columns,
            "status": "requires_review",
        })

    if not rows:
        findings.append({
            "type": "empty_training_history",
            "status": "requires_review",
        })

    return rows, findings


def _numeric_value(value: Any) -> bool:
    """Check whether a value is a finite numeric measurement."""

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))



def _inspect_metric_structure(
    metrics: Any,
    location: str,
) -> list[dict[str, Any]]:
    """Identify missing, non-numeric, or non-finite metric values."""

    findings = []

    if not isinstance(metrics, dict):
        return [{
            "type": "invalid_metric_structure",
            "location": location,
            "status": "requires_review",
        }]

    if not metrics:
        findings.append({
            "type": "empty_metric_structure",
            "location": location,
            "status": "requires_review",
        })

    for name, value in metrics.items():

        # This field identifies the metric used for checkpoint
        # selection; it is metadata, not a numerical measurement.
        if name == "checkpoint_selection_metric":
            continue

        field = f"{location}.{name}"

        if isinstance(value, dict):
            findings.extend(
                _inspect_metric_structure(value, field)
            )

        elif isinstance(value, list):

            for index, item in enumerate(value):

                if isinstance(item, dict):
                    findings.extend(
                        _inspect_metric_structure(
                            item,
                            f"{field}[{index}]",
                        )
                    )

                elif not _numeric_value(item):
                    findings.append({
                        "type": "invalid_metric_value",
                        "location": f"{field}[{index}]",
                        "value": item,
                        "status": "requires_review",
                    })

        elif not _numeric_value(value):
            findings.append({
                "type": "invalid_metric_value",
                "location": field,
                "value": value,
                "status": "requires_review",
            })

    return findings



def _inspect_history_progression(
    history: list[dict[str, str]],
) -> dict[str, Any]:
    """Inspect recorded epochs and numerical training progression."""

    epochs = []
    training_loss = []
    benchmark_a = []
    benchmark_b = []

    findings = []

    for index, row in enumerate(history):

        try:
            epochs.append(int(row["epoch"]))
            training_loss.append(float(row["train_loss"]))
            benchmark_a.append(
                float(row["benchmark_a_macro_f1"])
            )
            benchmark_b.append(
                float(row["benchmark_b_macro_f1"])
            )

        except (KeyError, TypeError, ValueError) as exc:

            findings.append({
                "type": "invalid_history_row",
                "row": index,
                "error": str(exc),
                "status": "requires_review",
            })

    if epochs:

        if len(epochs) != len(set(epochs)):
            findings.append({
                "type": "duplicate_training_epochs",
                "epochs": epochs,
                "status": "requires_review",
            })

        if epochs != sorted(epochs):
            findings.append({
                "type": "unordered_training_epochs",
                "epochs": epochs,
                "status": "requires_review",
            })

        if any(
            not _numeric_value(value)
            for values in (
                training_loss,
                benchmark_a,
                benchmark_b,
            )
            for value in values
        ):
            findings.append({
                "type": "non_finite_training_measurement",
                "status": "requires_review",
            })

    return {
        "epochs_recorded": len(epochs),
        "first_epoch": epochs[0] if epochs else None,
        "last_epoch": epochs[-1] if epochs else None,
        "epochs": epochs,
        "training_loss": training_loss,
        "benchmark_a_macro_f1": benchmark_a,
        "benchmark_b_macro_f1": benchmark_b,
        "findings": findings,
    }


def _inspect_configuration_consistency(
    config: dict[str, Any],
    experiment_record: dict[str, Any],
    history: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare saved configuration and experiment provenance."""

    findings = []

    recorded_config = experiment_record.get(
        "training_config",
        {},
    )

    if not isinstance(recorded_config, dict):
        return [{
            "type": "invalid_recorded_training_config",
            "status": "requires_review",
        }]

    for field in CONFIG_COMPARISON_FIELDS:

        saved_value = config.get(field)
        recorded_value = recorded_config.get(field)

        if saved_value != recorded_value:
            findings.append({
                "type": "configuration_difference",
                "field": field,
                "saved_config_value": saved_value,
                "experiment_record_value": recorded_value,
                "status": "requires_review",
            })

    configured_epochs = config.get("epochs")
    recorded_epochs = history["epochs_recorded"]

    if (
        isinstance(configured_epochs, int)
        and not isinstance(configured_epochs, bool)
        and configured_epochs != recorded_epochs
    ):
        findings.append({
            "type": "training_epoch_count_difference",
            "configured_epochs": configured_epochs,
            "recorded_epochs": recorded_epochs,
            "status": "requires_review",
        })

    return findings


def _inspect_artifacts(
    baseline_dir: Path,
) -> dict[str, Any]:
    """Inspect expected artefacts without loading checkpoint weights."""

    expected = {
        "checkpoint": (
            baseline_dir / "checkpoints" / "best_model.pt"
        ),
        "labels": baseline_dir / "labels.json",
        "config": baseline_dir / "config.json",
        "training_history": (
            baseline_dir / "results" / "training_history.csv"
        ),
        "test_summary": (
            baseline_dir / "results" / "test_summary.json"
        ),
        "experiment_record": (
            baseline_dir / "results" / "experiment_record.json"
        ),
    }

    result = {}

    for name, path in expected.items():

        if path.is_file():

            stat = path.stat()

            result[name] = {
                "exists": True,
                "path": str(path),
                "size_bytes": stat.st_size,
                "readable": True,
            }

        else:
            result[name] = {
                "exists": False,
                "path": str(path),
                "readable": False,
            }

    return result


def _inspect_validation_report(
    experiment_record: dict[str, Any],
) -> dict[str, Any]:
    """Summarise recorded automated validation results."""

    report = experiment_record.get(
        "validation_test_report",
        {},
    )

    if not isinstance(report, dict):
        return {
            "available": False,
            "status": "invalid_report_structure",
        }

    tests = report.get("tests", [])

    return {
        "available": bool(report),
        "app_path": report.get("app_path"),
        "total_tests": report.get(
            "total_tests",
            len(tests) if isinstance(tests, list) else None,
        ),
        "passed": report.get("passed"),
        "failed": report.get("failed"),
        "overall": report.get("overall"),
        "tests": tests,
    }


def build_evidence_inspection(
    project_root: str | Path,
    baseline_name: str = "ankh_base_cnn_frozen_baseline",
) -> dict[str, Any]:
    """Build a read-only experimental evidence inspection report."""

    root = Path(project_root).expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(
            f"Invalid project root: {root}"
        )

    baseline_dir = root / "outputs" / baseline_name

    if not baseline_dir.is_dir():
        raise NotADirectoryError(
            f"Baseline directory not found: {baseline_dir}"
        )

    artifacts = _inspect_artifacts(baseline_dir)

    config, config_findings = _read_json(
    baseline_dir / "config.json"
    )

    summary, summary_findings = _read_json(
        baseline_dir / "results" / "test_summary.json"
    )

    experiment_record, experiment_findings = _read_json(
        baseline_dir / "results" / "experiment_record.json"
    )

    history_rows, history_findings = _read_training_history(
        baseline_dir / "results" / "training_history.csv"
    )

    history = _inspect_history_progression(history_rows)

    findings =[]
    findings.extend(config_findings)
    findings.extend(summary_findings)
    findings.extend(experiment_findings)

    findings.extend(history_findings)
    findings.extend(history["findings"])

    findings.extend(
        _inspect_configuration_consistency(
            config,
            experiment_record,
            history,
        )
    )

    test_metrics = summary.get("test_metrics")

    findings.extend(
        _inspect_metric_structure(
            test_metrics,
            "test_metrics",
        )
    )

    validation_benchmarks = summary.get(
        "validation_benchmarks"
    )

    findings.extend(
        _inspect_metric_structure(
            validation_benchmarks,
            "validation_benchmarks",
        )
    )

    for name, artifact in artifacts.items():

        if not artifact["exists"]:
            findings.append({
                "type": "missing_artifact",
                "artifact": name,
                "path": artifact["path"],
                "status": "requires_review",
            })

    recorded_artifacts = experiment_record.get(
        "artifacts",
        {},
    )

    if not isinstance(recorded_artifacts, dict):
        findings.append({
            "type": "invalid_artifact_record",
            "status": "requires_review",
        })

    recorded_metrics = experiment_record.get(
        "official_test_metrics",
        {},
    )

    if not isinstance(recorded_metrics, dict):
        findings.append({
            "type": "invalid_official_test_metrics",
            "status": "requires_review",
        })

    return {
        "evidence_inspection_version": 1,
        "project_root": str(root),
        "baseline_name": baseline_name,
        "baseline_path": str(baseline_dir),

        "artifacts": artifacts,

        "training_evidence": {
            "history": {
                key: value
                for key, value in history.items()
                if key != "findings"
            },
            "configured_epochs": config.get("epochs"),
            "recorded_epochs": history["epochs_recorded"],
        },

        "evaluation_evidence": {
            "test_metrics": test_metrics,
            "validation_benchmarks": validation_benchmarks,
            "validation_test_report": (
                _inspect_validation_report(experiment_record)
            ),
        },

        "provenance": {
            "training_config": experiment_record.get(
                "training_config",
                {},
            ),
            "recorded_artifacts": recorded_artifacts,
            "official_test_metrics": recorded_metrics,
        },

        "findings": findings,

        "evidence_status": (
            "requires_review" if findings else "no_structural_findings"
        ),

        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "project_files_modified": False,
        },
    }


def format_evidence_inspection(
    report: dict[str, Any],
) -> str:
    """Format the evidence inspection as readable text."""

    artifacts = report["artifacts"]
    training = report["training_evidence"]
    history = training["history"]
    evaluation = report["evaluation_evidence"]
    validation = evaluation["validation_test_report"]

    lines = [
        "RSI-ENZYME EVIDENCE INSPECTION",
        "=" * 60,
        f"Baseline: {report['baseline_name']}",
        f"Path: {report['baseline_path']}",
        "",
        "ARTEFACT AVAILABILITY",
        "-" * 60,
    ]

    for name, artifact in artifacts.items():

        status = (
            "PRESENT"
            if artifact["exists"]
            else "MISSING"
        )

        size = artifact.get("size_bytes")

        suffix = (
            f" ({size:,} bytes)"
            if size is not None
            else ""
        )

        lines.append(f"{name}: {status}{suffix}")

    lines.extend([
        "",
        "TRAINING EVIDENCE",
        "-" * 60,
        f"Configured epochs: {training['configured_epochs']}",
        f"Recorded epochs: {history['epochs_recorded']}",
        f"First recorded epoch: {history['first_epoch']}",
        f"Last recorded epoch: {history['last_epoch']}",
        "",
        "EVALUATION EVIDENCE",
        "-" * 60,
        f"Test metrics available: "
        f"{isinstance(evaluation['test_metrics'], dict)}",
        f"Validation benchmarks available: "
        f"{isinstance(evaluation['validation_benchmarks'], dict)}",
        f"Automated validation available: {validation['available']}",
        f"Automated validation result: {validation.get('overall')}",
        "",
        "FINDINGS",
        "-" * 60,
    ])

    if report["findings"]:

        for finding in report["findings"]:
            lines.append(
                f"- {finding['type']}: "
                f"{finding.get('field', finding.get('artifact', finding.get('location', '')))}"
            )

    else:
        lines.append("No structural findings detected.")

    lines.extend([
        "",
        f"Evidence status: {report['evidence_status']}",
        "",
        "SAFETY",
        "-" * 60,
        "Checkpoint weights loaded: No",
        "Training executed: No",
        "Project files modified: No",
    ])

    return "\n".join(lines)
