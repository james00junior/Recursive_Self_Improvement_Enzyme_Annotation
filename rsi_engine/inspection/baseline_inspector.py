
"""Read-only inspection of an existing RSI-Enzyme baseline.

This module coordinates baseline artefact inspection and reuses
validation functionality from rsi_pipeline_consolidated.py.

It does not load model weights, execute training, or modify artefacts.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import math

from pathlib import Path
from typing import Any


def _load_pipeline(project_root: Path):
    """Import the existing pipeline without executing its main workflow."""

    pipeline_path = project_root / "rsi_pipeline_consolidated.py"

    if not pipeline_path.is_file():
        raise FileNotFoundError(
            f"Pipeline source not found: {pipeline_path}"
        )

    module_name = "rsi_pipeline_for_baseline_inspection"

    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(
        module_name,
        pipeline_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not import pipeline: {pipeline_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise

    return module

def _read_json(
    path: Path,
) -> tuple[Any, list[dict[str, Any]]]:
    """Read a JSON artefact and report structural or parsing errors."""

    if not path.is_file():
        return None, [{
            "type": "missing_artifact",
            "artifact": path.name,
            "path": str(path),
            "status": "requires_review",
        }]

    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, [{
            "type": "invalid_json",
            "artifact": path.name,
            "path": str(path),
            "error": str(exc),
            "status": "requires_review",
        }]

    return value, []


def _read_training_history(
    path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Read training history and report structural problems."""

    if not path.is_file():
        return [], [{
            "type": "missing_artifact",
            "artifact": path.name,
            "path": str(path),
            "status": "requires_review",
        }]

    try:
        with path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as stream:
            reader = csv.DictReader(stream)

            if not reader.fieldnames:
                return [], [{
                    "type": "empty_training_history",
                    "path": str(path),
                    "status": "requires_review",
                }]

            required_columns = {
                "epoch",
                "train_loss",
                "benchmark_a_macro_f1",
                "benchmark_b_macro_f1",
            }

            missing_columns = (
                required_columns - set(reader.fieldnames)
            )

            if missing_columns:
                return [], [{
                    "type": "missing_history_columns",
                    "missing_columns": sorted(missing_columns),
                    "status": "requires_review",
                }]

            history = list(reader)

    except (UnicodeDecodeError, csv.Error) as exc:
        return [], [{
            "type": "invalid_training_history",
            "path": str(path),
            "error": str(exc),
            "status": "requires_review",
        }]

    if not history:
        return [], [{
            "type": "empty_training_history",
            "path": str(path),
            "status": "requires_review",
        }]

    return history, []


def _inspect_label_vocabulary(
    path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summarise the saved EC label vocabulary."""

    labels, findings = _read_json(path)

    if labels is None:
        return {
            "count": 0,
            "unique_count": 0,
            "first_labels": [],
            "last_labels": [],
        }, findings

    if not isinstance(labels, list):
        findings.append({
            "type": "invalid_label_vocabulary",
            "path": str(path),
            "expected": "JSON list",
            "status": "requires_review",
        })

        return {
            "count": 0,
            "unique_count": 0,
            "first_labels": [],
            "last_labels": [],
        }, findings

    if not all(isinstance(label, str) for label in labels):
        findings.append({
            "type": "invalid_label_vocabulary",
            "path": str(path),
            "status": "requires_review",
        })

        return {
            "count": len(labels),
            "unique_count": None,
            "first_labels": labels[:15],
            "last_labels": labels[-15:],
        }, findings

    return {
        "count": len(labels),
        "unique_count": len(set(labels)),
        "first_labels": labels[:15],
        "last_labels": labels[-15:],
    }, findings


def _compare_configurations(
    saved_config: dict[str, Any],
    experiment_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Identify configuration differences requiring provenance review."""

    recorded_config = experiment_record.get(
        "training_config", {}
    )

    comparisons = (
        "max_train_samples",
        "max_valid_samples",
        "max_test_samples",
        "epochs",
        "batch_size",
        "max_length",
        "model_name",
        "freeze_encoder",
    )

    findings = []

    for key in comparisons:

        saved_value = saved_config.get(key)
        recorded_value = recorded_config.get(key)

        if saved_value != recorded_value:
            findings.append({
                "type": "configuration_difference",
                "field": key,
                "saved_config_value": saved_value,
                "experiment_record_value": recorded_value,
                "status": "requires_review",
            })

    return findings


def _inspect_training_history(
    history: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summarise training history after validating numeric values."""

    empty_summary = {
        "epochs_recorded": 0,
        "first_epoch": None,
        "last_epoch": None,
        "benchmark_a_macro_f1": [],
        "benchmark_b_macro_f1": [],
        "training_loss": [],
    }

    if not history:
        return empty_summary, []

    required_columns = {
        "epoch",
        "train_loss",
        "benchmark_a_macro_f1",
        "benchmark_b_macro_f1",
    }

    missing_columns = required_columns - set(history[0])

    if missing_columns:
        return empty_summary, [{
            "type": "missing_history_columns",
            "missing_columns": sorted(missing_columns),
            "status": "requires_review",
        }]

    try:
        epochs = [int(row["epoch"]) for row in history]

        training_loss = [
            float(row["train_loss"]) for row in history
        ]

        benchmark_a = [
            float(row["benchmark_a_macro_f1"])
            for row in history
        ]

        benchmark_b = [
            float(row["benchmark_b_macro_f1"])
            for row in history
        ]

    except (ValueError, TypeError, KeyError) as exc:
        return empty_summary, [{
            "type": "invalid_training_history",
            "error": str(exc),
            "status": "requires_review",
        }]

    measurements = training_loss + benchmark_a + benchmark_b

    if not all(math.isfinite(value) for value in measurements):
        return empty_summary, [{
            "type": "invalid_training_history",
            "error": "Training history contains non-finite measurements.",
            "status": "requires_review",
        }]

    return {
        "epochs_recorded": len(history),
        "first_epoch": epochs[0],
        "last_epoch": epochs[-1],
        "benchmark_a_macro_f1": benchmark_a,
        "benchmark_b_macro_f1": benchmark_b,
        "training_loss": training_loss,
    }, []


def build_baseline_inspection(
    project_root: str | Path,
    baseline_name: str = "ankh_base_cnn_frozen_baseline",
) -> dict[str, Any]:
    """Build a read-only inspection report for a saved baseline."""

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

    findings = []

    config, config_findings = _read_json(
        baseline_dir / "config.json"
    )

    summary, summary_findings = _read_json(
        baseline_dir / "results" / "test_summary.json"
    )

    experiment_record, experiment_findings = _read_json(
        baseline_dir / "results" / "experiment_record.json"
    )

    findings.extend(config_findings)
    findings.extend(summary_findings)
    findings.extend(experiment_findings)

    # Validate the expected JSON structures.
    for name, value in (
        ("config.json", config),
        ("test_summary.json", summary),
        ("experiment_record.json", experiment_record),
    ):
        if value is not None and not isinstance(value, dict):
            findings.append({
                "type": "invalid_json_structure",
                "artifact": name,
                "expected": "JSON object",
                "status": "requires_review",
            })

    config = config if isinstance(config, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    experiment_record = (
        experiment_record
        if isinstance(experiment_record, dict)
        else {}
    )

    labels, label_findings = _inspect_label_vocabulary(
        baseline_dir / "labels.json"
    )

    findings.extend(label_findings)

    history_rows, history_read_findings = _read_training_history(
        baseline_dir / "results" / "training_history.csv"
    )

    findings.extend(history_read_findings)

    history, history_findings = _inspect_training_history(
        history_rows
    )

    findings.extend(history_findings)

    # Only compare provenance when a valid experiment record exists.
    if experiment_record:
        findings.extend(
            _compare_configurations(
                config,
                experiment_record,
            )
        )

    # Run strict artifact validation, but preserve the inspection
    # report if the artifacts fail validation.
    artifact_validation = {}

    try:
        pipeline = _load_pipeline(root)

        artifact_validation = pipeline.validate_training_artifacts(
            baseline_dir
        )

    except (AssertionError, FileNotFoundError, ValueError,
            KeyError, TypeError, json.JSONDecodeError) as exc:

        findings.append({
            "type": "artifact_validation_failed",
            "error": str(exc),
            "status": "requires_review",
        })

        artifact_validation = {
            "validation_status": "requires_review",
            "error": str(exc),
        }

    return {
        "inspection_version": 1,
        "project_root": str(root),
        "baseline_name": baseline_name,
        "baseline_path": str(baseline_dir),

        "model": {
            "model_name": config.get("model_name"),
            "encoder_frozen": config.get("freeze_encoder"),
            "max_sequence_length": config.get("max_length"),
            "prediction_threshold": config.get("threshold"),
            "random_seed": config.get("seed"),
        },

        "configuration": config,

        "labels": labels,

        "training_history": history,

        "test_summary": summary,

        "experiment_record": experiment_record,

        "artifact_validation": artifact_validation,

        "findings": findings,

        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "project_files_modified": False,
        },
    }


def format_baseline_inspection(
    report: dict[str, Any],
) -> str:
    """Format the baseline inspection as readable text."""

    model = report["model"]
    history = report["training_history"]
    summary = report["test_summary"]
    metrics = summary.get("test_metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}

    lines = [
        "RSI-ENZYME BASELINE INSPECTION",
        "=" * 60,
        f"Baseline: {report['baseline_name']}",
        f"Path: {report['baseline_path']}",
        "",
        "MODEL",
        "-" * 60,
        f"Encoder: {model['model_name']}",
        f"Encoder frozen: {model['encoder_frozen']}",
        f"Maximum sequence length: {model['max_sequence_length']}",
        f"Prediction threshold: {model['prediction_threshold']}",
        f"Random seed: {model['random_seed']}",
        "",
        "LABEL VOCABULARY",
        "-" * 60,
        f"Labels: {report['labels']['count']}",
        f"Unique labels: {report['labels']['unique_count']}",
        "",
        "TRAINING",
        "-" * 60,
        f"Recorded epochs: {history['epochs_recorded']}",
        f"Best epoch: {summary.get('best_epoch')}",
        "",
        "TEST PERFORMANCE",
        "-" * 60,
    ]

    for metric, value in metrics.items():
        lines.append(f"{metric}: {value}")

    lines.extend([
        "",
        "ARTIFACT VALIDATION",
        "-" * 60,
        f"Checkpoint size: "
        f"{report['artifact_validation'].get('checkpoint_bytes', 'Unavailable')} bytes",
        f"Artifact label count: "
        f"{report['artifact_validation'].get('label_count', 'Unavailable')}",
        "",
        "FINDINGS REQUIRING REVIEW",
        "-" * 60,
    ])

    if report["findings"]:
        for finding in report["findings"]:
            if not isinstance(finding, dict):
                lines.append(f"Finding: {finding}")
                continue
            # Configuration consistency findings
            if all(
                key in finding
                for key in (
                "field",
                "saved_config_value",
                "experiment_record_value",
                )
            ):
                lines.append(
                f"{finding['field']}: "
                f"saved={finding['saved_config_value']}, "
                f"recorded={finding['experiment_record_value']}"
                )
                continue

            # General inspection findings
            label = (
                finding.get("code")
                or finding.get("type")
                or finding.get("category")
                or "Finding"
            )

            detail = (
                finding.get("message")
                or finding.get("description")
                or finding.get("reason")
            )

            if detail:
                lines.append(f"{label}: {detail}")
            else:
                lines.append(f"{label}: {finding}")

    return "\n".join(lines)
