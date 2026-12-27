"""Compare experiment metrics against a validation baseline.

This module performs metric comparison only. It does not authorize
experiments, establish scientific admissibility, or promote checkpoints.
"""

from __future__ import annotations

import math
from typing import Any

import json
from pathlib import Path
from rsi_engine.experiments.results.experiment_result_store import (
    load_experiment_result,
)

SUPPORTED_METRICS = {
    "macro_f1",
    "macro_f1_evaluable",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_auprc",
    "hierarchical_f1",
}

DEFAULT_PRIMARY_METRIC = "macro_f1_evaluable"


def _validate_metrics(
    metrics: dict[str, Any],
    *,
    name: str,
) -> dict[str, float]:
    if not isinstance(metrics, dict):
        raise ValueError(f"{name} metrics must be a dictionary.")

    validated: dict[str, float] = {}

    for metric_name, value in metrics.items():
        if metric_name not in SUPPORTED_METRICS:
            continue

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{name} metric {metric_name!r} must be numeric."
            )

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{name} metric {metric_name!r} must be finite."
            )

        validated[metric_name] = numeric_value

    return validated


def compare_validation_metrics(
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    *,
    primary_metric: str = DEFAULT_PRIMARY_METRIC,
) -> dict[str, Any]:
    """Compare candidate and baseline metrics from the same validation set.

    The caller is responsible for ensuring that both dictionaries refer
    to the same validation benchmark and evaluation protocol.
    """

    if primary_metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported primary metric: {primary_metric!r}."
        )

    baseline = _validate_metrics(
        baseline_metrics,
        name="Baseline",
    )
    candidate = _validate_metrics(
        candidate_metrics,
        name="Candidate",
    )

    if primary_metric not in baseline or primary_metric not in candidate:
        raise ValueError(
            f"The primary metric {primary_metric!r} must exist "
            "in both baseline and candidate metrics."
        )

    common_metrics = sorted(set(baseline) & set(candidate))

    comparisons: dict[str, dict[str, float | None]] = {}

    for metric_name in common_metrics:
        baseline_value = baseline[metric_name]
        candidate_value = candidate[metric_name]

        absolute_change = candidate_value - baseline_value

        relative_change = (
            absolute_change / baseline_value
            if baseline_value != 0
            else None
        )

        comparisons[metric_name] = {
            "baseline": baseline_value,
            "candidate": candidate_value,
            "absolute_change": absolute_change,
            "relative_change": relative_change,
        }

    primary_change = (
        candidate[primary_metric] - baseline[primary_metric]
    )

    return {
        "comparison_type": "validation_metrics",
        "primary_metric": primary_metric,
        "primary_improved": primary_change > 0,
        "primary_change": primary_change,
        "metrics": comparisons,
        "scientifically_admissible": False,
        "checkpoint_promoted": False,
    }


def load_baseline_validation_metrics(
    summary_path: str | Path,
    benchmark: str,
) -> dict[str, Any]:
    """Load baseline metrics for one named validation benchmark.

    Deliberately reads only validation_benchmarks. The held-out test
    metrics are never returned or used.
    """

    benchmark_keys = {
        "benchmark_a": "benchmark_a_metrics",
        "benchmark_b": "benchmark_b_metrics",
    }

    if benchmark not in benchmark_keys:
        raise ValueError(
            f"Unsupported validation benchmark: {benchmark!r}."
        )

    path = Path(summary_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Baseline summary not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    if not isinstance(summary, dict):
        raise ValueError("Baseline summary must be a JSON object.")

    validation = summary.get("validation_benchmarks")

    if not isinstance(validation, dict):
        raise ValueError("Validation benchmark data is missing.")

    metric_key = benchmark_keys[benchmark]
    raw_metrics = validation.get(metric_key)

    if not isinstance(raw_metrics, dict) or not raw_metrics:
        raise ValueError(
            f"Metrics for {benchmark} are missing or invalid."
        )

    metrics = _validate_metrics(
        raw_metrics,
        name=f"Baseline {benchmark}",
    )

    if DEFAULT_PRIMARY_METRIC not in metrics:
        raise ValueError(
            f"Baseline {benchmark} is missing the primary metric."
        )

    return {
        "benchmark": benchmark,
        "metrics": metrics,
        "primary_metric": DEFAULT_PRIMARY_METRIC,
        "checkpoint_selection_metric": validation.get(
            "checkpoint_selection_metric"
        ),
        "source": str(path),
    }


def compare_stored_experiment_result(
    results_root: str | Path,
    run_id: str,
    baseline_summary_path: str | Path,
    benchmark: str,
    *,
    expected_baseline: str,
    expected_dataset: str,
) -> dict[str, Any]:
    """Compare a stored experiment against its matching validation baseline.

    Only completed validation experiments with matching baseline,
    dataset and benchmark provenance are accepted.
    """

    if benchmark not in {"benchmark_a", "benchmark_b"}:
        raise ValueError(
            f"Unsupported validation benchmark: {benchmark!r}."
        )

    record = load_experiment_result(results_root, run_id)

    if not isinstance(record, dict):
        raise ValueError("Stored experiment record is invalid.")

    provenance = record.get("provenance")

    if not isinstance(provenance, dict):
        raise ValueError("Experiment provenance is missing.")

    if provenance.get("baseline") != expected_baseline:
        raise ValueError("Experiment baseline does not match.")

    if provenance.get("dataset") != expected_dataset:
        raise ValueError("Experiment dataset does not match.")

    if provenance.get("evaluation_split") != "validation":
        raise ValueError(
            "Only validation experiments can be compared."
        )

    if provenance.get("validation_benchmark") != benchmark:
        raise ValueError(
            "Experiment provenance benchmark does not match."
        )

    runner_result = record.get("runner_result")

    if not isinstance(runner_result, dict):
        raise ValueError("Runner result is missing or invalid.")

    if runner_result.get("status") != "completed":
        raise ValueError(
            "Only completed experiment executions can be compared."
        )

    if runner_result.get("execution_started") is not True:
        raise ValueError(
            "Experiment execution was not confirmed."
        )

    details = runner_result.get("details")

    if not isinstance(details, dict):
        raise ValueError("Runner execution details are missing.")

    handler_result = details.get("handler_result")

    if not isinstance(handler_result, dict):
        raise ValueError("Handler result is missing.")

    if handler_result.get("validation_benchmark") != benchmark:
        raise ValueError(
            "Handler result benchmark does not match provenance."
        )

    candidate_metrics = handler_result.get("metrics")

    if not isinstance(candidate_metrics, dict):
        raise ValueError("Candidate validation metrics are missing.")

    baseline = load_baseline_validation_metrics(
        baseline_summary_path,
        benchmark,
    )

    comparison = compare_validation_metrics(
        baseline["metrics"],
        candidate_metrics,
    )

    comparison.update({
        "run_id": record["run_id"],
        "experiment_id": record["experiment_id"],
        "benchmark": benchmark,
        "baseline": expected_baseline,
        "dataset": expected_dataset,
        "evaluation_split": "validation",
    })

    return comparison