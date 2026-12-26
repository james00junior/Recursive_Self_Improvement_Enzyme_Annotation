
"""Masked, validation-only threshold calibration for RSI-Enzyme."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import f1_score

CALIBRATION_VERSION = "1.1"
SUPPORTED_OBJECTIVE = "macro_f1_evaluable"


def partition_validation_rows(
    n_rows: int,
    *,
    calibration_fraction: float = 0.80,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Create a reproducible, disjoint validation-row partition."""

    if (
        not isinstance(n_rows, int)
        or isinstance(n_rows, bool)
        or n_rows < 2
    ):
        raise ValueError("n_rows must be an integer of at least 2")

    if (
        not isinstance(calibration_fraction, (int, float))
        or isinstance(calibration_fraction, bool)
        or not np.isfinite(calibration_fraction)
        or not 0 < calibration_fraction < 1
    ):
        raise ValueError(
            "calibration_fraction must be between 0 and 1"
        )

    if (
        not isinstance(random_seed, int)
        or isinstance(random_seed, bool)
        or random_seed < 0
    ):
        raise ValueError(
            "random_seed must be a non-negative integer"
        )

    n_calibration = int(np.floor(
        n_rows * calibration_fraction
    ))

    if not 0 < n_calibration < n_rows:
        raise ValueError(
            "The requested partition must leave at least one "
            "row in both calibration and assessment subsets"
        )

    rng = np.random.default_rng(random_seed)
    shuffled_indices = rng.permutation(n_rows)

    calibration_indices = np.sort(
        shuffled_indices[:n_calibration]
    )
    assessment_indices = np.sort(
        shuffled_indices[n_calibration:]
    )

    return {
        "method": "deterministic_row_level_holdout",
        "random_seed": random_seed,
        "calibration_fraction": calibration_fraction,
        "assessment_fraction": round(
            1.0 - calibration_fraction,
            10,
        ),
        "n_rows": n_rows,
        "calibration_count": len(calibration_indices),
        "assessment_count": len(assessment_indices),
        "calibration_indices": calibration_indices.tolist(),
        "assessment_indices": assessment_indices.tolist(),
    }



def partition_benchmark_masks(
    benchmark_a_mask: Any,
    benchmark_b_mask: Any,
    partition: dict[str, Any],
) -> dict[str, Any]:
    """Apply one shared row partition to both validation benchmarks."""

    benchmark_a = np.asarray(benchmark_a_mask, dtype=bool)
    benchmark_b = np.asarray(benchmark_b_mask, dtype=bool)

    if benchmark_a.ndim != 2 or benchmark_b.ndim != 2:
        raise ValueError("Benchmark masks must be 2D.")

    if benchmark_a.shape != benchmark_b.shape:
        raise ValueError(
            "Benchmark A and B masks must have identical shapes."
        )

    n_rows = benchmark_a.shape[0]

    if not isinstance(partition, dict):
        raise TypeError("partition must be a dictionary.")

    calibration_indices = np.asarray(
        partition.get("calibration_indices"),
        dtype=np.int64,
    )
    assessment_indices = np.asarray(
        partition.get("assessment_indices"),
        dtype=np.int64,
    )

    if (
        partition.get("n_rows") != n_rows
        or calibration_indices.ndim != 1
        or assessment_indices.ndim != 1
    ):
        raise ValueError(
            "Partition metadata does not match benchmark rows."
        )

    combined = np.concatenate([
        calibration_indices,
        assessment_indices,
    ])

    if (
        np.any(combined < 0)
        or np.any(combined >= n_rows)
        or len(np.unique(combined)) != n_rows
        or not np.array_equal(np.sort(combined), np.arange(n_rows))
    ):
        raise ValueError(
            "Calibration and assessment indices must form "
            "a complete, disjoint partition of validation rows."
        )

    # Validate subset eligibility at row level.
    benchmark_a_rows = np.any(benchmark_a, axis=1)
    benchmark_b_rows = np.any(benchmark_b, axis=1)

    if np.any(benchmark_a_rows & ~benchmark_b_rows):
        raise ValueError(
            "Benchmark A must be a subset of benchmark B."
        )

    # Preserve all original label-level mask columns.
    return {
        "benchmark_a": {
            "calibration_mask": benchmark_a[
                calibration_indices, :
            ].copy(),
            "assessment_mask": benchmark_a[
                assessment_indices, :
            ].copy(),
        },
        "benchmark_b": {
            "calibration_mask": benchmark_b[
                calibration_indices, :
            ].copy(),
            "assessment_mask": benchmark_b[
                assessment_indices, :
            ].copy(),
        },
        "partition_metadata": {
            "random_seed": partition.get("random_seed"),
            "calibration_count": len(calibration_indices),
            "assessment_count": len(assessment_indices),
            "shared_across_benchmarks": True,
        },
    }



def _validate_inputs(
    y_true: Any,
    y_prob: Any,
    masks: Any,
    threshold_grid: Sequence[float],
    split: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    if split != "validation":
        raise ValueError("Calibration is restricted to the validation split.")

    true = np.asarray(y_true)
    probabilities = np.asarray(y_prob, dtype=np.float64)
    known = np.asarray(masks).astype(bool)

    if true.ndim != 2 or probabilities.ndim != 2 or known.ndim != 2:
        raise ValueError("Targets, probabilities, and masks must be 2D.")

    if true.shape != probabilities.shape or true.shape != known.shape:
        raise ValueError(
            "Targets, probabilities, and masks must have identical shapes."
        )

    if true.size == 0:
        raise ValueError("Validation matrices must not be empty.")

    if not np.isin(true, [0, 1]).all():
        raise ValueError("Targets must contain only binary values.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain non-finite values.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities must be between 0 and 1.")

    grid = np.asarray(list(threshold_grid), dtype=np.float64)

    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("Threshold grid must not be empty.")

    if not np.isfinite(grid).all():
        raise ValueError("Threshold grid contains non-finite values.")

    if np.any(grid < 0) or np.any(grid > 1):
        raise ValueError("Thresholds must be between 0 and 1.")

    if not known.any():
        raise ValueError("Validation data contains no observed targets.")

    return true.astype(np.int8), probabilities, known, np.unique(grid)


def _evaluate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    masks: np.ndarray,
    labels: Sequence[str],
    threshold: float | np.ndarray,
    metric_evaluator: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate predictions using the injected application evaluator."""

    metrics = metric_evaluator(
        y_true,
        y_prob,
        masks,
        labels,
        threshold,
    )

    if not isinstance(metrics, dict):
        raise TypeError(
            "Metric evaluator must return a dictionary."
        )

    required_metrics = {
        "macro_f1",
        "macro_f1_evaluable",
        "micro_f1",
        "micro_precision",
        "micro_recall",
        "macro_auprc",
        "hierarchical_f1",
        "num_observed_classes",
        "num_evaluable_classes",
        "known_target_entries",
    }

    missing = required_metrics.difference(metrics)

    if missing:
        raise ValueError(
            "Metric evaluator omitted required metrics: "
            f"{sorted(missing)}"
        )

    return metrics


def _objective_value(metrics: dict[str, Any]) -> float:
    value = metrics["macro_f1_evaluable"]

    if not np.isfinite(value):
        raise ValueError(
            "Macro-F1 is undefined: no evaluable validation classes."
        )

    return float(value)


def _best_global_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    masks: np.ndarray,
    grid: np.ndarray,
    default_threshold: float,
    labels: Sequence[str],
    metric_evaluator: Callable[..., dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:

    candidates = []

    for threshold in grid:
        #predictions = (y_prob >= threshold).astype(np.int32)

        metrics = _evaluate_metrics(
            y_true,
            y_prob,
            masks,
            labels,
            float(threshold),
            metric_evaluator
        )

        candidates.append({
            "threshold": float(threshold),
            "metrics": metrics,
        })

    best = max(
        candidates,
        key=lambda item: (
            _objective_value(item["metrics"]),
            -abs(item["threshold"] - default_threshold),
            -item["threshold"],
        ),
    )

    return best["threshold"], candidates


def _per_label_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    masks: np.ndarray,
    grid: np.ndarray,
    global_threshold: float,
    minimum_positive_support: int,
    minimum_negative_support: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:

    n_labels = y_true.shape[1]

    thresholds = np.full(
        n_labels,
        global_threshold,
        dtype=np.float64,
    )

    reports = []

    for j in range(n_labels):
        valid = masks[:, j]
        truth = y_true[valid, j]
        probabilities = y_prob[valid, j]

        positive_support = int((truth == 1).sum())
        negative_support = int((truth == 0).sum())

        report = {
            "label_index": j,
            "positive_support": positive_support,
            "negative_support": negative_support,
            "observed_support": int(valid.sum()),
            "calibrated_individually": False,
            "selected_threshold": float(global_threshold)
        }

        if (
            positive_support < minimum_positive_support
            or negative_support < minimum_negative_support
        ):
            report["fallback_reason"] = "insufficient_validation_support"
            reports.append(report)
            continue

        best_threshold = global_threshold
        best_f1 = -1.0

        for threshold in grid:
            predicted = (probabilities >= threshold).astype(np.int32)

            score = float(
                f1_score(truth, predicted, zero_division=0)
            )

            if (
                score > best_f1
                or (
                    score == best_f1
                    and abs(threshold - global_threshold)
                    < abs(best_threshold - global_threshold)
                )
            ):
                best_f1 = score
                best_threshold = float(threshold)

        thresholds[j] = best_threshold

        report.update({
            "calibrated_individually": True,
            "selected_threshold": best_threshold,
            "validation_f1": best_f1
        })

        reports.append(report)

    return thresholds, reports



def fit_thresholds(
    y_true: Any,
    y_prob: Any,
    *,
    masks: Any,
    labels: Sequence[str],
    metric_evaluator: Callable[..., dict[str, Any]],
    split: str,
    threshold_grid: Sequence[float],
    default_threshold: float = 0.5,
    minimum_positive_support: int = 5,
    minimum_negative_support: int = 5,
    objective: str = SUPPORTED_OBJECTIVE,
) -> dict[str, Any]:
    """Fit global and per-label thresholds on calibration observations.

    This function fits both strategies but does not select a winning
    strategy. Strategy selection must happen using independent assessment
    observations.
    """
    if objective != SUPPORTED_OBJECTIVE:
        raise ValueError(
            f"Unsupported objective: {objective!r}. "
            f"Supported objective: {SUPPORTED_OBJECTIVE!r}."
        )

    if not callable(metric_evaluator):
        raise TypeError("metric_evaluator must be callable.")

    if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes)):
        raise TypeError("labels must be a sequence of label names.")

    labels = list(labels)
    if not labels or any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("labels must contain non-empty strings.")

    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique.")

    if not np.isfinite(default_threshold) or not 0.0 <= default_threshold <= 1.0:
        raise ValueError("default_threshold must be finite and in [0, 1].")

    for name, value in (
        ("minimum_positive_support", minimum_positive_support),
        ("minimum_negative_support", minimum_negative_support),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    y_true, y_prob, masks, grid = _validate_inputs(
        y_true,
        y_prob,
        masks,
        threshold_grid,
        split,
    )

    if y_true.shape[1] != len(labels):
        raise ValueError(
            "The number of labels must match the target matrix columns."
        )

    # Fit the global threshold using the existing application evaluator.
    global_threshold, global_candidates = _best_global_threshold(
        y_true,
        y_prob,
        masks,
        grid,
        float(default_threshold),
        labels,
        metric_evaluator,
    )

    # Fit per-label thresholds using the existing support-aware logic.
    per_label_thresholds, label_support = _per_label_thresholds(
        y_true,
        y_prob,
        masks,
        grid,
        global_threshold,
        minimum_positive_support,
        minimum_negative_support,
    )

    return {
        "calibration_version": CALIBRATION_VERSION,
        "experiment_type": "threshold_calibration",
        "data_split": split,
        "partition_role": "calibration",
        "objective": objective,
        "sample_count": int(y_true.shape[0]),
        "label_count": int(y_true.shape[1]),
        "labels": labels,
        "threshold_grid": grid.tolist(),
        "global_strategy": {
            "selected_threshold": float(global_threshold),
            "candidates": global_candidates,
        },
        "per_label_strategy": {
            "selected_thresholds": per_label_thresholds.tolist(),
            "label_support": label_support,
            "fallback_threshold": float(global_threshold),
        },
        "strategy_selected": False,
        "test_split_accessed": False,
        "model_weights_modified": False,
        "label_vocabulary_modified": False,
    }


def evaluate_thresholds(
    y_true: Any,
    y_prob: Any,
    *,
    masks: Any,
    labels: Sequence[str],
    metric_evaluator: Callable[..., dict[str, Any]],
    fitted_thresholds: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    """Evaluate previously fitted thresholds on independent assessment data.

    This function does not fit, optimise, or modify any thresholds.
    """
    if not callable(metric_evaluator):
        raise TypeError("metric_evaluator must be callable.")

    if not isinstance(fitted_thresholds, dict):
        raise TypeError("fitted_thresholds must be a dictionary.")

    if fitted_thresholds.get("partition_role") != "calibration":
        raise ValueError(
            "Thresholds must come from a calibration partition."
        )

    if fitted_thresholds.get("data_split") != "validation":
        raise ValueError(
            "Thresholds must have been fitted using the validation split."
        )

    labels = list(labels)
    fitted_labels = fitted_thresholds.get("labels")

    if labels != fitted_labels:
        raise ValueError(
            "Assessment labels must match the fitted threshold label order."
        )

    # The validation helper is reused for shape, mask, target and
    # probability checks. The placeholder grid is not used for fitting.
    y_true, y_prob, masks, _ = _validate_inputs(
        y_true,
        y_prob,
        masks,
        [0.5],
        split,
    )

    if y_true.shape[1] != len(labels):
        raise ValueError(
            "The number of labels must match the target matrix columns."
        )

    global_strategy = fitted_thresholds.get("global_strategy")
    per_label_strategy = fitted_thresholds.get("per_label_strategy")

    if not isinstance(global_strategy, dict):
        raise ValueError("Fitted global strategy is missing or invalid.")

    if not isinstance(per_label_strategy, dict):
        raise ValueError("Fitted per-label strategy is missing or invalid.")

    global_threshold = global_strategy.get("selected_threshold")
    per_label_values = per_label_strategy.get("selected_thresholds")

    if (
        isinstance(global_threshold, bool)
        or not isinstance(global_threshold, (int, float))
        or not np.isfinite(global_threshold)
        or not 0.0 <= global_threshold <= 1.0
    ):
        raise ValueError("Fitted global threshold must be finite and in [0, 1].")

    per_label_thresholds = np.asarray(per_label_values, dtype=np.float64)

    if per_label_thresholds.shape != (len(labels),):
        raise ValueError(
            "Fitted per-label thresholds must contain one value per label."
        )

    if (
        not np.all(np.isfinite(per_label_thresholds))
        or np.any(per_label_thresholds < 0.0)
        or np.any(per_label_thresholds > 1.0)
    ):
        raise ValueError(
            "Fitted per-label thresholds must be finite and in [0, 1]."
        )

    # Evaluate only. Neither threshold configuration is modified.
    global_metrics = _evaluate_metrics(
        y_true,
        y_prob,
        masks,
        labels,
        float(global_threshold),
        metric_evaluator,
    )

    per_label_metrics = _evaluate_metrics(
        y_true,
        y_prob,
        masks,
        labels,
        per_label_thresholds,
        metric_evaluator,
    )

    return {
        "calibration_version": CALIBRATION_VERSION,
        "experiment_type": "threshold_assessment",
        "data_split": split,
        "partition_role": "assessment",
        "sample_count": int(y_true.shape[0]),
        "label_count": int(y_true.shape[1]),
        "global_strategy": {
            "selected_threshold": float(global_threshold),
            "metrics": global_metrics,
        },
        "per_label_strategy": {
            "selected_thresholds": per_label_thresholds.tolist(),
            "metrics": per_label_metrics,
        },
        "strategy_selected": False,
        "thresholds_refitted": False,
        "test_split_accessed": False,
        "model_weights_modified": False,
        "label_vocabulary_modified": False,
    }



def calibrate_and_assess_benchmarks(
    y_true: Any,
    y_prob: Any,
    *,
    benchmark_a_mask: Any,
    benchmark_b_mask: Any,
    labels: Sequence[str],
    metric_evaluator: Callable[..., dict[str, Any]],
    threshold_grid: Sequence[float],
    calibration_fraction: float = 0.80,
    random_seed: int = 42,
    default_threshold: float = 0.5,
    minimum_positive_support: int = 5,
    minimum_negative_support: int = 5,
) -> dict[str, Any]:
    """Fit and assess threshold strategies independently for benchmarks A and B.

    A single deterministic row-level partition is shared by both benchmarks.
    Each benchmark retains its own label-level masks and threshold
    configurations.

    Strategy selection is deliberately not performed here.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_true.ndim != 2 or y_prob.ndim != 2:
        raise ValueError("y_true and y_prob must be 2D arrays.")

    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have matching shapes.")

    if y_true.shape[0] < 2:
        raise ValueError("At least two validation rows are required.")

    if not callable(metric_evaluator):
        raise TypeError("metric_evaluator must be callable.")

    # Create one shared row-level partition before applying either mask.
    partition = partition_validation_rows(
        y_true.shape[0],
        calibration_fraction=calibration_fraction,
        random_seed=random_seed,
    )

    # Preserve the benchmark-specific 2D masks while applying shared indices.
    partitioned = partition_benchmark_masks(
        benchmark_a_mask,
        benchmark_b_mask,
        partition,
    )

    results = {}

    for benchmark_name in ("benchmark_a", "benchmark_b"):
        benchmark_masks = partitioned[benchmark_name]

        calibration_mask = benchmark_masks["calibration_mask"]
        assessment_mask = benchmark_masks["assessment_mask"]

        # Fit using calibration observations only.
        fitted = fit_thresholds(
            y_true[partition["calibration_indices"], :],
            y_prob[partition["calibration_indices"], :],
            masks=calibration_mask,
            labels=labels,
            metric_evaluator=metric_evaluator,
            split="validation",
            threshold_grid=threshold_grid,
            default_threshold=default_threshold,
            minimum_positive_support=minimum_positive_support,
            minimum_negative_support=minimum_negative_support,
        )

        # Evaluate the frozen configurations using assessment observations.
        assessed = evaluate_thresholds(
            y_true[partition["assessment_indices"], :],
            y_prob[partition["assessment_indices"], :],
            masks=assessment_mask,
            labels=labels,
            metric_evaluator=metric_evaluator,
            fitted_thresholds=fitted,
            split="validation",
        )

        results[benchmark_name] = {
            "calibration": fitted,
            "assessment": assessed,
        }

    return {
        "calibration_version": CALIBRATION_VERSION,
        "experiment_type": "validation_benchmark_threshold_study",
        "dataset_split": "validation",
        "partition": partition,
        "partition_metadata": partitioned["partition_metadata"],
        "benchmarks": results,
        "strategy_selected": False,
        "test_split_accessed": False,
        "model_weights_modified": False,
        "label_vocabulary_modified": False,
    }


def calibrate_thresholds(
    y_true: Any,
    y_prob: Any,
    *,
    masks: Any,
    labels: Sequence[str],
    metric_evaluator: Callable[..., dict[str, Any]],
    split: str,
    threshold_grid: Sequence[float],
    default_threshold: float = 0.5,
    minimum_positive_support: int = 5,
    minimum_negative_support: int = 5,
    objective: str = SUPPORTED_OBJECTIVE,
) -> dict[str, Any]:

    if objective != SUPPORTED_OBJECTIVE:
        raise ValueError(
            f"Unsupported objective '{objective}'. "
            f"Expected '{SUPPORTED_OBJECTIVE}'."
        )

    if not np.isfinite(default_threshold) or not 0 <= default_threshold <= 1:
        raise ValueError("Default threshold must be between 0 and 1.")

    if (
        not isinstance(minimum_positive_support, int)
        or not isinstance(minimum_negative_support, int)
        or minimum_positive_support < 1
        or minimum_negative_support < 1
    ):
        raise ValueError("Minimum support values must be positive integers.")

    if not callable(metric_evaluator):
        raise TypeError("metric_evaluator must be callable.")

    if len(labels) != np.asarray(y_true).shape[1]:
        raise ValueError(
            "The number of labels must match the target matrix columns."
        )

    if not all(isinstance(label, str) and label.strip() for label in labels):
        raise ValueError("Labels must contain non-empty strings.")

    true, probabilities, known, grid = _validate_inputs(
        y_true,
        y_prob,
        masks,
        threshold_grid,
        split,
    )

    global_threshold, candidates = _best_global_threshold(
        true,
        probabilities,
        known,
        grid,
        default_threshold,
        labels,
        metric_evaluator
    )

    per_label, support_reports = _per_label_thresholds(
        true,
        probabilities,
        known,
        grid,
        global_threshold,
        minimum_positive_support,
        minimum_negative_support,
    )

    global_metrics = _evaluate_metrics(
        true,
        probabilities,
        known,
        labels,
        global_threshold,
        metric_evaluator,
    )

    per_label_metrics = _evaluate_metrics(
        true,
        probabilities,
        known,
        labels,
        per_label,
        metric_evaluator,
    )

    recommended_strategy = (
        "per_label"
        if (
            _objective_value(per_label_metrics)
            > _objective_value(global_metrics)
        )
        else "global"
    )

    return {
        "calibration_version": CALIBRATION_VERSION,
        "experiment_type": "threshold_calibration",
        "data_split": "validation",
        "objective": objective,
        "sample_count": int(true.shape[0]),
        "label_count": int(true.shape[1]),
        "threshold_grid": grid.tolist(),
        "global_strategy": {
            "selected_threshold": global_threshold,
            "metrics": global_metrics,
            "candidate_results": candidates,
        },
        "per_label_strategy": {
            "selected_thresholds": per_label.tolist(),
            "metrics": per_label_metrics,
            "label_support": support_reports,
            "individually_calibrated_count": sum(
                item["calibrated_individually"]
                for item in support_reports
            ),
            "fallback_count": sum(
                not item["calibrated_individually"]
                for item in support_reports
            ),
        },
        "recommended_strategy": recommended_strategy,
        "test_split_accessed": False,
        "model_weights_modified": False,
        "label_vocabulary_modified": False,
    }
