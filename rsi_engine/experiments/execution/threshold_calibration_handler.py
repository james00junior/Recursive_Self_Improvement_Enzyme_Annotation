
"""Resource-monitored execution handler for threshold calibration."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import psutil

import rsi_enzyme_ankh_cnn_multilabel as pipeline

from rsi_engine.experiments.calibration.threshold_calibration import (
    calibrate_and_assess_benchmarks,
    refit_selected_thresholds,
    select_threshold_strategy,
)


WORKER_MODULE = (
    "rsi_engine.experiments.execution.threshold_inference_worker"
)


class ResourceLimitExceeded(RuntimeError):
    """Raised when a declared execution resource limit is exceeded."""


def _json_safe(value: Any) -> Any:
    """Convert results into strict JSON-compatible Python values."""

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def _build_threshold_grid(
    parameter_space: dict[str, Any],
) -> list[float]:
    """Build the threshold grid exclusively from the specification."""

    grid = parameter_space.get("global_threshold")

    if not isinstance(grid, dict):
        raise ValueError("The global threshold specification is missing.")

    minimum = Decimal(str(grid["minimum"]))
    maximum = Decimal(str(grid["maximum"]))
    step = Decimal(str(grid["step"]))

    if not (
        Decimal("0") <= minimum < maximum <= Decimal("1")
        and step > 0
    ):
        raise ValueError("Invalid threshold grid boundaries.")

    intervals = (maximum - minimum) / step

    if intervals != intervals.to_integral_value():
        raise ValueError(
            "Threshold step must divide the configured range exactly."
        )

    count = int(intervals)

    return [
        float(minimum + index * step)
        for index in range(count + 1)
    ]


def _process_tree_memory_gb(
    process: psutil.Process,
) -> float:
    """Return combined RSS for the worker and its child processes."""

    processes = [process]

    try:
        processes.extend(process.children(recursive=True))
    except psutil.Error:
        pass

    total_bytes = 0

    for item in processes:
        try:
            total_bytes += item.memory_info().rss
        except psutil.Error:
            continue

    return total_bytes / (1024 ** 3)


def _stop_process(process: subprocess.Popen) -> None:
    """Terminate the worker and ensure it does not remain running."""

    if process.poll() is not None:
        return

    process.terminate()

    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _run_monitored_worker(
    *,
    project_root: Path,
    baseline_dir: Path,
    validation_path: Path,
    output_path: Path,
    log_path: Path,
    maximum_memory_gb: float,
    maximum_runtime_minutes: float,
) -> dict[str, float]:
    """Execute inference in an isolated, resource-monitored process."""

    command = [
        sys.executable,
        "-m",
        WORKER_MODULE,
        "--baseline-dir",
        str(baseline_dir),
        "--validation-path",
        str(validation_path),
        "--output-path",
        str(output_path),
    ]

    started = time.monotonic()
    peak_memory_gb = 0.0
    runtime_limit_seconds = maximum_runtime_minutes * 60

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=project_root,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        try:
            worker_process = psutil.Process(process.pid)

            while process.poll() is None:
                elapsed = time.monotonic() - started

                if elapsed > runtime_limit_seconds:
                    raise ResourceLimitExceeded(
                        "Worker exceeded its configured runtime limit."
                    )

                memory_gb = _process_tree_memory_gb(worker_process)
                peak_memory_gb = max(
                    peak_memory_gb,
                    memory_gb,
                )

                if memory_gb > maximum_memory_gb:
                    raise ResourceLimitExceeded(
                        "Worker exceeded its configured memory limit."
                    )

                time.sleep(1)

            return_code = process.returncode

        except Exception:
            _stop_process(process)
            raise

    elapsed = time.monotonic() - started

    if return_code != 0:
        log = log_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        raise RuntimeError(
            "Validation inference worker failed "
            f"with exit code {return_code}.\n{log[-12000:]}"
        )

    if not output_path.is_file():
        raise RuntimeError(
            "Inference worker completed without producing its output."
        )

    return {
        "elapsed_seconds": elapsed,
        "peak_worker_tree_rss_gb": peak_memory_gb,
    }


def _load_worker_output(
    output_path: Path,
) -> dict[str, Any]:
    """Load and validate the worker's non-pickled NPZ output."""

    with np.load(output_path, allow_pickle=False) as data:
        required = {
            "y_true",
            "y_prob",
            "base_mask",
            "benchmark_a_mask",
            "benchmark_b_mask",
            "benchmark_a_rows",
            "benchmark_b_rows",
            "labels",
            "metadata_json",
        }

        missing = required.difference(data.files)

        if missing:
            raise ValueError(
                f"Worker output is missing fields: {sorted(missing)}"
            )

        result = {
            key: data[key].copy()
            for key in required
            if key not in {"labels", "metadata_json"}
        }

        result["labels"] = data["labels"].astype(str).tolist()
        result["metadata"] = json.loads(
            str(data["metadata_json"].item())
        )

    return result


def run_threshold_calibration(
    specification: dict[str, Any],
    execution_context: dict[str, Any],
) -> dict[str, Any]:
    """Execute the approved validation-only threshold calibration."""

    if not isinstance(specification, dict):
        raise TypeError("Specification must be a dictionary.")

    if not isinstance(execution_context, dict):
        raise TypeError("Execution context must be a dictionary.")

    if specification.get("experiment_type") != "threshold_calibration":
        raise ValueError("Unsupported experiment type.")

    if (
        execution_context.get("experiment_id")
        != specification.get("experiment_id")
    ):
        raise ValueError("Execution context experiment ID mismatch.")

    resources = execution_context.get("resource_requirements")

    if not isinstance(resources, dict):
        raise ValueError("Authorized resource requirements are missing.")

    maximum_memory_gb = resources.get("maximum_memory_gb")
    maximum_runtime_minutes = resources.get("maximum_runtime_minutes")

    for name, value in (
        ("maximum_memory_gb", maximum_memory_gb),
        ("maximum_runtime_minutes", maximum_runtime_minutes),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Invalid resource limit: {name}.")

    project_root = Path(__file__).resolve().parents[3]

    baseline_name = specification.get("baseline_name")

    if (
        not isinstance(baseline_name, str)
        or not baseline_name.strip()
        or Path(baseline_name).name != baseline_name
    ):
        raise ValueError("Invalid baseline name.")

    baseline_dir = project_root / "outputs" / baseline_name
    validation_path = project_root / "data" / "processed" / "valid.json"

    if not baseline_dir.is_dir():
        raise FileNotFoundError(
            f"Baseline directory not found: {baseline_dir}"
        )

    if not validation_path.is_file():
        raise FileNotFoundError(
            f"Validation dataset not found: {validation_path}"
        )

    parameter_space = specification.get("parameter_space")

    if not isinstance(parameter_space, dict):
        raise ValueError("Specification parameter space is missing.")

    per_label_policy = parameter_space.get("per_label_threshold")

    if not isinstance(per_label_policy, dict):
        raise ValueError("Per-label threshold policy is missing.")

    if per_label_policy.get("enabled") is not True:
        raise ValueError("Per-label threshold calibration is not enabled.")

    minimum_positive_support = per_label_policy.get(
        "minimum_positive_support"
    )

    if (
        isinstance(minimum_positive_support, bool)
        or not isinstance(minimum_positive_support, int)
        or minimum_positive_support < 1
    ):
        raise ValueError("Invalid per-label positive support requirement.")

    threshold_grid = _build_threshold_grid(parameter_space)

    with tempfile.TemporaryDirectory(
        prefix="rsi_threshold_calibration_"
    ) as temporary_directory:

        temporary_root = Path(temporary_directory)
        output_path = temporary_root / "validation_predictions.npz"
        log_path = temporary_root / "inference_worker.log"

        resource_usage = _run_monitored_worker(
            project_root=project_root,
            baseline_dir=baseline_dir,
            validation_path=validation_path,
            output_path=output_path,
            log_path=log_path,
            maximum_memory_gb=float(maximum_memory_gb),
            maximum_runtime_minutes=float(maximum_runtime_minutes),
        )

        inference = _load_worker_output(output_path)

    study = calibrate_and_assess_benchmarks(
        inference["y_true"],
        inference["y_prob"],
        benchmark_a_mask=inference["benchmark_a_mask"],
        benchmark_b_mask=inference["benchmark_b_mask"],
        labels=inference["labels"],
        metric_evaluator=pipeline.calculate_masked_metrics,
        threshold_grid=threshold_grid,
        minimum_positive_support=minimum_positive_support,
    )

    selection = select_threshold_strategy(study)

    result = {
        "handler_version": "1.0",
        "experiment_type": "threshold_calibration",
        "experiment_id": specification["experiment_id"],
        "experiment_status": selection["selection_status"],
        "resource_usage": resource_usage,
        "resource_limits": {
            "maximum_memory_gb": float(maximum_memory_gb),
            "maximum_runtime_minutes": float(maximum_runtime_minutes),
            "monitoring_method": "worker_process_tree_rss",
        },
        "inference_metadata": inference["metadata"],
        "threshold_grid": threshold_grid,
        "threshold_study": study,
        "selection": selection,
        "final_threshold_configuration": None,
        "policy_flags": {
            "dataset_split": "validation",
            "test_split_accessed": False,
            "model_weights_modified": False,
            "label_vocabulary_modified": False,
            "baseline_checkpoint_modified": False,
            "original_dataset_modified": False,
        },
    }

    if selection["selection_status"] == "selected":
        final_thresholds = refit_selected_thresholds(
            inference["y_true"],
            inference["y_prob"],
            benchmark_a_mask=inference["benchmark_a_mask"],
            benchmark_b_mask=inference["benchmark_b_mask"],
            labels=inference["labels"],
            metric_evaluator=pipeline.calculate_masked_metrics,
            selection_result=selection,
            threshold_grid=threshold_grid,
            minimum_positive_support=minimum_positive_support,
        )

        result["final_threshold_configuration"] = final_thresholds
        result["experiment_status"] = "completed"

    return _json_safe(result)
