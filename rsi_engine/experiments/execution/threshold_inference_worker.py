"""Isolated validation-inference worker for threshold calibration.

This module runs the existing validation-only inference adapter in a
separate process. It writes predictions to a caller-provided temporary
NPZ file and never accesses the official test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np


def run_worker(
    baseline_dir: str | Path,
    validation_path: str | Path,
    output_path: str | Path,
) -> None:
    """Run validation inference and persist its arrays and metadata."""

    from rsi_engine.experiments.calibration.validation_inference import (
        run_validation_inference,
    )

    output_path = Path(output_path)

    if output_path.suffix != ".npz":
        raise ValueError("Worker output path must have an .npz extension.")

    if output_path.exists():
        raise FileExistsError(
            f"Worker output already exists: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = run_validation_inference(
        baseline_dir=baseline_dir,
        validation_path=validation_path,
    )

    required_arrays = (
        "y_true",
        "y_prob",
        "base_mask",
        "benchmark_a_mask",
        "benchmark_b_mask",
        "benchmark_a_rows",
        "benchmark_b_rows",
    )

    missing = [
        key for key in required_arrays
        if key not in result
    ]

    if missing:
        raise ValueError(
            f"Inference result is missing arrays: {missing}"
        )

    arrays = {
        key: np.asarray(result[key])
        for key in required_arrays
    }

    metadata = result.get("metadata")

    if not isinstance(metadata, dict):
        raise ValueError("Inference metadata must be a dictionary.")

    labels = result.get("labels")

    if (
        not isinstance(labels, Sequence)
        or isinstance(labels, (str, bytes))
        or not labels
        or any(not isinstance(label, str) for label in labels)
    ):
        raise ValueError("Inference labels must be a non-empty string sequence.")

    metadata_json = json.dumps(
        metadata,
        sort_keys=True,
        allow_nan=False,
    )

    matrix_shape = arrays["y_true"].shape

    if len(matrix_shape) != 2:
        raise ValueError("Inference target matrix must be two-dimensional.")

    for key in (
        "y_prob",
        "base_mask",
        "benchmark_a_mask",
        "benchmark_b_mask",
    ):
        if arrays[key].shape != matrix_shape:
            raise ValueError(
                f"{key} shape does not match the target matrix."
            )

    if matrix_shape[1] != len(labels):
        raise ValueError(
            "Inference label count does not match prediction columns."
        )

    for key in ("benchmark_a_rows", "benchmark_b_rows"):
        if arrays[key].shape != (matrix_shape[0],):
            raise ValueError(
                f"{key} must contain one value per validation row."
            )

    if not np.isfinite(arrays["y_prob"]).all():
        raise ValueError("Inference probabilities contain non-finite values.")

    if (
        np.any(arrays["y_prob"] < 0)
        or np.any(arrays["y_prob"] > 1)
    ):
        raise ValueError("Inference probabilities must be in [0, 1].")

    if np.any(
        arrays["benchmark_a_rows"] & ~arrays["benchmark_b_rows"]
    ):
        raise ValueError("Benchmark A rows must be a subset of Benchmark B.")

    np.savez_compressed(
        output_path,
        **arrays,
        labels=np.asarray(labels, dtype=str),
        metadata_json=np.asarray(metadata_json),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated validation-only threshold inference."
    )

    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--validation-path", required=True)
    parser.add_argument("--output-path", required=True)

    args = parser.parse_args(argv)

    run_worker(
        baseline_dir=args.baseline_dir,
        validation_path=args.validation_path,
        output_path=args.output_path,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())