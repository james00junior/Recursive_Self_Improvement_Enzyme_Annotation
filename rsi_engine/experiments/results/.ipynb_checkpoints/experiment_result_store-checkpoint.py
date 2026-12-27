"""Persistent storage for RSI-Enzyme experiment execution results.

Each execution receives a unique run ID, even when the same experiment
is executed multiple times.

The store preserves execution results and optional specification and
provenance snapshots. It does not modify model checkpoints or baselines.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_REQUIRED_RESULT_FIELDS = {
    "runner_version",
    "experiment_id",
    "status",
    "execution_started",
    "message",
    "details",
    "timestamp",
}

_ALLOWED_STATUSES = {"completed", "failed", "rejected"}


def _validate_json_value(value: Any, field_name: str) -> None:
    """Reject values that cannot be safely represented as JSON."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"'{field_name}' must contain JSON-serializable values."
        ) from exc


def _validate_execution_result(result: dict[str, Any]) -> None:
    """Validate the execution result returned by run_experiment."""
    if not isinstance(result, dict):
        raise ValueError("Execution result must be a dictionary.")

    missing = _REQUIRED_RESULT_FIELDS - result.keys()
    if missing:
        raise ValueError(
            f"Execution result is missing required fields: {sorted(missing)}"
        )

    if not isinstance(result["experiment_id"], str) or not result[
        "experiment_id"
    ].strip():
        raise ValueError("Execution result has an invalid experiment_id.")

    if result["status"] not in _ALLOWED_STATUSES:
        raise ValueError(
            f"Unsupported execution status: {result['status']!r}"
        )

    if not isinstance(result["execution_started"], bool):
        raise ValueError("execution_started must be a boolean.")

    if not isinstance(result["details"], dict):
        raise ValueError("Execution result details must be a dictionary.")

    _validate_json_value(result, "execution_result")


def save_experiment_result(
    execution_result: dict[str, Any],
    results_root: str | Path,
    *,
    specification: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist one execution result without overwriting existing runs.

    Returns the complete stored record, including its unique run ID.
    """
    _validate_execution_result(execution_result)

    if specification is not None and not isinstance(specification, dict):
        raise ValueError("Specification must be a dictionary or None.")

    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("Provenance must be a dictionary or None.")

    environment_provenance = execution_result["details"].get(
        "environment_provenance"
    )

    if (
        environment_provenance is not None
        and not isinstance(environment_provenance, dict)
    ):
        raise ValueError(
            "Environment provenance must be a dictionary or None."
        )

    _validate_json_value(specification, "specification")
    _validate_json_value(provenance, "provenance")
    _validate_json_value(
        environment_provenance,
        "environment_provenance",
    )


    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)

    run_id = uuid.uuid4().hex
    record = {
        "schema_version": "1.0",
        "run_id": run_id,
        "experiment_id": execution_result["experiment_id"],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "runner_result": deepcopy(execution_result),
        "specification": deepcopy(specification),
        "provenance": deepcopy(provenance),
        "environment_provenance": deepcopy(environment_provenance)
    }

    payload = json.dumps(
        record,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=root,
            prefix=f".{run_id}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(payload)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        destination = root / f"{run_id}.json"

        # Atomic creation that refuses to overwrite an existing run.
        os.link(temporary_path, destination)

    except FileExistsError as exc:
        raise RuntimeError(
            f"Result run ID collision: {run_id}"
        ) from exc

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return record


def load_experiment_result(
    results_root: str | Path,
    run_id: str,
) -> dict[str, Any]:
    """Load one stored execution result by its unique run ID."""
    if (
        not isinstance(run_id, str)
        or len(run_id) != 32
        or any(character not in "0123456789abcdef" for character in run_id)
    ):
        raise ValueError("run_id must be a 32-character hexadecimal ID.")

    result_path = Path(results_root) / f"{run_id}.json"

    if not result_path.is_file():
        raise FileNotFoundError(f"Experiment result not found: {run_id}")

    with result_path.open("r", encoding="utf-8") as file:
        record = json.load(file)

    if record.get("run_id") != run_id:
        raise ValueError("Stored result run ID does not match its filename.")

    return record


def list_experiment_results(
    results_root: str | Path,
    *,
    experiment_id: str | None = None,
) -> list[dict[str, Any]]:
    """List stored runs, optionally filtered by experiment ID."""
    root = Path(results_root)

    if not root.exists():
        return []

    if not root.is_dir():
        raise ValueError("Results root must be a directory.")

    records = []

    for result_path in root.glob("*.json"):
        with result_path.open("r", encoding="utf-8") as file:
            record = json.load(file)

        if experiment_id is not None:
            if record.get("experiment_id") != experiment_id:
                continue

        records.append(record)

    return sorted(
        records,
        key=lambda record: record.get("recorded_at", ""),
    )