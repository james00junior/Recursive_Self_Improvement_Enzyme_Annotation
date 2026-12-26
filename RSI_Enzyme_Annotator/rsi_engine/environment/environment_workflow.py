"""Coordinate environment selection and provenance capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rsi_engine.environment.environment_provenance import (
    build_environment_provenance,
    save_environment_provenance,
)
from rsi_engine.environment.environment_inspector import inspect_environment

WORKFLOW_VERSION = "1.0"


def prepare_selected_environment(
    selection_result: dict[str, Any],
    *,
    experiment_id: str | None = None,
    output_path: str | Path | None = None,
    operation_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Capture provenance for a successfully selected environment."""

    if not isinstance(selection_result, dict):
        raise ValueError("selection_result must be a dictionary.")

    if selection_result.get("selection_status") != "selected":
        raise ValueError(
            "Cannot prepare an environment without a successful selection."
        )

    environment = selection_result.get("selected_environment")
    inspection_result = selection_result.get("inspection_result")

    if not isinstance(environment, dict):
        raise ValueError(
            "selection_result must contain a selected_environment."
        )

    if not isinstance(inspection_result, dict):
        raise ValueError(
            "selection_result must contain an inspection_result."
        )

    if inspection_result.get("environment") != environment:
        raise ValueError(
            "Selected environment does not match the inspected environment."
        )

    provenance = build_environment_provenance(
        inspection_result,
        experiment_id=experiment_id,
        environment_role="pre_execution",
        operation_results=operation_results,
    )

    saved_path = None

    if output_path is not None:
        saved_path = save_environment_provenance(
            provenance,
            output_path,
        )

    return {
        "workflow_version": WORKFLOW_VERSION,
        "workflow_status": "prepared",
        "selected_environment": environment,
        "provenance": provenance,
        "provenance_path": (
            str(saved_path) if saved_path is not None else None
        ),
        "read_only": True,
    }


def capture_execution_environment(
    environment: dict[str, Any],
    *,
    experiment_id: str | None = None,
    operation_results: list[dict[str, Any]] | None = None,
    package_names: list[str] | None = None,
    timeout: int = 30,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect the environment used for execution and capture provenance."""

    if not isinstance(environment, dict):
        raise ValueError("environment must be a dictionary.")

    inspection_result = inspect_environment(
        environment,
        package_names=package_names,
        timeout=timeout,
    )

    if inspection_result.get("inspection_status") != "completed":
        return {
            "workflow_version": WORKFLOW_VERSION,
            "workflow_status": "inspection_failed",
            "inspection_result": inspection_result,
            "provenance": None,
            "provenance_path": None,
            "read_only": True,
        }

    provenance = build_environment_provenance(
        inspection_result,
        experiment_id=experiment_id,
        environment_role="execution",
        operation_results=operation_results,
    )

    saved_path = None

    if output_path is not None:
        saved_path = save_environment_provenance(
            provenance,
            output_path,
        )

    return {
        "workflow_version": WORKFLOW_VERSION,
        "workflow_status": "captured",
        "inspection_result": inspection_result,
        "provenance": provenance,
        "provenance_path": (
            str(saved_path) if saved_path is not None else None
        ),
        "read_only": True,
    }