
"""Controlled execution orchestration for RSI-Enzyme experiments.

The runner only dispatches to trusted, explicitly registered handlers.
It does not dynamically import modules, evaluate specification-provided
code, or modify the original experiment specification report.

Individual handlers remain responsible for enforcing the approved
experiment protocol and resource constraints during execution.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Callable

from rsi_engine.environment.environment_workflow import (
    capture_execution_environment,
    prepare_selected_environment,
)
from .experiment_executor import authorize_experiment


ExperimentHandler = Callable[
    [dict[str, Any], dict[str, Any]],
    dict[str, Any],
]

RUNNER_VERSION = "1.1"


def _result(
    *,
    status: str,
    experiment_id: str,
    execution_started: bool,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a consistent execution result."""
    return {
        "runner_version": RUNNER_VERSION,
        "experiment_id": experiment_id,
        "status": status,
        "execution_started": execution_started,
        "message": message,
        "details": details or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _capture_post_execution(
    environment: dict[str, Any],
    experiment_id: str,
) -> dict[str, Any]:
    """Capture execution provenance without masking experiment outcomes."""
    try:
        return capture_execution_environment(
            environment,
            experiment_id=experiment_id,
        )
    except Exception as exc:
        return {
            "workflow_status": "capture_error",
            "provenance": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def run_experiment(
    specification_report: dict[str, Any],
    experiment_id: str,
    handlers: dict[str, ExperimentHandler],
    *,
    environment_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one authorized experiment through a trusted handler.

    Handler contract:
        handler(specification, execution_context) -> dict

    The specification passed to the handler is a deep copy. The execution
    context contains the experiment ID and a copy of its declared resource
    requirements.

    If environment_selection is supplied, the runner validates the selected
    environment and captures pre- and post-execution provenance.

    This function does not create environments or install dependencies.
    """
    if not isinstance(specification_report, dict):
        return _result(
            status="rejected",
            experiment_id=str(experiment_id),
            execution_started=False,
            message="Specification report must be a dictionary.",
        )

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        return _result(
            status="rejected",
            experiment_id=str(experiment_id),
            execution_started=False,
            message="A non-empty experiment ID is required.",
        )

    if not isinstance(handlers, dict):
        return _result(
            status="rejected",
            experiment_id=experiment_id,
            execution_started=False,
            message="Handlers must be supplied as a dictionary.",
        )

    # Recheck authorization immediately before dispatch.
    authorization = authorize_experiment(
        specification_report,
        experiment_id,
    )

    if authorization.get("authorized") is not True:
        return _result(
            status="rejected",
            experiment_id=experiment_id,
            execution_started=False,
            message="Experiment authorization was not granted.",
            details={"authorization": authorization},
        )

    specifications = specification_report.get("specifications", [])
    matching = [
        item
        for item in specifications
        if isinstance(item, dict)
        and item.get("experiment_id") == experiment_id
    ]

    # Defend against a report changing between authorization and dispatch.
    if len(matching) != 1:
        return _result(
            status="rejected",
            experiment_id=experiment_id,
            execution_started=False,
            message="Experiment specification is missing or not unique.",
        )

    specification = deepcopy(matching[0])
    experiment_type = specification.get("experiment_type")

    if not isinstance(experiment_type, str) or not experiment_type:
        return _result(
            status="rejected",
            experiment_id=experiment_id,
            execution_started=False,
            message="Experiment type is missing or invalid.",
        )

    handler = handlers.get(experiment_type)

    if handler is None:
        return _result(
            status="rejected",
            experiment_id=experiment_id,
            execution_started=False,
            message=f"No trusted handler is registered for '{experiment_type}'.",
        )

    if not callable(handler):
        return _result(
            status="rejected",
            experiment_id=experiment_id,
            execution_started=False,
            message="The registered experiment handler is not callable.",
        )

    execution_context = {
        "experiment_id": experiment_id,
        "resource_requirements": deepcopy(
            specification.get("resource_requirements", {})
        ),
        "authorization": deepcopy(authorization),
    }

    selected_environment = None
    pre_execution_provenance = None

    if environment_selection is not None:
        try:
            preparation = prepare_selected_environment(
                environment_selection,
                experiment_id=experiment_id,
            )
        except Exception as exc:
            return _result(
                status="rejected",
                experiment_id=experiment_id,
                execution_started=False,
                message="Environment preparation or provenance capture failed.",
                details={
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )

        if preparation.get("workflow_status") != "prepared":
            return _result(
                status="rejected",
                experiment_id=experiment_id,
                execution_started=False,
                message="The selected environment was not prepared successfully.",
                details={"environment_preparation": preparation},
            )

        selected_environment = preparation.get("selected_environment")
        pre_execution_provenance = preparation.get("provenance")

        if (
            not isinstance(selected_environment, dict)
            or not isinstance(pre_execution_provenance, dict)
        ):
            return _result(
                status="rejected",
                experiment_id=experiment_id,
                execution_started=False,
                message="Environment preparation returned incomplete provenance.",
                details={"environment_preparation": preparation},
            )

        execution_context["environment"] = deepcopy(
            selected_environment
        )
        execution_context["environment_preparation"] = deepcopy(
            preparation
        )
        execution_context["pre_execution_provenance"] = deepcopy(
            pre_execution_provenance
        )

    # From this point onward, the handler may perform experiment work.
    try:
        handler_result = handler(
            specification,
            execution_context,
        )
    except Exception as exc:
        details = {
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

        if selected_environment is not None:
            execution_capture = _capture_post_execution(
                selected_environment,
                experiment_id,
            )
            details["environment_provenance"] = {
                "pre_execution": pre_execution_provenance,
                "execution": execution_capture,
            }

        return _result(
            status="failed",
            experiment_id=experiment_id,
            execution_started=True,
            message="The experiment handler raised an exception.",
            details=details,
        )

    if not isinstance(handler_result, dict):
        details = {
            "returned_type": type(handler_result).__name__,
        }

        if selected_environment is not None:
            execution_capture = _capture_post_execution(
                selected_environment,
                experiment_id,
            )
            details["environment_provenance"] = {
                "pre_execution": pre_execution_provenance,
                "execution": execution_capture,
            }

        return _result(
            status="failed",
            experiment_id=experiment_id,
            execution_started=True,
            message="The experiment handler returned an invalid result.",
            details=details,
        )

    details = {"handler_result": handler_result}

    if selected_environment is not None:
        execution_capture = _capture_post_execution(
            selected_environment,
            experiment_id,
        )
        details["environment_provenance"] = {
            "pre_execution": pre_execution_provenance,
            "execution": execution_capture,
        }

    return _result(
        status="completed",
        experiment_id=experiment_id,
        execution_started=True,
        message="Experiment handler completed successfully.",
        details=details,
    )
