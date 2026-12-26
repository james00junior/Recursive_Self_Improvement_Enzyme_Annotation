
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

from .experiment_executor import authorize_experiment


ExperimentHandler = Callable[
    [dict[str, Any], dict[str, Any]],
    dict[str, Any],
]

RUNNER_VERSION = "1.0"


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


def run_experiment(
    specification_report: dict[str, Any],
    experiment_id: str,
    handlers: dict[str, ExperimentHandler],
) -> dict[str, Any]:
    """Run one authorized experiment through a trusted handler.

    Handler contract:
        handler(specification, execution_context) -> dict

    The specification passed to the handler is a deep copy. The execution
    context contains the experiment ID and a copy of its declared resource
    requirements.

    This function does not itself implement training or inference.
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

    # From this point onward, the handler may perform experiment work.
    try:
        handler_result = handler(
            specification,
            execution_context,
        )
    except Exception as exc:
        return _result(
            status="failed",
            experiment_id=experiment_id,
            execution_started=True,
            message="The experiment handler raised an exception.",
            details={
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )

    if not isinstance(handler_result, dict):
        return _result(
            status="failed",
            experiment_id=experiment_id,
            execution_started=True,
            message="The experiment handler returned an invalid result.",
            details={
                "returned_type": type(handler_result).__name__,
            },
        )

    return _result(
        status="completed",
        experiment_id=experiment_id,
        execution_started=True,
        message="Experiment handler completed successfully.",
        details={"handler_result": handler_result},
    )
