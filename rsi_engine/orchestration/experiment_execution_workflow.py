"""Controlled experiment execution and result persistence workflow."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from rsi_engine.experiments.execution.experiment_runner import (
    run_experiment,
)
from rsi_engine.experiments.execution.trusted_handler_registry import (
    build_trusted_handler_registry,
)
from rsi_engine.experiments.results.experiment_result_store import (
    save_experiment_result,
)


def execute_experiment_workflow(
    specification_report: dict[str, Any],
    experiment_id: str,
    results_root: str | Path,
    *,
    provenance: dict[str, Any] | None = None,
    environment_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute an experiment through trusted handlers and persist its result.

    Authorization is rechecked by the experiment runner immediately
    before dispatch. Both successful and rejected execution attempts
    are persisted for traceability.
    """

    specifications = (
        specification_report.get("specifications", [])
        if isinstance(specification_report, dict)
        else []
    )

    matching = [
        item
        for item in specifications
        if isinstance(item, dict)
        and item.get("experiment_id") == experiment_id
    ]

    specification = (
        deepcopy(matching[0])
        if len(matching) == 1
        else None
    )

    execution_result = run_experiment(
        specification_report,
        experiment_id,
        build_trusted_handler_registry(),
        environment_selection=environment_selection,
    )

    return save_experiment_result(
        execution_result,
        results_root,
        specification=specification,
        provenance=provenance,
    )