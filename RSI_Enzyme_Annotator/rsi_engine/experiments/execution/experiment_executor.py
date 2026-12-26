
"""Controlled authorization gate for RSI-Enzyme experiments.

This module evaluates whether an individual experiment is eligible
for controlled execution.

It does not execute experiments, load checkpoints, train models,
run inference, or modify project artefacts.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from rsi_engine.experiments.specification.experiment_specification import (
    validate_experiment_specifications,
)
from copy import deepcopy

EXECUTOR_VERSION = "1.0"


def _rejection(
    reasons: list[str],
    validation_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a consistent rejected authorization decision."""

    return {
        "executor_version": EXECUTOR_VERSION,
        "decision": "rejected",
        "authorized": False,
        "reasons": reasons,
        "validation": validation_report,
        "execution_started": False,
    }


def authorize_experiment(
    specification_report: dict[str, Any],
    experiment_id: str,
) -> dict[str, Any]:
    """Evaluate authorization eligibility for one experiment.

    Authorization requires:
    - A structurally valid specification report.
    - A uniquely identifiable target experiment.
    - Successful resource preflight.
    - Explicit scientific approval.
    - Compliance with the existing specification safety contract.

    This function only returns an authorization decision.
    It does not execute the experiment.
    """

    if not isinstance(specification_report, dict):
        raise TypeError(
            "specification_report must be a dictionary"
        )

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError(
            "experiment_id must be a non-empty string"
        )

    specifications = specification_report.get("specifications")

    if not isinstance(specifications, list):
        return _rejection([
            "Specification report does not contain a valid specifications list."
        ])

    matching = [
        item
        for item in specifications
        if isinstance(item, dict)
        and item.get("experiment_id") == experiment_id
    ]

    if not matching:
        return _rejection([
            f"Experiment ID not found: {experiment_id}"
        ])

    if len(matching) > 1:
        return _rejection([
            f"Experiment ID is not unique: {experiment_id}"
        ])

    try:
        # Validate an isolated copy containing only the requested experiment.
        # Preserve the original report's top-level safety declarations.
        target_report = deepcopy(specification_report)
        target_report["specifications"] = [
            deepcopy(matching[0])
        ]

        validation = validate_experiment_specifications(
            target_report
        )
        
    except (TypeError, ValueError, KeyError) as exc:
        return _rejection([
            f"Specification validation failed: {exc}"
        ])

    reasons: list[str] = []

    if not validation["valid"]:
        reasons.extend(validation["errors"])

    if not validation["resource_preflight_passed"]:
        reasons.append(
            "Resource preflight did not pass."
        )

    if not validation["scientific_review_approved"]:
        reasons.append(
            "Scientific review has not been approved for all specifications."
        )

    if not validation["approval_eligible"]:
        reasons.append(
            "The specification report is not eligible for execution approval."
        )

    target = matching[0]
    review = target.get("scientific_review")

    if not isinstance(review, dict):
        reasons.append(
            "Target experiment has no valid scientific review record."
        )
    else:
        if review.get("status") != "approved":
            reasons.append(
                "Target experiment has not received scientific approval."
            )

        for field in ("reviewer", "rationale", "approved_at"):
            value = review.get(field)

            if not isinstance(value, str) or not value.strip():
                reasons.append(
                    f"Scientific approval is missing a valid {field}."
                )

        approved_at = review.get("approved_at")

        if isinstance(approved_at, str) and approved_at.strip():
            try:
                datetime.fromisoformat(
                    approved_at.replace("Z", "+00:00")
                )
            except ValueError:
                reasons.append(
                    "Scientific approval timestamp is invalid."
                )

    if reasons:
        return _rejection(
            reasons,
            validation_report=validation,
        )

    return {
        "executor_version": EXECUTOR_VERSION,
        "decision": "authorized",
        "authorized": True,
        "experiment_id": experiment_id,
        "reasons": [],
        "validation": validation,
        "scientific_review": {
            "status": review["status"],
            "reviewer": review["reviewer"],
            "approved_at": review["approved_at"],
        },
        "execution_started": False,
        "decision_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "notice": (
            "Authorization eligibility granted. "
            "No experiment has been executed."
        ),
    }
