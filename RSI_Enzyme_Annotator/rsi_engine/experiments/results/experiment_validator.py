"""Validation of stored RSI-Enzyme experiment results.

Structural validity, execution validity, provenance validity, and
scientific admissibility are reported separately.

A structurally valid result is not automatically scientifically valid.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


SUPPORTED_SCHEMA_VERSIONS = {"1.0"}
SUPPORTED_STATUSES = {"completed", "failed", "rejected"}

REQUIRED_PROVENANCE_FIELDS = {
    "baseline",
    "dataset",
    "evaluation_split",
}


def _finding(
    code: str,
    message: str,
    severity: str = "error",
) -> dict[str, str]:
    return {
        "code": code,
        "message": message,
        "severity": severity,
    }


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_timestamp(value: Any) -> bool:
    if not _is_non_empty_string(value):
        return False

    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False

    return True


def validate_experiment_result(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Validate one stored experiment result.

    The validator does not load model weights, inspect datasets,
    execute experiments, or access the test dataset.

    Scientific admissibility requires explicit provenance declarations.
    """
    structural_findings = []
    execution_findings = []
    provenance_findings = []
    scientific_findings = []

    structural_valid = True
    execution_valid = False
    provenance_valid = False
    scientifically_admissible = False

    if not isinstance(record, dict):
        return {
            "structural_valid": False,
            "execution_valid": False,
            "provenance_valid": False,
            "scientifically_admissible": False,
            "findings": [
                _finding(
                    "invalid_record",
                    "Stored result must be a dictionary.",
                )
            ],
        }

    required_fields = {
        "schema_version",
        "run_id",
        "experiment_id",
        "recorded_at",
        "runner_result",
        "specification",
        "provenance",
    }

    missing = required_fields - record.keys()

    if missing:
        structural_valid = False
        structural_findings.append(
            _finding(
                "missing_record_fields",
                f"Missing stored fields: {sorted(missing)}",
            )
        )

    if record.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        structural_valid = False
        structural_findings.append(
            _finding(
                "unsupported_schema_version",
                "Stored result schema version is unsupported.",
            )
        )

    if not _is_non_empty_string(record.get("run_id")):
        structural_valid = False
        structural_findings.append(
            _finding("invalid_run_id", "Run ID must be a non-empty string.")
        )

    if not _is_non_empty_string(record.get("experiment_id")):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_experiment_id",
                "Experiment ID must be a non-empty string.",
            )
        )

    if not _validate_timestamp(record.get("recorded_at")):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_recorded_at",
                "Recorded timestamp is invalid.",
            )
        )

    runner_result = record.get("runner_result")

    if not isinstance(runner_result, dict):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_runner_result",
                "Runner result must be a dictionary.",
            )
        )
        runner_result = {}

    runner_required = {
        "runner_version",
        "experiment_id",
        "status",
        "execution_started",
        "message",
        "details",
        "timestamp",
    }

    missing_runner_fields = runner_required - runner_result.keys()

    if missing_runner_fields:
        structural_valid = False
        structural_findings.append(
            _finding(
                "missing_runner_fields",
                f"Missing runner fields: {sorted(missing_runner_fields)}",
            )
        )

    if runner_result.get("experiment_id") != record.get("experiment_id"):
        structural_valid = False
        structural_findings.append(
            _finding(
                "experiment_id_mismatch",
                "Stored and runner experiment IDs do not match.",
            )
        )

    if runner_result.get("status") not in SUPPORTED_STATUSES:
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_execution_status",
                "Runner execution status is unsupported.",
            )
        )

    if not isinstance(runner_result.get("execution_started"), bool):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_execution_started",
                "execution_started must be a boolean.",
            )
        )

    if not isinstance(runner_result.get("details"), dict):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_execution_details",
                "Runner details must be a dictionary.",
            )
        )

    if not _validate_timestamp(runner_result.get("timestamp")):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_execution_timestamp",
                "Runner execution timestamp is invalid.",
            )
        )

    if not isinstance(record.get("specification"), (dict, type(None))):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_specification",
                "Specification must be a dictionary or None.",
            )
        )

    if not isinstance(record.get("provenance"), (dict, type(None))):
        structural_valid = False
        structural_findings.append(
            _finding(
                "invalid_provenance",
                "Provenance must be a dictionary or None.",
            )
        )

    if structural_valid:
        status = runner_result["status"]
        execution_started = runner_result["execution_started"]

        execution_valid = (
            status == "completed"
            and execution_started is True
        )

        if not execution_valid:
            execution_findings.append(
                _finding(
                    "execution_not_completed",
                    "Execution did not complete successfully.",
                )
            )

    provenance = record.get("provenance")

    if isinstance(provenance, dict):
        missing_provenance = REQUIRED_PROVENANCE_FIELDS - provenance.keys()

        if missing_provenance:
            provenance_findings.append(
                _finding(
                    "incomplete_provenance",
                    f"Missing provenance fields: {sorted(missing_provenance)}",
                )
            )
        else:
            provenance_valid = all(
                _is_non_empty_string(provenance.get(field))
                for field in REQUIRED_PROVENANCE_FIELDS
            )

    if not provenance_valid and not provenance_findings:
        provenance_findings.append(
            _finding(
                "provenance_unavailable",
                "Provenance is unavailable.",
            )
        )

    if provenance_valid:
        evaluation_split = provenance["evaluation_split"].lower()

        if evaluation_split != "validation":
            scientific_findings.append(
                _finding(
                    "invalid_evaluation_split",
                    "Experiment selection must use the validation split.",
                )
            )
        else:
            scientific_findings.append(
                _finding(
                    "metrics_not_independently_verified",
                    "Validation split is declared, but metric provenance, "
                    "annotation masks, and evaluation protocol have not "
                    "been independently verified.",
                    severity="warning",
                )
            )

    if not provenance_valid:
        scientific_findings.append(
            _finding(
                "scientific_admissibility_unverified",
                "Scientific admissibility cannot be established without "
                "complete provenance.",
            )
        )

    # This initial validator deliberately does not certify scientific
    # admissibility merely from stored declarations.
    scientifically_admissible = False

    findings = (
        structural_findings
        + execution_findings
        + provenance_findings
        + scientific_findings
    )

    return {
        "run_id": record.get("run_id"),
        "experiment_id": record.get("experiment_id"),
        "structural_valid": structural_valid,
        "execution_valid": execution_valid,
        "provenance_valid": provenance_valid,
        "scientifically_admissible": scientifically_admissible,
        "findings": findings,
    }