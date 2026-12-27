
"""Validation of stored RSI-Enzyme experiment results.

Structural validity, execution validity, provenance validity, environment
validity, and scientific admissibility are reported separately.

A structurally valid result is not automatically scientifically valid.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from rsi_engine.environment.environment_provenance import (
    fingerprint_environment
)

SUPPORTED_SCHEMA_VERSIONS = {"1.0"}
SUPPORTED_STATUSES = {"completed", "failed", "rejected"}

REQUIRED_PROVENANCE_FIELDS = {
    "baseline",
    "dataset",
    "evaluation_split",
}

REQUIRED_ENVIRONMENT_FIELDS = {
    "schema_version",
    "experiment_id",
    "environment_role",
    "recorded_at",
    "environment",
    "inspection",
    "operations",
    "environment_fingerprint",
}

SUPPORTED_ENVIRONMENT_SCHEMA_VERSIONS = {"1.0"}
VALID_ENVIRONMENT_ROLES = {"pre_execution", "execution"}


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



def _validate_environment_snapshot(
    snapshot: Any,
    *,
    expected_role: str,
    experiment_id: str,
) -> list[dict[str, str]]:
    """Validate one environment provenance snapshot, including its fingerprint."""
    findings = []

    if not isinstance(snapshot, dict):
        return [
            _finding(
                "invalid_environment_snapshot",
                f"{expected_role} environment snapshot must be a dictionary.",
            )
        ]

    missing = REQUIRED_ENVIRONMENT_FIELDS - snapshot.keys()

    if missing:
        findings.append(
            _finding(
                "incomplete_environment_snapshot",
                f"{expected_role} snapshot is missing fields: "
                f"{sorted(missing)}",
            )
        )

    if snapshot.get("schema_version") not in (
        SUPPORTED_ENVIRONMENT_SCHEMA_VERSIONS
    ):
        findings.append(
            _finding(
                "unsupported_environment_schema",
                f"{expected_role} snapshot schema version is unsupported.",
            )
        )

    if snapshot.get("environment_role") != expected_role:
        findings.append(
            _finding(
                "environment_role_mismatch",
                f"Expected environment role '{expected_role}'.",
            )
        )

    snapshot_experiment_id = snapshot.get("experiment_id")

    if snapshot_experiment_id is not None:
        if not _is_non_empty_string(snapshot_experiment_id):
            findings.append(
                _finding(
                    "invalid_environment_experiment_id",
                    f"{expected_role} snapshot experiment ID is invalid.",
                )
            )
        elif snapshot_experiment_id != experiment_id:
            findings.append(
                _finding(
                    "environment_experiment_id_mismatch",
                    f"{expected_role} snapshot belongs to another experiment.",
                )
            )

    timestamp_value = snapshot.get("recorded_at")

    if not _validate_timestamp(timestamp_value):
        findings.append(
            _finding(
                "invalid_environment_timestamp",
                f"{expected_role} snapshot timestamp is invalid.",
            )
        )
    else:
        timestamp = datetime.fromisoformat(
            timestamp_value.replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            findings.append(
                _finding(
                    "environment_timestamp_timezone_missing",
                    f"{expected_role} snapshot timestamp must include a timezone.",
                )
            )

    environment = snapshot.get("environment")
    inspection = snapshot.get("inspection")

    environment_is_valid = isinstance(environment, dict)
    inspection_is_valid = isinstance(inspection, dict)

    if not environment_is_valid:
        findings.append(
            _finding(
                "invalid_environment_details",
                f"{expected_role} snapshot environment must be a dictionary.",
            )
        )

    if not inspection_is_valid:
        findings.append(
            _finding(
                "invalid_environment_inspection",
                f"{expected_role} snapshot inspection must be a dictionary.",
            )
        )

    operations = snapshot.get("operations")

    if not isinstance(operations, list) or not all(
        isinstance(operation, dict) for operation in operations
    ):
        findings.append(
            _finding(
                "invalid_environment_operations",
                f"{expected_role} snapshot operations must be "
                "a list of dictionaries.",
            )
        )

    fingerprint = snapshot.get("environment_fingerprint")

    fingerprint_format_valid = (
        isinstance(fingerprint, str)
        and re.fullmatch(r"[a-fA-F0-9]{64}", fingerprint) is not None
    )

    if not fingerprint_format_valid:
        findings.append(
            _finding(
                "invalid_environment_fingerprint",
                f"{expected_role} snapshot fingerprint must be a "
                "64-character SHA-256 hexadecimal string.",
            )
        )

    elif environment_is_valid and inspection_is_valid:
        try:
            calculated_fingerprint = fingerprint_environment(
                environment,
                inspection,
            )
        except (TypeError, ValueError, AttributeError):
            findings.append(
                _finding(
                    "environment_fingerprint_calculation_failed",
                    f"Could not calculate the {expected_role} environment "
                    "fingerprint from the stored environment data.",
                )
            )
        else:
            if calculated_fingerprint.lower() != fingerprint.lower():
                findings.append(
                    _finding(
                        "environment_fingerprint_mismatch",
                        f"{expected_role} environment fingerprint does not "
                        "match the stored environment and inspection data.",
                    )
                )

    return findings



def _validate_environment_provenance(
    environment_provenance: Any,
    *,
    experiment_id: str,
) -> tuple[bool, list[dict[str, str]]]:
    """Validate pre-execution and execution environment provenance."""
    if environment_provenance is None:
        return False, [
            _finding(
                "environment_provenance_unavailable",
                "Environment provenance is unavailable.",
                severity="warning",
            )
        ]

    if not isinstance(environment_provenance, dict):
        return False, [
            _finding(
                "invalid_environment_provenance",
                "Environment provenance must be a dictionary or None.",
            )
        ]

    findings: list[dict[str, str]] = []

    for role in ("pre_execution", "execution"):
        if role not in environment_provenance:
            findings.append(
                _finding(
                    "environment_snapshot_unavailable",
                    f"The {role} environment snapshot is unavailable.",
                    severity="warning",
                )
            )
            continue

        findings.extend(
            _validate_environment_snapshot(
                environment_provenance[role],
                expected_role=role,
                experiment_id=experiment_id,
            )
        )

    return not findings, findings


def validate_experiment_result(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Validate one stored experiment result.

    The validator does not load model weights, inspect datasets,
    execute experiments, or access the test dataset.

    Scientific admissibility requires explicit provenance declarations.
    Environment validity is assessed independently.
    """
    environment_findings: list[dict[str, str]] = []
    structural_findings: list[dict[str, str]] = []
    execution_findings: list[dict[str, str]] = []
    provenance_findings: list[dict[str, str]] = []
    scientific_findings: list[dict[str, str]] = []

    environment_valid = False
    structural_valid = True
    execution_valid = False
    provenance_valid = False
    scientifically_admissible = False

    if not isinstance(record, dict):
        invalid_record_finding = _finding(
            "invalid_record",
            "Stored result must be a dictionary.",
        )

        environment_findings.append(
            _finding(
                "environment_provenance_unavailable",
                "Environment provenance cannot be checked because "
                "the stored result is invalid.",
                severity="warning",
            )
        )

        return {
            "structural_valid": False,
            "execution_valid": False,
            "provenance_valid": False,
            "scientifically_admissible": False,
            "environment_valid": False,
            "environment_findings": environment_findings,
            "findings": [
                invalid_record_finding,
                *environment_findings,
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
            _finding(
                "invalid_run_id",
                "Run ID must be a non-empty string.",
            )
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

    # Stored declarations alone do not certify scientific admissibility.
    scientifically_admissible = False

    environment_valid, environment_findings = (
        _validate_environment_provenance(
            record.get("environment_provenance"),
            experiment_id=record.get("experiment_id", ""),
        )
    )

    findings = (
        structural_findings
        + execution_findings
        + provenance_findings
        + environment_findings
        + scientific_findings
    )

    return {
        "run_id": record.get("run_id"),
        "experiment_id": record.get("experiment_id"),
        "structural_valid": structural_valid,
        "execution_valid": execution_valid,
        "provenance_valid": provenance_valid,
        "environment_valid": environment_valid,
        "scientifically_admissible": scientifically_admissible,
        "environment_findings": environment_findings,
        "findings": findings,
    }
