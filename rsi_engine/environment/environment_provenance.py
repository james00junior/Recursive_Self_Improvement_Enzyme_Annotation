
"""Capture and persist environment provenance without modifying environments."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROVENANCE_SCHEMA_VERSION = "1.0"
VALID_ENVIRONMENT_ROLES = {"pre_execution", "execution"}


def _json_copy(value: Any, *, field_name: str) -> Any:
    """Return a JSON-safe copy, rejecting unsupported values."""
    try:
        return json.loads(json.dumps(value, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must contain only JSON-serializable values."
        ) from exc


def _validate_inspection_result(
    inspection_result: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(inspection_result, dict):
        raise ValueError("inspection_result must be a dictionary.")

    environment = inspection_result.get("environment")
    inspection = inspection_result.get("inspection")

    if not isinstance(environment, dict):
        raise ValueError(
            "inspection_result must contain an 'environment' dictionary."
        )

    if not isinstance(inspection, dict):
        raise ValueError(
            "inspection_result must contain an 'inspection' dictionary."
        )

    if inspection_result.get("inspection_status") != "completed":
        raise ValueError(
            "Cannot record provenance from an unsuccessful inspection."
        )

    return environment, inspection


def _stable_fingerprint_payload(
    environment: dict[str, Any],
    inspection: dict[str, Any],
) -> dict[str, Any]:
    """Select stable software and platform details for fingerprinting."""
    python_info = inspection.get("python", {})
    platform_info = inspection.get("platform", {})
    hardware = inspection.get("hardware", {})
    packages = inspection.get("packages", {})

    if not isinstance(python_info, dict):
        python_info = {}
    if not isinstance(platform_info, dict):
        platform_info = {}
    if not isinstance(hardware, dict):
        hardware = {}
    if not isinstance(packages, dict):
        packages = {}

    stable_packages = {}

    for package_name, package_info in sorted(packages.items()):
        if not isinstance(package_info, dict):
            continue

        if package_info.get("installed") is not True:
            continue

        version = package_info.get("version")
        if version is not None:
            stable_packages[str(package_name)] = str(version)

    torch_info = hardware.get("torch", {})
    if not isinstance(torch_info, dict):
        torch_info = {}

    stable_torch = {
        key: torch_info[key]
        for key in (
            "available",
            "version",
            "cuda_available",
            "mps_available",
        )
        if key in torch_info
    }

    return {
        "python": {
            key: python_info[key]
            for key in ("version", "implementation")
            if key in python_info
        },
        "platform": {
            key: platform_info[key]
            for key in ("system", "release", "machine", "platform")
            if key in platform_info
        },
        "packages": stable_packages,
        "torch": stable_torch,
        "environment_type": environment.get("environment_type"),
    }


def fingerprint_environment(
    environment: dict[str, Any],
    inspection: dict[str, Any],
) -> str:
    """Create a stable SHA-256 fingerprint for an inspected environment."""
    if not isinstance(environment, dict) or not isinstance(inspection, dict):
        raise ValueError("environment and inspection must be dictionaries.")

    payload = _stable_fingerprint_payload(environment, inspection)
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")

    return hashlib.sha256(canonical).hexdigest()


def build_environment_provenance(
    inspection_result: dict[str, Any],
    *,
    experiment_id: str | None = None,
    environment_role: str = "pre_execution",
    operation_results: list[dict[str, Any]] | None = None,
    recorded_at: str | None = None,
) -> dict[str, Any]:
    """
    Build a provenance record from an environment inspector result.

    environment_role:
        - pre_execution: an inspected candidate environment.
        - execution: an environment inspected for actual experiment execution.

    operation_results stores executor responses, including failed operations.
    """
    environment, inspection = _validate_inspection_result(inspection_result)

    if environment_role not in VALID_ENVIRONMENT_ROLES:
        raise ValueError(
            "environment_role must be one of: "
            + ", ".join(sorted(VALID_ENVIRONMENT_ROLES))
        )

    if experiment_id is not None and (
        not isinstance(experiment_id, str) or not experiment_id.strip()
    ):
        raise ValueError("experiment_id must be a non-empty string or None.")

    if operation_results is None:
        operation_results = []

    if not isinstance(operation_results, list):
        raise ValueError("operation_results must be a list.")

    for index, operation in enumerate(operation_results):
        if not isinstance(operation, dict):
            raise ValueError(
                f"operation_results[{index}] must be a dictionary."
            )

    if recorded_at is None:
        recorded_at = (
            datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
    else:
        if not isinstance(recorded_at, str) or not recorded_at.strip():
            raise ValueError("recorded_at must be a non-empty ISO timestamp.")

        try:
            parsed = datetime.fromisoformat(
                recorded_at.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                "recorded_at must be a valid ISO timestamp."
            ) from exc

        if parsed.tzinfo is None:
            raise ValueError("recorded_at must include a timezone.")

    environment_copy = _json_copy(environment, field_name="environment")
    inspection_copy = _json_copy(inspection, field_name="inspection")
    operations_copy = _json_copy(
        operation_results,
        field_name="operation_results",
    )

    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "environment_role": environment_role,
        "recorded_at": recorded_at,
        "environment": environment_copy,
        "inspection": inspection_copy,
        "operations": operations_copy,
        "environment_fingerprint": fingerprint_environment(
            environment_copy,
            inspection_copy,
        ),
    }


def save_environment_provenance(
    provenance: dict[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist provenance as JSON without silently overwriting a record."""
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a dictionary.")

    if provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        raise ValueError("Unsupported or missing provenance schema version.")

    _json_copy(provenance, field_name="provenance")

    path = Path(output_path).expanduser()

    if not path.parent.exists():
        raise FileNotFoundError(
            f"Output directory does not exist: {path.parent}"
        )

    if path.exists() and not overwrite:
        raise FileExistsError(f"Provenance file already exists: {path}")

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
            json.dump(provenance, file, indent=2, sort_keys=True)
            file.write("\n")

        if path.exists() and not overwrite:
            raise FileExistsError(f"Provenance file already exists: {path}")

        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return path


def load_environment_provenance(
    input_path: str | Path,
) -> dict[str, Any]:
    """Load and validate a previously saved provenance record."""
    path = Path(input_path).expanduser()

    with path.open("r", encoding="utf-8") as file:
        try:
            provenance = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid provenance JSON file: {path}"
            ) from exc

    if not isinstance(provenance, dict):
        raise ValueError("Provenance document must be a JSON object.")

    if provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        raise ValueError("Unsupported or missing provenance schema version.")

    required_fields = {
        "experiment_id",
        "environment_role",
        "recorded_at",
        "environment",
        "inspection",
        "operations",
        "environment_fingerprint",
    }

    missing_fields = required_fields.difference(provenance)
    if missing_fields:
        raise ValueError(
            "Provenance document is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )

    if provenance["environment_role"] not in VALID_ENVIRONMENT_ROLES:
        raise ValueError("Invalid environment_role in provenance document.")

    return provenance
