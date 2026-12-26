
"""Manage Python environments through explicit policies and authorization."""

from __future__ import annotations

from typing import Any


MANAGER_VERSION = "1.0"

DEFAULT_POLICY = {
    "allow_existing_environment_modification": False,
    "allow_environment_creation": True,
    "allow_dependency_installation": True,
    "require_explicit_authorization": True,
    "protect_active_environment": True,
    "protect_base_environment": True,
    "allow_unpinned_dependencies": False,
}


def _validate_policy(policy: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and merge environment management policies."""
    merged = DEFAULT_POLICY.copy()

    if policy is None:
        return merged

    if not isinstance(policy, dict):
        raise TypeError("policy must be a dictionary")

    unknown = set(policy) - set(DEFAULT_POLICY)

    if unknown:
        raise ValueError(
            f"Unknown policy settings: {sorted(unknown)}"
        )

    for key, value in policy.items():
        if not isinstance(value, bool):
            raise ValueError(f"Policy setting '{key}' must be boolean")

        merged[key] = value

    return merged


def _validate_authorization(
    authorization: dict[str, Any] | None,
    operation: str,
    target: str,
) -> tuple[bool, str]:
    """Check explicit authorization for a machine-changing operation."""
    if not isinstance(authorization, dict):
        return False, "Explicit authorization is required."

    if authorization.get("approved") is not True:
        return False, "Operation has not been approved."

    if authorization.get("operation") != operation:
        return False, "Authorization does not match the requested operation."

    if authorization.get("target") != target:
        return False, "Authorization does not match the target environment."

    approver = authorization.get("approver")

    if not isinstance(approver, str) or not approver.strip():
        return False, "Authorization must identify an approver."

    return True, "Authorization validated."


def select_environment(
    inspection_results: dict[str, Any],
    compatibility_results: dict[str, Any],
    *,
    preferred_environment: str | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select a suitable inspected environment without modifying it."""
    active_policy = _validate_policy(policy)

    if not isinstance(inspection_results, dict):
        raise TypeError("inspection_results must be a dictionary")

    if not isinstance(compatibility_results, dict):
        raise TypeError("compatibility_results must be a dictionary")

    inspections = inspection_results.get("results")
    compatibility = compatibility_results.get("results")

    if not isinstance(inspections, list):
        raise ValueError("inspection_results must contain a results list")

    if not isinstance(compatibility, list):
        raise ValueError(
            "compatibility_results must contain a results list"
        )

    inspected_by_path = {}

    for item in inspections:
        if not isinstance(item, dict):
            continue

        environment = item.get("environment")

        if not isinstance(environment, dict):
            continue

        path = environment.get("python_executable")

        if isinstance(path, str):
            inspected_by_path[path] = item

    candidates = []

    for item in compatibility:
        if not isinstance(item, dict):
            continue

        environment = item.get("environment", {})

        if not isinstance(environment, dict):
            continue

        path = environment.get("python_executable")

        if not isinstance(path, str):
            continue

        inspection = inspected_by_path.get(path)

        if inspection is None:
            continue

        if inspection.get("inspection_status") != "completed":
            continue

        if item.get("compatibility_status") not in {
            "compatible",
            "compatible_with_warnings",
        }:
            continue

        if (
            active_policy["protect_active_environment"]
            and environment.get("is_active") is True
        ):
            continue

        environment_type = environment.get("environment_type")

        if (
            active_policy["protect_base_environment"]
            and environment_type == "conda_base"
        ):
            continue

        candidates.append({
            "environment": environment,
            "inspection": inspection,
            "compatibility": item,
        })

    if preferred_environment is not None:
        preferred = [
            candidate
            for candidate in candidates
            if (
                candidate["environment"].get("name")
                == preferred_environment
                or candidate["environment"].get("python_executable")
                == preferred_environment
            )
        ]

        if not preferred:
            return {
                "manager_version": MANAGER_VERSION,
                "selection_status": "no_suitable_environment",
                "selected_environment": None,
                "reason": (
                    "The preferred environment is unavailable, "
                    "uninspected, protected or incompatible."
                ),
                "read_only": True,
            }

        candidates = preferred

    if not candidates:
        return {
            "manager_version": MANAGER_VERSION,
            "selection_status": "no_suitable_environment",
            "selected_environment": None,
            "reason": "No inspected and compatible environment was found.",
            "read_only": True,
        }

    selected = candidates[0]

    return {
        "manager_version": MANAGER_VERSION,
        "selection_status": "selected",
        "selected_environment": selected["environment"],
        "inspection_result": selected["inspection"],
        "compatibility": selected["compatibility"],
        "reason": "Environment passed inspection and compatibility checks.",
        "read_only": True,
    }


def prepare_environment_creation(
    *,
    name: str,
    target_path: str,
    python_version: str,
    manager: str = "venv",
    authorization: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare an isolated environment creation request."""
    active_policy = _validate_policy(policy)

    if not active_policy["allow_environment_creation"]:
        raise PermissionError("Environment creation is disabled by policy.")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")

    if not isinstance(target_path, str) or not target_path.strip():
        raise ValueError("target_path must be a non-empty string")

    if not isinstance(python_version, str) or not python_version.strip():
        raise ValueError("python_version must be a non-empty string")

    if manager not in {"venv", "conda"}:
        raise ValueError("manager must be 'venv' or 'conda'")

    approved, reason = _validate_authorization(
        authorization,
        "create_environment",
        target_path,
    )

    if active_policy["require_explicit_authorization"] and not approved:
        raise PermissionError(reason)

    return {
        "manager_version": MANAGER_VERSION,
        "operation": "create_environment",
        "manager": manager,
        "name": name.strip(),
        "target_path": target_path,
        "python_version": python_version.strip(),
        "authorization": {
            "approved": approved,
            "reason": reason,
        },
        "requires_execution": True,
        "executed": False,
    }


def prepare_dependency_installation(
    *,
    target_environment: dict[str, Any],
    dependencies: list[str],
    authorization: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare an explicitly authorized dependency installation."""
    active_policy = _validate_policy(policy)

    if not active_policy["allow_dependency_installation"]:
        raise PermissionError(
            "Dependency installation is disabled by policy."
        )

    if not isinstance(target_environment, dict):
        raise TypeError("target_environment must be a dictionary")

    executable = target_environment.get("python_executable")

    if not isinstance(executable, str) or not executable.strip():
        raise ValueError(
            "target_environment must contain python_executable"
        )

    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("dependencies must be a non-empty list")

    normalized = []

    for dependency in dependencies:
        if not isinstance(dependency, str) or not dependency.strip():
            raise ValueError(
                "dependencies must contain non-empty strings"
            )

        dependency = dependency.strip()

        if (
            not active_policy["allow_unpinned_dependencies"]
            and "==" not in dependency
        ):
            raise ValueError(
                f"Dependency must use an exact version pin: {dependency}"
            )

        normalized.append(dependency)

    if len(normalized) != len(set(normalized)):
        raise ValueError("dependencies must not contain duplicates")

    if (
        active_policy["protect_active_environment"]
        and target_environment.get("is_active") is True
    ):
        raise PermissionError("The active environment is protected.")

    if (
        active_policy["protect_base_environment"]
        and target_environment.get("environment_type") == "conda_base"
    ):
        raise PermissionError("The Conda base environment is protected.")

    approved, reason = _validate_authorization(
        authorization,
        "install_dependencies",
        executable,
    )

    if active_policy["require_explicit_authorization"] and not approved:
        raise PermissionError(reason)

    return {
        "manager_version": MANAGER_VERSION,
        "operation": "install_dependencies",
        "target_environment": target_environment.copy(),
        "dependencies": normalized,
        "authorization": {
            "approved": approved,
            "reason": reason,
        },
        "requires_execution": True,
        "executed": False,
    }
