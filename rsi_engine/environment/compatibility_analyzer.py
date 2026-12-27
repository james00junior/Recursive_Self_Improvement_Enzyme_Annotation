"""Analyze whether Python environments satisfy experiment requirements."""

from __future__ import annotations

import re
from typing import Any


ANALYZER_VERSION = "1.0"

SUPPORTED_OPERATORS = (">=", "<=", "==", "!=", ">", "<", "~=")


def _parse_version(version: str) -> tuple[int, ...]:
    """Parse a numeric dotted version without external dependencies."""
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    value = version.strip()

    # Ignore common local/build suffixes and prerelease suffixes.
    value = re.split(r"[+-]", value, maxsplit=1)[0]
    match = re.match(r"^(\d+(?:\.\d+)*)(?:[a-zA-Z].*)?$", value)

    if not match:
        raise ValueError(f"Unsupported version format: {version!r}")

    return tuple(int(part) for part in match.group(1).split("."))


def _compare_versions(left: str, right: str) -> int:
    """Compare numeric dotted versions."""
    a = _parse_version(left)
    b = _parse_version(right)

    width = max(len(a), len(b))
    a += (0,) * (width - len(a))
    b += (0,) * (width - len(b))

    return (a > b) - (a < b)


def _satisfies_version(version: str, specification: str) -> bool:
    """Evaluate comma-separated version constraints."""
    if not isinstance(specification, str) or not specification.strip():
        raise ValueError("version specification must be a non-empty string")

    clauses = [part.strip() for part in specification.split(",")]

    for clause in clauses:
        if not clause:
            raise ValueError("version specification contains an empty clause")

        operator = next(
            (item for item in SUPPORTED_OPERATORS if clause.startswith(item)),
            None,
        )

        if operator is None:
            raise ValueError(
                f"Unsupported version constraint: {clause!r}"
            )

        expected = clause[len(operator):].strip()

        if not expected:
            raise ValueError(
                f"Missing version after operator {operator!r}"
            )

        if operator == "==" and expected.endswith(".*"):
            prefix = expected[:-2]
            _parse_version(prefix)
            actual_parts = _parse_version(version)
            expected_parts = _parse_version(prefix)

            if actual_parts[:len(expected_parts)] != expected_parts:
                return False
            continue

        comparison = _compare_versions(version, expected)

        if operator == ">=" and comparison < 0:
            return False
        if operator == "<=" and comparison > 0:
            return False
        if operator == ">" and comparison <= 0:
            return False
        if operator == "<" and comparison >= 0:
            return False
        if operator == "==" and comparison != 0:
            return False
        if operator == "!=" and comparison == 0:
            return False

        if operator == "~=":
            expected_parts = _parse_version(expected)
            actual_parts = _parse_version(version)

            if comparison < 0:
                return False

            # Compatible release: same prefix, excluding final component.
            if len(expected_parts) > 1:
                prefix = expected_parts[:-1]
                if actual_parts[:len(prefix)] != prefix:
                    return False

    return True


def _validate_requirements(requirements: dict[str, Any]) -> None:
    """Validate the experiment requirements structure."""
    if not isinstance(requirements, dict):
        raise TypeError("requirements must be a dictionary")

    allowed_keys = {
        "python_version",
        "required_packages",
        "package_versions",
        "hardware",
        "platform",
    }

    unknown_keys = set(requirements) - allowed_keys
    if unknown_keys:
        raise ValueError(
            f"Unsupported requirement keys: {sorted(unknown_keys)}"
        )

    required_packages = requirements.get("required_packages", [])
    package_versions = requirements.get("package_versions", {})
    hardware = requirements.get("hardware", {})
    platform_requirements = requirements.get("platform", {})

    if not isinstance(required_packages, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in required_packages
    ):
        raise ValueError(
            "required_packages must be a list of non-empty strings"
        )

    if not isinstance(package_versions, dict):
        raise TypeError("package_versions must be a dictionary")

    for package, specification in package_versions.items():
        if not isinstance(package, str) or not package.strip():
            raise ValueError("package names must be non-empty strings")
        if not isinstance(specification, str) or not specification.strip():
            raise ValueError(
                "package version specifications must be non-empty strings"
            )
        # Validate syntax independently of any installed package.
        _satisfies_version("1.0", specification)

    python_spec = requirements.get("python_version")
    if python_spec is not None:
        if not isinstance(python_spec, str) or not python_spec.strip():
            raise ValueError(
                "python_version must be a non-empty version specification"
            )
        _satisfies_version("1.0", python_spec)

    if not isinstance(hardware, dict):
        raise TypeError("hardware must be a dictionary")

    if not isinstance(platform_requirements, dict):
        raise TypeError("platform must be a dictionary")

    for key in ("cuda", "mps", "torch"):
        if key in hardware and not isinstance(hardware[key], bool):
            raise ValueError(f"hardware.{key} must be a boolean")

    for key in ("system", "machine"):
        if key in platform_requirements and (
            not isinstance(platform_requirements[key], str)
            or not platform_requirements[key].strip()
        ):
            raise ValueError(f"platform.{key} must be a non-empty string")


def _add_issue(
    issues: list[dict[str, str]],
    *,
    code: str,
    message: str,
    severity: str,
) -> None:
    issues.append({
        "code": code,
        "message": message,
        "severity": severity,
    })


def analyze_compatibility(
    inspection_result: dict[str, Any],
    requirements: dict[str, Any],
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Analyze one inspected environment against experiment requirements.

    This function is read-only. It does not install packages, change
    environment variables, activate environments or execute experiments.
    """
    _validate_requirements(requirements)

    if not isinstance(inspection_result, dict):
        raise TypeError("inspection_result must be a dictionary")

    if policy is None:
        policy = {}

    if not isinstance(policy, dict):
        raise TypeError("policy must be a dictionary")

    allowed_policy_keys = {"unknown_package_version"}
    unknown_policy_keys = set(policy) - allowed_policy_keys

    if unknown_policy_keys:
        raise ValueError(
            f"Unsupported policy keys: {sorted(unknown_policy_keys)}"
        )

    unknown_version_policy = policy.get(
        "unknown_package_version",
        "warning",
    )

    if unknown_version_policy not in {"warning", "failure"}:
        raise ValueError(
            "unknown_package_version must be 'warning' or 'failure'"
        )

    environment = inspection_result.get("environment", {})
    inspection = inspection_result.get("inspection")

    result = {
        "analyzer_version": ANALYZER_VERSION,
        "environment": {
            "name": environment.get("name", "unknown")
            if isinstance(environment, dict) else "unknown",
            "python_executable": environment.get("python_executable")
            if isinstance(environment, dict) else None,
        },
        "compatibility_status": "incompatible",
        "compatible": False,
        "checks": [],
        "hard_failures": [],
        "warnings": [],
        "read_only": True,
    }

    if inspection_result.get("inspection_status") != "completed":
        _add_issue(
            result["hard_failures"],
            code="inspection_incomplete",
            message="Environment inspection did not complete successfully.",
            severity="error",
        )
        return result

    if not isinstance(inspection, dict):
        _add_issue(
            result["hard_failures"],
            code="inspection_missing",
            message="Inspection report is missing or invalid.",
            severity="error",
        )
        return result

    python_info = inspection.get("python", {})
    packages = inspection.get("packages", {})
    hardware_info = inspection.get("hardware", {})
    platform_info = inspection.get("platform", {})

    if not all(isinstance(item, dict) for item in (
        python_info, packages, hardware_info, platform_info
    )):
        _add_issue(
            result["hard_failures"],
            code="inspection_structure_invalid",
            message="Inspection report contains invalid sections.",
            severity="error",
        )
        return result

    def check(
        code: str,
        passed: bool,
        message: str,
        *,
        severity: str = "error",
    ) -> None:
        result["checks"].append({
            "code": code,
            "passed": passed,
            "message": message,
        })

        if not passed:
            target = (
                result["hard_failures"]
                if severity == "error"
                else result["warnings"]
            )
            _add_issue(
                target,
                code=code,
                message=message,
                severity=severity,
            )

    # Python version.
    python_spec = requirements.get("python_version")
    if python_spec:
        actual = python_info.get("version")

        if actual:
            passed = _satisfies_version(actual, python_spec)
            check(
                "python_version",
                passed,
                f"Python {actual} {'satisfies' if passed else 'does not satisfy'} "
                f"the requirement {python_spec}.",
            )
        else:
            check(
                "python_version_unknown",
                False,
                "Python version could not be determined.",
            )

    # Required packages.
    required_packages = set(requirements.get("required_packages", []))
    package_versions = requirements.get("package_versions", {})
    required_packages.update(package_versions)

    for package in sorted(required_packages):
        package_info = packages.get(package)

        if not isinstance(package_info, dict):
            check(
                f"package:{package}",
                False,
                f"Required package {package!r} was not reported by inspection.",
            )
            continue

        installed = package_info.get("installed", False)
        importable = package_info.get("importable", False)

        if not installed or not importable:
            check(
                f"package:{package}",
                False,
                f"Required package {package!r} is missing or not importable.",
            )
            continue

        specification = package_versions.get(package)
        if specification:
            actual_version = package_info.get("version")

            if not actual_version:
                severity = (
                    "error"
                    if unknown_version_policy == "failure"
                    else "warning"
                )
                check(
                    f"package_version:{package}",
                    False,
                    f"Installed version of {package!r} could not be determined.",
                    severity=severity,
                )
                continue

            passed = _satisfies_version(
                actual_version,
                specification,
            )
            check(
                f"package_version:{package}",
                passed,
                f"{package} {actual_version} "
                f"{'satisfies' if passed else 'does not satisfy'} "
                f"the requirement {specification}.",
            )
        else:
            check(
                f"package:{package}",
                True,
                f"Required package {package!r} is installed and importable.",
            )

    # Hardware requirements.
    hardware_requirements = requirements.get("hardware", {})
    torch_info = hardware_info.get("torch", {})

    if not isinstance(torch_info, dict):
        torch_info = {}

    for capability, inspection_key in (
        ("cuda", "cuda_available"),
        ("mps", "mps_available"),
    ):
        if capability in hardware_requirements:
            required = hardware_requirements[capability]
            available = bool(torch_info.get(inspection_key, False))

            passed = available if required else True
            check(
                f"hardware:{capability}",
                passed,
                (
                    f"{capability.upper()} is "
                    f"{'available' if available else 'not available'}."
                ),
            )

    if hardware_requirements.get("torch") is True:
        check(
            "hardware:torch",
            bool(torch_info.get("available", False)),
            "PyTorch is available."
            if torch_info.get("available")
            else "PyTorch is required but unavailable.",
        )

    # Platform requirements.
    platform_requirements = requirements.get("platform", {})

    for key in ("system", "machine"):
        expected = platform_requirements.get(key)

        if expected:
            actual = platform_info.get(key)
            passed = (
                isinstance(actual, str)
                and actual.casefold() == expected.casefold()
            )
            check(
                f"platform:{key}",
                passed,
                f"Platform {key} is {actual!r}; required {expected!r}.",
            )

    result["compatible"] = not result["hard_failures"]

    if result["hard_failures"]:
        result["compatibility_status"] = "incompatible"
    elif result["warnings"]:
        result["compatibility_status"] = "compatible_with_warnings"
    else:
        result["compatibility_status"] = "compatible"

    return result


def analyze_environments(
    inspection_results: dict[str, Any],
    requirements: dict[str, Any],
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze every inspected environment without stopping on failures."""
    if not isinstance(inspection_results, dict):
        raise TypeError("inspection_results must be a dictionary")

    environments = inspection_results.get("results")

    if not isinstance(environments, list):
        raise ValueError(
            "inspection_results must contain a results list"
        )

    # Validate shared inputs before processing any environment.
    _validate_requirements(requirements)

    if policy is not None and not isinstance(policy, dict):
        raise TypeError("policy must be a dictionary")

    results = [
        analyze_compatibility(
            item,
            requirements,
            policy=policy,
        )
        for item in environments
    ]

    compatible_count = sum(item["compatible"] for item in results)
    incompatible_count = len(results) - compatible_count

    return {
        "analyzer_version": ANALYZER_VERSION,
        "environment_count": len(results),
        "compatible_count": compatible_count,
        "incompatible_count": incompatible_count,
        "results": results,
        "read_only": True,
    }