
"""Inspect Python environments without modifying them."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any


INSPECTOR_VERSION = "1.0"
DEFAULT_TIMEOUT_SECONDS = 30

DEFAULT_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
    "transformers",
    "tokenizers",
    "datasets",
    "accelerate",
    "pytest",
]

# Distribution names and import names are not always identical.
PACKAGE_IMPORT_NAMES = {
    "scikit-learn": "sklearn",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "opencv-python": "cv2",
}


_INSPECTION_SCRIPT = r'''
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys

requested_packages = json.loads(sys.argv[1])

report = {
    "python": {
        "version": platform.python_version(),
        "version_info": list(sys.version_info[:3]),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
    },
    "platform": {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    },
    "hardware": {
        "cpu_count": os.cpu_count(),
        "available_memory_bytes": None,
        "total_memory_bytes": None,
        "torch": {
            "available": False,
            "version": None,
            "cuda_available": False,
            "mps_available": False,
            "error": None,
        },
    },
    "packages": {},
    "inspection_errors": [],
}

# Obtain memory information without requiring an optional dependency.
try:
    if hasattr(os, "sysconf"):
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        total_pages = os.sysconf("SC_PHYS_PAGES")

        report["hardware"]["available_memory_bytes"] = (
            page_size * available_pages
        )
        report["hardware"]["total_memory_bytes"] = (
            page_size * total_pages
        )
except (OSError, ValueError, AttributeError) as exc:
    report["inspection_errors"].append(
        "Memory inspection: " + str(exc)
    )

for distribution_name in requested_packages:
    import_name = {
        "scikit-learn": "sklearn",
        "pillow": "PIL",
        "pyyaml": "yaml",
        "opencv-python": "cv2",
    }.get(distribution_name.lower(), distribution_name.replace("-", "_"))

    package_result = {
        "installed": False,
        "version": None,
        "import_name": import_name,
        "importable": False,
        "error": None,
    }

    try:
        package_result["version"] = (
            importlib.metadata.version(distribution_name)
        )
        package_result["installed"] = True
    except importlib.metadata.PackageNotFoundError:
        pass
    except Exception as exc:
        package_result["error"] = str(exc)

    try:
        spec = importlib.util.find_spec(import_name)
        package_result["importable"] = spec is not None
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        package_result["error"] = str(exc)

    report["packages"][distribution_name] = package_result

# Inspect PyTorch capabilities separately.
try:
    import torch

    report["hardware"]["torch"] = {
        "available": True,
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ),
        "error": None,
    }
except ImportError:
    report["hardware"]["torch"]["error"] = (
        "PyTorch is not installed or cannot be imported."
    )
except Exception as exc:
    report["hardware"]["torch"]["error"] = (
        type(exc).__name__ + ": " + str(exc)
    )

print(json.dumps(report))
'''


def _validate_environment(environment: dict[str, Any]) -> str:
    """Validate an environment record and return its Python executable."""
    if not isinstance(environment, dict):
        raise TypeError("environment must be a dictionary")

    executable = environment.get("python_executable")

    if not isinstance(executable, str) or not executable.strip():
        raise ValueError(
            "environment must contain a non-empty python_executable"
        )

    return executable


def _validate_packages(
    package_names: list[str] | None,
) -> list[str]:
    """Validate and normalize requested package names."""
    if package_names is None:
        return DEFAULT_PACKAGES.copy()

    if not isinstance(package_names, list):
        raise TypeError("package_names must be a list of strings")

    normalized = []

    for package in package_names:
        if not isinstance(package, str) or not package.strip():
            raise ValueError(
                "package_names must contain non-empty strings"
            )

        normalized.append(package.strip())

    if len(normalized) != len(set(normalized)):
        raise ValueError("package_names must not contain duplicates")

    return normalized


def inspect_environment(
    environment: dict[str, Any],
    *,
    package_names: list[str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Inspect one Python environment using its own interpreter.

    This function does not install, upgrade, uninstall or activate
    packages or environments.
    """
    executable = _validate_environment(environment)
    packages = _validate_packages(package_names)

    if (
        not isinstance(timeout, int)
        or isinstance(timeout, bool)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive integer")

    result: dict[str, Any] = {
        "inspector_version": INSPECTOR_VERSION,
        "environment": {
            "name": environment.get("name", "unknown"),
            "environment_type": environment.get(
                "environment_type", "unknown"
            ),
            "environment_path": environment.get("environment_path"),
            "python_executable": executable,
            "is_active": bool(environment.get("is_active", False)),
        },
        "inspection_status": "failed",
        "inspection": None,
        "error": None,
        "read_only": True,
    }

    try:
        completed = subprocess.run(
            [
                executable,
                "-c",
                _INSPECTION_SCRIPT,
                json.dumps(packages),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

        if completed.returncode != 0:
            result["error"] = {
                "type": "InterpreterExecutionError",
                "message": completed.stderr.strip()[:2000]
                or f"Interpreter exited with code {completed.returncode}",
                "return_code": completed.returncode,
            }
            return result

        try:
            inspection = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            result["error"] = {
                "type": "InvalidInspectionOutput",
                "message": str(exc),
                "output_excerpt": completed.stdout[:1000],
            }
            return result

        result["inspection"] = inspection
        result["inspection_status"] = "completed"

    except subprocess.TimeoutExpired:
        result["error"] = {
            "type": "InspectionTimeout",
            "message": f"Inspection exceeded {timeout} seconds",
        }
    except OSError as exc:
        result["error"] = {
            "type": "InterpreterUnavailable",
            "message": str(exc),
        }

    return result


def inspect_environments(
    discovery_result: dict[str, Any],
    package_names: list[str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Inspect all environments in a discovery report.

    A failure in one environment does not prevent inspection of others.
    """
    if not isinstance(discovery_result, dict):
        raise TypeError("discovery_result must be a dictionary")

    environments = discovery_result.get("environments")

    if not isinstance(environments, list):
        raise ValueError(
            "discovery_result must contain an environments list"
        )

    # Validate shared arguments before inspecting any environment.
    packages = _validate_packages(package_names)

    if (
        not isinstance(timeout, int)
        or isinstance(timeout, bool)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive integer")

    results = []

    for environment in environments:
        try:
            result = inspect_environment(
                environment,
                package_names=packages,
                timeout=timeout,
            )
        except (TypeError, ValueError) as exc:
            result = {
                "inspector_version": INSPECTOR_VERSION,
                "environment": {
                    "name": (
                        environment.get("name", "unknown")
                        if isinstance(environment, dict)
                        else "unknown"
                    )
                },
                "inspection_status": "failed",
                "inspection": None,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
                "read_only": True,
            }

        results.append(result)

    completed_count = sum(
        item["inspection_status"] == "completed"
        for item in results
    )

    failed_count = len(results) - completed_count

    return {
        "inspector_version": INSPECTOR_VERSION,
        "environment_count": len(results),
        "completed_count": completed_count,
        "failed_count": failed_count,
        "results": results,
        "read_only": True,
    }
