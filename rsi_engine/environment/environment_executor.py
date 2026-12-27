
"""Execute explicitly authorized Python environment operations."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


EXECUTOR_VERSION = "1.0"
DEFAULT_TIMEOUT_SECONDS = 600

_DEPENDENCY_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*==[A-Za-z0-9][A-Za-z0-9.+!-]*$"
)


def _validate_timeout(timeout: int) -> None:
    if (
        not isinstance(timeout, int)
        or isinstance(timeout, bool)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive integer")


def _validate_authorization(
    authorization: dict[str, Any] | None,
    operation: str,
    target: str,
) -> None:
    """Require fresh, operation-specific authorization."""
    if not isinstance(authorization, dict):
        raise PermissionError("Explicit authorization is required.")

    if authorization.get("approved") is not True:
        raise PermissionError("Operation has not been approved.")

    if authorization.get("operation") != operation:
        raise PermissionError(
            "Authorization does not match the requested operation."
        )

    if authorization.get("target") != target:
        raise PermissionError(
            "Authorization does not match the target."
        )

    approver = authorization.get("approver")

    if not isinstance(approver, str) or not approver.strip():
        raise PermissionError(
            "Authorization must identify an approver."
        )


def _validate_request(
    request: dict[str, Any],
    operation: str,
) -> None:
    if not isinstance(request, dict):
        raise TypeError("request must be a dictionary")

    if request.get("operation") != operation:
        raise ValueError("Request operation does not match.")

    if request.get("requires_execution") is not True:
        raise ValueError("Request is not marked for execution.")

    if request.get("executed") is not False:
        raise ValueError("Request has already been executed.")


def _validate_creation_target(target_path: str) -> Path:
    if not isinstance(target_path, str) or not target_path.strip():
        raise ValueError("target_path must be a non-empty string")

    target = Path(target_path).expanduser()

    if not target.is_absolute():
        raise ValueError("target_path must be absolute")

    if target.exists() or target.is_symlink():
        raise FileExistsError(
            f"Environment target already exists: {target}"
        )

    parent = target.parent.resolve()

    if not parent.is_dir():
        raise ValueError("The target parent directory must exist.")

    resolved_target = parent / target.name

    active_prefix = Path(sys.prefix).resolve()

    if (
        resolved_target == active_prefix
        or active_prefix in resolved_target.parents
    ):
        raise PermissionError(
            "Cannot create an environment inside the active environment."
        )

    return resolved_target


def _validate_dependencies(dependencies: Any) -> list[str]:
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("dependencies must be a non-empty list")

    normalized = []

    for dependency in dependencies:
        if not isinstance(dependency, str) or not _DEPENDENCY_PATTERN.fullmatch(
            dependency.strip()
        ):
            raise ValueError(
                "Every dependency must use a valid exact version pin "
                "such as numpy==2.1.0"
            )

        normalized.append(dependency.strip())

    if len(normalized) != len(set(normalized)):
        raise ValueError("dependencies must not contain duplicates")

    return normalized


def _execution_result(
    operation: str,
    target: str,
    *,
    status: str,
    command: list[str] | None = None,
    stdout: str = "",
    stderr: str = "",
    return_code: int | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "executor_version": EXECUTOR_VERSION,
        "operation": operation,
        "target": target,
        "execution_status": status,
        "command": command,
        "stdout": stdout[-10000:],
        "stderr": stderr[-10000:],
        "return_code": return_code,
        "error": error,
        "executed": status in {"completed", "failed"},
    }


def _run_command(
    command: list[str],
    *,
    operation: str,
    target: str,
    timeout: int,
) -> dict[str, Any]:
    """Run a fixed-argument subprocess without invoking a shell."""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )

        if completed.returncode != 0:
            return _execution_result(
                operation,
                target,
                status="failed",
                command=command,
                stdout=completed.stdout,
                stderr=completed.stderr,
                return_code=completed.returncode,
                error="Command returned a non-zero exit code.",
            )

        return _execution_result(
            operation,
            target,
            status="completed",
            command=command,
            stdout=completed.stdout,
            stderr=completed.stderr,
            return_code=completed.returncode,
        )

    except subprocess.TimeoutExpired as exc:
        return _execution_result(
            operation,
            target,
            status="failed",
            command=command,
            stdout=exc.stdout.decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or ""),
            stderr=exc.stderr.decode(errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or ""),
            error=f"Execution exceeded {timeout} seconds.",
        )

    except OSError as exc:
        return _execution_result(
            operation,
            target,
            status="failed",
            command=command,
            error=f"{type(exc).__name__}: {exc}",
        )


def execute_environment_creation(
    request: dict[str, Any],
    *,
    authorization: dict[str, Any] | None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    conda_executable: str = "conda",
) -> dict[str, Any]:
    """Create an isolated venv or Conda environment."""
    _validate_timeout(timeout)
    _validate_request(request, "create_environment")

    target = _validate_creation_target(request.get("target_path"))
    target_string = str(target)

    _validate_authorization(
        authorization,
        "create_environment",
        target_string,
    )

    manager = request.get("manager")
    python_version = request.get("python_version")

    if not isinstance(python_version, str) or not python_version.strip():
        raise ValueError("python_version must be a non-empty string")

    if manager == "venv":
        requested_version = python_version.strip()

        if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", requested_version):
            raise ValueError("Invalid Python version.")

        current_version = ".".join(
            str(part) for part in sys.version_info[:2]
        )

        requested_major_minor = ".".join(
            requested_version.split(".")[:2]
        )

        if requested_major_minor != current_version:
            raise ValueError(
                "The requested venv Python version must match the "
                "executor's Python version. Use Conda for another version."
            )

        command = [
            sys.executable,
            "-m",
            "venv",
            target_string,
        ]

    elif manager == "conda":
        if (
            not isinstance(conda_executable, str)
            or not conda_executable.strip()
        ):
            raise ValueError("conda_executable must be a non-empty string")

        command = [
            conda_executable,
            "create",
            "--yes",
            "--prefix",
            target_string,
            f"python={python_version.strip()}",
        ]

    else:
        raise ValueError("manager must be 'venv' or 'conda'")

    return _run_command(
        command,
        operation="create_environment",
        target=target_string,
        timeout=timeout,
    )


def execute_dependency_installation(
    request: dict[str, Any],
    *,
    authorization: dict[str, Any] | None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Install pinned dependencies into an explicitly approved environment."""
    _validate_timeout(timeout)
    _validate_request(request, "install_dependencies")

    environment = request.get("target_environment")

    if not isinstance(environment, dict):
        raise ValueError("target_environment must be a dictionary")

    executable = environment.get("python_executable")

    if not isinstance(executable, str) or not executable.strip():
        raise ValueError(
            "target_environment must contain python_executable"
        )

    executable_path = Path(executable).expanduser()

    if not executable_path.is_absolute():
        raise ValueError("python_executable must be an absolute path")

    environment_path = environment.get("environment_path")

    if not isinstance(environment_path, str) or not environment_path.strip():
        raise ValueError(
            "target_environment must contain environment_path"
        )

    root = Path(environment_path).expanduser().resolve()
    resolved_executable = executable_path.resolve()

    if not resolved_executable.is_relative_to(root):
        raise PermissionError(
            "Python executable is outside the target environment."
        )

    if environment.get("is_active") is True:
        raise PermissionError("The active environment is protected.")

    if environment.get("environment_type") == "conda_base":
        raise PermissionError("The Conda base environment is protected.")

    executable_string = str(resolved_executable)

    _validate_authorization(
        authorization,
        "install_dependencies",
        executable_string,
    )

    dependencies = _validate_dependencies(request.get("dependencies"))

    command = [
        executable_string,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        *dependencies,
    ]

    return _run_command(
        command,
        operation="install_dependencies",
        target=executable_string,
        timeout=timeout,
    )
