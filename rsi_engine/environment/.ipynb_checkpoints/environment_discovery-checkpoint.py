
"""Discover Python environments without modifying the host system."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


DISCOVERY_VERSION = "1.0"
DEFAULT_TIMEOUT_SECONDS = 10


def _python_executable_name() -> str:
    """Return the platform-specific Python executable name."""
    return "python.exe" if os.name == "nt" else "python"


def _resolve_path(value: str | Path) -> Path | None:
    """Resolve a path, returning None when it cannot be resolved."""
    try:
        return Path(value).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, TypeError):
        return None


def _environment_root(executable: Path) -> Path:
    """Infer an environment root from its Python executable path."""
    return executable.parent.parent


def _environment_type(
    executable: Path,
    root: Path,
    source: str,
) -> str:
    """Classify a discovered Python environment."""
    if source == "conda":
        return "conda"
    if source == "pyenv":
        return "pyenv"
    if source == "virtualenv":
        return "virtualenv"

    if (root / "conda-meta").is_dir():
        return "conda"

    if (root / "pyvenv.cfg").is_file():
        return "virtualenv"

    return "system"


def _add_candidate(
    candidates: dict[str, dict[str, Any]],
    executable: str | Path,
    *,
    source: str,
    name: str | None = None,
    active: bool = False,
) -> None:
    """Add a valid Python executable, deduplicating by resolved path."""
    resolved = _resolve_path(executable)

    if resolved is None or not resolved.is_file():
        return

    if os.name != "nt" and not os.access(resolved, os.X_OK):
        return

    key = str(resolved)
    root = _environment_root(resolved)

    if key not in candidates:
        candidates[key] = {
            "name": name or root.name or "unknown",
            "environment_type": _environment_type(
                resolved, root, source
            ),
            "environment_path": str(root),
            "python_executable": key,
            "sources": [],
            "is_active": False,
        }

    record = candidates[key]

    if source in {"conda", "active_conda", "pyenv", "virtualenv"}:
        record["environment_type"] = ("conda" if source == "active_conda" else source)

    if source not in record["sources"]:
        record["sources"].append(source)

    if active:
        record["is_active"] = True

    if name and record["name"] in {"unknown", root.name}:
        record["name"] = name


def _discover_conda(
    candidates: dict[str, dict[str, Any]],
    warnings: list[str],
    timeout: int,
) -> None:
    """Discover environments registered with Conda."""
    conda = shutil.which("conda")

    if not conda:
        return

    try:
        result = subprocess.run(
            [conda, "env", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

        if result.returncode != 0:
            warnings.append(
                "Conda environment listing failed: "
                + result.stderr.strip()[:500]
            )
            return

        data = json.loads(result.stdout)
        for env_path in data.get("envs", []):
            root = _resolve_path(env_path)
            if root is None:
                continue

            executable = root / "bin" / _python_executable_name()
            if os.name == "nt":
                executable = root / _python_executable_name()

            _add_candidate(
                candidates,
                executable,
                source="conda",
                name=root.name,
                active=(
                    str(root)
                    == os.environ.get("CONDA_PREFIX", "")
                ),
            )

    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        warnings.append(f"Could not inspect Conda environments: {exc}")


def _discover_pyenv(
    candidates: dict[str, dict[str, Any]],
    warnings: list[str],
    timeout: int,
) -> None:
    """Discover Python versions managed by pyenv."""
    pyenv = shutil.which("pyenv")
    pyenv_root = os.environ.get("PYENV_ROOT")

    if not pyenv_root and pyenv:
        try:
            result = subprocess.run(
                [pyenv, "root"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if result.returncode == 0:
                pyenv_root = result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            warnings.append(f"Could not determine pyenv root: {exc}")

    if not pyenv_root:
        return

    versions_dir = Path(pyenv_root).expanduser() / "versions"
    if not versions_dir.is_dir():
        return

    for version_dir in sorted(versions_dir.iterdir()):
        if not version_dir.is_dir():
            continue

        executable = version_dir / "bin" / _python_executable_name()

        _add_candidate(
            candidates,
            executable,
            source="pyenv",
            name=version_dir.name,
            active=(
                os.environ.get("PYENV_VERSION") == version_dir.name
            ),
        )



def _discover_path_interpreters(
    candidates: dict[str, dict[str, Any]],
) -> None:
    """Discover real Python interpreters exposed through PATH."""
    executable_names = (
        ["python.exe", "python3.exe"]
        if os.name == "nt"
        else ["python", "python3"]
    )

    for executable_name in executable_names:
        executable = shutil.which(executable_name)
        if not executable:
            continue

        resolved = _resolve_path(executable)
        if resolved is None:
            continue

        # pyenv shims are dispatchers, not independent environments.
        if ".pyenv/shims" in resolved.as_posix():
            continue

        _add_candidate(
            candidates,
            resolved,
            source="path",
            active=(resolved == _resolve_path(sys.executable)),
        )



def _discover_project_environments(
    candidates: dict[str, dict[str, Any]],
    project_root: str | Path | None,
) -> None:
    """Discover conventional virtual environments in a project."""
    if project_root is None:
        return

    root = _resolve_path(project_root)
    if root is None or not root.is_dir():
        return

    for directory_name in (".venv", "venv"):
        environment_path = root / directory_name

        if os.name == "nt":
            executable = environment_path / "Scripts" / "python.exe"
        else:
            executable = environment_path / "bin" / "python"

        _add_candidate(
            candidates,
            executable,
            source="project",
            name=directory_name,
            active=(
                os.environ.get("VIRTUAL_ENV") is not None
                and _resolve_path(os.environ["VIRTUAL_ENV"])
                == _resolve_path(environment_path)
            ),
        )


def discover_environments(
    project_root: str | Path | None = None,
    *,
    include_conda: bool = True,
    include_pyenv: bool = True,
    include_path: bool = True,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Discover Python environments available to the current user.

    This function is read-only. It does not activate environments,
    install packages, create environments or modify configuration.

    Returns:
        A dictionary containing discovery metadata, environment records
        and non-fatal discovery warnings.
    """
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError("timeout must be a positive integer")

    candidates: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    # The interpreter executing this function is always included.
    _add_candidate(
        candidates,
        sys.executable,
        source="current_interpreter",
        active=True,
    )

    # Active environment variables provide useful discovery hints.
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        root = _resolve_path(conda_prefix)
        if root:
            executable = root / "bin" / _python_executable_name()
            if os.name == "nt":
                executable = root / _python_executable_name()

            _add_candidate(
                candidates,
                executable,
                source="active_conda",
                name=root.name,
                active=True,
            )

    virtual_env = os.environ.get("VIRTUAL_ENV")
    if virtual_env:
        root = _resolve_path(virtual_env)
        if root:
            executable = root / "bin" / _python_executable_name()
            if os.name == "nt":
                executable = root / "Scripts" / "python.exe"

            _add_candidate(
                candidates,
                executable,
                source="virtualenv",
                name=root.name,
                active=True,
            )

    if include_conda:
        _discover_conda(candidates, warnings, timeout)

    if include_pyenv:
        _discover_pyenv(candidates, warnings, timeout)

    if include_path:
        _discover_path_interpreters(candidates)

    _discover_project_environments(candidates, project_root)

    environments = sorted(
        candidates.values(),
        key=lambda item: (
            not item["is_active"],
            item["name"].lower(),
            item["python_executable"],
        ),
    )

    return {
        "discovery_version": DISCOVERY_VERSION,
        "host_platform": platform.platform(),
        "current_python": str(Path(sys.executable).resolve()),
        "environment_count": len(environments),
        "environments": environments,
        "warnings": warnings,
        "read_only": True,
    }
