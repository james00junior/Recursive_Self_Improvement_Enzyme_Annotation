
"""Tests for controlled environment execution."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from rsi_engine.environment.environment_executor import (
    execute_dependency_installation,
    execute_environment_creation,
)


def _authorization(operation, target):
    return {
        "approved": True,
        "operation": operation,
        "target": str(target),
        "approver": "test-user"
    }


def _creation_request(target, manager="venv"):
    return {
        "operation": "create_environment",
        "manager": manager,
        "name": "test-env",
        "target_path": str(target),
        "python_version": ".".join(
            str(part) for part in sys.version_info[:2]
        ),
        "requires_execution": True,
        "executed": False,
    }


def _target_environment(root, **overrides):
    environment = {
        "name": "test-env",
        "environment_type": "venv",
        "environment_path": str(root),
        "python_executable": str(root / "bin" / "python"),
        "is_active": False,
    }
    environment.update(overrides)
    return environment


def _installation_request(environment, dependencies=None):
    return {
        "operation": "install_dependencies",
        "target_environment": environment,
        "dependencies": dependencies or ["numpy==2.1.0"],
        "requires_execution": True,
        "executed": False,
    }


def _successful_process(*args, **kwargs):
    return SimpleNamespace(
        returncode=0,
        stdout="success",
        stderr="",
    )


def test_creates_venv_with_authorization(tmp_path, monkeypatch):
    target = tmp_path / "new-env"
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return _successful_process()

    monkeypatch.setattr(
        subprocess,
        "run",
        fake_run,
    )

    result = execute_environment_creation(
        _creation_request(target),
        authorization=_authorization("create_environment", target),
    )

    assert result["execution_status"] == "completed"
    assert result["executed"] is True
    assert captured["command"][0] == sys.executable
    assert captured["command"][1:3] == ["-m", "venv"]
    assert captured["kwargs"]["shell"] is False


def test_creates_conda_environment_with_authorization(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "conda-env"
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return _successful_process()

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = execute_environment_creation(
        _creation_request(target, manager="conda"),
        authorization=_authorization("create_environment", target),
    )

    assert result["execution_status"] == "completed"
    assert captured["command"][:2] == ["conda", "create"]
    assert "--prefix" in captured["command"]


def test_rejects_creation_without_authorization(tmp_path):
    target = tmp_path / "new-env"

    with pytest.raises(PermissionError, match="authorization"):
        execute_environment_creation(
            _creation_request(target),
            authorization=None,
        )


def test_rejects_mismatched_creation_authorization(tmp_path):
    target = tmp_path / "new-env"

    with pytest.raises(PermissionError, match="target"):
        execute_environment_creation(
            _creation_request(target),
            authorization=_authorization(
                "create_environment",
                tmp_path / "different-env",
            ),
        )


def test_rejects_existing_creation_target(tmp_path):
    target = tmp_path / "existing-env"
    target.mkdir()

    with pytest.raises(FileExistsError):
        execute_environment_creation(
            _creation_request(target),
            authorization=_authorization("create_environment", target),
        )


def test_rejects_relative_creation_target():
    with pytest.raises(ValueError, match="absolute"):
        execute_environment_creation(
            _creation_request("relative-env"),
            authorization=_authorization(
                "create_environment",
                "relative-env",
            ),
        )


def test_rejects_unsupported_environment_manager(tmp_path):
    target = tmp_path / "new-env"
    request = _creation_request(target, manager="unknown")

    with pytest.raises(ValueError, match="manager"):
        execute_environment_creation(
            request,
            authorization=_authorization("create_environment", target),
        )


def test_rejects_creation_with_mismatched_venv_python_version(tmp_path):
    target = tmp_path / "new-env"
    request = _creation_request(target)
    request["python_version"] = "0.0"

    with pytest.raises(ValueError, match="must match"):
        execute_environment_creation(
            request,
            authorization=_authorization("create_environment", target),
        )


def test_installs_pinned_dependencies(tmp_path, monkeypatch):
    root = tmp_path / "env"
    root.mkdir()
    environment = _target_environment(root)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return _successful_process()

    monkeypatch.setattr(subprocess, "run", fake_run)

    executable = environment["python_executable"]

    result = execute_dependency_installation(
        _installation_request(
            environment,
            ["numpy==2.1.0", "torch==2.5.0"],
        ),
        authorization=_authorization("install_dependencies", executable),
    )

    assert result["execution_status"] == "completed"
    assert result["executed"] is True
    assert captured["command"][1:3] == ["-m", "pip"]
    assert "numpy==2.1.0" in captured["command"]
    assert "torch==2.5.0" in captured["command"]


def test_rejects_dependency_installation_without_authorization(tmp_path):
    root = tmp_path / "env"
    root.mkdir()
    environment = _target_environment(root)

    with pytest.raises(PermissionError, match="authorization"):
        execute_dependency_installation(
            _installation_request(environment),
            authorization=None,
        )


def test_rejects_unpinned_dependencies(tmp_path):
    root = tmp_path / "env"
    root.mkdir()
    environment = _target_environment(root)
    executable = environment["python_executable"]

    with pytest.raises(ValueError, match="exact version pin"):
        execute_dependency_installation(
            _installation_request(environment, ["numpy"]),
            authorization=_authorization(
                "install_dependencies",
                executable,
            ),
        )


def test_protects_active_environment_from_installation(tmp_path):
    root = tmp_path / "env"
    root.mkdir()

    environment = _target_environment(root, is_active=True)
    executable = environment["python_executable"]

    with pytest.raises(PermissionError, match="active environment"):
        execute_dependency_installation(
            _installation_request(environment),
            authorization=_authorization(
                "install_dependencies",
                executable,
            ),
        )


def test_protects_conda_base_environment(tmp_path):
    root = tmp_path / "env"
    root.mkdir()

    environment = _target_environment(
        root,
        environment_type="conda_base",
    )
    executable = environment["python_executable"]

    with pytest.raises(PermissionError, match="base environment"):
        execute_dependency_installation(
            _installation_request(environment),
            authorization=_authorization(
                "install_dependencies",
                executable,
            ),
        )


def test_rejects_python_executable_outside_environment(tmp_path):
    root = tmp_path / "env"
    root.mkdir()

    environment = _target_environment(
        root,
        python_executable=str(tmp_path / "other" / "python"),
    )
    executable = environment["python_executable"]

    with pytest.raises(PermissionError, match="outside"):
        execute_dependency_installation(
            _installation_request(environment),
            authorization=_authorization(
                "install_dependencies",
                executable,
            ),
        )


def test_reports_nonzero_subprocess_exit(tmp_path, monkeypatch):
    root = tmp_path / "env"
    root.mkdir()

    environment = _target_environment(root)
    executable = environment["python_executable"]

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="installation failed",
        ),
    )

    result = execute_dependency_installation(
        _installation_request(environment),
        authorization=_authorization(
            "install_dependencies",
            executable,
        ),
    )

    assert result["execution_status"] == "failed"
    assert result["return_code"] == 1
    assert "installation failed" in result["stderr"]


def test_rejects_invalid_timeout(tmp_path):
    target = tmp_path / "new-env"

    with pytest.raises(ValueError, match="timeout"):
        execute_environment_creation(
            _creation_request(target),
            authorization=_authorization("create_environment", target),
            timeout=0,
        )


def test_rejects_already_executed_request(tmp_path):
    target = tmp_path / "new-env"
    request = _creation_request(target)
    request["executed"] = True

    with pytest.raises(ValueError, match="already been executed"):
        execute_environment_creation(
            request,
            authorization=_authorization("create_environment", target),
        )
