
"""Tests for read-only Python environment discovery."""

from pathlib import Path

import pytest

from rsi_engine.environment.environment_discovery import (
    _add_candidate,
    discover_environments,
)


def test_discovery_includes_current_interpreter():
    result = discover_environments(
        include_conda=False,
        include_pyenv=False,
        include_path=False,
    )

    assert result["read_only"] is True
    assert result["environment_count"] >= 1
    assert result["current_python"]

    current = [
        env for env in result["environments"]
        if env["python_executable"] == result["current_python"]
    ]

    assert len(current) == 1
    assert current[0]["is_active"] is True
    assert "current_interpreter" in current[0]["sources"]


def test_discovery_returns_expected_environment_fields():
    result = discover_environments(
        include_conda=False,
        include_pyenv=False,
        include_path=False,
    )

    required_fields = {
        "name",
        "environment_type",
        "environment_path",
        "python_executable",
        "sources",
        "is_active",
    }

    for environment in result["environments"]:
        assert required_fields.issubset(environment)
        assert Path(environment["python_executable"]).is_file()
        assert isinstance(environment["sources"], list)


def test_discovery_deduplicates_same_executable():
    candidates = {}

    executable = Path(__import__("sys").executable)

    _add_candidate(
        candidates,
        executable,
        source="current_interpreter",
        active=True,
    )
    _add_candidate(
        candidates,
        executable,
        source="path",
    )

    assert len(candidates) == 1

    record = next(iter(candidates.values()))

    assert record["is_active"] is True
    assert "current_interpreter" in record["sources"]
    assert "path" in record["sources"]


def test_discovery_rejects_invalid_timeout():
    with pytest.raises(ValueError, match="timeout"):
        discover_environments(timeout=0)


def test_discovery_rejects_boolean_timeout():
    with pytest.raises(ValueError, match="timeout"):
        discover_environments(timeout=True)


def test_discovery_reports_project_environment_when_present(tmp_path):
    project_root = tmp_path / "project"
    environment_root = project_root / ".venv"

    if __import__("os").name == "nt":
        executable = environment_root / "Scripts" / "python.exe"
    else:
        executable = environment_root / "bin" / "python"

    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"test executable")

    result = discover_environments(
        project_root=project_root,
        include_conda=False,
        include_pyenv=False,
        include_path=False,
    )

    # Invalid executable files must not be reported as Python environments.
    assert str(executable.resolve()) not in {
        env["python_executable"] for env in result["environments"]
    }



def test_path_discovery_skips_pyenv_shims(monkeypatch):
    from rsi_engine.environment import environment_discovery as discovery

    candidates = {}

    monkeypatch.setattr(
        discovery.shutil,
        "which",
        lambda name: "/Users/test/.pyenv/shims/python",
    )

    discovery._discover_path_interpreters(candidates)

    assert candidates == {}




