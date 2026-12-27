
"""Tests for Python environment inspection."""

import sys

import pytest

from rsi_engine.environment.environment_inspector import (
    inspect_environment,
    inspect_environments,
)


def _current_environment():
    return {
        "name": "test-environment",
        "environment_type": "test",
        "environment_path": sys.prefix,
        "python_executable": sys.executable,
        "is_active": True,
    }


def test_inspector_reports_python_information():
    result = inspect_environment(
        _current_environment(),
        package_names=[],
    )

    assert result["inspection_status"] == "completed"
    assert result["read_only"] is True

    inspection = result["inspection"]

    assert inspection["python"]["version"]
    assert inspection["python"]["executable"] == sys.executable
    assert inspection["python"]["implementation"]
    assert inspection["platform"]["system"]
    assert inspection["platform"]["machine"]


def test_inspector_reports_requested_packages():
    result = inspect_environment(
        _current_environment(),
        package_names=["numpy", "scikit-learn"],
    )

    assert result["inspection_status"] == "completed"

    packages = result["inspection"]["packages"]

    assert "numpy" in packages
    assert "scikit-learn" in packages
    assert packages["numpy"]["importable"] is True
    assert packages["scikit-learn"]["import_name"] == "sklearn"


def test_inspector_reports_torch_capabilities():
    result = inspect_environment(
        _current_environment(),
        package_names=["torch"],
    )

    assert result["inspection_status"] == "completed"

    torch_info = result["inspection"]["hardware"]["torch"]

    assert "available" in torch_info
    assert "cuda_available" in torch_info
    assert "mps_available" in torch_info


def test_inspector_reports_cpu_and_memory_information():
    result = inspect_environment(
        _current_environment(),
        package_names=[],
    )

    hardware = result["inspection"]["hardware"]

    assert hardware["cpu_count"] is None or hardware["cpu_count"] > 0

    if hardware["available_memory_bytes"] is not None:
        assert hardware["available_memory_bytes"] > 0

    if hardware["total_memory_bytes"] is not None:
        assert hardware["total_memory_bytes"] > 0


def test_inspector_handles_unavailable_interpreter():
    environment = {
        "name": "missing",
        "python_executable": "/nonexistent/python",
    }

    result = inspect_environment(environment)

    assert result["inspection_status"] == "failed"
    assert result["error"]["type"] == "InterpreterUnavailable"


def test_inspector_rejects_invalid_timeout():
    with pytest.raises(ValueError, match="timeout"):
        inspect_environment(_current_environment(), timeout=0)


def test_inspector_rejects_invalid_package_names():
    with pytest.raises(ValueError, match="non-empty strings"):
        inspect_environment(
            _current_environment(),
            package_names=["numpy", ""],
        )


def test_inspector_continues_after_individual_environment_failure():
    discovery_result = {
        "environments": [
            _current_environment(),
            {
                "name": "missing",
                "python_executable": "/nonexistent/python",
            },
        ]
    }

    result = inspect_environments(
        discovery_result,
        package_names=[],
    )

    assert result["environment_count"] == 2
    assert result["completed_count"] == 1
    assert result["failed_count"] == 1

    assert result["results"][0]["inspection_status"] == "completed"
    assert result["results"][1]["inspection_status"] == "failed"


def test_inspector_rejects_invalid_discovery_result():
    with pytest.raises(ValueError, match="environments list"):
        inspect_environments({})



