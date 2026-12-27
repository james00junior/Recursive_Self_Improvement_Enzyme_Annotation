import pytest

from rsi_engine.environment.environment_workflow import (
    prepare_selected_environment,
)

from unittest.mock import patch

from rsi_engine.environment.environment_workflow import (
    capture_execution_environment,
)


def _selection():
    environment = {
        "name": "test-env",
        "environment_type": "venv",
        "environment_path": "/env",
        "python_executable": "/env/bin/python",
        "is_active": False,
    }

    inspection = {
        "environment": environment,
        "inspection_status": "completed",
        "inspection": {
            "python": {
                "version": "3.11.0",
                "implementation": "CPython",
            },
            "platform": {
                "system": "Linux",
                "release": "test",
                "machine": "x86_64",
            },
            "hardware": {
                "torch": {
                    "available": True,
                    "version": "2.5.0",
                    "cuda_available": False,
                    "mps_available": False,
                }
            },
            "packages": {},
        },
    }

    return {
        "selection_status": "selected",
        "selected_environment": environment,
        "inspection_result": inspection,
    }


def test_prepares_selected_environment_provenance():
    result = prepare_selected_environment(
        _selection(),
        experiment_id="experiment-001",
    )

    assert result["workflow_status"] == "prepared"
    assert result["provenance"]["environment_role"] == "pre_execution"
    assert result["provenance"]["experiment_id"] == "experiment-001"
    assert result["provenance"]["environment"]["name"] == "test-env"
    assert result["provenance"]["environment_fingerprint"]
    assert result["read_only"] is True


def test_rejects_unsuccessful_selection():
    with pytest.raises(ValueError, match="successful selection"):
        prepare_selected_environment({
            "selection_status": "no_suitable_environment",
        })


def test_rejects_mismatched_environment():
    selection = _selection()

    selection["selected_environment"] = {
        **selection["selected_environment"],
        "name": "different-env",
    }

    with pytest.raises(ValueError, match="does not match"):
        prepare_selected_environment(selection)

def test_persists_pre_execution_provenance(tmp_path):
    output_path = tmp_path / "provenance.json"

    result = prepare_selected_environment(
        _selection(),
        output_path=output_path,
    )

    assert output_path.exists()
    assert result["provenance_path"] == str(output_path)


def test_preserves_successful_operation_results():
    operation = {
        "operation": "create_environment",
        "execution_status": "completed",
        "executed": True,
        "return_code": 0,
    }

    result = prepare_selected_environment(
        _selection(),
        operation_results=[operation],
    )

    assert result["provenance"]["operations"] == [operation]


def test_preserves_failed_operation_results():
    operation = {
        "operation": "install_dependencies",
        "execution_status": "failed",
        "executed": True,
        "return_code": 1,
        "error": "Package installation failed.",
    }

    result = prepare_selected_environment(
        _selection(),
        operation_results=[operation],
    )

    assert result["provenance"]["operations"] == [operation]


def test_captures_execution_environment_provenance():
    selection = _selection()
    environment = selection["selected_environment"]

    with patch(
        "rsi_engine.environment.environment_workflow.inspect_environment"
    ) as mock_inspect:
        mock_inspect.return_value = selection["inspection_result"]

        result = capture_execution_environment(
            environment,
            experiment_id="experiment-001",
        )

    assert result["workflow_status"] == "captured"
    assert result["provenance"]["environment_role"] == "execution"
    assert result["provenance"]["experiment_id"] == "experiment-001"
    assert result["provenance"]["environment_fingerprint"]
    mock_inspect.assert_called_once_with(
        environment,
        package_names=None,
        timeout=30,
    )


def test_does_not_create_provenance_when_execution_inspection_fails():
    environment = _selection()["selected_environment"]

    failed_inspection = {
        "environment": environment,
        "inspection_status": "failed",
        "inspection": None,
        "error": {"type": "InterpreterUnavailable"},
    }

    with patch(
        "rsi_engine.environment.environment_workflow.inspect_environment",
        return_value=failed_inspection,
    ):
        result = capture_execution_environment(environment)

    assert result["workflow_status"] == "inspection_failed"
    assert result["provenance"] is None
    assert result["provenance_path"] is None