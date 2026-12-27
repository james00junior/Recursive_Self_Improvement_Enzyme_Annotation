
"""Tests for environment management policies."""

import pytest

from rsi_engine.environment.environment_manager import (
    prepare_dependency_installation,
    prepare_environment_creation,
    select_environment,
)


def _environment(
    name="test-env",
    executable="/env/bin/python",
    environment_type="venv",
    is_active=False,
):
    return {
        "name": name,
        "environment_type": environment_type,
        "environment_path": "/env",
        "python_executable": executable,
        "is_active": is_active,
    }


def _authorization(operation, target):
    return {
        "approved": True,
        "operation": operation,
        "target": target,
        "approver": "test-user",
    }


def test_selects_compatible_inspected_environment():
    environment = _environment()

    inspections = {
        "results": [{
            "environment": environment,
            "inspection_status": "completed",
        }]
    }

    compatibility = {
        "results": [{
            "environment": environment,
            "compatibility_status": "compatible",
        }]
    }

    result = select_environment(inspections, compatibility)

    assert result["selection_status"] == "selected"
    assert result["selected_environment"]["name"] == "test-env"
    assert result["read_only"] is True


def test_rejects_uninspected_environment():
    environment = _environment()

    result = select_environment(
        {"results": []},
        {
            "results": [{
                "environment": environment,
                "compatibility_status": "compatible",
            }]
        },
    )

    assert result["selection_status"] == "no_suitable_environment"


def test_rejects_incompatible_environment():
    environment = _environment()

    result = select_environment(
        {
            "results": [{
                "environment": environment,
                "inspection_status": "completed",
            }]
        },
        {
            "results": [{
                "environment": environment,
                "compatibility_status": "incompatible",
            }]
        },
    )

    assert result["selection_status"] == "no_suitable_environment"


def test_protects_active_environment_during_selection():
    environment = _environment(is_active=True)

    result = select_environment(
        {
            "results": [{
                "environment": environment,
                "inspection_status": "completed",
            }]
        },
        {
            "results": [{
                "environment": environment,
                "compatibility_status": "compatible",
            }]
        },
    )

    assert result["selection_status"] == "no_suitable_environment"


def test_supports_preferred_environment():
    environment = _environment()

    result = select_environment(
        {
            "results": [{
                "environment": environment,
                "inspection_status": "completed",
            }]
        },
        {
            "results": [{
                "environment": environment,
                "compatibility_status": "compatible_with_warnings",
            }]
        },
        preferred_environment="test-env",
    )

    assert result["selection_status"] == "selected"


def test_requires_authorization_for_creation():
    with pytest.raises(PermissionError, match="authorization"):
        prepare_environment_creation(
            name="rsi-experiment",
            target_path="/tmp/rsi-experiment",
            python_version="3.11",
        )


def test_prepares_authorized_environment_creation():
    target = "/tmp/rsi-experiment"

    result = prepare_environment_creation(
        name="rsi-experiment",
        target_path=target,
        python_version="3.11",
        authorization=_authorization("create_environment", target),
    )

    assert result["operation"] == "create_environment"
    assert result["authorization"]["approved"] is True
    assert result["requires_execution"] is True
    assert result["executed"] is False


def test_rejects_creation_when_policy_disables_it():
    with pytest.raises(PermissionError, match="disabled"):
        prepare_environment_creation(
            name="rsi-experiment",
            target_path="/tmp/rsi-experiment",
            python_version="3.11",
            policy={"allow_environment_creation": False},
        )


def test_requires_exact_dependency_versions():
    with pytest.raises(ValueError, match="exact version pin"):
        prepare_dependency_installation(
            target_environment=_environment(),
            dependencies=["numpy"],
            authorization=_authorization(
                "install_dependencies",
                "/env/bin/python",
            ),
        )


def test_prepares_authorized_dependency_installation():
    executable = "/env/bin/python"

    result = prepare_dependency_installation(
        target_environment=_environment(),
        dependencies=["numpy==2.1.0", "torch==2.5.0"],
        authorization=_authorization(
            "install_dependencies",
            executable,
        ),
    )

    assert result["operation"] == "install_dependencies"
    assert result["authorization"]["approved"] is True
    assert len(result["dependencies"]) == 2
    assert result["executed"] is False


def test_protects_active_environment_from_installation():
    with pytest.raises(PermissionError, match="active environment"):
        prepare_dependency_installation(
            target_environment=_environment(is_active=True),
            dependencies=["numpy==2.1.0"],
            authorization=_authorization(
                "install_dependencies",
                "/env/bin/python",
            ),
        )


def test_rejects_unknown_policy_settings():
    with pytest.raises(ValueError, match="Unknown policy"):
        prepare_environment_creation(
            name="rsi-experiment",
            target_path="/tmp/rsi-experiment",
            python_version="3.11",
            policy={"allow_everything": True},
        )


def test_selected_environment_preserves_inspection_result():
    environment = _environment()

    inspection = {
        "environment": environment,
        "inspection_status": "completed",
        "inspection": {
            "python": {"version": "3.11.0"},
            "packages": {},
        },
    }

    inspections = {
        "results": [inspection],
    }

    compatibility = {
        "results": [{
            "environment": environment,
            "compatibility_status": "compatible",
        }],
    }

    result = select_environment(inspections, compatibility)

    assert result["selection_status"] == "selected"
    assert result["inspection_result"] == inspection
    assert result["selected_environment"] == environment