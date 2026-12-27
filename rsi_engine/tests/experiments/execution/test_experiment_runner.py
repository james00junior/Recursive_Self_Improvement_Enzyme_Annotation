
"""Tests for controlled RSI-Enzyme experiment execution."""

from copy import deepcopy

from rsi_engine.experiments.execution.experiment_runner import run_experiment

from rsi_engine.tests.experiments.execution.test_experiment_executor import (
    prepare_authorized_report,
)

import rsi_engine.experiments.execution.experiment_runner as runner_module


def test_unauthorized_experiment_is_not_dispatched():
    report = prepare_authorized_report()
    report["specifications"][0]["scientific_review"]["status"] = "pending"

    calls = []

    def handler(specification, context):
        calls.append(specification)
        return {"ok": True}

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
    )

    assert result["status"] == "rejected"
    assert result["execution_started"] is False
    assert calls == []


def test_missing_handler_is_rejected():
    report = prepare_authorized_report()

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {},
    )

    assert result["status"] == "rejected"
    assert result["execution_started"] is False
    assert "No trusted handler" in result["message"]


def test_authorized_experiment_dispatches_to_matching_handler():
    report = prepare_authorized_report()
    calls = []

    def handler(specification, context):
        calls.append((specification, context))
        return {"selected_threshold": 0.4}

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
    )

    assert result["status"] == "completed"
    assert result["execution_started"] is True
    assert len(calls) == 1
    assert calls[0][0]["experiment_id"] == "RSI-EXP-001"
    assert calls[0][1]["experiment_id"] == "RSI-EXP-001"
    assert result["details"]["handler_result"]["selected_threshold"] == 0.4


def test_runner_does_not_modify_original_specification_report():
    report = prepare_authorized_report()
    original = deepcopy(report)

    def handler(specification, context):
        specification["experiment_name"] = "Changed by handler"
        context["resource_requirements"]["maximum_memory_gb"] = 999
        return {"ok": True}

    run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
    )

    assert report == original


def test_handler_exception_is_recorded_as_failure():
    report = prepare_authorized_report()

    def handler(specification, context):
        raise RuntimeError("Simulated experiment failure")

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
    )

    assert result["status"] == "failed"
    assert result["execution_started"] is True
    assert result["details"]["error_type"] == "RuntimeError"
    assert "Simulated experiment failure" in result["details"]["error"]


def test_non_dictionary_handler_result_is_rejected_as_failure():
    report = prepare_authorized_report()

    def handler(specification, context):
        return "not a structured result"

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
    )

    assert result["status"] == "failed"
    assert result["execution_started"] is True
    assert result["details"]["returned_type"] == "str"


def test_wrong_experiment_type_handler_is_not_called():
    report = prepare_authorized_report()
    calls = []

    def handler(specification, context):
        calls.append(True)
        return {"ok": True}

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"encoder_finetuning_comparison": handler},
    )

    assert result["status"] == "rejected"
    assert result["execution_started"] is False
    assert calls == []


def test_unknown_experiment_is_not_dispatched():
    report = prepare_authorized_report()
    calls = []

    def handler(specification, context):
        calls.append(True)
        return {"ok": True}

    result = run_experiment(
        report,
        "RSI-EXP-999",
        {"threshold_calibration": handler},
    )

    assert result["status"] == "rejected"
    assert result["execution_started"] is False
    assert calls == []


def _build_environment_selection():
    environment = {
        "name": "test-environment",
        "environment_type": "venv",
        "python_executable": "/usr/bin/python3",
        "environment_path": "/tmp/test-environment",
        "is_active": False,
    }

    inspection_result = {
        "environment": environment,
        "inspection_status": "completed",
        "inspection": {
            "python": {
                "version": "3.11.0",
                "implementation": "CPython",
            },
            "platform": {
                "system": "Darwin",
                "machine": "arm64",
            },
            "hardware": {
                "torch": {
                    "available": True,
                    "version": "2.5.0",
                    "mps_available": True,
                    "cuda_available": False,
                },
            },
            "packages": {},
        },
    }

    return {
        "selection_status": "selected",
        "selected_environment": environment,
        "inspection_result": inspection_result,
    }


def test_environment_provenance_is_passed_to_handler(monkeypatch):
    report = prepare_authorized_report()
    selection = _build_environment_selection()
    calls = []

    execution_capture = {
        "workflow_status": "captured",
        "provenance": {
            "environment_role": "execution",
            "environment_fingerprint": "execution-fingerprint",
        },
    }

    monkeypatch.setattr(
        runner_module,
        "capture_execution_environment",
        lambda environment, **kwargs: execution_capture,
    )

    def handler(specification, context):
        calls.append(context)
        return {"ok": True}

    result = runner_module.run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
        environment_selection=selection,
    )

    assert result["status"] == "completed"
    assert len(calls) == 1

    context = calls[0]

    assert context["environment"]["name"] == "test-environment"
    assert (
        context["pre_execution_provenance"]["environment_role"]
        == "pre_execution"
    )
    assert result["details"]["environment_provenance"]["execution"] == (
        execution_capture
    )


def test_invalid_environment_selection_prevents_dispatch():
    report = prepare_authorized_report()
    selection = _build_environment_selection()
    selection["selection_status"] = "no_suitable_environment"

    calls = []

    def handler(specification, context):
        calls.append(True)
        return {"ok": True}

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
        environment_selection=selection,
    )

    assert result["status"] == "rejected"
    assert result["execution_started"] is False
    assert calls == []


def test_pre_execution_provenance_failure_prevents_dispatch(monkeypatch):
    report = prepare_authorized_report()
    selection = _build_environment_selection()
    calls = []

    def fail_preparation(*args, **kwargs):
        raise RuntimeError("Pre-execution inspection failed")

    monkeypatch.setattr(
        runner_module,
        "prepare_selected_environment",
        fail_preparation,
    )

    def handler(specification, context):
        calls.append(True)
        return {"ok": True}

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
        environment_selection=selection,
    )

    assert result["status"] == "rejected"
    assert result["execution_started"] is False
    assert result["details"]["error_type"] == "RuntimeError"
    assert calls == []


def test_execution_provenance_is_captured_when_handler_fails(monkeypatch):
    report = prepare_authorized_report()
    selection = _build_environment_selection()

    execution_capture = {
        "workflow_status": "captured",
        "provenance": {
            "environment_role": "execution",
            "environment_fingerprint": "after-failure-fingerprint",
        },
    }

    capture_calls = []

    def fake_capture(environment, **kwargs):
        capture_calls.append(environment)
        return execution_capture

    monkeypatch.setattr(
        runner_module,
        "capture_execution_environment",
        fake_capture,
    )

    def handler(specification, context):
        raise RuntimeError("Experiment failed")

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
        environment_selection=selection,
    )

    assert result["status"] == "failed"
    assert result["execution_started"] is True
    assert len(capture_calls) == 1
    assert (
        result["details"]["environment_provenance"]["execution"]
        == execution_capture
    )


def test_execution_provenance_failure_does_not_mask_success(monkeypatch):
    report = prepare_authorized_report()
    selection = _build_environment_selection()

    def fail_capture(*args, **kwargs):
        raise RuntimeError("Post-execution inspection failed")

    monkeypatch.setattr(
        runner_module,
        "capture_execution_environment",
        fail_capture,
    )

    def handler(specification, context):
        return {"ok": True}

    result = run_experiment(
        report,
        "RSI-EXP-001",
        {"threshold_calibration": handler},
        environment_selection=selection,
    )

    assert result["status"] == "completed"
    assert result["execution_started"] is True

    execution_provenance = result["details"]["environment_provenance"][
        "execution"
    ]

    assert execution_provenance["workflow_status"] == "capture_error"
    assert execution_provenance["error_type"] == "RuntimeError"
