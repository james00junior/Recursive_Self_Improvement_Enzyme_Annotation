
"""Tests for controlled RSI-Enzyme experiment execution."""

from copy import deepcopy

from rsi_engine.experiments.execution.experiment_runner import run_experiment
#from test_experiment_executor import prepare_authorized_report
from rsi_engine.tests.experiments.execution.test_experiment_executor import (
    prepare_authorized_report,
)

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
