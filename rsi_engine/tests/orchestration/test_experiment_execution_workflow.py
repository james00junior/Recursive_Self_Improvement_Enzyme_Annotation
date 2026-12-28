"""Tests for controlled experiment execution workflow."""

from rsi_engine.orchestration import (
    experiment_execution_workflow as workflow,
)
from rsi_engine.tests.experiments.execution.test_experiment_executor import (
    prepare_authorized_report,
)


def test_authorized_experiment_is_executed_and_persisted(
    tmp_path,
    monkeypatch,
):
    report = prepare_authorized_report()
    calls = []

    def fake_handler(specification, context):
        calls.append(context)
        return {"selected_threshold": 0.4}

    monkeypatch.setattr(
        workflow,
        "build_trusted_handler_registry",
        lambda: {"threshold_calibration": fake_handler},
    )

    provenance = {
        "baseline": "ankh_base_cnn_frozen_baseline",
        "dataset": "CLEAN100",
        "evaluation_split": "validation",
    }

    record = workflow.execute_experiment_workflow(
        report,
        "RSI-EXP-001",
        tmp_path,
        provenance=provenance,
    )

    assert record["runner_result"]["status"] == "completed"
    assert record["runner_result"]["execution_started"] is True
    assert record["specification"]["experiment_id"] == "RSI-EXP-001"
    assert record["provenance"] == provenance
    assert len(calls) == 1

    assert len(list(tmp_path.glob("*.json"))) == 1


def test_unauthorized_experiment_is_persisted_without_dispatch(
    tmp_path,
    monkeypatch,
):
    report = prepare_authorized_report()
    report["specifications"][0]["scientific_review"]["status"] = "pending"

    calls = []

    def fake_handler(specification, context):
        calls.append(True)
        return {"unexpected": True}

    monkeypatch.setattr(
        workflow,
        "build_trusted_handler_registry",
        lambda: {"threshold_calibration": fake_handler},
    )

    record = workflow.execute_experiment_workflow(
        report,
        "RSI-EXP-001",
        tmp_path,
    )

    assert record["runner_result"]["status"] == "rejected"
    assert record["runner_result"]["execution_started"] is False
    assert calls == []
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_workflow_preserves_failed_execution(
    tmp_path,
    monkeypatch,
):
    report = prepare_authorized_report()

    def failing_handler(specification, context):
        raise RuntimeError("Simulated execution failure")

    monkeypatch.setattr(
        workflow,
        "build_trusted_handler_registry",
        lambda: {"threshold_calibration": failing_handler},
    )

    record = workflow.execute_experiment_workflow(
        report,
        "RSI-EXP-001",
        tmp_path,
    )

    assert record["runner_result"]["status"] == "failed"
    assert record["runner_result"]["execution_started"] is True
    assert "Simulated execution failure" in (
        record["runner_result"]["details"]["error"]
    )