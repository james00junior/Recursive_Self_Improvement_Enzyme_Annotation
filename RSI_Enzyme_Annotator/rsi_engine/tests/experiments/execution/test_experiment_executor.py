
"""Tests for the RSI-Enzyme experiment authorization gate."""

from copy import deepcopy

import pytest

from rsi_engine.experiments.execution.experiment_executor import authorize_experiment
#from test_experiment_specification import make_specification_report
from rsi_engine.tests.experiments.specification.test_experiment_specification import (
    make_specification_report,
)

def get_specification(report, experiment_id):
    return next(
        item for item in report["specifications"]
        if item["experiment_id"] == experiment_id
    )


def approve(specification):
    specification["scientific_review"] = {
        "status": "approved",
        "reviewer": "Independent reviewer",
        "rationale": "Scientific methodology reviewed.",
        "approved_at": "2026-12-22T12:00:00Z",
    }


def configure_resources(specification):
    resources = specification["resource_requirements"]

    resources.update({
        "maximum_memory_gb": 8,
        "maximum_runtime_minutes": 120,
    })

    if specification["experiment_type"] == "encoder_finetuning_comparison":
        resources.update({
            "maximum_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "maximum_sequence_length": 256,
            "maximum_epochs": 5,
        })


def prepare_authorized_report():
    report = make_specification_report()

    for specification in report["specifications"]:
        approve(specification)
        configure_resources(specification)

    return report


def test_pending_experiment_is_rejected():
    report = make_specification_report()

    result = authorize_experiment(report, "RSI-EXP-001")

    assert result["decision"] == "rejected"
    assert result["authorized"] is False
    assert result["execution_started"] is False


def test_unknown_experiment_is_rejected():
    report = make_specification_report()

    result = authorize_experiment(report, "RSI-EXP-999")

    assert result["authorized"] is False
    assert any("not found" in reason for reason in result["reasons"])


def test_approved_experiment_with_missing_limits_is_rejected():
    report = make_specification_report()
    approve(get_specification(report, "RSI-EXP-001"))

    result = authorize_experiment(report, "RSI-EXP-001")

    assert result["authorized"] is False


def test_fully_approved_and_resource_ready_report():
    report = prepare_authorized_report()

    result = authorize_experiment(report, "RSI-EXP-001")

    assert result["decision"] == "authorized"
    assert result["authorized"] is True
    assert result["execution_started"] is False


def test_duplicate_experiment_id_is_rejected():
    report = make_specification_report()
    report["specifications"].append(
        deepcopy(report["specifications"][0])
    )

    result = authorize_experiment(report, "RSI-EXP-001")

    assert result["authorized"] is False
    assert any("not unique" in reason for reason in result["reasons"])


def test_invalid_approval_timestamp_is_rejected():
    report = prepare_authorized_report()

    get_specification(
        report, "RSI-EXP-001"
    )["scientific_review"]["approved_at"] = "not-a-date"

    result = authorize_experiment(report, "RSI-EXP-001")

    assert result["authorized"] is False


def test_authorization_does_not_modify_original_report():
    report = prepare_authorized_report()
    original = deepcopy(report)

    authorize_experiment(report, "RSI-EXP-001")

    assert report == original


def test_one_pending_experiment_does_not_block_another():
    report = prepare_authorized_report()

    get_specification(
        report, "RSI-EXP-002"
    )["scientific_review"] = {
        "status": "pending",
        "reviewer": None,
        "rationale": None,
        "approved_at": None,
    }

    result = authorize_experiment(report, "RSI-EXP-001")

    assert result["authorized"] is True
