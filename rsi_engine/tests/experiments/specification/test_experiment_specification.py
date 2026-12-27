
"""Independent tests for RSI-Enzyme experiment specifications.

These tests use synthetic proposal data. They do not load real checkpoints,
read datasets, execute training, or modify project artefacts.

Run from the project root:

    python -m pytest -v rsi_engine/tests/test_experiment_specification.py
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from rsi_engine.experiments.design.experiment_designer import build_experiment_design
from rsi_engine.experiments.specification.experiment_specification import (
    build_experiment_specifications,
    validate_experiment_specifications,
)


def make_experiment_design():
    """Build a deterministic synthetic design containing both proposals."""
    research_report = {
        "baseline_name": "ankh_base_cnn_frozen_baseline",
        "research_status": "requires_attention",
        "baseline_inspection": {
            "model": {
                "encoder": "ElnaggarLab/ankh-base",
                "encoder_frozen": True,
            },
            "configuration": {
                "model_name": "ElnaggarLab/ankh-base",
                "freeze_encoder": True,
                "epochs": 15,
                "max_length": 256,
                "seed": 42,
            },
        },
        "evidence_inspection": {
            "findings": [],
        },
        "scientific_audit": {
            "findings": [],
        },
    }

    return build_experiment_design(research_report)


def make_specification_report():
    """Build the specifications and return their report."""
    design = make_experiment_design()
    return build_experiment_specifications(design)


def get_specification(report, experiment_id):
    """Retrieve a specification by its stable experiment ID."""
    return next(
        item
        for item in report["specifications"]
        if item["experiment_id"] == experiment_id
    )


def test_builds_two_experiment_specifications():
    report = make_specification_report()

    assert report["specification_count"] == 2

    assert {
        item["experiment_id"]
        for item in report["specifications"]
    } == {
        "RSI-EXP-001",
        "RSI-EXP-002",
    }


def test_specifications_remain_unauthorized():
    report = make_specification_report()

    assert report["execution_authorized"] is False

    for specification in report["specifications"]:
        assert specification["specification_status"] == "draft"
        assert specification["execution_status"] == "not_authorized"


def test_threshold_specification_uses_validation_only():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    assert (
        specification["data_policy"]["permitted_data_split"]
        == "validation"
    )

    assert specification["data_policy"]["test_metrics_access"] is False

    assert (
        specification["objective"]["primary_metric"]
        == "macro_f1_evaluable"
    )

    assert (
        specification["evaluation_protocol"]["candidate_strategies"]
        == [
            "global_threshold",
            "per_label_threshold_with_global_fallback",
        ]
    )


def test_threshold_grid_is_explicit_and_valid():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    grid = specification["parameter_space"]["global_threshold"]

    assert grid["minimum"] == 0.05
    assert grid["maximum"] == 0.95
    assert grid["step"] == 0.05


def test_threshold_specification_has_per_label_fallback():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    policy = specification["parameter_space"]["per_label_threshold"]

    assert policy["enabled"] is True
    assert policy["minimum_positive_support"] == 20
    assert policy["fallback"] == "selected_global_threshold"


def test_finetuning_specification_has_frozen_control():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-002",
    )

    assert (
        specification["evaluation_protocol"]["control"][
            "encoder_training_strategy"
        ]
        == "fully_frozen"
    )

    treatments = specification["evaluation_protocol"]["treatments"]

    assert [
        item["unfreeze_last_n_layers"]
        for item in treatments
    ] == [1, 2, 4]


def test_finetuning_requires_architecture_preflight():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-002",
    )

    preflight = specification["evaluation_protocol"][
        "architecture_preflight"
    ]

    assert len(preflight) >= 3
    assert any(
        "actual encoder layer structure" in item
        for item in preflight
    )


def test_finetuning_requires_resource_limits():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-002",
    )

    resources = specification["resource_requirements"]

    assert resources["target_device"] == "MPS"
    assert resources["maximum_memory_gb"] is None
    assert resources["maximum_batch_size"] is None
    assert resources[
        "limits_must_be_configured_before_execution"
    ] is True


def test_valid_specifications_pass_validation():
    report = make_specification_report()

    validation = validate_experiment_specifications(report)


    assert validation["valid"] is True


def test_validator_rejects_test_metric_access():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    specification["data_policy"]["test_metrics_access"] = True

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "Official test metrics" in error
        for error in validation["errors"]
    )


def test_validator_rejects_baseline_checkpoint_overwrite():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-002",
    )

    specification["safety"]["baseline_checkpoint_overwritten"] = True

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "baseline_checkpoint_overwritten" in error
        for error in validation["errors"]
    )


def test_validator_rejects_invalid_threshold_grid():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    specification["parameter_space"]["global_threshold"][
        "minimum"
    ] = 1.2

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "Threshold grid" in error
        for error in validation["errors"]
    )


def test_validator_rejects_execution_authorization():
    report = make_specification_report()

    report["execution_authorized"] = True

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "must not authorize execution" in error
        for error in validation["errors"]
    )


def test_validator_rejects_invalid_execution_status():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    specification["execution_status"] = "authorized"

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "not_authorized" in error
        for error in validation["errors"]
    )


def test_builder_rejects_duplicate_experiment_ids():
    design = make_experiment_design()

    design["experiments"].append(
        deepcopy(design["experiments"][0])
    )

    with pytest.raises(ValueError, match="Duplicate experiment ID"):
        build_experiment_specifications(design)


def test_builder_rejects_unsupported_experiment_id():
    design = make_experiment_design()

    design["experiments"][0]["experiment_id"] = "RSI-EXP-999"

    with pytest.raises(ValueError, match="Unsupported experiment ID"):
        build_experiment_specifications(design)


def test_builder_rejects_finetuning_for_unfrozen_baseline():
    design = make_experiment_design()

    design["baseline_metadata"]["encoder_frozen"] = False

    with pytest.raises(
        ValueError,
        match="encoder_frozen=True",
    ):
        build_experiment_specifications(design)


def test_builder_does_not_modify_input_design():
    design = make_experiment_design()
    original = deepcopy(design)

    build_experiment_specifications(design)

    assert design == original


def test_validator_does_not_modify_specification_report():
    report = make_specification_report()
    original = deepcopy(report)

    validate_experiment_specifications(report)

    assert report == original


def test_empty_specification_report_is_rejected_if_safety_missing():
    report = {
        "specifications": [],
        "execution_authorized": False,
    }

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "Top-level safety declaration is missing" in error
        for error in validation["errors"]
    )



def test_resource_preflight_fails_when_limits_are_missing():
    report = make_specification_report()

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is True
    assert validation["resource_preflight_passed"] is False

    finetuning = get_specification(report, "RSI-EXP-002")
    assert finetuning["execution_status"] == "not_authorized"


def test_finetuning_resource_preflight_requires_explicit_limits():
    report = make_specification_report()

    specification = get_specification(report, "RSI-EXP-002")
    resources = specification["resource_requirements"]

    resources.update({
        "maximum_memory_gb": 8,
        "maximum_runtime_minutes": 120,
        "maximum_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "maximum_sequence_length": 256,
        "maximum_epochs": 5,
    })

    validation = validate_experiment_specifications(report)

    assert validation["resource_reports"][1]["passed"] is True


def test_resource_preflight_rejects_invalid_limits():
    report = make_specification_report()

    specification = get_specification(report, "RSI-EXP-002")
    resources = specification["resource_requirements"]

    resources.update({
        "maximum_memory_gb": -1,
        "maximum_runtime_minutes": 120,
        "maximum_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "maximum_sequence_length": 256,
        "maximum_epochs": 5,
    })

    validation = validate_experiment_specifications(report)

    assert validation["resource_preflight_passed"] is False
    assert "maximum_memory_gb" in (
        validation["resource_reports"][1]["invalid_fields"]
    )


def test_scientific_review_is_pending_by_default():
    report = make_specification_report()

    validation = validate_experiment_specifications(report)

    assert validation["scientific_review_approved"] is False
    assert validation["approval_eligible"] is False

    for specification in report["specifications"]:
        assert specification["scientific_review"]["status"] == "pending"


def test_resource_readiness_does_not_grant_scientific_approval():
    report = make_specification_report()

    for specification in report["specifications"]:
        resources = specification["resource_requirements"]
        resources["maximum_memory_gb"] = 8
        resources["maximum_runtime_minutes"] = 120

        if specification["experiment_type"] == "encoder_finetuning_comparison":
            resources.update({
                "maximum_batch_size": 2,
                "gradient_accumulation_steps": 8,
                "maximum_sequence_length": 256,
                "maximum_epochs": 5,
            })

    validation = validate_experiment_specifications(report)

    assert validation["resource_preflight_passed"] is True
    assert validation["scientific_review_approved"] is False
    assert validation["approval_eligible"] is False
    assert validation["execution_authorized"] is False


def test_scientific_approval_requires_reviewer_and_rationale():
    report = make_specification_report()

    specification = get_specification(report, "RSI-EXP-001")

    specification["scientific_review"] = {
        "status": "approved",
        "reviewer": None,
        "rationale": None,
        "approved_at": None,
    }

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "Scientific approval requires reviewer" in error
        for error in validation["errors"]
    )


def test_invalid_finetuning_treatment_is_rejected():
    report = make_specification_report()

    specification = get_specification(report, "RSI-EXP-002")

    specification["evaluation_protocol"]["treatments"][0][
        "unfreeze_last_n_layers"
    ] = 0

    validation = validate_experiment_specifications(report)

    assert validation["valid"] is False
    assert any(
        "invalid unfreeze layer count" in error
        for error in validation["errors"]
    )


def test_approved_review_alone_does_not_authorize_execution():
    report = make_specification_report()

    for specification in report["specifications"]:
        specification["scientific_review"] = {
            "status": "approved",
            "reviewer": "Independent reviewer",
            "rationale": "Methodology reviewed.",
            "approved_at": "2026-12-22T12:00:00Z",
        }

    validation = validate_experiment_specifications(report)

    assert validation["scientific_review_approved"] is True
    assert validation["execution_authorized"] is False


def test_threshold_specification_has_explicit_resource_limits():
    report = make_specification_report()

    specification = get_specification(
        report,
        "RSI-EXP-001",
    )

    resources = specification["resource_requirements"]

    assert resources["maximum_memory_gb"] == 6
    assert resources["maximum_runtime_minutes"] == 60