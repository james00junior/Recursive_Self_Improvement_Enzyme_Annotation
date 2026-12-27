
"""Planning-only experiment specification for RSI-Enzyme.

Converts approved experiment proposals into structured specifications
with parameter spaces, evaluation protocols, resource requirements,
acceptance criteria, and safety constraints.

This module does not execute experiments, train models, load checkpoints,
read datasets, or modify project files.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


SPECIFICATION_VERSION = "1.0"

SAFETY_REQUIREMENTS = {
    "official_test_set_used_for_selection": False,
    "baseline_checkpoint_overwritten": False,
    "original_datasets_modified": False,
    "original_pipeline_modified": False,
    "training_executed": False,
    "checkpoint_weights_loaded": False,
    "project_files_modified": False,
}


def _require_list(
    value: Any,
    field_name: str,
) -> list[Any]:
    """Validate that a required proposal field is a list."""
    if not isinstance(value, list):
        raise ValueError(
            f"Proposal field '{field_name}' must be a list"
        )

    return value


def _validate_proposal(
    proposal: Any,
) -> None:
    """Check the minimum structure required from an experiment proposal."""
    if not isinstance(proposal, dict):
        raise TypeError("Each experiment proposal must be a dictionary")

    required_fields = (
        "experiment_id",
        "title",
        "research_question",
        "hypothesis",
        "independent_variables",
        "controlled_variables",
        "procedure",
        "evaluation_metrics",
        "acceptance_criteria",
        "constraints",
        "execution_status",
    )

    missing = [
        field
        for field in required_fields
        if field not in proposal
    ]

    if missing:
        raise ValueError(
            "Experiment proposal is missing required fields: "
            + ", ".join(missing)
        )

    for field in (
        "experiment_id",
        "title",
        "research_question",
        "hypothesis",
    ):
        if not isinstance(proposal[field], str) or not proposal[field].strip():
            raise ValueError(
                f"Proposal field '{field}' must be a non-empty string"
            )

    for field in (
        "independent_variables",
        "controlled_variables",
        "procedure",
        "evaluation_metrics",
        "acceptance_criteria",
        "constraints",
    ):
        _require_list(proposal[field], field)

    if proposal["execution_status"] != "proposed":
        raise ValueError(
            "Only proposals with execution_status='proposed' "
            "can be specified"
        )


def _build_threshold_specification(
    proposal: dict[str, Any],
    baseline_name: str,
) -> dict[str, Any]:
    """Specify validation-only prediction-threshold calibration."""
    return {
        "specification_version": SPECIFICATION_VERSION,
        "experiment_id": proposal["experiment_id"],
        "title": proposal["title"],
        "baseline_name": baseline_name,
        "source_proposal": deepcopy(proposal),
        "research_question": proposal["research_question"],
        "hypothesis": proposal["hypothesis"],
        "experiment_type": "threshold_calibration",
        "objective": {
            "primary_metric": "macro_f1_evaluable",
            "secondary_metrics": [
                "micro_f1",
                "micro_precision",
                "micro_recall",
                "macro_auprc",
                "hierarchical_f1"
            ],
            "selection_rule": (
                "Select the strategy using Benchmark A assessment "
                "macro_f1_evaluable. Benchmark B is supporting evidence "
                "and cannot override Benchmark A. If Benchmark A scores "
                "are tied within the configured tolerance, prefer the "
                "global threshold strategy."
            )
        },
        "data_policy": {
            "permitted_data_split": "validation",
            "training_split": "not_used_for_threshold_selection",
            "official_test_split": "prohibited_for_selection",
            "test_metrics_access": False,
            "label_vocabulary_changes": False,
        },
        "evaluation_protocol": {
            "prediction_source": "existing_trained_checkpoint",
            "prediction_generation": (
                "Use the same verified prediction-generation "
                "procedure for every threshold strategy."
            ),
            "candidate_strategies": [
                "global_threshold",
                "per_label_threshold_with_global_fallback",
            ],
            "threshold_grid": {
                "minimum": 0.05,
                "maximum": 0.95,
                "step": 0.05,
            },
            "per_label_threshold_policy": {
                "minimum_positive_support": 20,
                "insufficient_support_action": (
                    "Use the selected global threshold for that label."
                ),
                "status": "provisional_configurable_default",
            },
            "selection_procedure": [
                (
                    "Partition the underlying validation observations once, "
                    "before applying benchmark masks, using a deterministic "
                    "80/20 calibration and assessment split."
                ),
                (
                    "Record the random seed, partition indices, and split "
                    "configuration to ensure reproducibility."
                ),
                (
                    "Derive benchmark A and benchmark B masks independently "
                    "within both subsets, preserving their existing definitions."
                ),
                (
                    "Ensure no underlying validation observation occurs in "
                    "both calibration and assessment subsets."
                ),
                (
                    "Fit global and per-label threshold candidates using only "
                    "the calibration subset of each benchmark."
                ),
                (
                    "Evaluate both candidate strategies on the corresponding "
                    "assessment subset using the verified application evaluator."
                ),
                (
                    "Select the strategy using benchmark A's assessment "
                    "macro_f1_evaluable as the primary selection metric. "
                    "Use predefined secondary metrics and benchmark B results "
                    "as supporting evidence."
                ),
                (
                    "After strategy selection, fit separate final threshold "
                    "configurations for benchmark A and benchmark B using "
                    "all permitted validation observations."
                ),
                (
                    "Freeze and record both final configurations before any "
                    "official test evaluation."
                ),
            ],
            "metric_implementation": (
                "Use the verified existing evaluation implementation; "
                "do not introduce a different metric implementation "
                "within this experiment."
            ),
        },
        "parameter_space": {
            "global_threshold": {
                "minimum": 0.05,
                "maximum": 0.95,
                "step": 0.05,
            },
            "per_label_threshold": {
                "enabled": True,
                "minimum_positive_support": 20,
                "fallback": "selected_global_threshold",
                "configurable": True,
            },
            "selection_metric": {
                "value": "macro_f1_evaluable",
                "configurable_before_execution": False,
            },
        },
        "controlled_variables": deepcopy(
            proposal["controlled_variables"]
        ),
        "acceptance_criteria": deepcopy(
            proposal["acceptance_criteria"]
        ),
        "required_outputs": [
            "threshold_experiment_record.json",
            "validation_threshold_comparison.json",
            "selected_threshold_configuration.json",
            "validation_metric_summary.json",
        ],
        "resource_requirements": {
            "model_training_required": False,
            "checkpoint_inference_required": True,
            "checkpoint_modification_allowed": False,
            "maximum_memory_gb": 6,
            "maximum_runtime_minutes": 60,
            "maximum_epochs": None,
            "limits_must_be_configured_before_execution": True,
        },
        "safety": {
            "official_test_set_access": False,
            "baseline_checkpoint_overwritten": False,
            "original_dataset_modified": False,
            "original_pipeline_modified": False,
            "checkpoint_weights_modified": False,
            "label_vocabulary_modified": False,
            "baseline_artifacts_overwritten": False,
           "dataset_files_modified": False,
        },
        "scientific_review": {
            "status": "pending",
            "reviewer": None,
            "rationale": None,
            "approved_at": None,
        },
        "specification_status": "draft",
        "execution_status": "not_authorized",
    }


def _build_finetuning_specification(
    proposal: dict[str, Any],
    baseline_name: str,
    baseline_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Specify frozen versus partial encoder fine-tuning."""
    return {
        "specification_version": SPECIFICATION_VERSION,
        "experiment_id": proposal["experiment_id"],
        "title": proposal["title"],
        "baseline_name": baseline_name,
        "source_proposal": deepcopy(proposal),
        "research_question": proposal["research_question"],
        "hypothesis": proposal["hypothesis"],
        "experiment_type": "encoder_finetuning_comparison",
        "objective": {
            "primary_metric": "validation_macro_f1",
            "secondary_metrics": [
                "validation_micro_f1",
                "validation_macro_auprc",
                "training_duration",
                "peak_memory_gb",
            ],
            "selection_rule": (
                "Compare the frozen control and partial fine-tuning "
                "treatments using predefined validation metrics and "
                "resource constraints."
            ),
        },
        "data_policy": {
            "training_split": "train",
            "evaluation_split": "validation",
            "official_test_split": "prohibited_for_selection",
            "test_metrics_access": False,
            "identical_data_splits_required": True,
            "identical_label_vocabulary_required": True,
        },
        "evaluation_protocol": {
            "control": {
                "encoder_training_strategy": "fully_frozen",
            },
            "treatments": [
                {
                    "encoder_training_strategy": "partially_unfrozen",
                    "unfreeze_last_n_layers": 1,
                },
                {
                    "encoder_training_strategy": "partially_unfrozen",
                    "unfreeze_last_n_layers": 2,
                },
                {
                    "encoder_training_strategy": "partially_unfrozen",
                    "unfreeze_last_n_layers": 4,
                },
            ],
            "comparison_requirements": [
                (
                    "Use the same training, validation, and label "
                    "definitions for every comparison."
                ),
                (
                    "Use a reproducible initialization and random "
                    "seed policy."
                ),
                (
                    "Keep the prediction head architecture constant."
                ),
                (
                    "Record encoder and head learning rates separately."
                ),
                (
                    "Record training duration and peak memory usage."
                ),
                (
                    "Compare all treatments against the frozen control."
                ),
            ],
            "architecture_preflight": [
                (
                    "Determine the actual encoder layer structure "
                    "before selecting an unfreezing configuration."
                ),
                (
                    "Reject configurations that request more layers "
                    "than the encoder contains."
                ),
                (
                    "Verify that the training implementation supports "
                    "selective encoder-layer unfreezing."
                ),
            ],
        },
        "parameter_space": {
            "unfreeze_last_n_layers": {
                "candidate_values": [1, 2, 4],
                "requires_architecture_preflight": True,
            },
            "encoder_learning_rate": {
                "candidate_values": [
                    0.000001,
                    0.000003,
                    0.00001,
                ],
                "status": "provisional_search_space",
            },
            "prediction_head_learning_rate": {
                "baseline_reference": 0.0001,
                "status": "provisional_fixed_value",
            },
            "maximum_epochs": {
                "value": None,
                "must_be_configured_before_execution": True,
            },
            "random_seed": {
                "baseline_reference": baseline_metadata.get(
                    "random_seed"
                ),
                "must_be_explicitly_recorded": True,
            },
        },
        "controlled_variables": deepcopy(
            proposal["controlled_variables"]
        ),
        "acceptance_criteria": deepcopy(
            proposal["acceptance_criteria"]
        ),
        "stopping_rules": {
            "maximum_epochs": None,
            "early_stopping_patience": None,
            "non_finite_loss": "stop_run",
            "memory_limit_exceeded": "stop_run",
            "validation_failure": "stop_run",
            "limits_require_operator_configuration": True,
        },
        "required_outputs": [
            "experiment_record.json",
            "training_history.csv",
            "validation_metric_summary.json",
            "resource_usage.json",
            "experiment_checkpoint.pt",
        ],
        "resource_requirements": {
            "target_device": "MPS",
            "maximum_memory_gb": None,
            "maximum_runtime_minutes": None,
            "maximum_batch_size": None,
            "gradient_accumulation_steps": None,
            "maximum_sequence_length": baseline_metadata.get(
                "max_sequence_length"
            ),
            "limits_must_be_configured_before_execution": True,
            "resource_measurement_required": True,
        },
        "artifact_policy": {
            "baseline_checkpoint_read_only": True,
            "new_experiment_output_directory_required": True,
            "overwrite_existing_experiment": False,
            "checkpoint_selection_split": "validation",
            "official_test_set_used_for_checkpoint_selection": False,
        },
        "scientific_review": {
            "status": "pending",
            "reviewer": None,
            "rationale": None,
            "approved_at": None
        },
        "safety": {
            "official_test_set_access": False,
            "baseline_checkpoint_overwritten": False,
            "original_dataset_modified": False,
            "original_pipeline_modified": False,
            "checkpoint_weights_modified": False,
            "label_vocabulary_modified": False,
            "baseline_artifacts_overwritten": False,
            "dataset_files_modified": False,
        },
        "validation_benchmarks": {
            "benchmark_a": {
                "role": "primary",
                "threshold_configuration": "independent",
            },
            "benchmark_b": {
                "role": "secondary",
                "threshold_configuration": "independent",
            },
            "preserve_existing_definitions": True,
        },
        "resampling": {
            "method": "deterministic_row_level_holdout",
            "calibration_fraction": 0.80,
            "assessment_fraction": 0.20,
            "random_seed": 42,
            "partition_before_benchmark_masking": True,
            "shared_partition_across_benchmarks": True,
            "check_label_support": True,
            "insufficient_support_action": "reject_or_report_unreliable_comparison",
        },
        "specification_status": "draft",
        "execution_status": "not_authorized",
    }


def build_experiment_specifications(
    experiment_design: dict[str, Any],
) -> dict[str, Any]:
    """Convert experiment proposals into detailed specifications.

    The function is deterministic and planning-only. It does not read
    project files, inspect checkpoint weights, or execute experiments.
    """
    if not isinstance(experiment_design, dict):
        raise TypeError("experiment_design must be a dictionary")

    experiments = experiment_design.get("experiments")

    if not isinstance(experiments, list):
        raise ValueError(
            "experiment_design must contain an experiments list"
        )

    baseline_name = experiment_design.get("baseline_name", "unknown")
    if not isinstance(baseline_name, str) or not baseline_name.strip():
        raise ValueError("baseline_name must be a non-empty string")

    baseline_metadata = experiment_design.get(
        "baseline_metadata",
        {},
    )
    if not isinstance(baseline_metadata, dict):
        raise ValueError("baseline_metadata must be a dictionary")

    specifications: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for proposal in experiments:
        _validate_proposal(proposal)

        experiment_id = proposal["experiment_id"]

        if experiment_id in seen_ids:
            raise ValueError(
                f"Duplicate experiment ID: {experiment_id}"
            )

        seen_ids.add(experiment_id)

        if experiment_id == "RSI-EXP-001":
            specification = _build_threshold_specification(
                proposal,
                baseline_name,
            )

        elif experiment_id == "RSI-EXP-002":
            if baseline_metadata.get("encoder_frozen") is not True:
                raise ValueError(
                    "Partial fine-tuning specification requires "
                    "a baseline with encoder_frozen=True"
                )

            specification = _build_finetuning_specification(
                proposal,
                baseline_name,
                baseline_metadata,
            )

        else:
            raise ValueError(
                f"Unsupported experiment ID: {experiment_id}"
            )

        specifications.append(specification)

    specifications.sort(
        key=lambda item: item["experiment_id"]
    )

    return {
        "specification_version": SPECIFICATION_VERSION,
        "baseline_name": baseline_name,
        "specification_count": len(specifications),
        "specifications": specifications,
        "execution_authorized": False,
        "safety": deepcopy(SAFETY_REQUIREMENTS),
    }


def _is_positive_number(value: Any) -> bool:
    """Return True for finite positive numeric values, excluding booleans."""
    import math

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _resource_preflight(
    specification: dict[str, Any],
) -> dict[str, Any]:
    """Check whether required execution limits are explicitly configured."""
    resources = specification.get("resource_requirements", {})

    if not isinstance(resources, dict):
        return {
            "passed": False,
            "missing_fields": ["resource_requirements"],
            "invalid_fields": [],
        }

    experiment_type = specification.get("experiment_type")

    required_fields = [
        "maximum_memory_gb",
        "maximum_runtime_minutes",
    ]

    if experiment_type == "encoder_finetuning_comparison":
        required_fields.extend([
            "maximum_batch_size",
            "gradient_accumulation_steps",
            "maximum_sequence_length",
            "maximum_epochs",
        ])

    missing_fields = []
    invalid_fields = []

    for field in required_fields:
        value = resources.get(field)

        if value is None:
            missing_fields.append(field)
        elif not _is_positive_number(value):
            invalid_fields.append(field)

    return {
        "passed": not missing_fields and not invalid_fields,
        "missing_fields": missing_fields,
        "invalid_fields": invalid_fields,
    }


def _validate_one_specification(
    specification: Any,
) -> list[str]:
    """Return structural, consistency, and safety errors."""
    errors: list[str] = []

    if not isinstance(specification, dict):
        return ["Specification must be a dictionary"]

    required_fields = (
        "specification_version",
        "experiment_id",
        "title",
        "experiment_type",
        "data_policy",
        "evaluation_protocol",
        "parameter_space",
        "acceptance_criteria",
        "resource_requirements",
        "safety",
        "scientific_review",
        "specification_status",
        "execution_status",
    )

    for field in required_fields:
        if field not in specification:
            errors.append(f"Missing required field: {field}")

    if errors:
        return errors

    if specification["specification_version"] != SPECIFICATION_VERSION:
        errors.append("Unsupported specification version")

    if specification["execution_status"] != "not_authorized":
        errors.append(
            "Execution status must remain 'not_authorized'"
        )

    if specification["specification_status"] != "draft":
        errors.append(
            "Specification status must remain 'draft' until reviewed"
        )

    data_policy = specification["data_policy"]
    evaluation = specification["evaluation_protocol"]
    parameter_space = specification["parameter_space"]
    safety = specification["safety"]
    resources = specification["resource_requirements"]
    review = specification["scientific_review"]

    for name, value in (
        ("data_policy", data_policy),
        ("evaluation_protocol", evaluation),
        ("parameter_space", parameter_space),
        ("safety", safety),
        ("resource_requirements", resources),
        ("scientific_review", review),
    ):
        if not isinstance(value, dict):
            errors.append(f"{name} must be a dictionary")

    if errors:
        return errors

    if data_policy.get("test_metrics_access") is not False:
        errors.append(
            "Official test metrics must not be accessed for selection"
        )

    if (
        data_policy.get("official_test_split")
        != "prohibited_for_selection"
    ):
        errors.append(
            "Official test split must be prohibited for selection"
        )

    forbidden_safety_values = (
        "official_test_set_access",
        "baseline_checkpoint_overwritten",
        "original_dataset_modified",
        "original_pipeline_modified",
    )

    for key in forbidden_safety_values:
        if safety.get(key) is not False:
            errors.append(
                f"Safety requirement violated: {key}"
            )

    if specification["experiment_type"] == "threshold_calibration":
        if data_policy.get("permitted_data_split") != "validation":
            errors.append(
                "Threshold calibration must use validation data only"
            )

        grid = parameter_space.get("global_threshold")

        if not isinstance(grid, dict):
            errors.append(
                "global_threshold must be a dictionary"
            )
        else:
            minimum = grid.get("minimum")
            maximum = grid.get("maximum")
            step = grid.get("step")

            if not all(
                _is_positive_number(value)
                for value in (minimum, maximum, step)
            ):
                errors.append(
                    "Threshold grid values must be finite positive numbers"
                )
            elif not (
                0 < minimum < maximum < 1
                and step < maximum - minimum
            ):
                errors.append(
                    "Threshold grid must satisfy "
                    "0 < minimum < maximum < 1 and "
                    "0 < step < maximum - minimum"
                )

        if evaluation.get("candidate_strategies") != [
            "global_threshold",
            "per_label_threshold_with_global_fallback",
        ]:
            errors.append(
                "Threshold calibration strategies are missing "
                "or inconsistent"
            )

        per_label = parameter_space.get("per_label_threshold")

        if not isinstance(per_label, dict):
            errors.append(
                "per_label_threshold must be a dictionary"
            )
        elif (
            per_label.get("enabled") is True
            and (
                not _is_positive_number(
                    per_label.get("minimum_positive_support")
                )
                or per_label.get("fallback")
                != "selected_global_threshold"
            )
        ):
            errors.append(
                "Per-label thresholds require positive support "
                "and a global-threshold fallback"
            )

    elif specification["experiment_type"] == "encoder_finetuning_comparison":
        artifact_policy = specification.get("artifact_policy")

        if not isinstance(artifact_policy, dict):
            errors.append("artifact_policy must be a dictionary")
        else:
            if artifact_policy.get("baseline_checkpoint_read_only") is not True:
                errors.append(
                    "The baseline checkpoint must remain read-only"
                )

            if artifact_policy.get(
                "new_experiment_output_directory_required"
            ) is not True:
                errors.append(
                    "A separate experiment output directory is required"
                )

        control = evaluation.get("control")
        treatments = evaluation.get("treatments")

        if not isinstance(control, dict):
            errors.append(
                "Fine-tuning requires a frozen control configuration"
            )
        elif control.get("encoder_training_strategy") != "fully_frozen":
            errors.append(
                "Fine-tuning control must use a fully frozen encoder"
            )

        if not isinstance(treatments, list) or not treatments:
            errors.append(
                "Fine-tuning requires at least one treatment"
            )
        else:
            for index, treatment in enumerate(treatments):
                if not isinstance(treatment, dict):
                    errors.append(
                        f"Treatment {index + 1} must be a dictionary"
                    )
                    continue

                if treatment.get(
                    "encoder_training_strategy"
                ) != "partially_unfrozen":
                    errors.append(
                        f"Treatment {index + 1} must use "
                        "partially_unfrozen strategy"
                    )

                layers = treatment.get("unfreeze_last_n_layers")

                if (
                    not isinstance(layers, int)
                    or isinstance(layers, bool)
                    or layers <= 0
                ):
                    errors.append(
                        f"Treatment {index + 1} has an invalid "
                        "unfreeze layer count"
                    )

        if not evaluation.get("architecture_preflight"):
            errors.append(
                "Fine-tuning requires architecture preflight checks"
            )

        if resources.get("target_device") != "MPS":
            errors.append(
                "Fine-tuning target device must be explicitly configured"
            )

    else:
        errors.append(
            "Unsupported experiment type: "
            f"{specification['experiment_type']}"
        )

    if not isinstance(
        specification["acceptance_criteria"],
        list,
    ) or not specification["acceptance_criteria"]:
        errors.append(
            "acceptance_criteria must be a non-empty list"
        )

    if (
        resources.get(
            "limits_must_be_configured_before_execution"
        ) is not True
    ):
        errors.append(
            "Resource limits must be configured before execution"
        )

    if not isinstance(review, dict):
        errors.append(
            "scientific_review must be a dictionary"
        )
    elif review.get("status") not in ("pending", "approved", "rejected"):
        errors.append(
            "Scientific review status must be pending, approved, "
            "or rejected"
        )
    elif review.get("status") == "approved":
        if not all(
            isinstance(review.get(field), str)
            and review[field].strip()
            for field in ("reviewer", "rationale", "approved_at")
        ):
            errors.append(
                "Scientific approval requires reviewer, rationale, "
                "and approval timestamp"
            )

    return errors




def validate_experiment_specifications(
    specification_report: dict[str, Any],
) -> dict[str, Any]:
    """Validate specifications without authorizing execution.

    Structural validity, resource readiness, and scientific approval
    are reported separately.
    """
    if not isinstance(specification_report, dict):
        raise TypeError(
            "specification_report must be a dictionary"
        )

    specifications = specification_report.get("specifications")

    if not isinstance(specifications, list):
        raise ValueError(
            "specification_report must contain a specifications list"
        )

    errors: list[str] = []
    seen_ids: set[str] = set()
    resource_reports: list[dict[str, Any]] = []
    review_statuses: list[str] = []

    for index, specification in enumerate(specifications):
        item_errors = _validate_one_specification(specification)

        if isinstance(specification, dict):
            experiment_id = specification.get("experiment_id")

            if isinstance(experiment_id, str):
                if experiment_id in seen_ids:
                    item_errors.append(
                        f"Duplicate experiment ID: {experiment_id}"
                    )
                seen_ids.add(experiment_id)

            resource_reports.append(
                _resource_preflight(specification)
            )

            review = specification.get("scientific_review", {})

            if isinstance(review, dict):
                review_statuses.append(
                    review.get("status", "pending")
                )
            else:
                review_statuses.append("invalid")
        else:
            resource_reports.append({
                "passed": False,
                "missing_fields": [],
                "invalid_fields": [],
            })
            review_statuses.append("invalid")

        errors.extend(
            f"Specification {index + 1}: {error}"
            for error in item_errors
        )

    report_safety = specification_report.get("safety")

    if not isinstance(report_safety, dict):
        errors.append("Top-level safety declaration is missing")
    else:
        for key, expected_value in SAFETY_REQUIREMENTS.items():
            if report_safety.get(key) is not expected_value:
                errors.append(
                    f"Top-level safety requirement violated: {key}"
                )

    if specification_report.get("execution_authorized") is not False:
        errors.append(
            "The specification report must not authorize execution"
        )

    structurally_valid = len(errors) == 0

    resource_preflight_passed = (
        len(resource_reports) == len(specifications)
        and all(item["passed"] for item in resource_reports)
    )

    scientific_review_approved = (
        len(review_statuses) == len(specifications)
        and all(status == "approved" for status in review_statuses)
    )

    approval_eligible = (
        structurally_valid
        and resource_preflight_passed
        and scientific_review_approved
    )

    return {
        "validation_version": "1.1",
        "valid": structurally_valid,
        "specification_count": len(specifications),
        "validated_count": (
            len(specifications) if structurally_valid else 0
        ),
        "errors": errors,
        "resource_preflight_passed": resource_preflight_passed,
        "resource_reports": resource_reports,
        "scientific_review_approved": scientific_review_approved,
        "approval_eligible": approval_eligible,
        "execution_authorized": False,
    }

