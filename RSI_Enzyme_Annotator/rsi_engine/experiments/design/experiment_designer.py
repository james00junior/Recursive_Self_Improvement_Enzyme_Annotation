
"""Planning-only experiment design for RSI-Enzyme.

Consumes a consolidated research report and produces structured,
testable experiment proposals.

This module does not execute experiments, train models, load checkpoints,
modify datasets, or modify project files.
"""

from __future__ import annotations

from typing import Any


DESIGN_VERSION = "1.1"

'''
functions from v1.0

def _finding_text(finding: Any) -> str:
    """Convert a finding into searchable descriptive text."""
    if isinstance(finding, dict):
        parts = (
            finding.get("code", ""),
            finding.get("type", ""),
            finding.get("category", ""),
            finding.get("severity", ""),
            finding.get("message", ""),
            finding.get("description", ""),
            finding.get("reason", ""),
        )
        return " ".join(str(part) for part in parts if part).lower()

    return str(finding).lower()


def _collect_findings(report: dict[str, Any]) -> list[str]:
    """Collect findings from the existing research report components."""
    findings: list[str] = []

    component_paths = (
        ("baseline_inspection", "findings"),
        ("evidence_inspection", "findings"),
        ("scientific_audit", "findings"),
    )

    for component_name, findings_key in component_paths:
        component = report.get(component_name, {})
        if not isinstance(component, dict):
            continue

        component_findings = component.get(findings_key, [])
        if not isinstance(component_findings, list):
            continue

        findings.extend(
            _finding_text(finding)
            for finding in component_findings
        )

    return findings
'''

def _get_baseline_metadata(
    report: dict[str, Any],
) -> dict[str, Any]:
    """Extract non-test baseline metadata."""
    baseline = report.get("baseline_inspection", {})

    if not isinstance(baseline, dict):
        baseline = {}

    model = baseline.get("model", {})
    configuration = baseline.get("configuration", {})

    if not isinstance(model, dict):
        model = {}

    if not isinstance(configuration, dict):
        configuration = {}

    return {
        "baseline_name": report.get("baseline_name", "unknown"),
        "encoder": model.get(
            "encoder",
            configuration.get("model_name", "unknown"),
        ),
        "encoder_frozen": model.get(
            "encoder_frozen",
            configuration.get("freeze_encoder"),
        ),
        "configured_epochs": configuration.get("epochs"),
        "max_sequence_length": configuration.get("max_length"),
        "random_seed": configuration.get("seed"),
    }


def _proposal(
    *,
    experiment_id: str,
    title: str,
    research_question: str,
    hypothesis: str,
    rationale: str,
    independent_variables: list[str],
    controlled_variables: list[str],
    procedure: list[str],
    metrics: list[str],
    acceptance_criteria: list[str],
    constraints: list[str],
    priority: int,
    feasibility: str,
    expected_information_gain: str,
    dependencies: list[str] | None = None,
) -> dict[str, Any]:
    """Create a consistently structured experiment proposal."""
    return {
        "experiment_id": experiment_id,
        "title": title,
        "research_question": research_question,
        "hypothesis": hypothesis,
        "scientific_rationale": rationale,
        "independent_variables": independent_variables,
        "controlled_variables": controlled_variables,
        "procedure": procedure,
        "evaluation_metrics": metrics,
        "acceptance_criteria": acceptance_criteria,
        "constraints": constraints,
        "priority": priority,
        "feasibility": feasibility,
        "expected_information_gain": expected_information_gain,
        "dependencies": dependencies or [],
        "execution_status": "proposed",
    }


def build_experiment_design(
    research_report: dict[str, Any],
) -> dict[str, Any]:
    """Build experiment proposals from a consolidated research report.

    The function is deterministic and planning-only. It does not access
    checkpoint weights, test metrics, datasets, or training functions.
    """
    if not isinstance(research_report, dict):
        raise TypeError("research_report must be a dictionary")

    required_components = (
        "baseline_inspection",
        "evidence_inspection",
        "scientific_audit",
    )

    missing = [
        component
        for component in required_components
        if component not in research_report
    ]

    if missing:
        raise ValueError(
            "Research report is missing required components: "
            + ", ".join(missing)
        )

    metadata = _get_baseline_metadata(research_report)
    has_frozen_encoder = metadata["encoder_frozen"] is True

    proposals: list[dict[str, Any]] = []



    # Proposal 2: calibrate prediction thresholds on validation data only.
    proposals.append(
        _proposal(
            experiment_id="RSI-EXP-001",
            title="Validation-only prediction-threshold calibration",
            research_question=(
                "Can a validation-selected prediction threshold improve "
                "the precision-recall balance without using official "
                "test-set information?"
            ),
            hypothesis=(
                "A threshold selected using validation predictions "
                "will provide a more appropriate precision-recall "
                "trade-off than an arbitrary fixed threshold."
            ),
            rationale=(
                "A fixed threshold of 0.5 is a modelling choice, not "
                "a universally optimal decision boundary. Threshold "
                "selection should be evaluated using validation data "
                "and then frozen before final test evaluation."
            ),
            independent_variables=[
                "Global prediction threshold",
                "Per-label prediction thresholds, as a separate strategy",
            ],
            controlled_variables=[
                "Trained model checkpoint",
                "Label vocabulary",
                "Validation split",
                "Prediction generation procedure",
                "Metric implementation",
            ],
            procedure=[
                "Generate predictions on the validation split.",
                "Evaluate a predefined threshold grid.",
                "Compare global and per-label threshold strategies.",
                "Select the strategy using predefined validation metrics.",
                "Freeze the selected thresholds before any official test evaluation.",
            ],
            metrics=[
                "Validation macro F1",
                "Validation micro F1",
                "Validation precision",
                "Validation recall",
                "Validation macro AUPRC",
            ],
            acceptance_criteria=[
                "Threshold selection uses validation data only.",
                "The selection metric is specified before evaluation.",
                "The selected threshold is recorded and frozen.",
                "The official test set is not used for threshold selection.",
            ],
            constraints=[
                "Never tune thresholds using official test metrics.",
                "Do not modify model weights.",
                "Do not modify the label vocabulary.",
                "Prevent per-label thresholds from being fitted on insufficient validation support.",
            ],
            priority=1,
            feasibility="high",
            expected_information_gain=(
                "Determines whether the current decision threshold "
                "is contributing to an unsuitable precision-recall trade-off."
            ),
            dependencies=[
                "A valid trained checkpoint",
                "Validation prediction generation",
                "A verified validation evaluation implementation",
            ],
        )
    )

    # Proposal 3: investigate the effect of encoder fine-tuning.
    if has_frozen_encoder:
        proposals.append(
            _proposal(
                experiment_id="RSI-EXP-002",
                title="Frozen versus partial encoder fine-tuning",
                research_question=(
                    "Does selectively fine-tuning upper encoder layers "
                    "improve enzyme annotation compared with frozen "
                    "Ankh representations?"
                ),
                hypothesis=(
                    "Fine-tuning a limited number of upper encoder "
                    "layers may improve task-specific representations "
                    "while requiring fewer resources than full "
                    "encoder fine-tuning."
                ),
                rationale=(
                    "The existing experiment uses a frozen encoder. "
                    "It therefore evaluates a frozen-feature CNN "
                    "approach rather than the effect of adapting "
                    "the encoder to the enzyme annotation task."
                ),
                independent_variables=[
                    "Encoder training strategy: frozen",
                    "Encoder training strategy: partially unfrozen",
                    "Number of unfrozen encoder layers",
                ],
                controlled_variables=[
                    "Dataset split",
                    "Label vocabulary",
                    "Prediction threshold selection procedure",
                    "CNN head architecture",
                    "Random seed",
                    "Evaluation implementation",
                ],
                procedure=[
                    "Establish a reproducible frozen-encoder control.",
                    "Define a limited set of encoder layers to unfreeze.",
                    "Use a lower encoder learning rate than the prediction head.",
                    "Monitor training and validation behaviour.",
                    "Compare strategies using validation metrics.",
                ],
                metrics=[
                    "Validation macro F1",
                    "Validation micro F1",
                    "Validation macro AUPRC",
                    "Training duration",
                    "Peak memory usage",
                ],
                acceptance_criteria=[
                    "The frozen and partially unfrozen experiments use identical data splits.",
                    "The comparison is based on validation metrics.",
                    "Resource usage is recorded.",
                    "The selected configuration is not chosen using official test results.",
                ],
                constraints=[
                    "Respect the available local memory budget.",
                    "Use smaller batches and gradient accumulation where necessary.",
                    "Keep the original frozen baseline unchanged.",
                    "Do not use the official test set for model selection.",
                ],
                priority=2,
                feasibility="moderate",
                expected_information_gain=(
                    "Establishes whether task-specific encoder adaptation "
                    "offers measurable validation improvements over "
                    "frozen representations."
                ),
                dependencies=[
                    "Verified training procedure",
                    "Reliable validation evaluation",
                    "Reproducible frozen-encoder control",
                ],
            )
        )

    proposals.sort(key=lambda item: item["priority"])

    return {
        "design_version": DESIGN_VERSION,
        "baseline_name": metadata["baseline_name"],
        "baseline_metadata": metadata,
        "research_status": research_report.get(
            "research_status",
            "unknown",
        ),
        "experiment_count": len(proposals),
        "experiments": proposals,
        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "datasets_modified": False,
            "project_files_modified": False,
            "official_test_metrics_used_for_selection": False,
        },
    }


def format_experiment_design(
    design: dict[str, Any],
) -> str:
    """Format experiment proposals as a readable research report."""
    if not isinstance(design, dict):
        raise TypeError("design must be a dictionary")

    lines = [
        "RSI-ENZYME EXPERIMENT DESIGN",
        "=" * 70,
        "",
        f"Baseline: {design.get('baseline_name', 'unknown')}",
        f"Experiments proposed: {design.get('experiment_count', 0)}",
        "",
        "EXPERIMENT PROPOSALS",
        "-" * 70,
    ]

    for index, experiment in enumerate(
        design.get("experiments", []),
        start=1,
    ):
        lines.extend([
            "",
            f"{index}. {experiment['title']}",
            f"   ID: {experiment['experiment_id']}",
            f"   Priority: {experiment['priority']}",
            f"   Feasibility: {experiment['feasibility']}",
            f"   Status: {experiment['execution_status']}",
            "",
            "   Research question:",
            f"   {experiment['research_question']}",
            "",
            "   Hypothesis:",
            f"   {experiment['hypothesis']}",
            "",
            "   Scientific rationale:",
            f"   {experiment['scientific_rationale']}",
            "",
            "   Independent variables:",
        ])

        lines.extend(
            f"   - {item}"
            for item in experiment["independent_variables"]
        )

        lines.append("   Controlled variables:")

        lines.extend(
            f"   - {item}"
            for item in experiment["controlled_variables"]
        )

        lines.append("   Procedure:")

        lines.extend(
            f"   - {item}"
            for item in experiment["procedure"]
        )

        lines.append("   Evaluation metrics:")

        lines.extend(
            f"   - {item}"
            for item in experiment["evaluation_metrics"]
        )

        lines.append("   Acceptance criteria:")

        lines.extend(
            f"   - {item}"
            for item in experiment["acceptance_criteria"]
        )

        lines.append("   Constraints:")

        lines.extend(
            f"   - {item}"
            for item in experiment["constraints"]
        )

    safety = design.get("safety", {})

    lines.extend([
        "",
        "SAFETY",
        "-" * 70,
        f"Checkpoint weights loaded: {safety.get('checkpoint_weights_loaded')}",
        f"Training executed: {safety.get('training_executed')}",
        f"Datasets modified: {safety.get('datasets_modified')}",
        f"Project files modified: {safety.get('project_files_modified')}",
        (
            "Official test metrics used for selection: "
            f"{safety.get('official_test_metrics_used_for_selection')}"
        ),
    ])

    return "\n".join(lines)
