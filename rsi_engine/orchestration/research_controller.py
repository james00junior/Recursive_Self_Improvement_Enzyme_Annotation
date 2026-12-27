
"""Read-only research controller for the RSI-Enzyme intelligence engine.

Coordinates system inventory, baseline inspection, evidence inspection,
and scientific auditing into one consolidated research report.

It does not execute training, load model weights, or modify project files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rsi_engine.inspection.system_inventory import (
    build_system_inventory,
)

from rsi_engine.inspection.baseline_inspector import (
    build_baseline_inspection,
    format_baseline_inspection,
)

from rsi_engine.inspection.evidence_inspector import (
    build_evidence_inspection,
    format_evidence_inspection,
)

from rsi_engine.inspection.scientific_auditor import (
    build_scientific_audit,
    format_scientific_audit,
)

from rsi_engine.experiments.design.experiment_designer import (
    build_experiment_design,
    format_experiment_design,
)

from rsi_engine.experiments.specification.experiment_specification import (
    build_experiment_specifications,
    validate_experiment_specifications,
)


def build_research_report(
    project_root: str | Path,
    baseline_name: str = "ankh_base_cnn_frozen_baseline",
) -> dict[str, Any]:
    """Coordinate all RSI-Enzyme inspection and audit components."""

    root = Path(project_root).expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(
            f"Invalid project root: {root}"
        )

    # 1. Discover project resources and saved artefacts.
    inventory = build_system_inventory(
        project_root=root,
    )

    # 2. Inspect the selected baseline.
    baseline = build_baseline_inspection(
        project_root=root,
        baseline_name=baseline_name,
    )

    # 3. Inspect experimental evidence and provenance.
    evidence = build_evidence_inspection(
        project_root=root,
        baseline_name=baseline_name,
    )

    # 4. Audit scientific consistency and limitations.
    scientific_audit = build_scientific_audit(
        baseline_report=baseline,
        evidence_report=evidence,
    )

    return {
        "research_report_version": 1,
        "project_root": str(root),
        "baseline_name": baseline_name,

        "system_inventory": inventory,
        "baseline_inspection": baseline,
        "evidence_inspection": evidence,
        "scientific_audit": scientific_audit,

        "research_status": scientific_audit["audit_status"],

        "component_status": {
            "system_inventory": "completed",
            "baseline_inspector": "completed",
            "evidence_inspector": "completed",
            "scientific_auditor": "completed",
        },

        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "project_files_modified": False,
        },
    }


def format_research_report(
    report: dict[str, Any],
) -> str:
    """Format the consolidated research report."""

    inventory = report["system_inventory"]
    baseline = report["baseline_inspection"]
    evidence = report["evidence_inspection"]
    audit = report["scientific_audit"]

    lines = [
        "RSI-ENZYME RESEARCH SYSTEM REPORT",
        "=" * 70,
        f"Project root: {report['project_root']}",
        f"Baseline: {report['baseline_name']}",
        f"Research status: {report['research_status']}",
        "",
        "COMPONENT EXECUTION",
        "-" * 70,
    ]

    for component, status in report["component_status"].items():
        lines.append(f"{component}: {status}")

    lines.extend([
        "",
        "SYSTEM INVENTORY",
        "-" * 70,
        f"Source files inspected: "
        f"{len(inventory['source_files'])}",
        f"Project directories inspected: "
        f"{len(inventory['directories'])}",
        f"Output candidates detected: "
        f"{len(inventory['output_candidates'])}",
        "",
        "BASELINE INSPECTION",
        "-" * 70,
        f"Model: {baseline['model']['model_name']}",
        f"Encoder frozen: {baseline['model']['encoder_frozen']}",
        f"Recorded epochs: "
        f"{baseline['training_history']['epochs_recorded']}",
        "",
        "EVIDENCE INSPECTION",
        "-" * 70,
        f"Evidence status: {evidence['evidence_status']}",
        f"Evidence findings: {len(evidence['findings'])}",
        "",
        "SCIENTIFIC AUDIT",
        "-" * 70,
        f"Audit status: {audit['audit_status']}",
        f"High-severity findings: "
        f"{audit['finding_counts']['high']}",
        f"Medium-severity findings: "
        f"{audit['finding_counts']['medium']}",
        f"Informational findings: "
        f"{audit['finding_counts']['informational']}",
        "",
        "SCIENTIFIC FINDINGS",
        "-" * 70,
    ])

    if audit["findings"]:

        for index, finding in enumerate(
            audit["findings"],
            start=1,
        ):
            lines.append(
                f"{index}. [{finding['severity'].upper()}] "
                f"{finding['category']}: "
                f"{finding['message']}"
            )

    else:
        lines.append("No scientific audit findings detected.")

    lines.extend([
        "",
        "SAFETY",
        "-" * 70,
        "Checkpoint weights loaded: No",
        "Training executed: No",
        "Project files modified: No",
        "",
        "DETAILED COMPONENT REPORTS",
        "-" * 70,
        "",
        format_baseline_inspection(baseline),
        "",
        format_evidence_inspection(evidence),
        "",
        format_scientific_audit(audit),
    ])

    return "\n".join(lines)



def build_research_design(
    project_root: str | Path,
    baseline_name: str = "ankh_base_cnn_frozen_baseline",
) -> dict[str, Any]:
    """Build and validate a complete research planning report.

    This function is planning-only. It does not execute experiments,
    load checkpoint weights, or modify project files.
    """

    # 1. Inspect the research system.
    research_report = build_research_report(
        project_root=project_root,
        baseline_name=baseline_name,
    )

    # 2. Generate experiment proposals.
    experiment_design = build_experiment_design(
        research_report,
    )

    # 3. Convert proposals into detailed specifications.
    specification_report = build_experiment_specifications(
        experiment_design,
    )

    # 4. Validate experiment specifications.
    specification_validation = validate_experiment_specifications(
        specification_report,
    )

    # 5. Determine planning readiness.
    planning_status = (
        "valid"
        if specification_validation["valid"]
        else "requires_attention"
    )

    return {
        "research_report": research_report,
        "experiment_design": experiment_design,
        "experiment_specifications": specification_report,
        "specification_validation": specification_validation,

        "design_status": "completed",
        "planning_status": planning_status,

        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "datasets_modified": False,
            "project_files_modified": False,
            "official_test_metrics_used_for_selection": False,
            "baseline_checkpoint_overwritten": False,
            "original_pipeline_modified": False,
            "experiments_executed": False,
            "execution_authorized": False,
        },
    }


def format_research_design(
    design_report: dict[str, Any],
) -> str:
    """Format the complete research planning report."""

    if not isinstance(design_report, dict):
        raise TypeError("design_report must be a dictionary")

    research_report = design_report.get("research_report")
    experiment_design = design_report.get("experiment_design")
    specification_report = design_report.get(
        "experiment_specifications"
    )
    validation = design_report.get("specification_validation")

    if not isinstance(research_report, dict):
        raise ValueError("Missing or invalid research_report")

    if not isinstance(experiment_design, dict):
        raise ValueError("Missing or invalid experiment_design")

    if not isinstance(specification_report, dict):
        raise ValueError("Missing or invalid experiment_specifications")

    if not isinstance(validation, dict):
        raise ValueError("Missing or invalid specification_validation")

    lines = [
        format_research_report(research_report),
        "",
        "",
        format_experiment_design(experiment_design),
        "",
        "",
        "EXPERIMENT SPECIFICATION REPORT",
        "=" * 70,
        f"Specifications generated: "
        f"{specification_report.get('specification_count', 0)}",
        f"Specification validation: {validation.get('valid')}",
        f"Resource preflight passed: "
        f"{validation.get('resource_preflight_passed')}",
        f"Scientific review approved: "
        f"{validation.get('scientific_review_approved')}",
        f"Approval eligible: {validation.get('approval_eligible')}",
        "",
        "INDIVIDUAL SPECIFICATIONS",
        "-" * 70,
    ]

    for specification in specification_report.get(
        "specifications", []
    ):
        lines.extend([
            f"Experiment: {specification.get('experiment_id')}",
            f"Title: {specification.get('title')}",
            f"Specification status: "
            f"{specification.get('specification_status')}",
            f"Execution status: "
            f"{specification.get('execution_status')}",
            "",
        ])

    lines.extend([
        "VALIDATION ERRORS",
        "-" * 70,
    ])

    errors = validation.get("errors", [])

    if errors:
        for error in errors:
            lines.append(f"- {error}")
    else:
        lines.append("No specification validation errors.")

    lines.extend([
        "",
        "COMBINED RESEARCH PLANNING SAFETY",
        "=" * 70,
        f"Design status: {design_report.get('design_status')}",
        f"Planning status: {design_report.get('planning_status')}",
    ])

    for key, value in design_report.get("safety", {}).items():
        lines.append(f"{key}: {value}")

    return "\n".join(lines)
