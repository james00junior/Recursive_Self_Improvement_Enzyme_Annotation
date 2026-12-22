
"""Read-only research controller for the RSI-Enzyme intelligence engine.

Coordinates system inventory, baseline inspection, evidence inspection,
and scientific auditing into one consolidated research report.

It does not execute training, load model weights, or modify project files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .system_inventory import (
    build_system_inventory,
)

from .baseline_inspector import (
    build_baseline_inspection,
    format_baseline_inspection,
)

from .evidence_inspector import (
    build_evidence_inspection,
    format_evidence_inspection,
)

from .scientific_auditor import (
    build_scientific_audit,
    format_scientific_audit,
)

from .experiment_designer import (
    build_experiment_design,
    format_experiment_design,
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
    """Build a consolidated research report and experiment design.

    This function is planning-only. It does not execute experiments,
    load checkpoint weights, or modify project files.
    """

    research_report = build_research_report(
        project_root=project_root,
        baseline_name=baseline_name,
    )

    experiment_design = build_experiment_design(
        research_report,
    )

    return {
        "research_report": research_report,
        "experiment_design": experiment_design,
        "design_status": "completed",
        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "datasets_modified": False,
            "project_files_modified": False,
            "official_test_metrics_used_for_selection": False,
        },
    }


def format_research_design(
    design_report: dict[str, Any],
) -> str:
    """Format the combined research and experiment-design report."""

    if not isinstance(design_report, dict):
        raise TypeError("design_report must be a dictionary")

    research_report = design_report.get("research_report")
    experiment_design = design_report.get("experiment_design")

    if not isinstance(research_report, dict):
        raise ValueError("Missing or invalid research_report")

    if not isinstance(experiment_design, dict):
        raise ValueError("Missing or invalid experiment_design")

    lines = [
        format_research_report(research_report),
        "",
        "",
        format_experiment_design(experiment_design),
        "",
        "",
        "COMBINED RESEARCH DESIGN SAFETY",
        "=" * 70,
        f"Design status: {design_report.get('design_status')}",
    ]

    safety = design_report.get("safety", {})

    for key, value in safety.items():
        lines.append(f"{key}: {value}")

    return "\n".join(lines)
