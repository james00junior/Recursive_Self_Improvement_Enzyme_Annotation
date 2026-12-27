
"""Read-only scientific audit of RSI-Enzyme baseline evidence.

This module evaluates the consistency, completeness, and scientific
interpretability of existing baseline inspection reports.

It does not execute training, load model weights, modify artefacts,
or independently establish predictive validity.
"""

from __future__ import annotations

import math

from typing import Any


def _finding(
    category: str,
    severity: str,
    message: str,
    evidence: Any = None,
) -> dict[str, Any]:
    """Create a structured scientific audit finding."""

    return {
        "category": category,
        "severity": severity,
        "message": message,
        "evidence": evidence,
    }


def _flatten_metrics(
    value: Any,
    prefix: str = "",
) -> dict[str, float]:
    """Flatten nested numeric metric dictionaries."""

    flattened = {}

    if not isinstance(value, dict):
        return flattened

    for key, item in value.items():

        name = f"{prefix}.{key}" if prefix else str(key)

        if isinstance(item, dict):
            flattened.update(
                _flatten_metrics(item, name)
            )

        elif (
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
        ):
            flattened[name] = float(item)

    return flattened


def _inspect_metric_ranges(
    metrics: dict[str, Any],
    location: str,
) -> list[dict[str, Any]]:
    """Check conventional bounded classification metrics."""

    findings = []

    bounded_terms = (
        "f1",
        "auprc",
        "precision",
        "recall",
        "accuracy",
        "specificity",
    )

    for name, value in _flatten_metrics(metrics).items():

        metric_name = name.lower()

        if any(term in metric_name for term in bounded_terms):

            if not 0.0 <= value <= 1.0:
                findings.append(
                    _finding(
                        category="metric_range",
                        severity="high",
                        message=(
                            f"{location}.{name} is outside "
                            "the expected [0, 1] range."
                        ),
                        evidence={"value": value},
                    )
                )

    return findings


def _compare_test_metrics(
    test_summary: dict[str, Any],
    experiment_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare shared official test metrics across saved reports."""

    summary_metrics = _flatten_metrics(
        test_summary.get("test_metrics", {})
    )

    recorded_metrics = _flatten_metrics(
        experiment_record.get("official_test_metrics", {})
    )

    findings = []

    shared_fields = (
        set(summary_metrics)
        & set(recorded_metrics)
    )

    for field in sorted(shared_fields):

        summary_value = summary_metrics[field]
        recorded_value = recorded_metrics[field]

        if not math.isclose(
            summary_value,
            recorded_value,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            findings.append(
                _finding(
                    category="test_metric_disagreement",
                    severity="high",
                    message=(
                        f"Official test metric '{field}' "
                        "differs between saved reports."
                    ),
                    evidence={
                        "test_summary": summary_value,
                        "experiment_record": recorded_value,
                    },
                )
            )

    return findings


def _inspect_training_design(
    baseline_report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Identify relevant limitations in the recorded training design."""

    findings = []

    model = baseline_report.get("model", {})

    if model.get("encoder_frozen") is True:
        findings.append(
            _finding(
                category="training_design",
                severity="informational",
                message=(
                    "The encoder was frozen. This experiment "
                    "represents a frozen-feature CNN baseline, "
                    "not full encoder fine-tuning."
                ),
                evidence={
                    "model_name": model.get("model_name"),
                    "encoder_frozen": True,
                },
            )
        )

    history = baseline_report.get(
        "training_history",
        {},
    )

    epochs_recorded = history.get("epochs_recorded")

    configured_epochs = baseline_report.get(
        "configuration",
        {},
    ).get("epochs")

    if (
        isinstance(configured_epochs, int)
        and not isinstance(configured_epochs, bool)
        and isinstance(epochs_recorded, int)
        and configured_epochs != epochs_recorded
    ):
        findings.append(
            _finding(
                category="training_completeness",
                severity="high",
                message=(
                    "The number of recorded training epochs "
                    "differs from the configured epoch count."
                ),
                evidence={
                    "configured_epochs": configured_epochs,
                    "recorded_epochs": epochs_recorded,
                },
            )
        )

    return findings


def _inspect_evidence_completeness(
    evidence_report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Identify missing or structurally incomplete evidence."""

    findings = []

    artifacts = evidence_report.get(
        "artifacts",
        {},
    )

    required_artifacts = (
        "checkpoint",
        "labels",
        "config",
        "training_history",
        "test_summary",
        "experiment_record",
    )

    for name in required_artifacts:

        artifact = artifacts.get(name, {})

        if not artifact.get("exists", False):
            findings.append(
                _finding(
                    category="evidence_completeness",
                    severity="high",
                    message=(
                        f"Required experiment artefact "
                        f"'{name}' is missing."
                    ),
                    evidence=artifact.get("path"),
                )
            )

    return findings


def _inspect_validation_interpretation(
    evidence_report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Prevent automated checks from being interpreted as model performance."""

    validation = evidence_report.get(
        "evaluation_evidence",
        {},
    ).get(
        "validation_test_report",
        {},
    )

    if not validation.get("available", False):
        return [
            _finding(
                category="validation_evidence",
                severity="medium",
                message=(
                    "No usable automated validation report "
                    "was available for inspection."
                ),
            )
        ]

    return [
        _finding(
            category="validation_interpretation",
            severity="informational",
            message=(
                "Automated validation results establish "
                "whether specified checks passed. They do not "
                "independently establish predictive performance "
                "or scientific validity."
            ),
            evidence={
                "total_tests": validation.get("total_tests"),
                "passed": validation.get("passed"),
                "failed": validation.get("failed"),
                "overall": validation.get("overall"),
            },
        )
    ]


def build_scientific_audit(
    baseline_report: dict[str, Any],
    evidence_report: dict[str, Any],
) -> dict[str, Any]:
    """Build a scientific audit from existing inspection reports."""

    if not isinstance(baseline_report, dict):
        raise TypeError(
            "baseline_report must be a dictionary."
        )

    if not isinstance(evidence_report, dict):
        raise TypeError(
            "evidence_report must be a dictionary."
        )

    findings = []

    findings.extend(
        _inspect_training_design(baseline_report)
    )

    findings.extend(
        _inspect_evidence_completeness(evidence_report)
    )

    findings.extend(
        _inspect_validation_interpretation(evidence_report)
    )

    test_summary = baseline_report.get(
        "test_summary",
        {},
    )

    experiment_record = baseline_report.get(
        "experiment_record",
        {},
    )

    findings.extend(
        _inspect_metric_ranges(
            test_summary.get("test_metrics", {}),
            "test_metrics",
        )
    )

    findings.extend(
        _inspect_metric_ranges(
            test_summary.get("validation_benchmarks", {}),
            "validation_benchmarks",
        )
    )

    findings.extend(
        _compare_test_metrics(
            test_summary,
            experiment_record,
        )
    )

    high_findings = [
        item for item in findings
        if item["severity"] == "high"
    ]

    medium_findings = [
        item for item in findings
        if item["severity"] == "medium"
    ]

    informational_findings = [
        item for item in findings
        if item["severity"] == "informational"
    ]

    if high_findings:
        audit_status = "requires_attention"

    elif medium_findings:
        audit_status = "incomplete_evidence"

    else:
        audit_status = "no_major_structural_issues_detected"

    return {
        "scientific_audit_version": 1,

        "baseline_name": baseline_report.get(
            "baseline_name"
        ),

        "audit_status": audit_status,

        "finding_counts": {
            "high": len(high_findings),
            "medium": len(medium_findings),
            "informational": len(informational_findings),
            "total": len(findings),
        },

        "findings": findings,

        "scientific_limitations": [
            "Predictive performance has not been independently reproduced.",
            "Training and test dataset overlap has not been independently audited.",
            "Data preprocessing and annotation validity have not been independently established.",
            "Statistical uncertainty and confidence intervals have not been evaluated.",
            "External generalisation has not been established.",
            "The biological validity of individual predictions has not been independently assessed.",
        ],

        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "project_files_modified": False,
        },

        "interpretation": (
            "This audit evaluates the available experimental "
            "evidence and its internal consistency. It is not "
            "an independent reproduction of the experiment "
            "or a certification of scientific validity."
        ),
    }


def format_scientific_audit(
    report: dict[str, Any],
) -> str:
    """Format the scientific audit as readable text."""

    counts = report["finding_counts"]

    lines = [
        "RSI-ENZYME SCIENTIFIC AUDIT",
        "=" * 60,
        f"Baseline: {report['baseline_name']}",
        f"Audit status: {report['audit_status']}",
        "",
        "FINDING SUMMARY",
        "-" * 60,
        f"High severity: {counts['high']}",
        f"Medium severity: {counts['medium']}",
        f"Informational: {counts['informational']}",
        f"Total findings: {counts['total']}",
        "",
        "SCIENTIFIC FINDINGS",
        "-" * 60,
    ]

    if report["findings"]:

        for index, finding in enumerate(
            report["findings"],
            start=1,
        ):
            lines.extend([
                f"{index}. [{finding['severity'].upper()}] "
                f"{finding['category']}",
                f"   {finding['message']}",
            ])

            if finding["evidence"] is not None:
                lines.append(
                    f"   Evidence: {finding['evidence']}"
                )

    else:
        lines.append("No findings detected.")

    lines.extend([
        "",
        "SCIENTIFIC LIMITATIONS",
        "-" * 60,
    ])

    for limitation in report["scientific_limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "INTERPRETATION",
        "-" * 60,
        report["interpretation"],
        "",
        "SAFETY",
        "-" * 60,
        "Checkpoint weights loaded: No",
        "Training executed: No",
        "Project files modified: No",
    ])

    return "\n".join(lines)