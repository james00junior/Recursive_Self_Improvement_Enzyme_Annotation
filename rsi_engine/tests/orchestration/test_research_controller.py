from pathlib import Path

import pytest

from rsi_engine.orchestration.research_controller import (
    build_research_report,
    format_research_report,
)


PROJECT_ROOT = (
    Path.home()
    / "Documents"
    / "ml_hands_on_challenge"
    / "ml_biosciences_submission"
    / "RSI_Enzyme_Annotator"
)


def test_invalid_project_root():
    with pytest.raises(NotADirectoryError):
        build_research_report(
            project_root=PROJECT_ROOT / "does_not_exist"
        )


def test_research_report_structure():
    report = build_research_report(
        project_root=PROJECT_ROOT,
        baseline_name="ankh_base_cnn_frozen_baseline",
    )

    assert report["research_report_version"] == 1

    assert set(report["component_status"]) == {
        "system_inventory",
        "baseline_inspector",
        "evidence_inspector",
        "scientific_auditor",
    }

    assert "system_inventory" in report
    assert "baseline_inspection" in report
    assert "evidence_inspection" in report
    assert "scientific_audit" in report


def test_research_safety():
    report = build_research_report(
        project_root=PROJECT_ROOT,
        baseline_name="ankh_base_cnn_frozen_baseline",
    )

    assert report["safety"] == {
        "checkpoint_weights_loaded": False,
        "training_executed": False,
        "project_files_modified": False,
    }


def test_report_formatting():
    report = build_research_report(
        project_root=PROJECT_ROOT,
        baseline_name="ankh_base_cnn_frozen_baseline",
    )

    formatted = format_research_report(report)

    assert "RSI-ENZYME RESEARCH SYSTEM REPORT" in formatted
    assert "SYSTEM INVENTORY" in formatted
    assert "BASELINE INSPECTION" in formatted
    assert "EVIDENCE INSPECTION" in formatted
    assert "SCIENTIFIC AUDIT" in formatted
    assert "SAFETY" in formatted