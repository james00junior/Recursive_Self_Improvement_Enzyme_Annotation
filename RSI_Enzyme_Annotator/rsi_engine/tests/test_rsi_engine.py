
"""Independent, temporary-fixture tests for the RSI-Enzyme inspection engine.

Run from the RSI_Enzyme project root:
    python -m pytest -v rsi_engine/tests/test_rsi_engine.py

These tests do not use the real baseline or checkpoint. A tiny temporary
pipeline stub replaces the production validator during baseline-inspector tests.
"""

from __future__ import annotations


import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rsi_engine.inspection.system_inventory import build_system_inventory
from rsi_engine.inspection.baseline_inspector import build_baseline_inspection
from rsi_engine.inspection.evidence_inspector import build_evidence_inspection
from rsi_engine.inspection.scientific_auditor import build_scientific_audit

from rsi_engine.orchestration.research_controller import (
    build_research_report,
    format_research_report,
)

from rsi_engine.experiments.design.experiment_designer import (
    build_experiment_design,
    format_experiment_design,
)

BASELINE = "ankh_base_cnn_frozen_baseline"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def make_project(root: Path) -> Path:
    """Create a small, self-contained project fixture."""
    baseline = root / "outputs" / BASELINE
    results = baseline / "results"

    (baseline / "checkpoints").mkdir(parents=True)
    results.mkdir(parents=True)

    # Placeholder bytes: no test opens or deserializes this checkpoint.
    (baseline / "checkpoints" / "best_model.pt").write_bytes(
        b"fixture-checkpoint"
    )

    write_json(
        baseline / "labels.json",
        ["1.1.1.1", "2.2.2.2"],
    )

    config = {
        "model_name": "fixture-encoder",
        "freeze_encoder": True,
        "max_length": 256,
        "threshold": 0.5,
        "seed": 42,
        "epochs": 2,
        "batch_size": 4,
        "max_train_samples": 8,
        "max_valid_samples": 2,
        "max_test_samples": 2,
    }

    write_json(baseline / "config.json", config)

    metrics = {
        "macro_f1_evaluable": 0.2,
        "micro_f1": 0.3,
        "macro_auprc": 0.25,
        "hierarchical_f1": 0.28,
    }

    validation = {
        "benchmark_a_metrics": {"macro_f1": 0.2},
        "benchmark_b_metrics": {"macro_f1": 0.18},
        "benchmark_a_rows": 2,
        "benchmark_b_rows": 3,
    }

    summary = {
        "test_metrics": metrics,
        "validation_benchmarks": validation,
        "num_ec_labels": 2,
        "best_epoch": 1,
    }

    write_json(results / "test_summary.json", summary)

    experiment = {
        "training_config": config,
        "artifacts": {
            "checkpoint": "checkpoints/best_model.pt",
        },
        "official_test_metrics": metrics,
        "validation_test_report": {
            "total_tests": 2,
            "passed": 2,
            "failed": 0,
            "overall": "passed",
            "tests": [],
        },
    }

    write_json(
        results / "experiment_record.json",
        experiment,
    )

    with (
        results / "training_history.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "epoch",
                "train_loss",
                "benchmark_a_macro_f1",
                "benchmark_b_macro_f1",
            ],
        )

        writer.writeheader()

        writer.writerows([
            {
                "epoch": 1,
                "train_loss": 0.8,
                "benchmark_a_macro_f1": 0.1,
                "benchmark_b_macro_f1": 0.09,
            },
            {
                "epoch": 2,
                "train_loss": 0.6,
                "benchmark_a_macro_f1": 0.2,
                "benchmark_b_macro_f1": 0.18,
            },
        ])

    # A stub keeps baseline-inspector tests independent of the full pipeline.
    (root / "rsi_pipeline_consolidated.py").write_text(
        "from pathlib import Path\n"
        "def validate_training_artifacts(output_dir: Path) -> dict:\n"
        "    p = Path(output_dir)\n"
        "    return {\n"
        "        'checkpoint_bytes': "
        "(p / 'checkpoints' / 'best_model.pt').stat().st_size,\n"
        "        'label_count': 2,\n"
        "        'history_epochs': 2,\n"
        "        'best_epoch': 1,\n"
        "    }\n",
        encoding="utf-8",
    )

    return root


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return make_project(tmp_path / "fixture_project")


# ---------------------------------------------------------------------------
# System inventory
# ---------------------------------------------------------------------------

def test_system_inventory_finds_experiment_record_in_results(
    project: Path,
) -> None:
    inventory = build_system_inventory(project)

    candidate = next(
        item
        for item in inventory["output_candidates"]
        if item["name"] == BASELINE
    )

    assert (
        candidate["artefacts"]["experiment_record"].get(
            "size_bytes", 0
        ) > 0
    )


# ---------------------------------------------------------------------------
# Baseline inspector
# ---------------------------------------------------------------------------

def test_baseline_inspector_reads_fixture_without_loading_checkpoint(
    project: Path,
) -> None:
    report = build_baseline_inspection(project, BASELINE)

    assert report["labels"]["count"] == 2
    assert report["training_history"]["epochs_recorded"] == 2
    assert report["artifact_validation"]["checkpoint_bytes"] > 0

    assert report["safety"] == {
        "checkpoint_weights_loaded": False,
        "training_executed": False,
        "project_files_modified": False,
    }


def test_baseline_inspector_handles_missing_experiment_record(
    project: Path,
) -> None:
    experiment_path = (
        project / "outputs" / BASELINE
        / "results" / "experiment_record.json"
    )

    experiment_path.unlink()

    report = build_baseline_inspection(project, BASELINE)

    assert any(
        finding.get("type") == "missing_artifact"
        for finding in report["findings"]
    )


def test_baseline_inspector_handles_malformed_config_json(
    project: Path,
) -> None:
    config_path = project / "outputs" / BASELINE / "config.json"

    config_path.write_text(
        '{"model_name": "fixture-encoder",',
        encoding="utf-8",
    )

    report = build_baseline_inspection(project, BASELINE)

    assert any(
        finding.get("type") in {
            "invalid_json",
            "invalid_config",
        }
        for finding in report["findings"]
    )


def test_baseline_inspector_handles_missing_history_columns(
    project: Path,
) -> None:
    history_path = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    history_path.write_text(
        "epoch,train_loss\n1,0.85\n2,0.72\n",
        encoding="utf-8",
    )

    report = build_baseline_inspection(project, BASELINE)

    assert any(
        finding.get("type") in {
            "missing_history_columns",
            "invalid_training_history",
        }
        for finding in report["findings"]
    )


def test_baseline_inspector_handles_empty_history(
    project: Path,
) -> None:
    history_path = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    history_path.write_text(
        "epoch,train_loss,benchmark_a_macro_f1,"
        "benchmark_b_macro_f1\n",
        encoding="utf-8",
    )

    report = build_baseline_inspection(project, BASELINE)

    assert any(
        finding.get("type") in {
            "empty_training_history",
            "invalid_training_history",
        }
        for finding in report["findings"]
    )


def test_baseline_inspector_handles_non_numeric_history_values(
    project: Path,
) -> None:
    history_path = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    history_path.write_text(
        "epoch,train_loss,benchmark_a_macro_f1,"
        "benchmark_b_macro_f1\n"
        "one,invalid,0.12,0.15\n",
        encoding="utf-8",
    )

    report = build_baseline_inspection(project, BASELINE)

    assert any(
        finding.get("type") in {
            "invalid_training_history",
            "non_numeric_training_history",
        }
        for finding in report["findings"]
    )


# ---------------------------------------------------------------------------
# Evidence inspector
# ---------------------------------------------------------------------------

def test_evidence_inspector_reports_consistent_fixture(
    project: Path,
) -> None:
    report = build_evidence_inspection(project, BASELINE)

    assert report["training_evidence"]["recorded_epochs"] == 2
    assert report["evidence_status"] == "no_structural_findings"
    assert report["safety"]["checkpoint_weights_loaded"] is False


def test_evidence_inspector_flags_missing_history_columns(
    project: Path,
) -> None:
    history_path = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["epoch", "train_loss"],
        )
        writer.writeheader()
        writer.writerow({
            "epoch": 1,
            "train_loss": 0.7,
        })

    report = build_evidence_inspection(project, BASELINE)

    findings_text = str(report["findings"]).lower()

    assert "benchmark_a_macro_f1" in findings_text
    assert "benchmark_b_macro_f1" in findings_text
    assert report["evidence_status"] == "requires_review"


def test_evidence_inspector_flags_empty_history(
    project: Path,
) -> None:
    history_path = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    history_path.write_text(
        "epoch,train_loss,benchmark_a_macro_f1,"
        "benchmark_b_macro_f1\n",
        encoding="utf-8",
    )

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert "empty" in str(report["findings"]).lower()


def test_evidence_inspector_flags_non_numeric_history_values(
    project: Path,
) -> None:
    history_path = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "epoch",
                "train_loss",
                "benchmark_a_macro_f1",
                "benchmark_b_macro_f1",
            ],
        )

        writer.writeheader()

        writer.writerow({
            "epoch": "one",
            "train_loss": "not-a-number",
            "benchmark_a_macro_f1": "0.2",
            "benchmark_b_macro_f1": "0.1",
        })

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert report["findings"]


def test_evidence_inspector_reports_missing_experiment_record(
    project: Path,
) -> None:
    experiment_path = (
        project / "outputs" / BASELINE
        / "results" / "experiment_record.json"
    )

    experiment_path.unlink()

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert report["findings"]


def test_evidence_inspector_reports_malformed_config_json(
    project: Path,
) -> None:
    config_path = project / "outputs" / BASELINE / "config.json"

    config_path.write_text(
        '{"model_name": "fixture-encoder",',
        encoding="utf-8",
    )

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert report["findings"]


# ---------------------------------------------------------------------------
# Scientific auditor
# ---------------------------------------------------------------------------

def test_scientific_auditor_distinguishes_design_limitations(
    project: Path,
) -> None:
    baseline = build_baseline_inspection(project, BASELINE)
    evidence = build_evidence_inspection(project, BASELINE)

    audit = build_scientific_audit(baseline, evidence)

    categories = {
        finding["category"]
        for finding in audit["findings"]
    }

    assert "training_design" in categories
    assert "validation_interpretation" in categories
    assert audit["finding_counts"]["high"] == 0


# ---------------------------------------------------------------------------
# Research controller
# ---------------------------------------------------------------------------

def test_controller_builds_and_formats_consolidated_report(
    project: Path,
) -> None:
    report = build_research_report(project, BASELINE)
    rendered = format_research_report(report)

    assert report["component_status"] == {
        "system_inventory": "completed",
        "baseline_inspector": "completed",
        "evidence_inspector": "completed",
        "scientific_auditor": "completed",
    }
    

    assert "RSI-ENZYME RESEARCH SYSTEM REPORT" in rendered
    assert "SCIENTIFIC AUDIT" in rendered
    assert report["safety"]["checkpoint_weights_loaded"] is False


def test_invalid_project_root_is_rejected(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "does-not-exist"

    with pytest.raises(NotADirectoryError):
        build_research_report(missing)


def test_controller_handles_missing_experiment_record(
    project: Path,
) -> None:
    record = (
        project / "outputs" / BASELINE
        / "results" / "experiment_record.json"
    )

    record.unlink()

    report = build_research_report(
        project_root=project,
        baseline_name=BASELINE,
    )

    formatted = format_research_report(report)

    assert report is not None
    assert "experiment_record.json" in formatted


def test_controller_handles_malformed_config(
    project: Path,
) -> None:
    config = project / "outputs" / BASELINE / "config.json"

    config.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    report = build_research_report(
        project_root=project,
        baseline_name=BASELINE,
    )

    formatted = format_research_report(report)

    assert report is not None
    assert "config.json" in formatted


def test_controller_handles_invalid_training_history(
    project: Path,
) -> None:
    history = (
        project / "outputs" / BASELINE
        / "results" / "training_history.csv"
    )

    history.write_text(
        "epoch,train_loss,benchmark_a_macro_f1,benchmark_b_macro_f1\n"
        "one,invalid,0.1,0.2\n",
        encoding="utf-8",
    )

    report = build_research_report(
        project_root=project,
        baseline_name=BASELINE,
    )

    assert report is not None

    print("\nBASELINE FINDINGS:")
    print(report["baseline_inspection"]["findings"])

    print("\nEVIDENCE FINDINGS:")
    print(report["evidence_inspection"]["findings"])


def test_controller_does_not_modify_project_files(
    project: Path,
) -> None:
    """Building a research report must not modify existing project files."""

    def snapshot(root: Path) -> dict[str, str]:
        result = {}

        for path in sorted(root.rglob("*")):
            if path.is_file():
                relative_path = str(path.relative_to(root))

                result[relative_path] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

        return result

    before = snapshot(project)

    build_research_report(
        project_root=project,
        baseline_name=BASELINE,
    )

    after = snapshot(project)

    assert before == after


def test_real_pipeline_import_has_no_project_side_effects(
    tmp_path: Path,
) -> None:
    """Import the production pipeline without touching project artefacts."""

    # The test file is at:
    # project_root/rsi_engine/tests/test_rsi_engine.py
    project_root = Path(__file__).resolve().parents[2]
    pipeline_path = project_root / "rsi_pipeline_consolidated.py"

    assert pipeline_path.is_file(), (
        f"Production pipeline not found at: {pipeline_path}"
    )

    isolated_home = tmp_path / "isolated_home"
    isolated_home.mkdir()

    expected_rsi_dir = (
        isolated_home
        / "Documents"
        / "ml_hands_on_challenge"
        / "ml_biosciences_submission"
        / "RSI_Enzyme"
    )

    script = """
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True

pipeline_path = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    "rsi_pipeline_import_safety_test",
    pipeline_path,
)

assert spec is not None
assert spec.loader is not None

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

assert callable(module.run_full_workflow)
assert module.RSI_DIR == (
    Path.home()
    / "Documents"
    / "ml_hands_on_challenge"
    / "ml_biosciences_submission"
    / "RSI_Enzyme"
)

print("PIPELINE_IMPORT_OK")
"""

    env = os.environ.copy()
    env["HOME"] = str(isolated_home)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    result = subprocess.run(
        [sys.executable, "-c", script, str(pipeline_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, (
        "Production pipeline import failed.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    assert "PIPELINE_IMPORT_OK" in result.stdout

    assert not expected_rsi_dir.exists(), (
        "Importing rsi_pipeline_consolidated.py created project files "
        "or directories unexpectedly."
    )


# ---------------------------------------------------------------------------
# Experiment designer
# ---------------------------------------------------------------------------

def make_research_report() -> dict:
    """Create a minimal research report for experiment-design tests."""
    return {
        "baseline_name": BASELINE,
        "research_status": "requires_attention",
        "baseline_inspection": {
            "model": {
                "encoder": "ElnaggarLab/ankh-base",
                "encoder_frozen": True,
            },
            "configuration": {
                "epochs": 15,
                "max_length": 256,
                "seed": 42,
            },
            "findings": [],
            "test_summary": {
                "macro_f1": 0.002,
                "micro_f1": 0.001,
            },
        },
        "evidence_inspection": {
            "findings": [
                {
                    "type": "training_epoch_count_difference",
                    "message": (
                        "Configured and recorded epoch counts differ."
                    ),
                }
            ],
        },
        "scientific_audit": {
            "findings": [
                {
                    "severity": "HIGH",
                    "code": "training_completeness",
                    "message": (
                        "Recorded training epochs differ from "
                        "configured epochs."
                    ),
                },
                {
                    "severity": "INFORMATIONAL",
                    "code": "training_design",
                    "message": "The encoder was frozen.",
                },
            ],
        },
    }


def test_experiment_designer_builds_expected_proposals() -> None:
    report = make_research_report()

    design = build_experiment_design(report)

    assert design["baseline_name"] == BASELINE
    assert design["experiment_count"] == 2
    assert len(design["experiments"]) == 2

    assert [
        experiment["experiment_id"]
        for experiment in design["experiments"]
    ] == [
        "RSI-EXP-001",
        "RSI-EXP-002",
    ]

    assert [
        experiment["title"]
        for experiment in design["experiments"]
    ] == [
        "Validation-only prediction-threshold calibration",
        "Frozen versus partial encoder fine-tuning",
    ]


def test_experiment_designer_uses_explicit_experiment_priorities() -> None:
    design = build_experiment_design(make_research_report())

    experiments = design["experiments"]

    assert len(experiments) == 2

    assert experiments[0]["experiment_id"] == "RSI-EXP-001"
    assert experiments[0]["priority"] == 1

    assert experiments[1]["experiment_id"] == "RSI-EXP-002"
    assert experiments[1]["priority"] == 2


def test_experiment_designer_preserves_test_set_boundary() -> None:
    design = build_experiment_design(make_research_report())

    assert design["safety"] == {
        "checkpoint_weights_loaded": False,
        "training_executed": False,
        "datasets_modified": False,
        "project_files_modified": False,
        "official_test_metrics_used_for_selection": False,
    }

    for experiment in design["experiments"]:
        assert any(
            "official test" in constraint.lower()
            for constraint in experiment["constraints"]
        )


def test_experiment_designer_does_not_use_test_metrics() -> None:
    report_a = make_research_report()
    report_b = make_research_report()

    report_a["baseline_inspection"]["test_summary"] = {
        "macro_f1": 0.001,
        "micro_f1": 0.002,
    }

    report_b["baseline_inspection"]["test_summary"] = {
        "macro_f1": 0.99,
        "micro_f1": 0.98,
    }

    design_a = build_experiment_design(report_a)
    design_b = build_experiment_design(report_b)

    assert design_a == design_b


def test_experiment_designer_rejects_invalid_report() -> None:
    with pytest.raises(TypeError):
        build_experiment_design(None)

    with pytest.raises(ValueError):
        build_experiment_design({})


def test_experiment_designer_formats_report() -> None:
    design = build_experiment_design(make_research_report())

    formatted = format_experiment_design(design)

    assert "RSI-ENZYME EXPERIMENT DESIGN" in formatted
    assert "Experiments proposed: 2" in formatted

    assert "Validation-only prediction-threshold calibration" in formatted
    assert "Frozen versus partial encoder fine-tuning" in formatted

    assert "Training completion and provenance verification" not in formatted

    assert "Checkpoint weights loaded: False" in formatted
    assert "Training executed: False" in formatted
    assert "Official test metrics used for selection: False" in formatted


def test_experiment_designer_does_not_modify_input_report() -> None:
    import copy

    report = make_research_report()
    original = copy.deepcopy(report)

    build_experiment_design(report)

    assert report == original


def test_experiment_designer_omits_finetuning_when_encoder_not_frozen() -> None:
    report = make_research_report()
    report["baseline_inspection"]["model"]["encoder_frozen"] = False

    design = build_experiment_design(report)

    assert design["experiment_count"] == 1

    assert design["experiments"][0]["experiment_id"] == "RSI-EXP-001"
    assert design["experiments"][0]["priority"] == 1


# ---------------------------------------------------------------------------
# Combined research design controller
# ---------------------------------------------------------------------------


def test_controller_builds_combined_research_design(
    tmp_path: Path,
) -> None:
    from rsi_engine.orchestration.research_controller import (
        build_research_design,
        format_research_design,
    )

    make_project(tmp_path)

    result = build_research_design(
        project_root=tmp_path,
        baseline_name=BASELINE,
    )

    assert "research_report" in result
    assert "experiment_design" in result
    assert result["design_status"] == "completed"
    assert result["research_report"]["baseline_name"] == BASELINE

    experiment_design = result["experiment_design"]

    assert experiment_design["experiment_count"] == 2
    assert [
        experiment["experiment_id"]
        for experiment in experiment_design["experiments"]
    ] == [
        "RSI-EXP-001",
        "RSI-EXP-002",
    ]

    assert all(
        experiment["execution_status"] == "proposed"
        for experiment in experiment_design["experiments"]
    )

    specification_report = result["experiment_specifications"]

    assert specification_report["specification_count"] == 2
    assert {
        specification["experiment_id"]
        for specification in specification_report["specifications"]
    } == {
        "RSI-EXP-001",
        "RSI-EXP-002",
    }

    validation = result["specification_validation"]

    assert validation["valid"] is True
    assert validation["resource_preflight_passed"] is False
    assert validation["scientific_review_approved"] is False
    assert validation["execution_authorized"] is False
    assert result["planning_status"] == "valid"

    assert result["safety"] == {
        "checkpoint_weights_loaded": False,
        "training_executed": False,
        "datasets_modified": False,
        "project_files_modified": False,
        "official_test_metrics_used_for_selection": False,
        "baseline_checkpoint_overwritten": False,
        "original_pipeline_modified": False,
        "experiments_executed": False,
        "execution_authorized": False,
    }

    formatted = format_research_design(result)

    assert "RSI-ENZYME RESEARCH SYSTEM REPORT" in formatted
    assert "RSI-ENZYME EXPERIMENT DESIGN" in formatted
    assert "EXPERIMENT SPECIFICATION REPORT" in formatted
    assert "VALIDATION ERRORS" in formatted
    assert "COMBINED RESEARCH PLANNING SAFETY" in formatted

