import pytest

from rsi_engine.experiments.results.experiment_comparator import (
    compare_validation_metrics,
)

from rsi_engine.experiments.results.experiment_comparator import (
    compare_stored_experiment_result,
)
from rsi_engine.experiments.results.experiment_result_store import (
    save_experiment_result,
)


BASELINE = {
    "macro_f1": 0.0037104,
    "macro_f1_evaluable": 0.0037104,
    "micro_precision": 0.0007043,
    "micro_recall": 0.5234216,
    "micro_f1": 0.0014068,
    "macro_auprc": 0.0185464,
    "hierarchical_f1": 0.0071246,
}

CANDIDATE = {
    "macro_f1": 0.0042,
    "macro_f1_evaluable": 0.0042,
    "micro_precision": 0.0008,
    "micro_recall": 0.55,
    "micro_f1": 0.0016,
    "macro_auprc": 0.020,
    "hierarchical_f1": 0.008,
}


import json
from datetime import datetime, timezone


BASELINE_METRICS = {
    "macro_f1_evaluable": 0.0037104,
    "micro_f1": 0.0014068,
    "macro_auprc": 0.0185464,
}


def create_candidate_result(
    results_root,
    *,
    status="completed",
    split="validation",
    provenance_benchmark="benchmark_a",
    handler_benchmark="benchmark_a",
    baseline="ankh_base_cnn_frozen_baseline",
    dataset="CLEAN100",
):
    timestamp = datetime.now(timezone.utc).isoformat()

    execution_result = {
        "runner_version": "1.0",
        "experiment_id": "candidate_experiment_001",
        "status": status,
        "execution_started": True,
        "message": "Candidate execution",
        "details": {
            "handler_result": {
                "validation_benchmark": handler_benchmark,
                "metrics": {
                    "macro_f1_evaluable": 0.0042,
                    "micro_f1": 0.0016,
                    "macro_auprc": 0.020,
                },
            }
        },
        "timestamp": timestamp,
    }

    provenance = {
        "baseline": baseline,
        "dataset": dataset,
        "evaluation_split": split,
        "validation_benchmark": provenance_benchmark,
    }

    return save_experiment_result(
        execution_result,
        results_root,
        provenance=provenance,
    )


def create_baseline_summary(tmp_path):
    summary_path = tmp_path / "test_summary.json"

    summary_path.write_text(json.dumps({
        "test_metrics": {
            "macro_f1_evaluable": 0.99,
        },
        "validation_benchmarks": {
            "benchmark_a_metrics": BASELINE_METRICS,
            "benchmark_b_metrics": {
                "macro_f1_evaluable": 0.0036189,
                "micro_f1": 0.0014097,
                "macro_auprc": 0.0179916,
            },
        },
    }))

    return summary_path


def test_compare_stored_completed_candidate(tmp_path):
    results_root = tmp_path / "experiment_results"
    summary_path = create_baseline_summary(tmp_path)

    record = create_candidate_result(results_root)

    result = compare_stored_experiment_result(
        results_root,
        record["run_id"],
        summary_path,
        "benchmark_a",
        expected_baseline="ankh_base_cnn_frozen_baseline",
        expected_dataset="CLEAN100",
    )

    assert result["primary_improved"] is True
    assert result["benchmark"] == "benchmark_a"
    assert result["scientifically_admissible"] is False
    assert result["checkpoint_promoted"] is False


def test_failed_candidate_cannot_be_compared(tmp_path):
    results_root = tmp_path / "experiment_results"
    summary_path = create_baseline_summary(tmp_path)

    record = create_candidate_result(
        results_root,
        status="failed",
    )

    with pytest.raises(ValueError, match="completed"):
        compare_stored_experiment_result(
            results_root,
            record["run_id"],
            summary_path,
            "benchmark_a",
            expected_baseline="ankh_base_cnn_frozen_baseline",
            expected_dataset="CLEAN100",
        )


def test_test_split_candidate_is_rejected(tmp_path):
    results_root = tmp_path / "experiment_results"
    summary_path = create_baseline_summary(tmp_path)

    record = create_candidate_result(
        results_root,
        split="test",
    )

    with pytest.raises(ValueError, match="validation"):
        compare_stored_experiment_result(
            results_root,
            record["run_id"],
            summary_path,
            "benchmark_a",
            expected_baseline="ankh_base_cnn_frozen_baseline",
            expected_dataset="CLEAN100",
        )


def test_benchmark_mismatch_is_rejected(tmp_path):
    results_root = tmp_path / "experiment_results"
    summary_path = create_baseline_summary(tmp_path)

    record = create_candidate_result(
        results_root,
        provenance_benchmark="benchmark_b",
        handler_benchmark="benchmark_b",
    )

    with pytest.raises(ValueError, match="benchmark"):
        compare_stored_experiment_result(
            results_root,
            record["run_id"],
            summary_path,
            "benchmark_a",
            expected_baseline="ankh_base_cnn_frozen_baseline",
            expected_dataset="CLEAN100",
        )


def test_handler_and_provenance_benchmark_mismatch_is_rejected(tmp_path):
    results_root = tmp_path / "experiment_results"
    summary_path = create_baseline_summary(tmp_path)

    record = create_candidate_result(
        results_root,
        provenance_benchmark="benchmark_a",
        handler_benchmark="benchmark_b",
    )

    with pytest.raises(ValueError, match="benchmark"):
        compare_stored_experiment_result(
            results_root,
            record["run_id"],
            summary_path,
            "benchmark_a",
            expected_baseline="ankh_base_cnn_frozen_baseline",
            expected_dataset="CLEAN100",
        )


def test_wrong_baseline_or_dataset_is_rejected(tmp_path):
    results_root = tmp_path / "experiment_results"
    summary_path = create_baseline_summary(tmp_path)

    record = create_candidate_result(
        results_root,
        baseline="different_baseline",
    )

    with pytest.raises(ValueError, match="baseline"):
        compare_stored_experiment_result(
            results_root,
            record["run_id"],
            summary_path,
            "benchmark_a",
            expected_baseline="ankh_base_cnn_frozen_baseline",
            expected_dataset="CLEAN100",
        )


def test_candidate_improvement_is_calculated():
    result = compare_validation_metrics(BASELINE, CANDIDATE)

    assert result["primary_metric"] == "macro_f1_evaluable"
    assert result["primary_improved"] is True
    assert result["metrics"]["macro_f1_evaluable"]["absolute_change"] == pytest.approx(
        0.0042 - 0.0037104
    )


def test_candidate_decline_is_reported():
    candidate = dict(CANDIDATE)
    candidate["macro_f1_evaluable"] = 0.003

    result = compare_validation_metrics(BASELINE, candidate)

    assert result["primary_improved"] is False


def test_relative_change_is_calculated():
    result = compare_validation_metrics(BASELINE, CANDIDATE)

    expected = (
        CANDIDATE["macro_f1_evaluable"]
        - BASELINE["macro_f1_evaluable"]
    ) / BASELINE["macro_f1_evaluable"]

    assert result["metrics"]["macro_f1_evaluable"]["relative_change"] == pytest.approx(
        expected
    )


def test_zero_baseline_has_no_relative_change():
    baseline = {"macro_f1_evaluable": 0.0}
    candidate = {"macro_f1_evaluable": 0.1}

    result = compare_validation_metrics(baseline, candidate)

    assert result["metrics"]["macro_f1_evaluable"]["relative_change"] is None
    assert result["primary_improved"] is True


def test_missing_primary_metric_is_rejected():
    with pytest.raises(ValueError, match="primary"):
        compare_validation_metrics(
            {"micro_f1": 0.1},
            {"micro_f1": 0.2},
        )


def test_non_finite_metric_is_rejected():
    candidate = dict(CANDIDATE)
    candidate["macro_f1_evaluable"] = float("nan")

    with pytest.raises(ValueError):
        compare_validation_metrics(BASELINE, candidate)


def test_test_metrics_are_not_accepted_as_metric_input():
    with pytest.raises(ValueError):
        compare_validation_metrics(
            {"test_macro_f1": 0.1},
            {"test_macro_f1": 0.2},
        )


import json

from rsi_engine.experiments.results.experiment_comparator import (
    load_baseline_validation_metrics,
)


def test_load_benchmark_a_validation_metrics(tmp_path):
    summary = {
        "test_metrics": {
            "macro_f1_evaluable": 0.99,
        },
        "validation_benchmarks": {
            "benchmark_a_metrics": {
                "macro_f1_evaluable": 0.0037104,
                "micro_f1": 0.0014068,
            },
            "benchmark_b_metrics": {
                "macro_f1_evaluable": 0.0036189,
            },
            "checkpoint_selection_metric": "benchmark_a_macro_f1_evaluable",
        },
    }

    path = tmp_path / "test_summary.json"
    path.write_text(json.dumps(summary))

    result = load_baseline_validation_metrics(path, "benchmark_a")

    assert result["benchmark"] == "benchmark_a"
    assert result["metrics"]["macro_f1_evaluable"] == pytest.approx(0.0037104)
    assert result["metrics"]["micro_f1"] == pytest.approx(0.0014068)
    assert "test_metrics" not in result


def test_load_benchmark_b_validation_metrics(tmp_path):
    summary = {
        "validation_benchmarks": {
            "benchmark_b_metrics": {
                "macro_f1_evaluable": 0.0036189,
            }
        }
    }

    path = tmp_path / "test_summary.json"
    path.write_text(json.dumps(summary))

    result = load_baseline_validation_metrics(path, "benchmark_b")

    assert result["benchmark"] == "benchmark_b"
    assert result["metrics"]["macro_f1_evaluable"] == pytest.approx(0.0036189)


def test_unknown_benchmark_is_rejected(tmp_path):
    path = tmp_path / "test_summary.json"
    path.write_text(json.dumps({"validation_benchmarks": {}}))

    with pytest.raises(ValueError, match="benchmark"):
        load_baseline_validation_metrics(path, "benchmark_c")


def test_missing_validation_metrics_are_rejected(tmp_path):
    path = tmp_path / "test_summary.json"
    path.write_text(json.dumps({
        "validation_benchmarks": {
            "benchmark_a_metrics": {}
        }
    }))

    with pytest.raises(ValueError):
        load_baseline_validation_metrics(path, "benchmark_a")