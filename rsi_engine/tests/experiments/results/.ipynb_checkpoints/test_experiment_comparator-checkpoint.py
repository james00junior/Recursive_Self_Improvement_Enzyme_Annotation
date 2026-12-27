import pytest

from rsi_engine.experiments.results.experiment_comparator import (
    compare_validation_metrics,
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