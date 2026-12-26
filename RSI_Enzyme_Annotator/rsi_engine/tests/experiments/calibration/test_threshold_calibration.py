
"""Tests for validation-only threshold calibration."""

import numpy as np
import pytest

from rsi_engine.experiments.calibration.threshold_calibration import calibrate_thresholds
from rsi_enzyme_ankh_cnn_multilabel import calculate_masked_metrics
from rsi_engine.experiments.calibration.threshold_calibration import (
    partition_validation_rows,
)
from rsi_engine.experiments.calibration.threshold_calibration import (
    partition_benchmark_masks,
)

from rsi_engine.experiments.calibration.threshold_calibration import (
    calibrate_thresholds,
    fit_thresholds,
    evaluate_thresholds,
    calibrate_and_assess_benchmarks,
)



@pytest.fixture
def validation_data():
    y_true = np.array([
        [1, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
    ])

    y_prob = np.array([
        [0.90, 0.10, 0.80],
        [0.80, 0.20, 0.30],
        [0.20, 0.80, 0.20],
        [0.10, 0.90, 0.10],
        [0.70, 0.30, 0.20],
        [0.30, 0.70, 0.10],
    ])

    masks = np.ones_like(y_true, dtype=bool)

    return y_true, y_prob, masks


def calibrate(y_true, y_prob, masks, **overrides):
    arguments = {
        "labels": ["1.1.1.1", "2.2.2.2", "3.3.3.3"],
        "metric_evaluator": calculate_masked_metrics,
        "split": "validation",
        "threshold_grid": [0.3, 0.5, 0.7],
        "minimum_positive_support": 2,
        "minimum_negative_support": 2,
    }
    arguments.update(overrides)

    return calibrate_thresholds(
        y_true,
        y_prob,
        masks=masks,
        **arguments,
    )


def test_application_evaluator_is_used(validation_data):
    y_true, y_prob, masks = validation_data

    calls = []

    def tracking_evaluator(
        targets,
        probabilities,
        known_masks,
        labels,
        threshold,
    ):
        calls.append(np.asarray(threshold).copy())

        return calculate_masked_metrics(
            targets,
            probabilities,
            known_masks,
            labels,
            threshold,
        )

    calibrate(
        y_true,
        y_prob,
        masks,
        metric_evaluator=tracking_evaluator,
    )

    assert len(calls) > 0
    assert any(np.asarray(value).ndim == 1 for value in calls)


def test_calibration_returns_both_strategies(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate(y_true, y_prob, masks)

    assert "global_strategy" in result
    assert "per_label_strategy" in result
    assert result["recommended_strategy"] in {"global", "per_label"}


def test_calibration_uses_validation_split_only(validation_data):
    y_true, y_prob, masks = validation_data

    with pytest.raises(ValueError, match="validation split"):
        calibrate(
            y_true,
            y_prob,
            masks,
            split="test",
        )


def test_global_threshold_is_from_declared_grid(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate(y_true, y_prob, masks)

    selected = result["global_strategy"]["selected_threshold"]

    assert selected in [0.3, 0.5, 0.7]


def test_per_label_thresholds_have_one_value_per_label(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate(y_true, y_prob, masks)

    thresholds = result["per_label_strategy"]["selected_thresholds"]

    assert len(thresholds) == y_true.shape[1]
    assert all(value in [0.3, 0.5, 0.7] for value in thresholds)


def test_insufficient_support_uses_global_fallback(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate(
        y_true,
        y_prob,
        masks,
        minimum_positive_support=2,
    )

    support = result["per_label_strategy"]["label_support"]

    # The third label has only one positive validation example.
    assert support[2]["calibrated_individually"] is False
    assert support[2]["fallback_reason"] == (
        "insufficient_validation_support"
    )

    global_threshold = result["global_strategy"]["selected_threshold"]
    per_label_threshold = (
        result["per_label_strategy"]["selected_thresholds"][2]
    )

    assert per_label_threshold == global_threshold


def test_metrics_are_returned(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate(y_true, y_prob, masks)

    expected = {
        "macro_f1",
        "macro_f1_evaluable",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_auprc",
        "num_observed_classes",
        "num_evaluable_classes",
        "known_target_entries",
        "hierarchical_f1"
    }

    for strategy in ("global_strategy", "per_label_strategy"):
        metrics = result[strategy]["metrics"]
        assert expected.issubset(metrics.keys())

        bounded_metrics = {
            "macro_f1",
            "macro_f1_evaluable",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "macro_auprc",
        }

        count_metrics = {
            "num_observed_classes",
            "num_evaluable_classes",
            "known_target_entries"
        }

        for metric in bounded_metrics:
            assert 0.0 <= metrics[metric] <= 1.0

        for metric in count_metrics:
            assert isinstance(metrics[metric], int)
            assert metrics[metric] >= 0


def test_test_split_and_model_weights_are_not_modified(validation_data):
    y_true, y_prob, masks = validation_data
    original_true = y_true.copy()
    original_prob = y_prob.copy()

    result = calibrate(y_true, y_prob, masks)

    assert result["test_split_accessed"] is False
    assert result["model_weights_modified"] is False
    assert result["label_vocabulary_modified"] is False
    np.testing.assert_array_equal(y_true, original_true)
    np.testing.assert_array_equal(y_prob, original_prob)


def test_mismatched_matrix_shapes_are_rejected(validation_data):
    y_true, y_prob, masks = validation_data

    with pytest.raises(ValueError, match="identical shapes"):
        calibrate(y_true, y_prob[:, :2], masks)


def test_non_binary_labels_are_rejected(validation_data):
    y_true, y_prob, masks = validation_data
    invalid = y_true.copy()
    invalid[0, 0] = 2

    with pytest.raises(ValueError, match="binary values"):
        calibrate(invalid, y_prob, masks)


def test_invalid_probability_values_are_rejected(validation_data):
    y_true, y_prob, masks = validation_data
    invalid = y_prob.copy()
    invalid[0, 0] = 1.5

    with pytest.raises(ValueError, match="between 0 and 1"):
        calibrate(y_true, invalid, masks)


def test_unsupported_objective_is_rejected(validation_data):
    y_true, y_prob, masks = validation_data

    with pytest.raises(ValueError, match="Unsupported objective"):
        calibrate(
            y_true,
            y_prob,
            masks,
            objective="micro_f1",
        )


def test_invalid_threshold_grid_is_rejected(validation_data):
    y_true, y_prob, masks = validation_data

    with pytest.raises(ValueError, match="between 0 and 1"):
        calibrate(
            y_true,
            y_prob,
            masks,
            threshold_grid=[0.2, 1.2],
        )


def test_calibration_is_deterministic(validation_data):
    y_true, y_prob, masks = validation_data

    first = calibrate(y_true, y_prob, masks)
    second = calibrate(y_true, y_prob, masks)

    assert (
        first["global_strategy"]["selected_threshold"]
        == second["global_strategy"]["selected_threshold"]
    )
    assert (
        first["per_label_strategy"]["selected_thresholds"]
        == second["per_label_strategy"]["selected_thresholds"]
    )

def test_unknown_annotations_are_excluded_from_metrics(validation_data):
    y_true, y_prob, masks = validation_data

    masks[0, 0] = False
    y_true[0, 0] = 0

    result = calibrate(y_true, y_prob, masks)

    assert result["global_strategy"]["metrics"]["known_target_entries"] == 17


def test_partition_is_deterministic():
    first = partition_validation_rows(100)
    second = partition_validation_rows(100)

    assert first == second


def test_partition_uses_expected_80_20_proportions():
    result = partition_validation_rows(100)

    assert result["calibration_count"] == 80
    assert result["assessment_count"] == 20


def test_partition_has_no_overlapping_rows():
    result = partition_validation_rows(100)

    calibration = set(result["calibration_indices"])
    assessment = set(result["assessment_indices"])

    assert calibration.isdisjoint(assessment)


def test_partition_accounts_for_every_validation_row():
    result = partition_validation_rows(100)

    combined = (
        result["calibration_indices"]
        + result["assessment_indices"]
    )

    assert sorted(combined) == list(range(100))


def test_partition_records_reproducibility_metadata():
    result = partition_validation_rows(
        100,
        calibration_fraction=0.8,
        random_seed=123,
    )

    assert result["method"] == "deterministic_row_level_holdout"
    assert result["random_seed"] == 123
    assert result["calibration_fraction"] == 0.8
    assert result["assessment_fraction"] == 0.2


def test_partition_rejects_invalid_row_count():
    import pytest

    with pytest.raises(ValueError):
        partition_validation_rows(1)


def test_partition_rejects_invalid_fraction():
    import pytest

    with pytest.raises(ValueError):
        partition_validation_rows(100, calibration_fraction=1.0)


def test_benchmark_masks_use_shared_partition():
    partition = partition_validation_rows(10)

    benchmark_a = np.ones((10, 3), dtype=bool)
    benchmark_b = np.ones((10, 3), dtype=bool)

    result = partition_benchmark_masks(
        benchmark_a,
        benchmark_b,
        partition,
    )

    assert result["partition_metadata"]["shared_across_benchmarks"] is True

    assert result["benchmark_a"]["calibration_mask"].shape == (8, 3)
    assert result["benchmark_a"]["assessment_mask"].shape == (2, 3)
    assert result["benchmark_b"]["calibration_mask"].shape == (8, 3)
    assert result["benchmark_b"]["assessment_mask"].shape == (2, 3)


def test_benchmark_a_remains_subset_of_b_after_partition():
    partition = partition_validation_rows(10)

    benchmark_b = np.ones((10, 2), dtype=bool)
    benchmark_a = benchmark_b.copy()
    benchmark_a[0, :] = False

    result = partition_benchmark_masks(
        benchmark_a,
        benchmark_b,
        partition,
    )

    assert np.all(
        result["benchmark_a"]["calibration_mask"]
        <= result["benchmark_b"]["calibration_mask"]
    )

    assert np.all(
        result["benchmark_a"]["assessment_mask"]
        <= result["benchmark_b"]["assessment_mask"]
    )


def test_benchmark_masks_preserve_partial_annotation_columns():
    partition = partition_validation_rows(10)

    benchmark_a = np.ones((10, 3), dtype=bool)
    benchmark_b = np.ones((10, 3), dtype=bool)

    benchmark_a[2, 1] = False
    benchmark_b[4, 2] = False

    result = partition_benchmark_masks(
        benchmark_a,
        benchmark_b,
        partition
    )

    calibration_indices = partition["calibration_indices"]
    assessment_indices = partition["assessment_indices"]

    np.testing.assert_array_equal(
        result["benchmark_a"]["calibration_mask"],
        benchmark_a[calibration_indices],
    )

    np.testing.assert_array_equal(
        result["benchmark_b"]["assessment_mask"],
        benchmark_b[assessment_indices],
    )


def test_benchmark_partition_rejects_invalid_subset_relationship():
    partition = partition_validation_rows(10)

    benchmark_a = np.ones((10, 2), dtype=bool)
    benchmark_b = np.ones((10, 2), dtype=bool)

    # Row 0 is eligible for A but completely excluded from B.
    benchmark_b[0, :] = False

    with pytest.raises(ValueError, match="subset"):
        partition_benchmark_masks(
            benchmark_a,
            benchmark_b,
            partition,
        )


def test_benchmark_partition_rejects_overlapping_indices():
    partition = partition_validation_rows(10)

    partition["assessment_indices"][0] = (
        partition["calibration_indices"][0]
    )

    masks = np.ones((10, 2), dtype=bool)

    with pytest.raises(ValueError, match="disjoint"):
        partition_benchmark_masks(
            masks,
            masks,
            partition,
        )



def test_partition_rejects_invalid_seed():
    import pytest

    with pytest.raises(ValueError):
        partition_validation_rows(100, random_seed=-1)

def test_macro_f1_matches_sklearn_on_evaluable_classes(validation_data):
    from sklearn.metrics import f1_score

    y_true, y_prob, masks = validation_data
    result = calibrate(y_true, y_prob, masks)

    threshold = result["global_strategy"]["selected_threshold"]
    predictions = (y_prob >= threshold).astype(int)

    expected = f1_score(
        y_true[:, 0],
        predictions[:, 0],
        zero_division=0,
    )

    assert result["global_strategy"]["metrics"]["macro_f1_evaluable"] == expected



def _threshold_test_evaluator(
    y_true,
    y_prob,
    masks,
    labels,
    threshold,
):
    """Deterministic evaluator for testing calibration workflow boundaries."""
    threshold_values = np.asarray(threshold, dtype=float)

    return {
        "macro_f1": 0.5,
        "macro_f1_evaluable": float(np.mean(threshold_values)),
        "micro_f1": 0.5,
        "micro_precision": 0.5,
        "micro_recall": 0.5,
        "macro_auprc": 0.5,
        "hierarchical_f1": 0.5,
        "num_observed_classes": len(labels),
        "num_evaluable_classes": len(labels),
        "known_target_entries": int(np.asarray(masks).sum()),
    }


def _fit_threshold_test_data(validation_data):
    y_true, y_prob, masks = validation_data

    result = fit_thresholds(
        y_true,
        y_prob,
        masks=masks,
        labels=["EC1", "EC2", "EC3"],
        metric_evaluator=_threshold_test_evaluator,
        split="validation",
        threshold_grid=[0.3, 0.5, 0.7],
        default_threshold=0.5,
        minimum_positive_support=2,
        minimum_negative_support=2,
    )

    return y_true, y_prob, masks, result


def test_fit_thresholds_returns_both_strategies_without_selecting(
    validation_data,
):
    _, _, _, result = _fit_threshold_test_data(validation_data)

    assert "global_strategy" in result
    assert "per_label_strategy" in result
    assert result["partition_role"] == "calibration"
    assert result["strategy_selected"] is False
    assert "recommended_strategy" not in result

    assert result["global_strategy"]["selected_threshold"] in {
        0.3, 0.5, 0.7
    }

    assert len(
        result["per_label_strategy"]["selected_thresholds"]
    ) == 3


def test_evaluate_thresholds_scores_frozen_strategies(validation_data):
    y_true, y_prob, masks, fitted = _fit_threshold_test_data(
        validation_data
    )

    original_global = fitted["global_strategy"]["selected_threshold"]
    original_per_label = list(
        fitted["per_label_strategy"]["selected_thresholds"]
    )

    result = evaluate_thresholds(
        y_true,
        y_prob,
        masks=masks,
        labels=["EC1", "EC2", "EC3"],
        metric_evaluator=_threshold_test_evaluator,
        fitted_thresholds=fitted,
        split="validation",
    )

    assert result["partition_role"] == "assessment"
    assert result["thresholds_refitted"] is False
    assert result["strategy_selected"] is False

    assert "metrics" in result["global_strategy"]
    assert "metrics" in result["per_label_strategy"]

    assert (
        result["global_strategy"]["selected_threshold"]
        == original_global
    )
    assert (
        result["per_label_strategy"]["selected_thresholds"]
        == original_per_label
    )


def test_evaluate_thresholds_rejects_non_validation_split(validation_data):
    y_true, y_prob, masks, fitted = _fit_threshold_test_data(
        validation_data
    )

    with pytest.raises(ValueError, match="validation split"):
        evaluate_thresholds(
            y_true,
            y_prob,
            masks=masks,
            labels=["EC1", "EC2", "EC3"],
            metric_evaluator=_threshold_test_evaluator,
            fitted_thresholds=fitted,
            split="test",
        )


def test_evaluate_thresholds_rejects_non_calibration_thresholds(
    validation_data,
):
    y_true, y_prob, masks, fitted = _fit_threshold_test_data(
        validation_data
    )

    fitted["partition_role"] = "assessment"

    with pytest.raises(ValueError, match="calibration partition"):
        evaluate_thresholds(
            y_true,
            y_prob,
            masks=masks,
            labels=["EC1", "EC2", "EC3"],
            metric_evaluator=_threshold_test_evaluator,
            fitted_thresholds=fitted,
            split="validation",
        )




def test_benchmark_integration_uses_shared_partition(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate_and_assess_benchmarks(
        y_true,
        y_prob,
        benchmark_a_mask=masks,
        benchmark_b_mask=masks,
        labels=["EC1", "EC2", "EC3"],
        metric_evaluator=_threshold_test_evaluator,
        threshold_grid=[0.3, 0.5, 0.7],
        random_seed=42,
    )

    partition = result["partition"]

    assert result["strategy_selected"] is False
    assert result["test_split_accessed"] is False

    assert set(partition["calibration_indices"]).isdisjoint(
        partition["assessment_indices"]
    )

    assert len(partition["calibration_indices"]) == 4
    assert len(partition["assessment_indices"]) == 2

    assert set(result["benchmarks"]) == {
        "benchmark_a",
        "benchmark_b",
    }


def test_benchmark_integration_returns_both_strategies(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate_and_assess_benchmarks(
        y_true,
        y_prob,
        benchmark_a_mask=masks,
        benchmark_b_mask=masks,
        labels=["EC1", "EC2", "EC3"],
        metric_evaluator=_threshold_test_evaluator,
        threshold_grid=[0.3, 0.5, 0.7],
    )

    for benchmark in ("benchmark_a", "benchmark_b"):
        benchmark_result = result["benchmarks"][benchmark]

        assert "global_strategy" in benchmark_result["calibration"]
        assert "per_label_strategy" in benchmark_result["calibration"]

        assert "global_strategy" in benchmark_result["assessment"]
        assert "per_label_strategy" in benchmark_result["assessment"]


def test_benchmark_integration_does_not_select_strategy(validation_data):
    y_true, y_prob, masks = validation_data

    result = calibrate_and_assess_benchmarks(
        y_true,
        y_prob,
        benchmark_a_mask=masks,
        benchmark_b_mask=masks,
        labels=["EC1", "EC2", "EC3"],
        metric_evaluator=_threshold_test_evaluator,
        threshold_grid=[0.3, 0.5, 0.7],
    )

    assert result["strategy_selected"] is False

    for benchmark in result["benchmarks"].values():
        assert benchmark["calibration"]["strategy_selected"] is False
        assert benchmark["assessment"]["strategy_selected"] is False



def test_benchmark_integration_preserves_distinct_benchmark_masks(
    validation_data,
):
    y_true, y_prob, _ = validation_data

    # Benchmark A is a strict subset of Benchmark B.
    benchmark_a_mask = np.zeros((6, 3), dtype=bool)
    benchmark_b_mask = np.zeros((6, 3), dtype=bool)

    benchmark_a_mask[0, 0] = True
    benchmark_a_mask[2, 1] = True
    benchmark_a_mask[4, 2] = True

    benchmark_b_mask[0, 0] = True
    benchmark_b_mask[1, 1] = True
    benchmark_b_mask[2, 1] = True
    benchmark_b_mask[4, 2] = True
    benchmark_b_mask[5, 0] = True

    result = calibrate_and_assess_benchmarks(
        y_true,
        y_prob,
        benchmark_a_mask=benchmark_a_mask,
        benchmark_b_mask=benchmark_b_mask,
        labels=["EC1", "EC2", "EC3"],
        metric_evaluator=_threshold_test_evaluator,
        threshold_grid=[0.3, 0.5, 0.7],
        random_seed=42,
    )

    assessment_indices = result["partition"]["assessment_indices"]

    expected_a_entries = int(
        benchmark_a_mask[assessment_indices, :].sum()
    )
    expected_b_entries = int(
        benchmark_b_mask[assessment_indices, :].sum()
    )

    actual_a_entries = result["benchmarks"]["benchmark_a"][
        "assessment"
    ]["global_strategy"]["metrics"]["known_target_entries"]

    actual_b_entries = result["benchmarks"]["benchmark_b"][
        "assessment"
    ]["global_strategy"]["metrics"]["known_target_entries"]

    assert actual_a_entries == expected_a_entries
    assert actual_b_entries == expected_b_entries
    assert actual_a_entries != actual_b_entries

