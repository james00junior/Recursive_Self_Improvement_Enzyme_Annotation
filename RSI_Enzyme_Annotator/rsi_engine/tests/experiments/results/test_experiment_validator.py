from rsi_engine.experiments.results.experiment_result_store import (
    save_experiment_result,
)

from rsi_engine.experiments.results.experiment_validator import (
    validate_experiment_result,
)


def make_record(tmp_path, provenance=None, status="completed"):
    execution_result = {
        "runner_version": "1.0",
        "experiment_id": "experiment_001",
        "status": status,
        "execution_started": status != "rejected",
        "message": "Test execution.",
        "details": {"handler_result": {"macro_f1": 0.25}},
        "timestamp": "2026-12-23T08:00:00+00:00",
    }

    return save_experiment_result(
        execution_result,
        tmp_path,
        specification={"experiment_type": "threshold_calibration"},
        provenance=provenance,
    )


def test_valid_record_has_valid_structure(tmp_path):
    record = make_record(tmp_path)

    report = validate_experiment_result(record)

    assert report["structural_valid"] is True


def test_completed_execution_is_valid(tmp_path):
    record = make_record(tmp_path)

    report = validate_experiment_result(record)

    assert report["execution_valid"] is True


def test_failed_execution_is_not_valid(tmp_path):
    record = make_record(tmp_path, status="failed")

    report = validate_experiment_result(record)

    assert report["execution_valid"] is False


def test_missing_provenance_is_not_valid(tmp_path):
    record = make_record(tmp_path)

    report = validate_experiment_result(record)

    assert report["provenance_valid"] is False


def test_complete_validation_provenance_is_recognized(tmp_path):
    record = make_record(
        tmp_path,
        provenance={
            "baseline": "ankh_base_cnn_frozen_baseline",
            "dataset": "CLEAN100",
            "evaluation_split": "validation",
        },
    )

    report = validate_experiment_result(record)

    assert report["provenance_valid"] is True
    assert report["scientifically_admissible"] is False


def test_test_split_is_not_scientifically_admissible(tmp_path):
    record = make_record(
        tmp_path,
        provenance={
            "baseline": "ankh_base_cnn_frozen_baseline",
            "dataset": "CLEAN100",
            "evaluation_split": "test",
        },
    )

    report = validate_experiment_result(record)

    assert report["scientifically_admissible"] is False
    assert any(
        finding["code"] == "invalid_evaluation_split"
        for finding in report["findings"]
    )


def test_experiment_id_mismatch_is_rejected(tmp_path):
    record = make_record(tmp_path)
    record["runner_result"]["experiment_id"] = "different_experiment"

    report = validate_experiment_result(record)

    assert report["structural_valid"] is False


def test_non_dictionary_record_is_rejected():
    report = validate_experiment_result(None)

    assert report["structural_valid"] is False