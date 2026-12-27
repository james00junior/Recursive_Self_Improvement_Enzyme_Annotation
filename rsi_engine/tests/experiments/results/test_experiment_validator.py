
from rsi_engine.experiments.results.experiment_result_store import (
    save_experiment_result,
)

from rsi_engine.experiments.results.experiment_validator import (
    validate_experiment_result,
)

from rsi_engine.environment.environment_provenance import (
    fingerprint_environment,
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


def make_environment_snapshot(role: str) -> dict:
    environment = {
        "environment_type": "conda",
    }

    inspection = {
        "python": {
            "version": "3.11.18",
        },
    }

    return {
        "schema_version": "1.0",
        "experiment_id": "experiment_001",
        "environment_role": role,
        "recorded_at": "2026-12-27T07:00:00Z",
        "environment": environment,
        "inspection": inspection,
        "operations": [],
        "environment_fingerprint": fingerprint_environment(
            environment,
            inspection,
        ),
    }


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
    assert report["environment_valid"] is False


def test_valid_environment_provenance_is_accepted(tmp_path):
    record = make_record(tmp_path)

    record["environment_provenance"] = {
        "pre_execution": make_environment_snapshot("pre_execution"),
        "execution": make_environment_snapshot("execution"),
    }

    result = validate_experiment_result(record)

    assert result["environment_valid"] is True
    assert result["environment_findings"] == []


def test_missing_environment_provenance_is_warning(tmp_path):
    record = make_record(tmp_path)

    result = validate_experiment_result(record)

    assert result["environment_valid"] is False
    assert any(
        finding["code"] == "environment_provenance_unavailable"
        and finding["severity"] == "warning"
        for finding in result["environment_findings"]
    )


def test_missing_execution_snapshot_is_warning(tmp_path):
    record = make_record(tmp_path)

    record["environment_provenance"] = {
        "pre_execution": make_environment_snapshot("pre_execution"),
    }

    result = validate_experiment_result(record)

    assert result["environment_valid"] is False
    assert any(
        finding["code"] == "environment_snapshot_unavailable"
        for finding in result["environment_findings"]
    )


def test_environment_role_mismatch_is_rejected(tmp_path):
    record = make_record(tmp_path)

    record["environment_provenance"] = {
        "pre_execution": make_environment_snapshot("execution"),
        "execution": make_environment_snapshot("execution"),
    }

    result = validate_experiment_result(record)

    assert result["environment_valid"] is False
    assert any(
        finding["code"] == "environment_role_mismatch"
        for finding in result["environment_findings"]
    )


def test_invalid_environment_fingerprint_is_rejected(tmp_path):
    record = make_record(tmp_path)

    execution = make_environment_snapshot("execution")
    execution["environment_fingerprint"] = "invalid"

    record["environment_provenance"] = {
        "pre_execution": make_environment_snapshot("pre_execution"),
        "execution": execution,
    }

    result = validate_experiment_result(record)

    assert result["environment_valid"] is False
    assert any(
        finding["code"] == "invalid_environment_fingerprint"
        for finding in result["environment_findings"]
    )


def test_environment_failure_does_not_change_scientific_admissibility(
    tmp_path,
):
    record = make_record(
        tmp_path,
        provenance={
            "baseline": "ankh_base_cnn_frozen_baseline",
            "dataset": "CLEAN100",
            "evaluation_split": "validation",
        },
    )

    record["environment_provenance"] = {
        "pre_execution": make_environment_snapshot("pre_execution"),
        "execution": make_environment_snapshot("execution"),
    }

    valid_result = validate_experiment_result(record)

    record["environment_provenance"]["execution"][
        "environment_fingerprint"
    ] = "invalid"

    invalid_result = validate_experiment_result(record)

    assert invalid_result["environment_valid"] is False
    assert (
        invalid_result["scientifically_admissible"]
        == valid_result["scientifically_admissible"]
    )
    assert (
        invalid_result["provenance_valid"]
        == valid_result["provenance_valid"]
    )


def test_environment_fingerprint_mismatch_is_rejected(tmp_path):
    record = make_record(tmp_path)

    pre_execution = make_environment_snapshot("pre_execution")
    execution = make_environment_snapshot("execution")

    # Change environment data without updating its fingerprint.
    execution["inspection"]["python"]["version"] = "3.12.0"

    record["environment_provenance"] = {
        "pre_execution": pre_execution,
        "execution": execution,
    }

    result = validate_experiment_result(record)

    assert result["environment_valid"] is False
    assert any(
        finding["code"] == "environment_fingerprint_mismatch"
        for finding in result["environment_findings"]
    )

def test_environment_fingerprint_ignores_unfingerprinted_fields(tmp_path):
    record = make_record(tmp_path)

    pre_execution = make_environment_snapshot("pre_execution")
    execution = make_environment_snapshot("execution")

    # These fields are not part of the stable fingerprint payload.
    execution["inspection"]["hardware"] = {
        "available_memory_bytes": 4000000000,
    }

    record["environment_provenance"] = {
        "pre_execution": pre_execution,
        "execution": execution,
    }

    result = validate_experiment_result(record)

    assert result["environment_valid"] is True