from pathlib import Path

import pytest

from rsi_engine.experiments.results.experiment_result_store import (
    list_experiment_results,
    load_experiment_result,
    save_experiment_result,
)


def make_execution_result(
    experiment_id="experiment_001",
    status="completed",
):
    return {
        "runner_version": "1.0",
        "experiment_id": experiment_id,
        "status": status,
        "execution_started": status != "rejected",
        "message": "Test execution result.",
        "details": {
            "handler_result": {
                "macro_f1": 0.25,
                "micro_f1": 0.40,
            }
        },
        "timestamp": "2026-12-23T08:00:00+00:00",
    }


def test_result_is_saved_and_loaded(tmp_path: Path):
    result = make_execution_result()

    saved = save_experiment_result(result, tmp_path)

    loaded = load_experiment_result(
        tmp_path,
        saved["run_id"],
    )

    assert loaded == saved
    assert loaded["experiment_id"] == "experiment_001"
    assert loaded["runner_result"] == result


def test_each_execution_receives_a_unique_run_id(tmp_path: Path):
    result = make_execution_result()

    first = save_experiment_result(result, tmp_path)
    second = save_experiment_result(result, tmp_path)

    assert first["run_id"] != second["run_id"]
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_results_can_be_filtered_by_experiment_id(tmp_path: Path):
    save_experiment_result(
        make_execution_result("experiment_001"),
        tmp_path,
    )
    save_experiment_result(
        make_execution_result("experiment_002"),
        tmp_path,
    )

    results = list_experiment_results(
        tmp_path,
        experiment_id="experiment_001",
    )

    assert len(results) == 1
    assert results[0]["experiment_id"] == "experiment_001"


def test_failed_execution_is_preserved(tmp_path: Path):
    result = make_execution_result(status="failed")

    saved = save_experiment_result(result, tmp_path)

    assert saved["runner_result"]["status"] == "failed"


def test_specification_and_provenance_are_preserved(tmp_path: Path):
    specification = {"experiment_type": "threshold_calibration"}
    provenance = {"baseline": "ankh_base_cnn_frozen_baseline"}

    saved = save_experiment_result(
        make_execution_result(),
        tmp_path,
        specification=specification,
        provenance=provenance,
    )

    assert saved["specification"] == specification
    assert saved["provenance"] == provenance


def test_invalid_execution_result_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="missing required fields"):
        save_experiment_result(
            {"experiment_id": "experiment_001"},
            tmp_path,
        )


def test_non_json_serializable_details_are_rejected(tmp_path: Path):
    result = make_execution_result()
    result["details"]["invalid"] = object()

    with pytest.raises(ValueError, match="JSON-serializable"):
        save_experiment_result(result, tmp_path)


def test_missing_run_id_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_experiment_result(
            tmp_path,
            "0123456789abcdef0123456789abcdef",
        )



def test_environment_provenance_is_preserved_and_loaded(tmp_path: Path):
    environment_provenance = {
        "pre_execution": {
            "environment_fingerprint": "pre_fingerprint",
            "environment_role": "pre_execution",
        },
        "execution": {
            "environment_fingerprint": "execution_fingerprint",
            "environment_role": "execution",
        },
    }

    result = make_execution_result()
    result["details"]["environment_provenance"] = (
        environment_provenance
    )

    saved = save_experiment_result(result, tmp_path)

    loaded = load_experiment_result(
        tmp_path,
        saved["run_id"],
    )

    assert saved["environment_provenance"] == environment_provenance
    assert loaded["environment_provenance"] == environment_provenance

    # The original runner result must remain unchanged.
    assert loaded["runner_result"] == result


def test_missing_environment_provenance_is_recorded_as_none(
    tmp_path: Path,
):
    result = make_execution_result()

    saved = save_experiment_result(result, tmp_path)

    loaded = load_experiment_result(
        tmp_path,
        saved["run_id"],
    )

    assert saved["environment_provenance"] is None
    assert loaded["environment_provenance"] is None


def test_invalid_environment_provenance_is_rejected(
    tmp_path: Path,
):
    result = make_execution_result()
    result["details"]["environment_provenance"] = [
        "invalid",
        "provenance",
    ]

    with pytest.raises(
        ValueError,
        match="Environment provenance must be a dictionary",
    ):
        save_experiment_result(result, tmp_path)