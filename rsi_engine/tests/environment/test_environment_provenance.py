
import json

import pytest

from rsi_engine.environment.environment_provenance import (
    build_environment_provenance,
    fingerprint_environment,
    load_environment_provenance,
    save_environment_provenance
)



@pytest.fixture
def inspection_result():
    return {
        "inspector_version": "1.0",
        "environment": {
            "name": "rsi-enzyme",
            "environment_type": "conda",
            "environment_path": "/opt/conda/envs/rsi-enzyme",
            "python_executable": "/opt/conda/envs/rsi-enzyme/bin/python",
            "is_active": True,
        },
        "inspection_status": "completed",
        "inspection": {
            "python": {
                "version": "3.11.18",
                "implementation": "CPython",
                "executable": "/opt/conda/envs/rsi-enzyme/bin/python",
            },
            "platform": {
                "system": "Darwin",
                "release": "26.6.2",
                "machine": "arm64",
                "platform": "macOS",
            },
            "hardware": {
                "torch": {
                    "available": True,
                    "version": "2.15.0",
                    "cuda_available": False,
                    "mps_available": True,
                },
                "cpu_count": 10,
                "available_memory_bytes": 8000000000,
                "total_memory_bytes": 16000000000,
            },
            "packages": {
                "numpy": {
                    "installed": True,
                    "version": "2.4.6",
                    "import_name": "numpy",
                    "importable": True,
                    "error": None,
                },
                "torch": {
                    "installed": True,
                    "version": "2.15.0",
                    "import_name": "torch",
                    "importable": True,
                    "error": None,
                },
                "transformers": {
                    "installed": True,
                    "version": "5.27.0",
                    "import_name": "transformers",
                    "importable": True,
                    "error": None,
                },
                "missing-package": {
                    "installed": False,
                    "version": None,
                    "import_name": "missing_package",
                    "importable": False,
                    "error": None,
                },
            },
            "inspection_errors": [],
        },
        "error": None,
        "read_only": True,
    }


def test_builds_pre_execution_provenance(inspection_result):
    record = build_environment_provenance(
        inspection_result,
        experiment_id="experiment-001",
        recorded_at="2026-12-26T18:00:00Z",
    )

    assert record["schema_version"] == "1.0"
    assert record["experiment_id"] == "experiment-001"
    assert record["environment_role"] == "pre_execution"
    assert record["environment"]["name"] == "rsi-enzyme"
    assert record["inspection"]["python"]["version"] == "3.11.18"
    assert record["inspection"]["packages"]["torch"]["version"] == "2.15.0"
    assert len(record["environment_fingerprint"]) == 64


def test_records_execution_environment_separately(inspection_result):
    candidate = build_environment_provenance(
        inspection_result,
        environment_role="pre_execution",
    )
    execution = build_environment_provenance(
        inspection_result,
        environment_role="execution",
    )

    assert candidate["environment_role"] == "pre_execution"
    assert execution["environment_role"] == "execution"


def test_records_operation_results(inspection_result):
    operations = [
        {
            "operation": "dependency_installation",
            "status": "success",
            "installed": ["numpy==2.4.6"],
        }
    ]

    record = build_environment_provenance(
        inspection_result,
        operation_results=operations,
    )

    assert record["operations"] == operations


def test_fingerprint_is_stable_across_experiments_and_timestamps(
    inspection_result,
):
    first = build_environment_provenance(
        inspection_result,
        experiment_id="experiment-001",
        recorded_at="2026-12-26T18:00:00Z",
    )
    second = build_environment_provenance(
        inspection_result,
        experiment_id="experiment-002",
        recorded_at="2026-12-27T18:00:00Z",
    )

    assert (
        first["environment_fingerprint"]
        == second["environment_fingerprint"]
    )


def test_fingerprint_changes_when_package_version_changes(
    inspection_result,
):
    changed = json.loads(json.dumps(inspection_result))
    changed["inspection"]["packages"]["numpy"]["version"] = "2.5.0"

    original_fingerprint = fingerprint_environment(
        inspection_result["environment"],
        inspection_result["inspection"],
    )
    changed_fingerprint = fingerprint_environment(
        changed["environment"],
        changed["inspection"],
    )

    assert original_fingerprint != changed_fingerprint


def test_fingerprint_ignores_transient_memory_measurement(
    inspection_result,
):
    changed = json.loads(json.dumps(inspection_result))
    changed["inspection"]["hardware"]["available_memory_gb"] = 3.0

    original = fingerprint_environment(
        inspection_result["environment"],
        inspection_result["inspection"],
    )
    updated = fingerprint_environment(
        changed["environment"],
        changed["inspection"],
    )

    assert original == updated


def test_rejects_unsuccessful_inspection(inspection_result):
    inspection_result["inspection_status"] = "failed"

    with pytest.raises(ValueError, match="unsuccessful inspection"):
        build_environment_provenance(inspection_result)

def test_rejects_missing_environment():
    with pytest.raises(ValueError, match="environment"):
        build_environment_provenance({"inspection": {}})


def test_rejects_missing_inspection():
    with pytest.raises(ValueError, match="inspection"):
        build_environment_provenance({"environment": {}})


def test_rejects_invalid_environment_role(inspection_result):
    with pytest.raises(ValueError, match="environment_role"):
        build_environment_provenance(
            inspection_result,
            environment_role="candidate",
        )


def test_rejects_invalid_timestamp(inspection_result):
    with pytest.raises(ValueError, match="ISO timestamp"):
        build_environment_provenance(
            inspection_result,
            recorded_at="not-a-timestamp",
        )


def test_rejects_timezone_naive_timestamp(inspection_result):
    with pytest.raises(ValueError, match="timezone"):
        build_environment_provenance(
            inspection_result,
            recorded_at="2026-12-26T18:00:00",
        )


def test_rejects_non_json_operation_result(inspection_result):
    with pytest.raises(ValueError, match="JSON-serializable"):
        build_environment_provenance(
            inspection_result,
            operation_results=[{"unexpected": object()}],
        )


def test_saves_and_loads_provenance(inspection_result, tmp_path):
    record = build_environment_provenance(
        inspection_result,
        experiment_id="experiment-001",
    )
    output_path = tmp_path / "environment_provenance.json"

    saved_path = save_environment_provenance(record, output_path)
    loaded = load_environment_provenance(saved_path)

    assert saved_path == output_path
    assert loaded == record


def test_does_not_overwrite_existing_record_by_default(
    inspection_result,
    tmp_path,
):
    record = build_environment_provenance(inspection_result)
    output_path = tmp_path / "environment_provenance.json"
    output_path.write_text('{"existing": true}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_environment_provenance(record, output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "existing": True
    }


def test_allows_explicit_overwrite(inspection_result, tmp_path):
    record = build_environment_provenance(inspection_result)
    output_path = tmp_path / "environment_provenance.json"
    output_path.write_text('{"existing": true}', encoding="utf-8")

    save_environment_provenance(
        record,
        output_path,
        overwrite=True,
    )

    assert load_environment_provenance(output_path) == record


def test_rejects_invalid_json_file(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid provenance JSON"):
        load_environment_provenance(path)


def test_rejects_unsupported_schema_version(tmp_path):
    path = tmp_path / "unsupported.json"
    path.write_text(
        json.dumps({"schema_version": "99.0"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported"):
        load_environment_provenance(path)



def test_fingerprint_changes_when_torch_version_changes(
    inspection_result,
):
    changed = json.loads(json.dumps(inspection_result))
    changed["inspection"]["hardware"]["torch"]["version"] = "2.16.0"

    original = fingerprint_environment(
        inspection_result["environment"],
        inspection_result["inspection"],
    )
    updated = fingerprint_environment(
        changed["environment"],
        changed["inspection"],
    )

    assert original != updated


def test_failed_executor_operation_is_preserved(inspection_result):
    failed_operation = {
        "operation": "install_dependencies",
        "execution_status": "failed",
        "executed": True,
        "error": "Package installation failed",
    }

    record = build_environment_provenance(
        inspection_result,
        operation_results=[failed_operation],
    )

    assert record["operations"][0]["execution_status"] == "failed"
    assert record["operations"][0]["error"] == "Package installation failed"
