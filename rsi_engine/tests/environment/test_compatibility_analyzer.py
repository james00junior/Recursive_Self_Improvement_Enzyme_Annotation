"""Tests for experiment environment compatibility analysis."""

import pytest

from rsi_engine.environment.compatibility_analyzer import (
    analyze_compatibility,
    analyze_environments,
)


def _inspection_result():
    return {
        "inspection_status": "completed",
        "environment": {
            "name": "test-environment",
            "python_executable": "/test/bin/python",
        },
        "inspection": {
            "python": {
                "version": "3.11.8",
            },
            "platform": {
                "system": "Darwin",
                "machine": "arm64",
            },
            "hardware": {
                "torch": {
                    "available": True,
                    "version": "2.5.0",
                    "cuda_available": False,
                    "mps_available": True,
                },
            },
            "packages": {
                "numpy": {
                    "installed": True,
                    "version": "2.1.0",
                    "importable": True,
                },
                "torch": {
                    "installed": True,
                    "version": "2.5.0",
                    "importable": True,
                },
            },
        },
        "read_only": True,
    }


def test_compatible_environment_passes_all_requirements():
    result = analyze_compatibility(
        _inspection_result(),
        {
            "python_version": ">=3.10,<3.12",
            "required_packages": ["numpy", "torch"],
            "package_versions": {
                "numpy": ">=2.0,<3.0",
            },
            "hardware": {
                "torch": True,
                "mps": True,
            },
            "platform": {
                "system": "Darwin",
                "machine": "arm64",
            },
        },
    )

    assert result["compatible"] is True
    assert result["compatibility_status"] == "compatible"
    assert result["hard_failures"] == []
    assert result["warnings"] == []
    assert result["read_only"] is True


def test_missing_required_package_is_incompatible():
    result = analyze_compatibility(
        _inspection_result(),
        {
            "required_packages": ["numpy", "transformers"],
        },
    )

    assert result["compatible"] is False
    assert result["compatibility_status"] == "incompatible"
    assert any(
        issue["code"] == "package:transformers"
        for issue in result["hard_failures"]
    )


def test_package_version_mismatch_is_incompatible():
    result = analyze_compatibility(
        _inspection_result(),
        {
            "package_versions": {
                "numpy": ">=3.0",
            },
        },
    )

    assert result["compatible"] is False
    assert any(
        issue["code"] == "package_version:numpy"
        for issue in result["hard_failures"]
    )


def test_unknown_package_version_defaults_to_warning():
    inspection = _inspection_result()
    inspection["inspection"]["packages"]["numpy"]["version"] = None

    result = analyze_compatibility(
        inspection,
        {
            "package_versions": {
                "numpy": ">=2.0",
            },
        },
    )

    assert result["compatible"] is True
    assert result["compatibility_status"] == "compatible_with_warnings"
    assert result["hard_failures"] == []
    assert any(
        issue["code"] == "package_version:numpy"
        for issue in result["warnings"]
    )


def test_unknown_package_version_can_be_treated_as_failure():
    inspection = _inspection_result()
    inspection["inspection"]["packages"]["numpy"]["version"] = None

    result = analyze_compatibility(
        inspection,
        {
            "package_versions": {
                "numpy": ">=2.0",
            },
        },
        policy={
            "unknown_package_version": "failure",
        },
    )

    assert result["compatible"] is False
    assert result["hard_failures"]


def test_missing_required_mps_is_incompatible():
    result = analyze_compatibility(
        _inspection_result(),
        {
            "hardware": {
                "mps": True,
            },
        },
    )

    assert result["compatible"] is True

    inspection = _inspection_result()
    inspection["inspection"]["hardware"]["torch"]["mps_available"] = False

    result = analyze_compatibility(
        inspection,
        {
            "hardware": {
                "mps": True,
            },
        },
    )

    assert result["compatible"] is False
    assert any(
        issue["code"] == "hardware:mps"
        for issue in result["hard_failures"]
    )


def test_platform_mismatch_is_incompatible():
    result = analyze_compatibility(
        _inspection_result(),
        {
            "platform": {
                "system": "Linux",
            },
        },
    )

    assert result["compatible"] is False
    assert any(
        issue["code"] == "platform:system"
        for issue in result["hard_failures"]
    )


def test_incomplete_inspection_is_incompatible():
    result = analyze_compatibility(
        {
            "inspection_status": "failed",
            "environment": {"name": "broken"},
        },
        {},
    )

    assert result["compatible"] is False
    assert result["compatibility_status"] == "incompatible"
    assert result["hard_failures"][0]["code"] == "inspection_incomplete"


def test_invalid_version_requirement_is_rejected():
    with pytest.raises(ValueError, match="Unsupported version constraint"):
        analyze_compatibility(
            _inspection_result(),
            {
                "python_version": "approximately 3.11",
            },
        )


def test_batch_analysis_continues_across_environment_results():
    inspection_results = {
        "results": [
            _inspection_result(),
            {
                "inspection_status": "failed",
                "environment": {"name": "broken"},
            },
        ],
    }

    result = analyze_environments(
        inspection_results,
        {
            "required_packages": ["numpy"],
        },
    )

    assert result["environment_count"] == 2
    assert result["compatible_count"] == 1
    assert result["incompatible_count"] == 1
    assert result["results"][0]["compatible"] is True
    assert result["results"][1]["compatible"] is False
    assert result["read_only"] is True


def test_invalid_requirements_are_rejected():
    with pytest.raises(ValueError, match="required_packages"):
        analyze_compatibility(
            _inspection_result(),
            {
                "required_packages": "numpy",
            },
        )


def test_version_constraints_support_multiple_operators():
    result = analyze_compatibility(
        _inspection_result(),
        {
            "python_version": ">=3.11,<3.12",
            "package_versions": {
                "numpy": ">=2.0,!=2.2.0,<3.0",
            },
        },
    )

    assert result["compatible"] is True