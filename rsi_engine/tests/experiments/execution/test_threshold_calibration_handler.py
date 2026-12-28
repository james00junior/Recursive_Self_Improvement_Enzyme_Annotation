
"""Tests for the threshold calibration execution handler."""

import numpy as np
import pytest

from rsi_engine.experiments.execution.threshold_calibration_handler import (
    _build_threshold_grid,
    _json_safe,
    run_threshold_calibration,
)


def test_threshold_grid_uses_specification_values():
    parameter_space = {
        "global_threshold": {
            "minimum": 0.05,
            "maximum": 0.95,
            "step": 0.05,
        }
    }

    grid = _build_threshold_grid(parameter_space)

    assert len(grid) == 19
    assert grid[0] == pytest.approx(0.05)
    assert grid[-1] == pytest.approx(0.95)
    assert 0.5 in grid


def test_threshold_grid_rejects_missing_configuration():
    with pytest.raises(ValueError):
        _build_threshold_grid({})


def test_threshold_grid_rejects_invalid_step():
    parameter_space = {
        "global_threshold": {
            "minimum": 0.05,
            "maximum": 0.95,
            "step": 0.07,
        }
    }

    with pytest.raises(ValueError):
        _build_threshold_grid(parameter_space)


def test_json_safe_converts_numpy_values():
    result = _json_safe({
        "array": np.array([1, 2, 3]),
        "integer": np.int64(5),
        "finite": np.float64(0.75),
        "undefined": np.float64(np.nan),
    })

    assert result["array"] == [1, 2, 3]
    assert result["integer"] == 5
    assert result["finite"] == pytest.approx(0.75)
    assert result["undefined"] is None


def test_handler_rejects_wrong_experiment_type():
    with pytest.raises(ValueError, match="Unsupported experiment type"):
        run_threshold_calibration(
            {"experiment_type": "encoder_finetuning_comparison"},
            {}
        )


def test_handler_rejects_missing_execution_context():
    with pytest.raises(ValueError, match="Execution context experiment ID mismatch"):
        run_threshold_calibration(
            {
                "experiment_type": "threshold_calibration",
                "experiment_id": "RSI-EXP-001",
            },
            {},
        )
