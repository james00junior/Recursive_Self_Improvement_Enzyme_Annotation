
"""Tests for the trusted experiment handler registry."""

from rsi_engine.experiments.execution.threshold_calibration_handler import (
    run_threshold_calibration,
)
from rsi_engine.experiments.execution.trusted_handler_registry import (
    build_trusted_handler_registry,
)


def test_registry_contains_threshold_calibration_handler():
    handlers = build_trusted_handler_registry()

    assert "threshold_calibration" in handlers
    assert handlers["threshold_calibration"] is run_threshold_calibration


def test_registry_does_not_register_unimplemented_experiments():
    handlers = build_trusted_handler_registry()

    assert "encoder_finetuning_comparison" not in handlers


def test_registry_returns_independent_dictionaries():
    first = build_trusted_handler_registry()
    second = build_trusted_handler_registry()

    assert first is not second
    assert first == second
