
"""Explicit registry of trusted RSI-Enzyme experiment handlers."""

from rsi_engine.experiments.execution.threshold_calibration_handler import (
    run_threshold_calibration,
)


def build_trusted_handler_registry():
    """Return the explicitly supported experiment handlers.

    Only handlers listed here can be dispatched through this registry.
    New experiment types must be registered deliberately.
    """
    return {
        "threshold_calibration": run_threshold_calibration,
    }
