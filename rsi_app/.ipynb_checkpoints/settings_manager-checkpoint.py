
"""Persistent application settings for RSI-Enzyme."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class SettingsManager:
    """Load, validate, and persist application preferences."""

    DEFAULT_SETTINGS = {
        "prediction_threshold": 0.5,
        "top_k": 10,
        "inference_batch_size": 64,
        "theme": "Light",
        "default_page": "Dashboard",
    }

    def __init__(self) -> None:
        self.settings_path = (
            Path(__file__).resolve().parent / "settings.json"
        )

        self.settings = self.DEFAULT_SETTINGS.copy()
        self.load()

    def load(self) -> dict[str, Any]:
        """Load settings, falling back to defaults when necessary."""

        if not self.settings_path.is_file():
            self.settings = self.DEFAULT_SETTINGS.copy()
            return self.settings.copy()

        try:
            with self.settings_path.open(
                "r", encoding="utf-8"
            ) as file:
                saved_settings = json.load(file)

            if not isinstance(saved_settings, dict):
                raise ValueError("Settings file must contain a JSON object.")

            loaded = self.DEFAULT_SETTINGS.copy()
            loaded.update(saved_settings)

            self.settings = self._validate(loaded)

        except (OSError, json.JSONDecodeError, ValueError):
            self.settings = self.DEFAULT_SETTINGS.copy()

        return self.settings.copy()

    def _validate(
        self,
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate supported settings and restore invalid values."""

        validated = self.DEFAULT_SETTINGS.copy()

        threshold = settings.get("prediction_threshold")
        if (
            isinstance(threshold, (int, float))
            and not isinstance(threshold, bool)
            and 0.0 <= threshold <= 1.0
        ):
            validated["prediction_threshold"] = float(threshold)

        top_k = settings.get("top_k")
        if (
            isinstance(top_k, int)
            and not isinstance(top_k, bool)
            and top_k >= 1
        ):
            validated["top_k"] = top_k

        batch_size = settings.get("inference_batch_size")
        if (
            isinstance(batch_size, int)
            and not isinstance(batch_size, bool)
            and batch_size >= 1
        ):
            validated["inference_batch_size"] = batch_size

        if settings.get("theme") in ("Light", "Dark"):
            validated["theme"] = settings["theme"]

        if settings.get("default_page") in (
            "Dashboard",
            "Datasets",
            "Annotation",
            "Experiments",
            "Models",
            "Settings",
        ):
            validated["default_page"] = settings["default_page"]

        return validated

    def get(self, key: str) -> Any:
        """Return one setting."""

        if key not in self.DEFAULT_SETTINGS:
            raise KeyError(f"Unknown setting: {key}")

        return self.settings[key]

    def update(self, key: str, value: Any) -> None:
        """Update and persist one setting."""

        if key not in self.DEFAULT_SETTINGS:
            raise KeyError(f"Unknown setting: {key}")

        updated = self.settings.copy()
        updated[key] = value

        validated = self._validate(updated)

        if validated[key] != value:
            raise ValueError(
                f"Invalid value for setting '{key}': {value!r}"
            )

        self.settings = validated
        self.save()

    def save(self) -> None:
        """Persist current settings as JSON."""

        self.settings = self._validate(self.settings)

        self.settings_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.settings_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                self.settings,
                file,
                indent=4,
            )
            file.write("\n")

    def reset(self) -> None:
        """Restore and persist default settings."""

        self.settings = self.DEFAULT_SETTINGS.copy()
        self.save()
