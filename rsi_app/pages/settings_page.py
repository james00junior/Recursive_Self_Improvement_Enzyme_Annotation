
"""Settings page for the RSI-Enzyme desktop application."""

from __future__ import annotations

import torch

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rsi_app.settings_manager import SettingsManager


class SettingsPage(QWidget):
    """Configure and persist application preferences."""

    def __init__(self) -> None:
        super().__init__()

        self.settings_manager = SettingsManager()

        self._build_ui()
        self._load_settings()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(40, 35, 40, 35)
        root_layout.setSpacing(22)

        heading = QLabel("Settings")
        heading.setObjectName("pageHeading")

        subtitle = QLabel(
            "Configure prediction defaults and application preferences."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)

        root_layout.addWidget(heading)
        root_layout.addWidget(subtitle)

        # Prediction settings
        prediction_group = QGroupBox("Prediction settings")
        prediction_layout = QFormLayout(prediction_group)
        prediction_layout.setSpacing(14)

        self.threshold_input = QDoubleSpinBox()
        self.threshold_input.setRange(0.0, 1.0)
        self.threshold_input.setDecimals(3)
        self.threshold_input.setSingleStep(0.05)
        self.threshold_input.setToolTip(
            "Minimum probability required for an EC prediction."
        )

        self.top_k_input = QSpinBox()
        self.top_k_input.setRange(1, 1595)
        self.top_k_input.setToolTip(
            "Maximum number of EC predictions returned per sequence."
        )

        self.batch_size_input = QSpinBox()
        self.batch_size_input.setRange(1, 512)
        self.batch_size_input.setToolTip(
            "Initial inference batch size. The inference service "
            "can reduce it automatically if memory is insufficient."
        )

        prediction_layout.addRow(
            "Confidence threshold:",
            self.threshold_input,
        )
        prediction_layout.addRow(
            "Maximum predictions (top-K):",
            self.top_k_input,
        )
        prediction_layout.addRow(
            "Inference batch size:",
            self.batch_size_input,
        )

        root_layout.addWidget(prediction_group)

        # Application preferences
        preferences_group = QGroupBox("Application preferences")
        preferences_layout = QFormLayout(preferences_group)
        preferences_layout.setSpacing(14)

        self.theme_input = QComboBox()
        self.theme_input.addItems(["Light", "Dark"])

        self.default_page_input = QComboBox()
        self.default_page_input.addItems(
            [
                "Dashboard",
                "Datasets",
                "Annotation",
                "Experiments",
                "Models",
                "Settings",
            ]
        )

        preferences_layout.addRow("Theme:", self.theme_input)
        preferences_layout.addRow(
            "Default launch page:",
            self.default_page_input,
        )

        root_layout.addWidget(preferences_group)

        # Hardware information
        hardware_group = QGroupBox("Hardware")
        hardware_layout = QFormLayout(hardware_group)
        hardware_layout.setSpacing(14)

        self.device_label = QLabel(self._get_device_name())
        self.device_label.setObjectName("settingsValue")

        device_note = QLabel(
            "The inference device is selected automatically. "
            "Changing it requires restarting the application."
        )
        device_note.setObjectName("pageSubtitle")
        device_note.setWordWrap(True)

        hardware_layout.addRow("Selected device:", self.device_label)
        hardware_layout.addRow("", device_note)

        root_layout.addWidget(hardware_group)

        # Save and reset actions
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.reset_button = QPushButton("Restore defaults")
        self.reset_button.clicked.connect(self._reset_settings)

        self.save_button = QPushButton("Save settings")
        self.save_button.setObjectName("primaryButton")
        self.save_button.clicked.connect(self._save_settings)

        button_layout.addWidget(self.reset_button)
        button_layout.addWidget(self.save_button)

        root_layout.addLayout(button_layout)
        root_layout.addStretch()

    def _apply_theme_stylesheet(self, theme: str) -> None:
        """Apply the selected theme to the Settings page controls."""

        if theme == "Dark":
            self.setStyleSheet(
                """
                QGroupBox {
                    color: #e5e7eb;
                    font-size: 15px;
                    font-weight: 600;
                    border: 1px solid #374151;
                    border-radius: 8px;
                    margin-top: 12px;
                    padding: 18px 14px 14px 14px;
                }

                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 12px;
                    padding: 0 5px;
                }

                QDoubleSpinBox,
                QSpinBox,
                QComboBox {
                    min-height: 32px;
                    padding: 3px 8px;
                    border: 1px solid #4b5563;
                    border-radius: 5px;
                    background-color: #1f2937;
                    color: #e5e7eb;
                }

                QComboBox QAbstractItemView {
                    background-color: #1f2937;
                    color: #e5e7eb;
                    selection-background-color: #355985;
                    selection-color: white;
                }

                QPushButton {
                    min-height: 36px;
                    padding: 0 16px;
                    border: 1px solid #4b5563;
                    border-radius: 5px;
                    background-color: #1f2937;
                    color: #e5e7eb;
                }

                QPushButton:hover {
                    background-color: #374151;
                }

                QPushButton#primaryButton {
                    background-color: #355985;
                    color: white;
                    border: none;
                    font-weight: 600;
                }

                QPushButton#primaryButton:hover {
                    background-color: #426b9b;
                }

                QLabel#settingsValue {
                    color: #e5e7eb;
                    font-weight: 600;
                }
                """
            )

        else:
            self.setStyleSheet(
                """
                QGroupBox {
                    color: #17243a;
                    font-size: 15px;
                    font-weight: 600;
                    border: 1px solid #dce3ec;
                    border-radius: 8px;
                    margin-top: 12px;
                    padding: 18px 14px 14px 14px;
                }

                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 12px;
                    padding: 0 5px;
                }

                QDoubleSpinBox,
                QSpinBox,
                QComboBox {
                    min-height: 32px;
                    padding: 3px 8px;
                    border: 1px solid #cbd5e1;
                    border-radius: 5px;
                    background-color: white;
                    color: #17243a;
                }

                QComboBox QAbstractItemView {
                    background-color: white;
                    color: #17243a;
                    selection-background-color: #dce7f5;
                    selection-color: #17243a;
                }

                QPushButton {
                    min-height: 36px;
                    padding: 0 16px;
                    border: 1px solid #cbd5e1;
                    border-radius: 5px;
                    background-color: white;
                    color: #17243a;
                }

                QPushButton:hover {
                    background-color: #edf2f7;
                }

                QPushButton#primaryButton {
                    background-color: #29466f;
                    color: white;
                    border: none;
                    font-weight: 600;
                }

                QPushButton#primaryButton:hover {
                    background-color: #355985;
                }

                QLabel#settingsValue {
                    color: #17243a;
                    font-weight: 600;
                }
                """
            )

    @staticmethod
    def _get_device_name() -> str:
        """Report the device selected by the inference service logic."""

        if torch.backends.mps.is_available():
            return "Apple Metal (MPS)"

        if torch.cuda.is_available():
            return "NVIDIA CUDA"

        return "CPU"

    def _load_settings(self) -> None:
        """Populate controls from persisted settings."""

        settings = self.settings_manager.settings

        self.threshold_input.setValue(
            settings["prediction_threshold"]
        )
        self.top_k_input.setValue(settings["top_k"])
        self.batch_size_input.setValue(
            settings["inference_batch_size"]
        )

        self.theme_input.setCurrentText(settings["theme"])
        self.default_page_input.setCurrentText(
            settings["default_page"]
        )

        self._apply_theme_stylesheet(settings["theme"])

    def _save_settings(self) -> None:
        """Validate and persist all settings."""

        try:
            self.settings_manager.update(
                "prediction_threshold",
                self.threshold_input.value(),
            )
            self.settings_manager.update(
                "top_k",
                self.top_k_input.value(),
            )
            self.settings_manager.update(
                "inference_batch_size",
                self.batch_size_input.value(),
            )
            self.settings_manager.update(
                "theme",
                self.theme_input.currentText(),
            )
            self.settings_manager.update(
                "default_page",
                self.default_page_input.currentText(),
            )

        except (ValueError, OSError) as exc:
            QMessageBox.critical(
                self,
                "Settings error",
                f"Could not save settings:\n{exc}",
            )
            return

        QMessageBox.information(
            self,
            "Settings saved",
            "Your application settings have been saved.",
        )

    def _reset_settings(self) -> None:
        """Restore the default settings."""

        answer = QMessageBox.question(
            self,
            "Restore defaults",
            "Restore all settings to their default values?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            self.settings_manager.reset()
            self._load_settings()

        except OSError as exc:
            QMessageBox.critical(
                self,
                "Settings error",
                f"Could not restore defaults:\n{exc}",
            )
            return

        QMessageBox.information(
            self,
            "Defaults restored",
            "Application settings have been restored.",
        )
