
"""Model registry page for the RSI-Enzyme desktop application."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ModelsPage(QWidget):
    """Display locally available enzyme prediction models."""

    def __init__(self) -> None:
        super().__init__()

        self.project_dir = Path(__file__).resolve().parents[2]

        self.model_dir = (
            self.project_dir
            / "outputs"
            / "ankh_base_cnn_frozen_baseline"
        )

        self.checkpoint_path = (
            self.model_dir / "checkpoints" / "best_model.pt"
        )
        self.config_path = self.model_dir / "config.json"
        self.labels_path = self.model_dir / "labels.json"

        self._build_ui()
        self.refresh_model_info()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(18)

        heading = QLabel("Models")
        heading.setObjectName("pageHeading")

        subtitle = QLabel(
            "View and manage locally available enzyme prediction models."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)

        layout.addWidget(heading)
        layout.addWidget(subtitle)

        self.model_title = QLabel("Ankh Base + CNN")
        self.model_title.setObjectName("modelTitle")

        self.model_description = QLabel(
            "Frozen Ankh encoder with a CNN classification head."
        )
        self.model_description.setObjectName("pageSubtitle")
        self.model_description.setWordWrap(True)

        layout.addSpacing(8)
        layout.addWidget(self.model_title)
        layout.addWidget(self.model_description)

        self.status_label = QLabel()
        self.status_label.setObjectName("modelStatus")
        layout.addWidget(self.status_label)

        grid = QGridLayout()
        grid.setSpacing(14)

        self.architecture_value = self._add_info_card(
            grid, 0, 0, "Architecture", "Not available"
        )
        self.labels_value = self._add_info_card(
            grid, 0, 1, "EC labels", "Not available"
        )
        self.checkpoint_value = self._add_info_card(
            grid, 1, 0, "Checkpoint size", "Not available"
        )
        self.encoder_value = self._add_info_card(
            grid, 1, 1, "Encoder", "Not available"
        )

        layout.addLayout(grid)

        path_heading = QLabel("Model location")
        path_heading.setObjectName("sectionHeading")
        layout.addWidget(path_heading)

        self.path_label = QLabel(str(self.model_dir))
        self.path_label.setObjectName("modelPath")
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)

        self.refresh_label = QLabel()
        self.refresh_label.setObjectName("pageSubtitle")
        self.refresh_label.setWordWrap(True)
        layout.addWidget(self.refresh_label)

        # Refresh model information button
        self.refresh_button = QPushButton(
            "Refresh Model Information"
        )
        self.refresh_button.setFixedSize(230, 42)
        self.refresh_button.clicked.connect(
            self.refresh_model_info
        )

        layout.addWidget(self.refresh_button)
        layout.addStretch()

        self.setStyleSheet(
            """
            QLabel#modelTitle {
                color: #17243a;
                font-size: 21px;
                font-weight: 600;
            }

            QLabel#modelStatus {
                color: #18794e;
                font-size: 13px;
                font-weight: 600;
                padding: 8px 0;
            }

            QLabel#sectionHeading {
                color: #17243a;
                font-size: 16px;
                font-weight: 600;
                margin-top: 12px;
            }

            QLabel#modelPath {
                color: #526176;
                font-size: 12px;
                background-color: #ffffff;
                border: 1px solid #dce3ec;
                border-radius: 6px;
                padding: 12px;
            }

            QFrame#infoCard {
                background-color: white;
                border: 1px solid #e1e7ef;
                border-radius: 8px;
            }

            QLabel#cardTitle {
                color: #65748b;
                font-size: 12px;
            }

            QLabel#cardValue {
                color: #17243a;
                font-size: 18px;
                font-weight: 600;
            }

            QPushButton {
                background-color: #29466f;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 16px;
                font-size: 13px;
            }

            QPushButton:hover {
                background-color: #355a89;
            }

            QPushButton:pressed {
                background-color: #203957;
            }
            """
        )

    @staticmethod
    def _add_info_card(
        grid: QGridLayout,
        row: int,
        column: int,
        title: str,
        value: str,
    ) -> QLabel:
        card = QFrame()
        card.setObjectName("infoCard")

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 16, 18, 16)
        card_layout.setSpacing(8)

        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")

        value_label = QLabel(value)
        value_label.setObjectName("cardValue")
        value_label.setWordWrap(True)

        card_layout.addWidget(title_label)
        card_layout.addWidget(value_label)

        grid.addWidget(card, row, column)

        return value_label

    def refresh_model_info(self) -> None:
        """Read model metadata without loading the checkpoint into memory."""

        self.refresh_button.setEnabled(False)
        self.refresh_button.setText("Refreshing...")

        required_files = {
            "checkpoint": self.checkpoint_path,
            "configuration": self.config_path,
            "label vocabulary": self.labels_path,
        }

        try:
            missing = [
                name
                for name, path in required_files.items()
                if not path.is_file()
            ]

            if missing:
                self.status_label.setText(
                    "Model incomplete — missing: " + ", ".join(missing)
                )
                self.status_label.setStyleSheet("color: #b42318;")
                self.refresh_label.setText(
                    "Check that the training artifacts exist "
                    "in the model directory."
                )
                return

            with self.config_path.open(
                "r", encoding="utf-8"
            ) as file:
                config = json.load(file)

            with self.labels_path.open(
                "r", encoding="utf-8"
            ) as file:
                labels = json.load(file)

            if not isinstance(labels, list):
                raise ValueError(
                    "The label vocabulary is not a list."
                )

            checkpoint_size = self.checkpoint_path.stat().st_size
            checkpoint_size_gb = checkpoint_size / (1024 ** 3)

            self.architecture_value.setText("Ankh + CNN")
            self.labels_value.setText(f"{len(labels):,}")
            self.checkpoint_value.setText(
                f"{checkpoint_size_gb:.2f} GB"
            )
            self.encoder_value.setText(
                config.get("model_name", "Unknown")
            )

            self.status_label.setText(
                "Available — checkpoint and metadata files found"
            )
            self.status_label.setStyleSheet("color: #18794e;")

            self.refresh_label.setText(
                "Baseline model. Checkpoint availability has been "
                "verified by checking the saved files. Model weights "
                "are not loaded until inference is requested."
            )

        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self.status_label.setText(
                "Unable to read model metadata."
            )
            self.status_label.setStyleSheet("color: #b42318;")
            self.refresh_label.setText(str(exc))

        finally:
            self.refresh_button.setEnabled(True)
            self.refresh_button.setText(
                "Refresh Model Information"
            )
