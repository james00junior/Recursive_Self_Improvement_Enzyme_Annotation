
"""Experiments page for the RSI-Enzyme desktop application."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ExperimentsPage(QWidget):
    """Display locally recorded training and evaluation experiments."""

    def __init__(self) -> None:
        super().__init__()

        self.project_dir = Path(__file__).resolve().parents[2]
        self.experiments_dir = self.project_dir / "outputs"

        self._build_ui()
        self.refresh_experiments()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(40, 30, 40, 30)
        root_layout.setSpacing(14)

        heading = QLabel("Experiments")
        heading.setObjectName("pageHeading")

        subtitle = QLabel(
            "Review recorded training runs, validation benchmarks, "
            "and model evaluation results."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)

        root_layout.addWidget(heading)
        root_layout.addWidget(subtitle)

        self.refresh_button = QPushButton("Refresh Experiments")
        self.refresh_button.setFixedSize(190, 40)
        self.refresh_button.clicked.connect(self.refresh_experiments)
        root_layout.addWidget(self.refresh_button, alignment=Qt.AlignLeft)

        self.status_label = QLabel("Loading experiment information...")
        self.status_label.setObjectName("experimentStatus")
        root_layout.addWidget(self.status_label)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 4, 8, 4)
        self.content_layout.setSpacing(18)

        self.scroll_area.setWidget(self.content)
        root_layout.addWidget(self.scroll_area, stretch=1)

        self.setStyleSheet(
            """
            QLabel#experimentTitle {
                color: #17243a;
                font-size: 21px;
                font-weight: 600;
            }

            QLabel#sectionHeading {
                color: #17243a;
                font-size: 16px;
                font-weight: 600;
                margin-top: 8px;
            }

            QLabel#experimentStatus {
                color: #18794e;
                font-size: 13px;
                font-weight: 600;
                padding: 4px 0;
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

            QLabel#detailText {
                color: #526176;
                font-size: 12px;
            }

            QFrame#infoCard {
                background-color: white;
                border: 1px solid #e1e7ef;
                border-radius: 8px;
            }

            QTableWidget {
                background-color: white;
                alternate-background-color: #f5f7fa;
                color: #26364d;
                border: 1px solid #e1e7ef;
                border-radius: 6px;
                gridline-color: #e8edf3;
                font-size: 12px;
            }

            QHeaderView::section {
                background-color: #edf1f6;
                color: #34445c;
                border: none;
                border-bottom: 1px solid #dce3ec;
                padding: 9px 6px;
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

            QPushButton:disabled {
                background-color: #8795a8;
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
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(7)

        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")

        value_label = QLabel(value)
        value_label.setObjectName("cardValue")
        value_label.setWordWrap(True)

        card_layout.addWidget(title_label)
        card_layout.addWidget(value_label)

        grid.addWidget(card, row, column)
        return value_label

    @staticmethod
    def _add_section_title(
        layout: QVBoxLayout,
        title: str,
    ) -> None:
        label = QLabel(title)
        label.setObjectName("sectionHeading")
        layout.addWidget(label)

    @staticmethod
    def _format_metric(value: Any) -> str:
        if isinstance(value, (int, float)):
            return f"{value:.6f}"
        return str(value)

    @staticmethod
    def _make_table(
        headers: list[str],
        rows: list[list[str]],
    ) -> QTableWidget:
        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.verticalHeader().setVisible(False)

        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)

                if column_index > 0:
                    item.setTextAlignment(
                        Qt.AlignRight | Qt.AlignVCenter
                    )

                table.setItem(row_index, column_index, item)

        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        table.horizontalHeader().setStretchLastSection(True)
        table.setMinimumHeight(
            min(300, max(90, (len(rows) + 1) * 34))
        )

        return table

    def _clear_content(self) -> None:
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.deleteLater()

    def _load_json(self, path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {path.name}")

        return data

    def _load_history(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def _add_overview(
        self,
        record: dict[str, Any],
        summary: dict[str, Any],
        model_dir: Path,
    ) -> None:
        config = record.get("training_config", {})
        artifacts = record.get("artifacts", {})
        artifact_files = artifacts.get("files", {})

        experiment_title = QLabel(model_dir.name)
        experiment_title.setObjectName("experimentTitle")
        self.content_layout.addWidget(experiment_title)

        description = QLabel(
            "Baseline experiment using a frozen Ankh-base encoder "
            "and a CNN classification head."
        )
        description.setObjectName("pageSubtitle")
        description.setWordWrap(True)
        self.content_layout.addWidget(description)

        grid = QGridLayout()
        grid.setSpacing(12)

        best_epoch = summary.get(
            "best_epoch",
            artifacts.get("best_epoch", "Unknown"),
        )

        training_seconds = summary.get("training_seconds")
        training_time = (
            f"{training_seconds / 60:.1f} minutes"
            if isinstance(training_seconds, (int, float))
            else "Not recorded"
        )

        checkpoint_path = Path(
            artifact_files.get(
                "checkpoint",
                model_dir / "checkpoints" / "best_model.pt",
            )
        )

        if not checkpoint_path.is_absolute():
            checkpoint_path = model_dir / checkpoint_path

        checkpoint_size = (
            checkpoint_path.stat().st_size / (1024 ** 3)
            if checkpoint_path.is_file()
            else None
        )

        self._add_info_card(
            grid, 0, 0, "Encoder", config.get("model_name", "Unknown")
        )
        self._add_info_card(
            grid, 0, 1, "Device", summary.get("device", "Unknown")
        )
        self._add_info_card(
            grid, 0, 2, "EC labels",
            str(artifacts.get("label_count", summary.get("num_ec_labels", "Unknown"))),
        )
        self._add_info_card(
            grid, 1, 0, "Best epoch", str(best_epoch)
        )
        self._add_info_card(
            grid, 1, 1, "Training time", training_time
        )
        self._add_info_card(
            grid, 1, 2, "Checkpoint size",
            f"{checkpoint_size:.2f} GiB"
            if checkpoint_size is not None
            else "Not available",
        )

        self.content_layout.addLayout(grid)

        details = QLabel(
            f"Configured epochs: {config.get('epochs', 'Unknown')}   |   "
            f"Batch size: {config.get('batch_size', 'Unknown')}   |   "
            f"Maximum sequence length: {config.get('max_length', 'Unknown')}   |   "
            f"Encoder frozen: {config.get('freeze_encoder', 'Unknown')}"
        )
        details.setObjectName("detailText")
        details.setWordWrap(True)
        self.content_layout.addWidget(details)

    def _add_test_metrics(
        self,
        summary: dict[str, Any],
    ) -> None:
        self._add_section_title(
            self.content_layout,
            "Official Test Evaluation",
        )

        metrics = summary.get("test_metrics", {})

        metric_names = [
            ("Macro F1", "macro_f1"),
            ("Micro F1", "micro_f1"),
            ("Micro precision", "micro_precision"),
            ("Micro recall", "micro_recall"),
            ("Macro AUPRC", "macro_auprc"),
            ("Hierarchical F1", "hierarchical_f1"),
        ]

        grid = QGridLayout()
        grid.setSpacing(12)

        for index, (title, key) in enumerate(metric_names):
            value = metrics.get(key)
            display = (
                self._format_metric(value)
                if value is not None
                else "Not available"
            )
            self._add_info_card(
                grid,
                index // 3,
                index % 3,
                title,
                display,
            )

        self.content_layout.addLayout(grid)

        extra = QLabel(
            f"Observed classes: {metrics.get('num_observed_classes', 'Unknown')}   |   "
            f"Evaluable classes: {metrics.get('num_evaluable_classes', 'Unknown')}   |   "
            f"Known target entries: {metrics.get('known_target_entries', 'Unknown'):,}"
            if isinstance(metrics.get("known_target_entries"), int)
            else (
                f"Observed classes: {metrics.get('num_observed_classes', 'Unknown')}   |   "
                f"Evaluable classes: {metrics.get('num_evaluable_classes', 'Unknown')}"
            )
        )
        extra.setObjectName("detailText")
        self.content_layout.addWidget(extra)

    def _add_benchmark_metrics(
        self,
        summary: dict[str, Any],
    ) -> None:
        self._add_section_title(
            self.content_layout,
            "Validation Benchmarks",
        )

        benchmarks = summary.get("validation_benchmarks", {})

        rows = []
        for benchmark_name, key in (
            ("Benchmark A", "benchmark_a_metrics"),
            ("Benchmark B", "benchmark_b_metrics"),
        ):
            metrics = benchmarks.get(key, {})
            rows.append(
                [
                    benchmark_name,
                    self._format_metric(metrics.get("macro_f1", "N/A")),
                    self._format_metric(metrics.get("micro_f1", "N/A")),
                    self._format_metric(metrics.get("macro_auprc", "N/A")),
                    self._format_metric(metrics.get("hierarchical_f1", "N/A")),
                    str(metrics.get("num_evaluable_classes", "N/A")),
                ]
            )

        table = self._make_table(
            [
                "Benchmark",
                "Macro F1",
                "Micro F1",
                "Macro AUPRC",
                "Hierarchical F1",
                "Evaluable classes",
            ],
            rows,
        )
        self.content_layout.addWidget(table)

        details = QLabel(
            f"Benchmark A rows: {benchmarks.get('benchmark_a_rows', 'Unknown')}   |   "
            f"Benchmark B rows: {benchmarks.get('benchmark_b_rows', 'Unknown')}   |   "
            f"Checkpoint selection metric: "
            f"{benchmarks.get('checkpoint_selection_metric', 'Unknown')}"
        )
        details.setObjectName("detailText")
        details.setWordWrap(True)
        self.content_layout.addWidget(details)

    def _add_training_history(
        self,
        history: list[dict[str, str]],
    ) -> None:
        self._add_section_title(
            self.content_layout,
            "Recorded Training History",
        )

        if not history:
            self.content_layout.addWidget(
                QLabel("No training history records were found.")
            )
            return

        columns = [
            ("epoch", "Epoch"),
            ("train_loss", "Training loss"),
            ("benchmark_a_macro_f1", "Benchmark A Macro F1"),
            ("benchmark_b_macro_f1", "Benchmark B Macro F1"),
            ("benchmark_a_macro_auprc", "Benchmark A AUPRC"),
            ("benchmark_b_macro_auprc", "Benchmark B AUPRC"),
            ("epoch_seconds", "Duration (seconds)"),
        ]

        rows = []
        for entry in history:
            row = []
            for key, _ in columns:
                raw_value = entry.get(key, "N/A")
                try:
                    value = float(raw_value)
                    if key == "epoch":
                        row.append(str(int(value)))
                    elif key == "epoch_seconds":
                        row.append(f"{value:.1f}")
                    else:
                        row.append(f"{value:.6f}")
                except (TypeError, ValueError):
                    row.append(str(raw_value))
            rows.append(row)

        table = self._make_table(
            [title for _, title in columns],
            rows,
        )
        self.content_layout.addWidget(table)

        note = QLabel(
            f"{len(history)} recorded epochs found in training_history.csv. "
            "This table shows recorded epochs only."
        )
        note.setObjectName("detailText")
        self.content_layout.addWidget(note)

    def _add_validation_report(
        self,
        record: dict[str, Any],
    ) -> None:
        self._add_section_title(
            self.content_layout,
            "Validation Test Report",
        )

        report = record.get("validation_test_report", {})
        tests = report.get("tests", [])

        passed = report.get("passed", 0)
        failed = report.get("failed", 0)
        skipped = report.get("skipped", 0)
        total = report.get("total", len(tests))

        report_label = QLabel(
            f"Overall: {report.get('overall', 'Not recorded')}   |   "
            f"Passed: {passed}   |   Failed: {failed}   |   "
            f"Skipped: {skipped}   |   Total: {total}"
        )
        report_label.setObjectName("detailText")
        self.content_layout.addWidget(report_label)

        rows = [
            [
                test.get("name", "Unnamed test"),
                test.get("status", "Unknown"),
                f"{test.get('seconds', 0):.4f}",
            ]
            for test in tests
        ]

        if rows:
            table = self._make_table(
                ["Validation test", "Status", "Duration (seconds)"],
                rows,
            )
            self.content_layout.addWidget(table)

    def refresh_experiments(self) -> None:
        """Reload experiment records and metrics from disk."""

        self.refresh_button.setEnabled(False)
        self.refresh_button.setText("Refreshing...")
        self._clear_content()

        try:
            experiment_dirs = sorted(
                path
                for path in self.experiments_dir.iterdir()
                if path.is_dir()
                and (path / "results" / "experiment_record.json").is_file()
                and (path / "results" / "test_summary.json").is_file()
            )

            if not experiment_dirs:
                self.status_label.setText(
                    "No recorded experiments found."
                )
                self.status_label.setStyleSheet("color: #b42318;")
                self.content_layout.addWidget(
                    QLabel(
                        "Experiment records will appear here when "
                        "training outputs include results/experiment_record.json "
                        "and results/test_summary.json."
                    )
                )
                return

            for model_dir in experiment_dirs:
                results_dir = model_dir / "results"

                record = self._load_json(
                    results_dir / "experiment_record.json"
                )
                summary = self._load_json(
                    results_dir / "test_summary.json"
                )
                history = self._load_history(
                    results_dir / "training_history.csv"
                )

                self._add_overview(record, summary, model_dir)
                self._add_test_metrics(summary)
                self._add_benchmark_metrics(summary)
                self._add_training_history(history)
                self._add_validation_report(record)

                if model_dir != experiment_dirs[-1]:
                    separator = QFrame()
                    separator.setFrameShape(QFrame.HLine)
                    separator.setStyleSheet(
                        "color: #dce3ec; margin-top: 12px; "
                        "margin-bottom: 12px;"
                    )
                    self.content_layout.addWidget(separator)

            self.status_label.setText(
                f"{len(experiment_dirs)} recorded experiment(s) loaded."
            )
            self.status_label.setStyleSheet("color: #18794e;")

        except (OSError, json.JSONDecodeError, csv.Error, ValueError) as exc:
            self.status_label.setText(
                "Unable to load experiment information."
            )
            self.status_label.setStyleSheet("color: #b42318;")
            self.content_layout.addWidget(
                QLabel(str(exc))
            )

        finally:
            self.refresh_button.setEnabled(True)
            self.refresh_button.setText("Refresh Experiments")
