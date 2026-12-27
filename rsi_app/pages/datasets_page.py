
"""Dataset management page for the RSI-Enzyme desktop application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rsi_dataset_io import DatasetBundle, load_dataset


class DatasetsPage(QWidget):
    """Import, validate and inspect protein sequence datasets."""

    def __init__(self) -> None:
        super().__init__()

        self.current_bundle: DatasetBundle | None = None

        self._build_ui()
        self._apply_styles()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 30)
        root.setSpacing(18)

        # Page heading
        heading = QLabel("Dataset Management")
        heading.setObjectName("pageHeading")

        subtitle = QLabel(
            "Import protein sequences, inspect annotations and "
            "review dataset validation results."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)

        root.addWidget(heading)
        root.addWidget(subtitle)

        # Import controls
        controls = QHBoxLayout()

        self.import_button = QPushButton("Import Dataset")
        self.import_button.setObjectName("primaryButton")
        self.import_button.clicked.connect(self._import_dataset)

        self.source_label = QLabel("No dataset loaded")
        self.source_label.setObjectName("sourceLabel")
        self.source_label.setWordWrap(True)

        controls.addWidget(self.import_button)
        controls.addWidget(self.source_label, stretch=1)

        root.addLayout(controls)

        # Dataset summary
        summary_frame = QFrame()
        summary_frame.setObjectName("contentPanel")

        summary_layout = QVBoxLayout(summary_frame)
        summary_layout.setContentsMargins(20, 18, 20, 18)
        summary_layout.setSpacing(8)

        summary_heading = QLabel("Dataset summary")
        summary_heading.setObjectName("sectionHeading")

        self.summary_label = QLabel(
            "Import a dataset to see its statistics."
        )
        self.summary_label.setObjectName("summaryText")
        self.summary_label.setWordWrap(True)

        summary_layout.addWidget(summary_heading)
        summary_layout.addWidget(self.summary_label)

        root.addWidget(summary_frame)

        # Validation messages
        warnings_frame = QFrame()
        warnings_frame.setObjectName("contentPanel")

        warnings_layout = QVBoxLayout(warnings_frame)
        warnings_layout.setContentsMargins(20, 16, 20, 16)
        warnings_layout.setSpacing(8)

        warnings_heading = QLabel("Validation messages")
        warnings_heading.setObjectName("sectionHeading")

        self.warnings_label = QLabel(
            "No validation results available."
        )
        self.warnings_label.setObjectName("summaryText")
        self.warnings_label.setWordWrap(True)

        warnings_layout.addWidget(warnings_heading)
        warnings_layout.addWidget(self.warnings_label)

        root.addWidget(warnings_frame)

        # Record preview
        preview_heading = QLabel("Protein records")
        preview_heading.setObjectName("sectionHeading")

        self.preview_status = QLabel(
            "No records to display."
        )
        self.preview_status.setObjectName("pageSubtitle")

        root.addWidget(preview_heading)
        root.addWidget(self.preview_status)

        self.records_table = QTableWidget()
        self.records_table.setColumnCount(4)
        self.records_table.setHorizontalHeaderLabels(
            ["ID", "Protein sequence", "EC annotations", "Length"]
        )

        self.records_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.records_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.records_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection
        )
        self.records_table.setAlternatingRowColors(True)
        self.records_table.verticalHeader().setVisible(False)

        header = self.records_table.horizontalHeader()
        header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            3, QHeaderView.ResizeMode.ResizeToContents
        )

        root.addWidget(self.records_table, stretch=1)

    def _import_dataset(self) -> None:
        """Open a file dialog and load the selected dataset."""

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Protein Dataset",
            "",
            (
                "Supported datasets "
                "(*.csv *.tsv *.tab *.json *.jsonl *.ndjson "
                "*.fa *.fasta *.faa);;"
                "All files (*)"
            ),
        )

        if not file_path:
            return

        self._load_dataset(file_path)

    def _load_dataset(self, file_path: str) -> None:
        """Load a dataset using the existing project data loader."""

        self.import_button.setEnabled(False)
        self.import_button.setText("Loading...")

        try:
            bundle = load_dataset(file_path)

        except Exception as exc:
            self.current_bundle = None
            self.source_label.setText("Dataset import failed")
            self.summary_label.setText("The dataset could not be loaded.")
            self.warnings_label.setText(str(exc))
            self.preview_status.setText("No records to display.")
            self.records_table.setRowCount(0)

        else:
            self.current_bundle = bundle
            self._display_dataset(bundle)

        finally:
            self.import_button.setEnabled(True)
            self.import_button.setText("Import Dataset")

    def _display_dataset(self, bundle: DatasetBundle) -> None:
        """Update the page with the loaded dataset."""

        source_name = Path(bundle.source_path).name

        self.source_label.setText(
            f"Loaded: {source_name} ({bundle.source_format})"
        )

        summary = bundle.summary

        summary_lines = [
            f"Records: {summary.get('records', len(bundle.records))}",
            f"Unique sequences: {summary.get('unique_sequences', 0)}",
            (
                "Duplicate sequence records: "
                f"{summary.get('duplicate_sequence_records', 0)}"
            ),
            (
                "Annotated records: "
                f"{summary.get('annotated_records', 0)}"
            ),
            (
                "Unique EC labels: "
                f"{summary.get('unique_ec_labels', 0)}"
            ),
            (
                "Complete EC labels: "
                f"{summary.get('complete_ec_labels', 0)}"
            ),
            (
                "Partial EC labels: "
                f"{summary.get('partial_ec_labels', 0)}"
            ),
            (
                "Mean sequence length: "
                f"{summary.get('mean_sequence_length', 0)}"
            ),
            (
                "Maximum sequence length: "
                f"{summary.get('max_sequence_length', 0)}"
            ),
            f"Task type: {bundle.task_type}",
        ]

        self.summary_label.setText("\n".join(summary_lines))

        if bundle.warnings:
            self.warnings_label.setText(
                "\n".join(f"• {warning}" for warning in bundle.warnings)
            )
        else:
            self.warnings_label.setText(
                "No validation warnings reported."
            )

        self._populate_records(bundle.records)

    def _populate_records(
        self,
        records: list[dict[str, Any]],
    ) -> None:
        """Display up to 100 records in the preview table."""

        preview_records = records[:100]

        self.records_table.setRowCount(len(preview_records))

        for row_index, record in enumerate(preview_records):
            identifier = str(record.get("id", "—"))
            sequence = str(record.get("primary", ""))
            annotations = record.get("ec_numbers", [])

            if isinstance(annotations, (list, tuple)):
                annotation_text = ", ".join(
                    str(annotation) for annotation in annotations
                )
            else:
                annotation_text = str(annotations)

            sequence_preview = (
                sequence[:100] + "..."
                if len(sequence) > 100
                else sequence
            )

            values = [
                identifier,
                sequence_preview,
                annotation_text or "—",
                str(len(sequence)),
            ]

            for column, value in enumerate(values):
                item = QTableWidgetItem(value)

                if column == 1:
                    item.setToolTip(sequence)

                self.records_table.setItem(
                    row_index,
                    column,
                    item,
                )

        self.preview_status.setText(
            f"Showing {len(preview_records)} of {len(records)} records."
        )

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QLabel#pageHeading {
                color: #17243a;
                font-size: 28px;
                font-weight: 700;
            }

            QLabel#pageSubtitle,
            QLabel#sourceLabel {
                color: #65748b;
                font-size: 13px;
            }

            QLabel#sectionHeading {
                color: #17243a;
                font-size: 16px;
                font-weight: 600;
            }

            QLabel#summaryText {
                color: #46566d;
                font-size: 12px;
            }

            QFrame#contentPanel {
                background-color: white;
                border: 1px solid #e5eaf1;
                border-radius: 8px;
            }

            QPushButton#primaryButton {
                background-color: #2868a8;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 11px 20px;
                font-size: 13px;
                font-weight: 600;
            }

            QPushButton#primaryButton:hover {
                background-color: #205789;
            }

            QPushButton#primaryButton:disabled {
                background-color: #9aafc5;
            }

            QTableWidget {
                background-color: white;
                alternate-background-color: #f5f7fa;
                color: #26364d;
                border: 1px solid #e5eaf1;
                border-radius: 6px;
                gridline-color: #e8edf3;
                font-size: 12px;
            }

            QHeaderView::section {
                background-color: #edf1f6;
                color: #40516a;
                border: none;
                border-bottom: 1px solid #dce3ec;
                padding: 10px;
                font-weight: 600;
            }
            """
        )
