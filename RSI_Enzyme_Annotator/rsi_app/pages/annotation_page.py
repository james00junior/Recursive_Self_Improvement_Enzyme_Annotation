
"""Annotation page for the RSI-Enzyme desktop application."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..inference_service import EnzymeInferenceService
from ..settings_manager import SettingsManager



class PredictionWorker(QThread):
    """Run batched enzyme predictions outside the GUI thread."""

    progress = Signal(int, int, float, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        inference_service: EnzymeInferenceService,
        sequences: list[dict[str, str]],
        batch_size: int = 64,
        top_k: int = 10,
        threshold: float = 0.5,
    ) -> None:
        super().__init__()

        self.inference_service = inference_service
        self.sequences = sequences
        self.batch_size = batch_size
        self.top_k = top_k
        self.threshold = threshold

    def run(self) -> None:
        """Process sequences in batches and report progress."""

        start_time = time.monotonic()
        total = len(self.sequences)
        all_predictions = []

        try:
            for start in range(0, total, self.batch_size):
                end = min(start + self.batch_size, total)

                batch_records = self.sequences[start:end]
                batch_sequences = [
                    record["sequence"]
                    for record in batch_records
                ]

                batch_predictions = (
                    self.inference_service.predict_sequences(
                        batch_sequences,
                        threshold=self.threshold,
                        top_k=self.top_k,
                        batch_size=self.batch_size,
                    )
                )

                all_predictions.extend(batch_predictions)

                elapsed = time.monotonic() - start_time

                self.progress.emit(
                    end,
                    total,
                    elapsed,
                    len(batch_sequences),
                )

            self.completed.emit(all_predictions)

        except Exception as exc:
            self.failed.emit(str(exc))



class AnnotationPage(QWidget):
    """Accept protein sequences and predict enzyme commission numbers."""

    VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")
    SEQUENCE_PREVIEW_LIMIT = 100
    RESULTS_PREVIEW_LIMIT = 1000
    INFERENCE_BATCH_SIZE = 64

    def __init__(self) -> None:
        super().__init__()

        self.sequences: list[dict[str, str]] = []
        self.fasta_path: Path | None = None
        self.worker: PredictionWorker | None = None

        #self.inference_service = EnzymeInferenceService(
        #    batch_size=self.INFERENCE_BATCH_SIZE
        #)
        self.settings_manager = SettingsManager()

        self.inference_service = EnzymeInferenceService(
            batch_size=self.settings_manager.get(
                 "inference_batch_size"
            )
        )

        self._build_ui()

    def _build_ui(self) -> None:
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(40, 32, 40, 32)
        layout.setSpacing(14)

        heading = QLabel("Annotation")
        heading.setObjectName("pageHeading")

        subtitle = QLabel(
            "Submit protein sequences for enzyme commission prediction."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)

        layout.addWidget(heading)
        layout.addWidget(subtitle)

        # Single sequence input
        single_heading = QLabel("Single sequence")
        single_heading.setObjectName("sectionHeading")
        layout.addWidget(single_heading)

        self.sequence_input = QPlainTextEdit()
        self.sequence_input.setPlaceholderText(
            "Paste one protein sequence here..."
        )
        self.sequence_input.setFixedHeight(110)
        layout.addWidget(self.sequence_input)

        self.add_sequence_button = QPushButton("Use pasted sequence")
        self.add_sequence_button.setFixedHeight(40)
        self.add_sequence_button.clicked.connect(
            self.load_single_sequence
        )
        layout.addWidget(self.add_sequence_button)

        # FASTA upload
        fasta_heading = QLabel("FASTA file")
        fasta_heading.setObjectName("sectionHeading")
        layout.addWidget(fasta_heading)

        fasta_row = QHBoxLayout()
        fasta_row.setSpacing(12)

        self.upload_button = QPushButton("Upload FASTA")
        self.upload_button.setFixedSize(150, 40)
        self.upload_button.clicked.connect(self.upload_fasta)

        self.file_label = QLabel("No FASTA file selected")
        self.file_label.setObjectName("pageSubtitle")
        self.file_label.setWordWrap(True)

        fasta_row.addWidget(self.upload_button)
        fasta_row.addWidget(self.file_label, stretch=1)
        layout.addLayout(fasta_row)

        # Loaded sequences
        loaded_heading = QLabel("Loaded sequences")
        loaded_heading.setObjectName("sectionHeading")
        layout.addWidget(loaded_heading)

        self.status_label = QLabel("No sequences loaded.")
        self.status_label.setObjectName("pageSubtitle")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.sequence_table = QTableWidget(0, 3)
        self.sequence_table.setHorizontalHeaderLabels(
            ["Sequence ID", "Length", "Status"]
        )
        self.sequence_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.sequence_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.sequence_table.setAlternatingRowColors(True)
        self.sequence_table.setFixedHeight(220)
        self.sequence_table.verticalHeader().setVisible(False)

        sequence_header = self.sequence_table.horizontalHeader()
        sequence_header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        sequence_header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        sequence_header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )

        layout.addWidget(self.sequence_table)

        # Prediction controls
        prediction_row = QHBoxLayout()
        prediction_row.setSpacing(12)

        self.predict_button = QPushButton("Predict EC")
        self.predict_button.clicked.connect(self.predict_ec)
        self.predict_button.setEnabled(False)
        self.predict_button.setFixedSize(150, 42)

        self.clear_button = QPushButton("Clear sequences")
        self.clear_button.clicked.connect(self.clear_sequences)
        self.clear_button.setFixedSize(150, 42)

        prediction_row.addWidget(self.predict_button)
        prediction_row.addWidget(self.clear_button)
        prediction_row.addStretch()

        layout.addLayout(prediction_row)

        # Prediction progress
        progress_heading = QLabel("Prediction progress")
        progress_heading.setObjectName("sectionHeading")
        layout.addWidget(progress_heading)

        self.progress_label = QLabel("Waiting for prediction.")
        self.progress_label.setObjectName("pageSubtitle")
        layout.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setFixedHeight(22)
        layout.addWidget(self.progress_bar)

        # Live prediction statistics
        stats_layout = QGridLayout()
        stats_layout.setHorizontalSpacing(30)
        stats_layout.setVerticalSpacing(12)

        self.processed_stat = self._create_stat_label(
            stats_layout, "Processed", 0, 0
        )
        self.remaining_stat = self._create_stat_label(
            stats_layout, "Remaining", 0, 1
        )
        self.elapsed_stat = self._create_stat_label(
            stats_layout, "Elapsed time", 1, 0
        )
        self.eta_stat = self._create_stat_label(
            stats_layout, "Estimated remaining", 1, 1
        )
        self.speed_stat = self._create_stat_label(
            stats_layout, "Processing speed", 2, 0
        )
        self.batch_stat = self._create_stat_label(
            stats_layout, "Last batch size", 2, 1
        )

        layout.addLayout(stats_layout)

        # Prediction results
        results_heading = QLabel("Prediction results")
        results_heading.setObjectName("sectionHeading")
        layout.addWidget(results_heading)

        self.prediction_status_label = QLabel(
            "No predictions available."
        )
        self.prediction_status_label.setObjectName("pageSubtitle")
        self.prediction_status_label.setWordWrap(True)
        layout.addWidget(self.prediction_status_label)

        self.results_table = QTableWidget(0, 3)
        self.results_table.setHorizontalHeaderLabels(
            ["Sequence ID", "Predicted EC Number", "Probability"]
        )
        self.results_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.results_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setFixedHeight(280)
        self.results_table.verticalHeader().setVisible(False)

        results_header = self.results_table.horizontalHeader()
        results_header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        results_header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        results_header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )

        layout.addWidget(self.results_table)
        layout.addStretch()

        scroll_area.setWidget(content)
        page_layout.addWidget(scroll_area)

        self.setStyleSheet(
            """
            QLabel#pageHeading {
                color: #17243a;
                font-size: 28px;
                font-weight: 700;
            }

            QLabel#pageSubtitle {
                color: #64748b;
                font-size: 14px;
            }

            QLabel#sectionHeading {
                color: #17243a;
                font-size: 16px;
                font-weight: 600;
                margin-top: 8px;
            }

            QPlainTextEdit {
                background-color: white;
                color: #17243a;
                border: 1px solid #dce3ec;
                border-radius: 6px;
                padding: 10px;
                font-size: 13px;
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

            QPushButton:disabled {
                background-color: #aab6c5;
                color: #eef2f7;
            }

            QTableWidget {
                background-color: white;
                color: #17243a;
                border: 1px solid #dce3ec;
                border-radius: 6px;
                gridline-color: #e8edf3;
                alternate-background-color: #f8fafc;
            }

            QHeaderView::section {
                background-color: #eef2f7;
                color: #344054;
                padding: 9px;
                border: none;
                font-weight: 600;
            }

            QProgressBar {
                background-color: #e8edf3;
                color: #17243a;
                border: none;
                border-radius: 6px;
                text-align: center;
                font-weight: 600;
            }

            QProgressBar::chunk {
                background-color: #27845c;
                border-radius: 6px;
            }

            QScrollArea {
                border: none;
                background-color: transparent;
            }
            """
        )

    @staticmethod
    def _create_stat_label(
        grid: QGridLayout,
        title: str,
        row: int,
        column: int,
    ) -> QLabel:
        """Create a label for one live progress statistic."""

        label = QLabel(f"{title}: —")
        label.setObjectName("pageSubtitle")
        grid.addWidget(label, row, column)
        return label

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format a duration as hours, minutes and seconds."""

        seconds = max(0, int(seconds))

        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        return f"{minutes:02d}:{seconds:02d}"

    @classmethod
    def validate_sequence(cls, sequence: str) -> tuple[bool, str]:
        """Validate a protein sequence using its amino-acid alphabet."""

        if not sequence:
            return False, "Sequence is empty."

        invalid = sorted(set(sequence) - cls.VALID_AMINO_ACIDS)

        if invalid:
            return (
                False,
                f"Invalid characters: {', '.join(invalid)}",
            )

        return True, "Valid protein sequence"

    @staticmethod
    def clean_sequence(sequence: str) -> str:
        """Remove whitespace and normalize sequence characters."""

        return "".join(sequence.split()).upper()

    def _clear_predictions(self) -> None:
        """Clear results belonging to previously loaded sequences."""

        self.results_table.setRowCount(0)
        self.prediction_status_label.setText(
            "No predictions available."
        )

        self.progress_bar.setValue(0)
        self.progress_label.setText("Waiting for prediction.")

        self.processed_stat.setText("Processed: —")
        self.remaining_stat.setText("Remaining: —")
        self.elapsed_stat.setText("Elapsed time: —")
        self.eta_stat.setText("Estimated remaining: —")
        self.speed_stat.setText("Processing speed: —")
        self.batch_stat.setText("Last batch size: —")

    def load_single_sequence(self) -> None:
        """Load one sequence pasted into the text area."""

        raw_sequence = self.sequence_input.toPlainText()

        lines = [
            line.strip()
            for line in raw_sequence.splitlines()
            if line.strip() and not line.strip().startswith(">")
        ]

        sequence = self.clean_sequence("".join(lines))

        valid, message = self.validate_sequence(sequence)

        if not valid:
            QMessageBox.warning(
                self,
                "Invalid sequence",
                message,
            )
            return

        self.sequences = [{
            "id": "Pasted_sequence",
            "sequence": sequence,
        }]

        self.fasta_path = None
        self.file_label.setText("Single sequence input")

        self._clear_predictions()
        self.refresh_sequence_table()

    def upload_fasta(self) -> None:
        """Read and load all records from a FASTA file."""

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select FASTA file",
            "",
            (
                "FASTA files (*.fasta *.fa *.faa *.fna);;"
                "Text files (*.txt);;All files (*)"
            ),
        )

        if not file_path:
            return

        try:
            records = self.parse_fasta(Path(file_path))

        except (OSError, UnicodeDecodeError, ValueError) as exc:
            QMessageBox.critical(
                self,
                "FASTA loading error",
                str(exc),
            )
            return

        self.sequences = records
        self.fasta_path = Path(file_path)
        self.file_label.setText(self.fasta_path.name)

        self._clear_predictions()
        self.refresh_sequence_table()

    @classmethod
    def parse_fasta(cls, file_path: Path) -> list[dict[str, str]]:
        """Parse protein sequences from a FASTA file."""

        records = []
        current_id = None
        current_sequence = []

        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                if line.startswith(">"):
                    if current_id is not None:
                        sequence = cls.clean_sequence(
                            "".join(current_sequence)
                        )

                        valid, message = cls.validate_sequence(sequence)

                        if not valid:
                            raise ValueError(
                                f"{current_id}: {message}"
                            )

                        records.append({
                            "id": current_id,
                            "sequence": sequence,
                        })

                    current_id = line[1:].strip()

                    if not current_id:
                        raise ValueError(
                            f"Missing FASTA identifier at line {line_number}."
                        )

                    current_sequence = []

                else:
                    if current_id is None:
                        raise ValueError(
                            "FASTA sequence data found before the first header."
                        )

                    current_sequence.append(line)

        if current_id is not None:
            sequence = cls.clean_sequence(
                "".join(current_sequence)
            )

            valid, message = cls.validate_sequence(sequence)

            if not valid:
                raise ValueError(f"{current_id}: {message}")

            records.append({
                "id": current_id,
                "sequence": sequence,
            })

        if not records:
            raise ValueError(
                "The selected FASTA file contains no sequences."
            )

        return records

    def refresh_sequence_table(self) -> None:
        """Display a preview of the loaded sequence records."""

        self.sequence_table.setRowCount(0)

        total = len(self.sequences)
        preview = self.sequences[:self.SEQUENCE_PREVIEW_LIMIT]

        for record in preview:
            row = self.sequence_table.rowCount()
            self.sequence_table.insertRow(row)

            self.sequence_table.setItem(
                row, 0, QTableWidgetItem(record["id"])
            )
            self.sequence_table.setItem(
                row, 1, QTableWidgetItem(
                    f"{len(record['sequence']):,}"
                )
            )
            self.sequence_table.setItem(
                row, 2, QTableWidgetItem("Valid")
            )

        if total > self.SEQUENCE_PREVIEW_LIMIT:
            self.status_label.setText(
                f"{total:,} sequence(s) loaded successfully. "
                f"Showing the first {self.SEQUENCE_PREVIEW_LIMIT}."
            )
        else:
            self.status_label.setText(
                f"{total:,} sequence(s) loaded successfully."
            )

        self.predict_button.setEnabled(total > 0)

    def predict_ec(self) -> None:
        """Start background EC prediction."""

        if not self.sequences:
            QMessageBox.warning(
                self,
                "No sequences",
                "Load at least one protein sequence before predicting.",
            )
            return

        if self.worker is not None and self.worker.isRunning():
            return

        self.settings_manager.load()

        batch_size = self.settings_manager.get(
             "inference_batch_size"
        )
        top_k = self.settings_manager.get("top_k")
        threshold = self.settings_manager.get(
             "prediction_threshold"
        )

        print(f"Prediction batch size: {batch_size}")
        print(f"Prediction top-K: {top_k}")
        print(f"Prediction threshold: {threshold}")

        self.predict_button.setEnabled(False)
        self.add_sequence_button.setEnabled(False)
        self.upload_button.setEnabled(False)
        self.clear_button.setEnabled(False)

        self.results_table.setRowCount(0)
        self.progress_bar.setValue(0)

        total = len(self.sequences)

        self.progress_label.setText(
            f"Starting prediction for {total:,} sequences..."
        )
        self.prediction_status_label.setText(
            "Prediction is running in the background."
        )

        self.processed_stat.setText("Processed: 0")
        self.remaining_stat.setText(f"Remaining: {total:,}")
        self.elapsed_stat.setText("Elapsed time: 00:00")
        self.eta_stat.setText("Estimated remaining: Calculating...")
        self.speed_stat.setText("Processing speed: Calculating...")
        self.batch_stat.setText(
            "Last batch size: Waiting "
            f"(maximum {batch_size})"
        )
        

        #self.worker = PredictionWorker(
        #    inference_service=self.inference_service,
        #    sequences=self.sequences.copy(),
        #    batch_size=self.INFERENCE_BATCH_SIZE,
        #    top_k=10,
        #)
        self.worker = PredictionWorker(
            inference_service=self.inference_service,
            sequences=self.sequences.copy(),
            batch_size=batch_size,
            top_k=top_k,
            threshold=threshold
        )

        self.worker.progress.connect(self._update_progress)
        self.worker.completed.connect(self._handle_predictions)
        self.worker.failed.connect(self._handle_prediction_error)
        self.worker.finished.connect(self._worker_finished)

        self.worker.start()

    def _update_progress(
        self,
        processed: int,
        total: int,
        elapsed: float,
        batch_size: int,
    ) -> None:
        """Update progress and time estimates after each batch."""

        if total <= 0:
            return

        percentage = (processed / total) * 100
        remaining = total - processed

        self.progress_bar.setValue(int(percentage))

        self.progress_label.setText(
            f"{percentage:.1f}% complete — "
            f"{processed:,} of {total:,} sequences processed."
        )

        self.processed_stat.setText(
            f"Processed: {processed:,}"
        )
        self.remaining_stat.setText(
            f"Remaining: {remaining:,}"
        )
        self.elapsed_stat.setText(
            f"Elapsed time: {self._format_duration(elapsed)}"
        )
        self.batch_stat.setText(
            f"Last batch size: {batch_size}"
        )

        if elapsed > 0:
            speed = processed / elapsed
            eta = remaining / speed if speed > 0 else 0

            self.speed_stat.setText(
                f"Processing speed: {speed:.2f} sequences/sec"
            )
            self.eta_stat.setText(
                "Estimated remaining: "
                f"{self._format_duration(eta)}"
            )

    def _handle_predictions(self, predictions: list[dict[str, Any]]) -> None:
        """Display prediction results after successful completion."""

        self.results_table.setRowCount(0)

        display_rows = []

        for record, result in zip(self.sequences, predictions):
            sequence_id = record["id"]
            sequence_predictions = result["predictions"]

            if not sequence_predictions:
                display_rows.append((
                    sequence_id,
                    "No predictions above threshold",
                    "—",
                ))
                continue

            for prediction in sequence_predictions:
                display_rows.append((
                    sequence_id,
                    prediction["ec_number"],
                    f"{prediction['probability']:.6f}",
                ))

        displayed_rows = display_rows[:self.RESULTS_PREVIEW_LIMIT]

        for sequence_id, ec_number, probability in displayed_rows:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)

            self.results_table.setItem(
                row, 0, QTableWidgetItem(sequence_id)
            )
            self.results_table.setItem(
                row, 1, QTableWidgetItem(ec_number)
            )
            self.results_table.setItem(
                row, 2, QTableWidgetItem(probability)
            )

        total_prediction_count = sum(
            len(result["predictions"])
            for result in predictions
        )

        self.progress_bar.setValue(100)
        self.progress_label.setText(
            f"100% complete — {len(predictions):,} sequences processed."
        )

        message = (
            f"Prediction completed for {len(predictions):,} "
            f"sequence(s). {total_prediction_count:,} EC "
            f"prediction(s) returned."
        )

        if len(display_rows) > self.RESULTS_PREVIEW_LIMIT:
            message += (
                f" Showing the first {self.RESULTS_PREVIEW_LIMIT:,} "
                "result rows in this table."
            )

        self.prediction_status_label.setText(message)

    def _handle_prediction_error(self, error_message: str) -> None:
        """Display inference errors."""

        self.progress_label.setText("Prediction failed.")
        self.prediction_status_label.setText("Prediction failed.")

        QMessageBox.critical(
            self,
            "Prediction error",
            f"An error occurred while predicting EC numbers:\n\n"
            f"{error_message}",
        )

    def _worker_finished(self) -> None:
        """Restore controls after the worker thread has stopped."""

        self.predict_button.setEnabled(bool(self.sequences))
        self.add_sequence_button.setEnabled(True)
        self.upload_button.setEnabled(True)
        self.clear_button.setEnabled(True)

        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None

    def clear_sequences(self) -> None:
        """Clear all loaded sequence records and prediction results."""

        if self.worker is not None and self.worker.isRunning():
            return

        self.sequences.clear()
        self.fasta_path = None

        self.sequence_input.clear()
        self.file_label.setText("No FASTA file selected")
        self.sequence_table.setRowCount(0)
        self.status_label.setText("No sequences loaded.")

        self._clear_predictions()
        self.predict_button.setEnabled(False)
