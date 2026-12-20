
"""Dashboard page for the RSI-Enzyme desktop application."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class MetricCard(QFrame):
    """Reusable dashboard metric card."""

    def __init__(
        self,
        title: str,
        value: str = "—",
        description: str = "No data loaded yet",
    ) -> None:
        super().__init__()

        self.setObjectName("metricCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("metricTitle")

        self.value_label = QLabel(value)
        self.value_label.setObjectName("metricValue")

        self.description_label = QLabel(description)
        self.description_label.setObjectName("metricDescription")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.description_label)

    def set_value(self, value: str, description: str | None = None) -> None:
        """Update the displayed metric."""

        self.value_label.setText(value)

        if description is not None:
            self.description_label.setText(description)


class DashboardPage(QWidget):
    """Main RSI-Enzyme dashboard."""

    def __init__(self) -> None:
        super().__init__()

        self._build_ui()
        self._apply_styles()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 30)
        root.setSpacing(24)

        # Welcome section
        welcome = QVBoxLayout()
        welcome.setSpacing(8)

        heading = QLabel("RSI-Enzyme Annotation Dashboard")
        heading.setObjectName("dashboardHeading")

        subtitle = QLabel(
            "Enzyme classification and protein sequence analysis workspace."
        )
        subtitle.setObjectName("dashboardSubtitle")

        welcome.addWidget(heading)
        welcome.addWidget(subtitle)

        root.addLayout(welcome)

        # Metrics
        metrics_layout = QGridLayout()
        metrics_layout.setSpacing(16)

        self.dataset_card = MetricCard(
            "DATASETS",
            "0",
            "Datasets loaded",
        )

        self.sequence_card = MetricCard(
            "PROTEIN SEQUENCES",
            "0",
            "Sequences available",
        )

        self.model_card = MetricCard(
            "MODELS",
            "0",
            "Models registered",
        )

        self.experiment_card = MetricCard(
            "EXPERIMENTS",
            "0",
            "Experiments recorded",
        )

        cards = [
            self.dataset_card,
            self.sequence_card,
            self.model_card,
            self.experiment_card,
        ]

        for index, card in enumerate(cards):
            metrics_layout.addWidget(card, 0, index)

        root.addLayout(metrics_layout)

        # Workflow section
        workflow_frame = QFrame()
        workflow_frame.setObjectName("contentPanel")

        workflow_layout = QVBoxLayout(workflow_frame)
        workflow_layout.setContentsMargins(24, 22, 24, 22)
        workflow_layout.setSpacing(16)

        workflow_heading = QLabel("Prediction workflow")
        workflow_heading.setObjectName("sectionHeading")

        workflow_description = QLabel(
            "The Application uses RSI to improve scientific workflows of enzyme EC annotation."
        )
        workflow_description.setObjectName("sectionDescription")
        workflow_description.setWordWrap(True)

        workflow_layout.addWidget(workflow_heading)
        workflow_layout.addWidget(workflow_description)

        steps_layout = QHBoxLayout()
        steps_layout.setSpacing(12)

        steps = [
            ("01", "Dataset ingestion", "Import protein sequences"),
            ("02", "Sequence analysis", "Validate and inspect records"),
            ("03", "EC prediction", "Generate enzyme classifications"),
            ("04", "Evaluation", "Review model performance"),
        ]

        for number, title, description in steps:
            step = QFrame()
            step.setObjectName("workflowStep")

            step_layout = QVBoxLayout(step)
            step_layout.setContentsMargins(16, 16, 16, 16)
            step_layout.setSpacing(8)

            number_label = QLabel(number)
            number_label.setObjectName("stepNumber")

            title_label = QLabel(title)
            title_label.setObjectName("stepTitle")
            title_label.setWordWrap(True)

            description_label = QLabel(description)
            description_label.setObjectName("stepDescription")
            description_label.setWordWrap(True)

            step_layout.addWidget(number_label)
            step_layout.addWidget(title_label)
            step_layout.addWidget(description_label)
            step_layout.addStretch()

            steps_layout.addWidget(step)

        workflow_layout.addLayout(steps_layout)
        root.addWidget(workflow_frame)

        # Recent activity
        activity_frame = QFrame()
        activity_frame.setObjectName("contentPanel")

        activity_layout = QVBoxLayout(activity_frame)
        activity_layout.setContentsMargins(24, 22, 24, 22)
        activity_layout.setSpacing(12)

        activity_heading = QLabel("Recent activity")
        activity_heading.setObjectName("sectionHeading")

        self.activity_message = QLabel(
            "No activity yet. Dataset imports and prediction runs "
            "will appear here."
        )
        self.activity_message.setObjectName("sectionDescription")
        self.activity_message.setWordWrap(True)

        activity_layout.addWidget(activity_heading)
        activity_layout.addWidget(self.activity_message)

        root.addWidget(activity_frame)
        root.addStretch()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QLabel#dashboardHeading {
                color: #17243a;
                font-size: 28px;
                font-weight: 700;
            }

            QLabel#dashboardSubtitle,
            QLabel#sectionDescription {
                color: #65748b;
                font-size: 13px;
            }

            QFrame#metricCard,
            QFrame#contentPanel {
                background-color: white;
                border: 1px solid #e5eaf1;
                border-radius: 10px;
            }

            QLabel#metricTitle {
                color: #65748b;
                font-size: 11px;
                font-weight: 600;
            }

            QLabel#metricValue {
                color: #17243a;
                font-size: 30px;
                font-weight: 700;
            }

            QLabel#metricDescription {
                color: #8a96a8;
                font-size: 11px;
            }

            QLabel#sectionHeading {
                color: #17243a;
                font-size: 17px;
                font-weight: 600;
            }

            QFrame#workflowStep {
                background-color: #f5f7fa;
                border: 1px solid #e8edf3;
                border-radius: 8px;
            }

            QLabel#stepNumber {
                color: #3974b8;
                font-size: 12px;
                font-weight: 700;
            }

            QLabel#stepTitle {
                color: #17243a;
                font-size: 13px;
                font-weight: 600;
            }

            QLabel#stepDescription {
                color: #65748b;
                font-size: 11px;
            }
            """
        )
