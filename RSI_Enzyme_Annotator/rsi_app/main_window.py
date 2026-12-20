
"""Main window for the RSI-Enzyme desktop application."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QStackedWidget,
    QWidget,
)

from rsi_app.pages.dashboard_page import DashboardPage
from rsi_app.pages.datasets_page import DatasetsPage
from rsi_app.pages.annotation_page import AnnotationPage
from rsi_app.pages.models_page import ModelsPage
from rsi_app.pages.experiments_page import ExperimentsPage
from rsi_app.pages.settings_page import SettingsPage
from rsi_app.settings_manager import SettingsManager


class MainWindow(QMainWindow):
    """Main application window with sidebar navigation."""

    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle("RSI-Enzyme")
        self.resize(1200, 760)
        self.setMinimumSize(900, 600)

        self.settings_manager = SettingsManager()

        self._build_ui()

    def _build_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        root_layout = QHBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Sidebar
        self.sidebar = QListWidget()
        self.sidebar.setFixedWidth(220)
        self.sidebar.addItems(
            [
                "Dashboard",
                "Datasets",
                "Annotation",
                "Experiments",
                "Models",
                "Settings",
            ]
        )

        # Main content area
        self.pages = QStackedWidget()

        self.dashboard_page = DashboardPage()
        self.datasets_page = DatasetsPage()
        self.annotation_page = AnnotationPage()
        self.experiments_page = ExperimentsPage()
        self.models_page = ModelsPage()
        self.settings_page = SettingsPage()

        for page in (
            self.dashboard_page,
            self.datasets_page,
            self.annotation_page,
            self.experiments_page,
            self.models_page,
            self.settings_page,
        ):
            self.pages.addWidget(page)

        root_layout.addWidget(self.sidebar)
        root_layout.addWidget(self.pages, stretch=1)

        self.sidebar.currentRowChanged.connect(
            self.pages.setCurrentIndex
        )

        # Restore the configured default launch page.
        page_names = [
            "Dashboard",
            "Datasets",
            "Annotation",
            "Experiments",
            "Models",
            "Settings",
        ]

        default_page = self.settings_manager.get("default_page")
        default_index = page_names.index(default_page)

        self.sidebar.setCurrentRow(default_index)

        # Apply the saved application theme.
        self.apply_theme()

    def apply_theme(self) -> None:
        """Apply the selected application theme."""

        theme = self.settings_manager.get("theme")

        if theme == "Dark":
            self.setStyleSheet(
                """
                QMainWindow {
                    background-color: #111827;
                }

                QWidget {
                    color: #e5e7eb;
                }

                QListWidget {
                    background-color: #17243a;
                    color: #dce5f2;
                    border: none;
                    padding: 18px 8px;
                    font-size: 14px;
                    outline: none;
                }

                QListWidget::item {
                    padding: 14px 12px;
                    margin: 3px 0;
                    border-radius: 6px;
                }

                QListWidget::item:selected {
                    background-color: #355985;
                    color: white;
                }

                QListWidget::item:hover {
                    background-color: #223653;
                }

                QLabel#pageHeading {
                    color: #f3f4f6;
                    font-size: 28px;
                    font-weight: 600;
                }

                QLabel#pageSubtitle {
                    color: #a3b1c6;
                    font-size: 14px;
                }
                """
            )

        else:
            self.setStyleSheet(
                """
                QMainWindow {
                    background-color: #f5f7fa;
                }

                QWidget {
                    color: #17243a;
                }

                QListWidget {
                    background-color: #17243a;
                    color: #dce5f2;
                    border: none;
                    padding: 18px 8px;
                    font-size: 14px;
                    outline: none;
                }

                QListWidget::item {
                    padding: 14px 12px;
                    margin: 3px 0;
                    border-radius: 6px;
                }

                QListWidget::item:selected {
                    background-color: #29466f;
                    color: white;
                }

                QListWidget::item:hover {
                    background-color: #223653;
                }

                QLabel#pageHeading {
                    color: #17243a;
                    font-size: 28px;
                    font-weight: 600;
                }

                QLabel#pageSubtitle {
                    color: #65748b;
                    font-size: 14px;
                }
                """
            )
