
"""RSI-Enzyme desktop application entry point."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from rsi_app.main_window import MainWindow


def main() -> int:
    """Create and launch the RSI-Enzyme desktop application."""

    app = QApplication(sys.argv)

    app.setApplicationName("RSI-Enzyme")
    app.setOrganizationName("RSI-Enzyme")
    app.setApplicationVersion("0.1.0")

    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
