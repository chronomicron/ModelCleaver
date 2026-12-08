"""Creates and runs the PySide6 desktop application. Applies the shared theme and
application icon, then delegates window composition and profile lifecycle to
MainWindow; GUI imports are intentionally isolated from the diagnostic CLI path.
Entry point: `run()`; called lazily by the CLI after GUI dependencies are requested.
Version history: see Git history for this file."""

from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from model_cleaver.ui.main_window import MainWindow
from model_cleaver.ui.theme import APP_STYLE


def run() -> int:
    app = QApplication([])
    icon_path = Path(__file__).resolve().parents[1] / "assets" / "model-cleaver-icon.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    app.setApplicationName("Model Cleaver")
    app.setOrganizationName("Model Cleaver")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    return app.exec()
