"""Qt application entry point."""

from PySide6.QtWidgets import QApplication

from model_cleaver.ui.main_window import MainWindow
from model_cleaver.ui.theme import APP_STYLE


def run() -> int:
    app = QApplication([])
    app.setApplicationName("Model Cleaver")
    app.setOrganizationName("Model Cleaver")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    return app.exec()
