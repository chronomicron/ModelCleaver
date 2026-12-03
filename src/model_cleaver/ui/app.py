"""Qt application entry point."""

from PySide6.QtWidgets import QApplication

from model_cleaver.ui.main_window import MainWindow


def run() -> int:
    app = QApplication([])
    app.setApplicationName("Model Cleaver")
    window = MainWindow()
    window.show()
    return app.exec()
