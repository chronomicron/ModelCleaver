"""In-app diagnostic page with clear next steps."""

from PySide6.QtWidgets import QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget

from model_cleaver.diagnostics import format_report, run_diagnostics


class DiagnosticsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel("Run a read-only self-check. Model Cleaver will report findings and setup guidance; it will not install software.")
        )
        self.report = QTextEdit()
        self.report.setReadOnly(True)
        button = QPushButton("Run self-diagnostics")
        button.clicked.connect(self.refresh)
        layout.addWidget(button)
        layout.addWidget(self.report)
        self.refresh()

    def refresh(self) -> None:
        self.report.setPlainText(format_report(run_diagnostics()))
