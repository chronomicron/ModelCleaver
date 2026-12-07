"""In-app diagnostic page with clear next steps."""

from collections.abc import Callable

from PySide6.QtWidgets import QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget

from model_cleaver.diagnostics import format_report, run_diagnostics


class DiagnosticsPage(QWidget):
    def __init__(self, log_message: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self._log_message = log_message
        self._last_nvidia_warning: str | None = None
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
        checks = run_diagnostics()
        self.report.setPlainText(format_report(checks))
        nvidia_check = next((item for item in checks if item.name == "nvidia-smi"), None)
        if nvidia_check is None:
            return

        if nvidia_check.status == "ready":
            if self._last_nvidia_warning and self._log_message:
                self._log_message("NVIDIA check recovered; nvidia-smi can see the GPU(s) again.")
            self._last_nvidia_warning = None
            return

        reason = nvidia_check.detail or nvidia_check.status
        warning = f"WARNING: NVIDIA GPU discovery is unavailable: {reason}"
        if nvidia_check.guidance:
            warning += f" Next step: {nvidia_check.guidance}"
        if warning != self._last_nvidia_warning and self._log_message:
            self._log_message(warning)
        self._last_nvidia_warning = warning
