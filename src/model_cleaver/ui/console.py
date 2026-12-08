"""Shared run-output console with elapsed-time status and durable per-session logs. It
appends messages to an application-data log while keeping view clearing separate from
log deletion, and exposes the log folder through the desktop environment. Long-running
work is performed by owning pages, not by the console.
Entry point: `RunConsole`; instantiated by `MainWindow` and receives log/activity callbacks from pages.
Version history: see Git history for this file."""

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)
from model_cleaver.ui.metal import RivetedFrame


class RunConsole(RivetedFrame):
    def __init__(self) -> None:
        super().__init__(("top_left", "top_right", "bottom_left", "bottom_right"))
        self.setObjectName("runConsole")
        self.log_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_path = self.log_dir / f"session-{stamp}.log"
        self._log_file = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._activity = ""
        self._elapsed_seconds = 0
        self._heartbeat_timer = QTimer(self)
        self._heartbeat_timer.setInterval(1000)
        self._heartbeat_timer.timeout.connect(self._heartbeat)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 10)
        layout.setSpacing(7)
        header = QHBoxLayout()
        title = QLabel("RUN OUTPUT")
        title.setObjectName("consoleTitle")
        self.state_label = QLabel("●  READY")
        self.state_label.setObjectName("consoleState")
        self.heartbeat_label = QLabel("Heartbeat idle")
        self.heartbeat_label.setObjectName("heartbeatLabel")
        header.addWidget(title)
        header.addSpacing(10)
        header.addWidget(self.state_label)
        header.addStretch(1)
        header.addWidget(self.heartbeat_label)
        self.open_logs_button = QPushButton("Open log folder")
        self.open_logs_button.setObjectName("smallAction")
        self.open_logs_button.clicked.connect(self.open_log_folder)
        self.clear_button = QPushButton("Clear view")
        self.clear_button.setObjectName("smallAction")
        self.clear_button.clicked.connect(self.clear_view)
        header.addWidget(self.open_logs_button)
        header.addWidget(self.clear_button)
        layout.addLayout(header)

        self.output = QPlainTextEdit()
        self.output.setObjectName("terminalOutput")
        self.output.setReadOnly(True)
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.output.setMaximumBlockCount(10000)
        self.output.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.output.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.output.setPlaceholderText("Run output and progress messages will appear here.")
        layout.addWidget(self.output, 1)

        footer = QHBoxLayout()
        self.path_label = QLabel(f"Session log: {self.log_path}")
        self.path_label.setObjectName("logPath")
        footer.addWidget(self.path_label, 1)
        self.new_output_label = QLabel("")
        self.new_output_label.setObjectName("newOutputNotice")
        footer.addWidget(self.new_output_label)
        layout.addLayout(footer)

    def write(self, message: str) -> None:
        timestamp = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")
        line = f"[{timestamp}]  {message}"
        scroll_bar = self.output.verticalScrollBar()
        # Preserve a reader's position; only auto-follow when they were already at the tail.
        follow_tail = scroll_bar.value() >= scroll_bar.maximum() - 1
        previous_value = scroll_bar.value()
        self.output.appendPlainText(line)
        self._log_file.write(line + "\n")
        self._log_file.flush()
        if follow_tail:
            scroll_bar.setValue(scroll_bar.maximum())
            self.new_output_label.clear()
        else:
            scroll_bar.setValue(previous_value)
            self.new_output_label.setText("New output below ↓")

    def start_activity(self, label: str) -> None:
        if self._activity:
            self.stop_activity(f"{self._activity} ended before the next activity started.")
        self._activity = label
        self._elapsed_seconds = 0
        self.state_label.setText("●  RUNNING")
        self.heartbeat_label.setText("Heartbeat · 00:00")
        self._heartbeat_timer.start()
        self.write(f"Started: {label}")

    def stop_activity(self, message: str = "Activity complete.") -> None:
        if self._heartbeat_timer.isActive():
            self._heartbeat_timer.stop()
        self.write(message)
        self._activity = ""
        self.state_label.setText("●  READY")
        self.heartbeat_label.setText("Heartbeat idle")

    def _heartbeat(self) -> None:
        self._elapsed_seconds += 1
        minutes, seconds = divmod(self._elapsed_seconds, 60)
        self.heartbeat_label.setText(f"Heartbeat · {minutes:02d}:{seconds:02d}")

    def clear_view(self) -> None:
        self.output.clear()
        self.new_output_label.clear()
        self.write("Visible output cleared; the complete session remains in the log file.")

    def focus_output(self) -> None:
        self.output.setFocus()
        self.output.moveCursor(QTextCursor.MoveOperation.End)

    def open_log_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.log_dir)))

    def close_log(self) -> None:
        if not self._log_file.closed:
            self._log_file.close()

