"""Local tool inventory with version and location in separate columns."""

from PySide6.QtWidgets import QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from model_cleaver.diagnostics import run_diagnostics


class ToolsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel("Detected tools and packages. Optional tools are only needed by workflows that use them.")
        )
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Component", "Status", "Version", "Location", "Details / setup guidance"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        self.refresh()

    def refresh(self) -> None:
        checks = run_diagnostics()
        self.table.setRowCount(len(checks))
        for row, check in enumerate(checks):
            values = (check.name, check.status, check.version, check.location, "\n".join(filter(None, (check.detail, check.guidance))))
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
