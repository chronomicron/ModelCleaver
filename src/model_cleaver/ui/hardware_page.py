"""Hardware inventory page with a prominent overview and collapsible details."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.hardware import HardwareSnapshot, scan_hardware
from model_cleaver.profile import AppProfile


class HardwarePage(QWidget):
    def __init__(self, profile: AppProfile) -> None:
        super().__init__()
        self.profile = profile
        self.snapshot: HardwareSnapshot | None = None
        self.gpu_checks: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        gpu_panel = QWidget()
        gpu_layout = QVBoxLayout(gpu_panel)
        gpu_layout.setContentsMargins(0, 0, 0, 0)
        gpu_layout.addWidget(QLabel("Select GPUs to include in future fit plans."))
        self.scan_status = QLabel("Hardware scan has not run.")
        self.scan_status.setWordWrap(True)
        gpu_layout.addWidget(self.scan_status)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Use", "GPU", "VRAM total", "VRAM free", "Driver", "PCI bus"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        gpu_layout.addWidget(self.table)
        self.refresh_button = QPushButton("Refresh hardware scan")
        self.refresh_button.clicked.connect(self.refresh)
        gpu_layout.addWidget(self.refresh_button)
        splitter.addWidget(gpu_panel)

        details_panel = QWidget()
        details_layout = QVBoxLayout(details_panel)
        details_layout.setContentsMargins(8, 0, 0, 0)
        self.details_toggle = QToolButton()
        self.details_toggle.setText("Hardware details")
        self.details_toggle.setCheckable(True)
        self.details_toggle.setChecked(not profile.hardware_details_collapsed)
        self.details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_toggle.setArrowType(
            Qt.ArrowType.DownArrow if self.details_toggle.isChecked() else Qt.ArrowType.RightArrow
        )
        self.details_toggle.toggled.connect(self._toggle_details)
        details_layout.addWidget(self.details_toggle)
        self.details_card = QGroupBox("Read-only system information")
        self.details_text = QLabel("Run a scan to see detected details.")
        self.details_text.setWordWrap(True)
        details_card_layout = QVBoxLayout(self.details_card)
        details_card_layout.addWidget(self.details_text)
        details_layout.addWidget(self.details_card)
        details_layout.addStretch(1)
        splitter.addWidget(details_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        self._toggle_details(self.details_toggle.isChecked())
        self.refresh()

    def _toggle_details(self, visible: bool) -> None:
        self.details_card.setVisible(visible)
        self.details_toggle.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)
        self.profile.hardware_details_collapsed = not visible

    def selected_gpu_uuids(self) -> list[str]:
        return [uuid for uuid, checkbox in self.gpu_checks.items() if checkbox.isChecked()]

    def apply_profile(self, profile: AppProfile) -> None:
        self.profile = profile
        self.details_toggle.setChecked(not profile.hardware_details_collapsed)
        selected = set(profile.selected_gpu_uuids)
        for uuid, checkbox in self.gpu_checks.items():
            checkbox.setChecked(uuid in selected if selected else True)

    def refresh(self) -> None:
        previous_selection = set(self.selected_gpu_uuids())
        snapshot = scan_hardware()
        self.snapshot = snapshot
        if snapshot.gpus:
            self.scan_status.setText(f"Detected {len(snapshot.gpus)} NVIDIA GPU(s).")
        else:
            detail = snapshot.note or "No NVIDIA devices were reported."
            self.scan_status.setText(f"No NVIDIA GPUs detected. {detail}")
        details = [
            f"Computer: {snapshot.computer_name}",
            f"Processor: {snapshot.processor}",
            f"Logical threads: {snapshot.logical_cpus}",
            f"Physical cores: {snapshot.physical_cores if snapshot.physical_cores is not None else 'unavailable'}",
            f"Reported CPU frequency: {snapshot.cpu_frequency_mhz:.0f} MHz" if snapshot.cpu_frequency_mhz else "Reported CPU frequency: unavailable",
            f"RAM: {snapshot.memory_total_mib:,} MiB" if snapshot.memory_total_mib is not None else "RAM: unavailable",
            f"Kernel: {snapshot.kernel}",
        ]
        self.details_text.setText("\n".join(details))

        self.gpu_checks.clear()
        self.table.setRowCount(len(snapshot.gpus))
        selected_profile = set(self.profile.selected_gpu_uuids)
        for row, gpu in enumerate(snapshot.gpus):
            checkbox = QCheckBox()
            checkbox.setAccessibleName(f"Select {gpu.name} for a future fit plan")
            if previous_selection:
                checkbox.setChecked(gpu.uuid in previous_selection)
            elif selected_profile:
                checkbox.setChecked(gpu.uuid in selected_profile)
            else:
                checkbox.setChecked(True)
            self.gpu_checks[gpu.uuid] = checkbox
            self.table.setCellWidget(row, 0, checkbox)
            values = [gpu.name, f"{gpu.total_mib:,} MiB", f"{gpu.free_mib:,} MiB", gpu.driver, gpu.pci_bus_id]
            for column, value in enumerate(values, start=1):
                self.table.setItem(row, column, QTableWidgetItem(value))
