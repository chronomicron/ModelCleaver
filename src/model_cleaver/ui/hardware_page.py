"""Compact hardware inventory with optional expanded system details."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QAbstractItemView,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.hardware import HardwareSnapshot, scan_hardware
from model_cleaver.profile import AppProfile


class HardwarePage(QWidget):
    profile_save_requested = Signal()

    def __init__(self, profile: AppProfile) -> None:
        super().__init__()
        self.profile = profile
        self.snapshot: HardwareSnapshot | None = None
        self.gpu_checks: dict[str, QCheckBox] = {}
        hardware_settings = profile.extra_settings.get("hardware_settings", {})
        if not isinstance(hardware_settings, dict):
            hardware_settings = {}

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        intro = QLabel("Choose GPUs for fit planning. PCIe, power, temperature, and fan readings are point-in-time sensor values.")
        intro.setWordWrap(True)
        toolbar.addWidget(intro, 1)
        self.refresh_button = QPushButton("Refresh hardware scan")
        self.refresh_button.clicked.connect(self.refresh)
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)

        self.scan_status = QLabel("Hardware scan has not run.")
        self.scan_status.setWordWrap(True)
        layout.addWidget(self.scan_status)

        self.table = QTableWidget(0, 13)
        self.table.setHorizontalHeaderLabels(
            ["Use", "GPU", "Architecture", "Compute", "Tensor cores", "VRAM total", "VRAM free", "PCIe link", "PCI bus", "GPU power", "GPU temp", "Fan", "Driver"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setMinimumHeight(96)
        self.table.setMaximumHeight(265)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(62)
        layout.addWidget(self.table, 0)

        self.details_toggle = QToolButton()
        self.details_toggle.setText("System details and power")
        self.details_toggle.setCheckable(True)
        self.details_toggle.setChecked(not profile.hardware_details_collapsed)
        self.details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_toggle.setArrowType(
            Qt.ArrowType.DownArrow if self.details_toggle.isChecked() else Qt.ArrowType.RightArrow
        )
        self.details_toggle.toggled.connect(self._toggle_details)
        layout.addWidget(self.details_toggle)

        self.details_card = QGroupBox("Detected host information")
        details = QGridLayout(self.details_card)
        self._detail_values: dict[str, QLabel] = {}
        detail_rows = [
            ("computer", "Computer"),
            ("processor", "Processor"),
            ("cores", "CPU cores / threads"),
            ("frequency", "Reported CPU frequency"),
            ("cpu_power", "CPU package power"),
            ("cpu_temperature", "CPU temperature"),
            ("ram", "System RAM"),
            ("os", "Operating system"),
            ("kernel", "Kernel"),
        ]
        for index, (key, title) in enumerate(detail_rows):
            row, column = divmod(index, 2)
            value = QLabel("Not scanned")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setWordWrap(True)
            self._detail_values[key] = value
            details.addWidget(QLabel(f"<b>{title}</b>"), row, column * 2)
            details.addWidget(value, row, column * 2 + 1)

        self.psu_capacity = QComboBox()
        self.psu_capacity.addItem("Not entered", 0)
        self._common_psu_watts = (450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1100, 1200, 1300, 1500, 1600)
        for watts in self._common_psu_watts:
            self.psu_capacity.addItem(f"{watts} W", watts)
        self.psu_capacity.addItem("Custom…", -1)
        self.psu_capacity.setToolTip("Choose the PSU's rated output from its label. This value is user-provided unless a compatible digital PSU sensor is detected.")
        self.psu_custom_capacity = QSpinBox()
        self.psu_custom_capacity.setRange(1, 5000)
        self.psu_custom_capacity.setSingleStep(25)
        self.psu_custom_capacity.setSuffix(" W")
        self.psu_custom_capacity.setValue(750)
        self.psu_custom_capacity.setVisible(False)
        self._set_psu_capacity(self._psu_capacity(hardware_settings))
        self.psu_capacity.currentIndexChanged.connect(self._psu_selection_changed)
        self.psu_custom_capacity.valueChanged.connect(self._save_hardware_settings)
        self.psu_custom_capacity.editingFinished.connect(lambda: self._save_hardware_settings(self._selected_psu_capacity()))
        psu_row = (len(detail_rows) + 1) // 2
        details.addWidget(QLabel("<b>PSU rated output</b>"), psu_row, 0)
        details.addWidget(self.psu_capacity, psu_row, 1)
        power_note = QLabel(
            "GPU draw is reported by NVIDIA telemetry. CPU package power appears only when Linux exposes an energy sensor. "
            "These readings do not equal whole-system wall power; use a wall meter for that."
        )
        power_note.setWordWrap(True)
        details.addWidget(self.psu_custom_capacity, psu_row, 2)
        details.addWidget(power_note, psu_row + 1, 0, 1, 4)
        layout.addWidget(self.details_card)
        layout.addStretch(1)

        self._toggle_details(self.details_toggle.isChecked())
        self.refresh()

    @staticmethod
    def _psu_capacity(settings: dict) -> int:
        try:
            return max(0, int(settings.get("psu_capacity_w", 0)))
        except (TypeError, ValueError):
            return 0

    def _set_psu_capacity(self, watts: int) -> None:
        index = self.psu_capacity.findData(watts)
        if watts == 0:
            index = self.psu_capacity.findData(0)
        if index < 0:
            index = self.psu_capacity.findData(-1)
            self.psu_custom_capacity.setValue(max(1, watts))
            self.psu_custom_capacity.setVisible(True)
        self.psu_capacity.setCurrentIndex(index)

    def _selected_psu_capacity(self) -> int:
        value = self.psu_capacity.currentData()
        return self.psu_custom_capacity.value() if value == -1 else int(value or 0)

    def _psu_selection_changed(self, _index: int) -> None:
        custom = self.psu_capacity.currentData() == -1
        self.psu_custom_capacity.setVisible(custom)
        if not custom:
            self._save_hardware_settings(self._selected_psu_capacity())

    @staticmethod
    def _mib(value: int | None) -> str:
        if value is None:
            return "Unavailable"
        return f"{value / 1024:.1f} GiB"

    @staticmethod
    def _power(draw: float | None, limit: float | None) -> str:
        if draw is None and limit is None:
            return "Unavailable"
        draw_text = f"{draw:.1f} W" if draw is not None else "—"
        limit_text = f"{limit:.0f} W" if limit is not None else "—"
        return f"{draw_text} / {limit_text} limit"

    @staticmethod
    def _temperature(value: float | None) -> str:
        return f"{value:.0f} °C" if value is not None else "Unavailable"

    @staticmethod
    def _fan(value: float | None) -> str:
        return f"{value:.0f}%" if value is not None else "Unavailable"

    def _toggle_details(self, visible: bool) -> None:
        self.details_card.setVisible(visible)
        self.details_toggle.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)
        self.profile.hardware_details_collapsed = not visible

    def _save_hardware_settings(self, _value: int) -> None:
        current = self.profile.extra_settings.get("hardware_settings", {})
        if not isinstance(current, dict):
            current = {}
        current["psu_capacity_w"] = self._selected_psu_capacity()
        self.profile.extra_settings["hardware_settings"] = current
        self.profile_save_requested.emit()

    def selected_gpu_uuids(self) -> list[str]:
        return [uuid for uuid, checkbox in self.gpu_checks.items() if checkbox.isChecked()]

    def apply_profile(self, profile: AppProfile) -> None:
        self.profile = profile
        self.details_toggle.setChecked(not profile.hardware_details_collapsed)
        settings = profile.extra_settings.get("hardware_settings", {})
        self.psu_capacity.blockSignals(True)
        self.psu_custom_capacity.blockSignals(True)
        self._set_psu_capacity(self._psu_capacity(settings if isinstance(settings, dict) else {}))
        self.psu_capacity.blockSignals(False)
        self.psu_custom_capacity.blockSignals(False)
        selected = set(profile.selected_gpu_uuids)
        for uuid, checkbox in self.gpu_checks.items():
            checkbox.setChecked(uuid in selected if selected else True)

    def refresh(self) -> None:
        previous_selection = set(self.selected_gpu_uuids())
        snapshot = scan_hardware()
        self.snapshot = snapshot
        if snapshot.gpus:
            note = f" {snapshot.note}" if snapshot.note else ""
            self.scan_status.setText(
                f"Detected {len(snapshot.gpus)} NVIDIA GPU(s). Each row shows its own memory and current telemetry.{note}"
            )
        else:
            detail = snapshot.note or "No NVIDIA devices were reported."
            self.scan_status.setText(f"No NVIDIA GPUs detected. {detail}")

        cpu_power = f"{snapshot.cpu_package_power_w:.1f} W (sampled)" if snapshot.cpu_package_power_w is not None else "Unavailable from Linux sensors"
        cpu_temperature = (
            f"{snapshot.cpu_temperature_c:.0f} °C · {snapshot.cpu_temperature_sensor}"
            if snapshot.cpu_temperature_c is not None
            else "Unavailable from Linux sensors"
        )
        self._detail_values["computer"].setText(snapshot.computer_name or "Unavailable")
        self._detail_values["processor"].setText(snapshot.processor or "Unavailable")
        physical = str(snapshot.physical_cores) if snapshot.physical_cores is not None else "unknown"
        self._detail_values["cores"].setText(f"{physical} / {snapshot.logical_cpus}")
        self._detail_values["frequency"].setText(f"{snapshot.cpu_frequency_mhz:.0f} MHz (sampled)" if snapshot.cpu_frequency_mhz else "Unavailable")
        self._detail_values["cpu_power"].setText(cpu_power)
        self._detail_values["cpu_temperature"].setText(cpu_temperature)
        self._detail_values["ram"].setText(self._mib(snapshot.memory_total_mib))
        self._detail_values["os"].setText(snapshot.operating_system)
        self._detail_values["kernel"].setText(snapshot.kernel)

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
            values = [
                gpu.name,
                gpu.architecture,
                gpu.compute_capability,
                gpu.tensor_cores,
                self._mib(gpu.total_mib),
                self._mib(gpu.free_mib),
                gpu.pcie_link,
                gpu.pci_bus_id,
                self._power(gpu.power_draw_w, gpu.power_limit_w),
                self._temperature(gpu.temperature_c),
                self._fan(gpu.fan_percent),
                gpu.driver,
            ]
            for column, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, column, item)
        table_height = min(265, max(96, 40 + len(snapshot.gpus) * 38))
        self.table.setMaximumHeight(table_height)
        self.table.setMinimumHeight(table_height)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
