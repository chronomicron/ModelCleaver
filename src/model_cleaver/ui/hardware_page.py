"""Category-based presentation of a read-only hardware snapshot, with preserved GPU
selection and profile-saved, user-entered PSU details. Calls hardware.py for discovery;
widgets format results and explicitly label unknown values instead of probing devices
themselves.
Entry point: `HardwarePage`; instantiated by `MainWindow`, which also reads its selected GPU UUIDs for benchmarks.
Version history: see Git history for this file."""

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSpinBox, QStackedWidget, QTableWidget, QTableWidgetItem, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from model_cleaver.hardware import HardwareSnapshot, scan_hardware
from model_cleaver.profile import AppProfile


class _HardwareScanSignals(QObject):
    finished = Signal(object, str)


class _HardwareScanWorker(QRunnable):
    """Run potentially slow host probes without blocking the Qt event loop."""

    def __init__(self) -> None:
        super().__init__()
        self.signals = _HardwareScanSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(scan_hardware(), "")
        except Exception as exc:
            self.signals.finished.emit(None, f"{type(exc).__name__}: {exc}")


class HardwarePage(QWidget):
    profile_save_requested = Signal()
    CATEGORIES = ("GPUs", "Motherboard / CPU / RAM", "Storage", "Power / Cooling")

    def __init__(self, profile: AppProfile) -> None:
        super().__init__()
        self.profile = profile
        self.snapshot: HardwareSnapshot | None = None
        self.gpu_checks: dict[str, QCheckBox] = {}
        self._scan_worker: _HardwareScanWorker | None = None
        self._scan_pool = QThreadPool.globalInstance()
        settings = self._settings()
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        toolbar = QHBoxLayout()
        intro = QLabel("Detected hardware inventory · read-only except your saved PSU details")
        intro.setWordWrap(True)
        toolbar.addWidget(intro, 1)
        self.refresh_button = QPushButton("Refresh scan")
        self.refresh_button.clicked.connect(self.refresh)
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)
        self.scan_status = QLabel("Hardware scan has not run.")
        self.scan_status.setWordWrap(True)
        layout.addWidget(self.scan_status)

        categories = QHBoxLayout()
        self.category_buttons: dict[str, QPushButton] = {}
        self.stack = QStackedWidget()
        for index, title in enumerate(self.CATEGORIES):
            button = QPushButton(title)
            button.setObjectName("hardwareCategory")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, i=index: self.stack.setCurrentIndex(i))
            self.category_buttons[title] = button
            categories.addWidget(button)
        layout.addLayout(categories)
        self.stack.currentChanged.connect(self._category_changed)
        layout.addWidget(self.stack, 1)

        self.gpu_scroll = QScrollArea()
        self.gpu_scroll.setWidgetResizable(True)
        self.gpu_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.gpu_container = QWidget()
        self.gpu_cards_layout = QVBoxLayout(self.gpu_container)
        self.gpu_cards_layout.setContentsMargins(2, 2, 2, 2)
        self.gpu_cards_layout.setSpacing(8)
        self.gpu_scroll.setWidget(self.gpu_container)
        self.stack.addWidget(self.gpu_scroll)
        self.host_table = self._table(["Component", "Detected information", "Source / notes"])
        self.stack.addWidget(self.host_table)
        self.storage_tree = QTreeWidget()
        self.storage_tree.setHeaderLabels(["Device / mount point", "Type / model", "Capacity", "Free", "Filesystem"])
        self.storage_tree.setAlternatingRowColors(True)
        self.storage_tree.setUniformRowHeights(True)
        self.storage_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.storage_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.stack.addWidget(self.storage_tree)

        power = QWidget()
        power_layout = QVBoxLayout(power)
        power_layout.setContentsMargins(0, 0, 0, 0)
        psu_group = QGroupBox("User-provided PSU information")
        psu_row = QHBoxLayout(psu_group)
        psu_row.addWidget(QLabel("PSU rated capacity · user entered"))
        self.psu_capacity = QComboBox()
        self.psu_capacity.addItem("Not entered", 0)
        for watts in (450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1100, 1200, 1300, 1500, 1600):
            self.psu_capacity.addItem(f"{watts} W", watts)
        self.psu_capacity.addItem("Custom…", -1)
        self.psu_custom_capacity = QSpinBox()
        self.psu_custom_capacity.setRange(1, 5000)
        self.psu_custom_capacity.setSingleStep(25)
        self.psu_custom_capacity.setSuffix(" W")
        self.psu_model = QLineEdit(str(settings.get("psu_model", "")))
        self.psu_model.setPlaceholderText("PSU model (optional)")
        psu_row.addWidget(self.psu_capacity)
        psu_row.addWidget(self.psu_custom_capacity)
        psu_row.addWidget(self.psu_model, 1)
        power_layout.addWidget(psu_group)
        self.psu_note = QLabel("Linux generally cannot read a standard PSU's rated capacity. Enter values from the PSU label.")
        self.psu_note.setWordWrap(True)
        power_layout.addWidget(self.psu_note)
        sensor_row = QHBoxLayout()
        power_group = QGroupBox("Component power telemetry")
        power_group_layout = QVBoxLayout(power_group)
        self.power_table = self._table(["Component", "Reading", "Source"])
        power_group_layout.addWidget(self.power_table)
        sensor_row.addWidget(power_group, 1)
        cooling_group = QGroupBox("Temperature and fan sensors")
        cooling_group_layout = QVBoxLayout(cooling_group)
        self.cooling_table = self._table(["Sensor", "Reading", "Source"])
        cooling_group_layout.addWidget(self.cooling_table)
        sensor_row.addWidget(cooling_group, 1)
        power_layout.addLayout(sensor_row, 1)
        note = QLabel("Component telemetry is not whole-system wall draw. Sensor visibility depends on the active driver and firmware; unavailable readings are not inferred.")
        note.setWordWrap(True)
        power_layout.addWidget(note)
        self.stack.addWidget(power)
        self.psu_capacity.currentIndexChanged.connect(self._psu_changed)
        self.psu_custom_capacity.valueChanged.connect(self._save_hardware_settings)
        self.psu_model.editingFinished.connect(lambda: self._save_hardware_settings())
        self._load_psu(settings)
        self._category_changed(0)
        self.refresh()

    @staticmethod
    def _table(headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setWordWrap(False)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setMinimumHeight(120)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if len(headers) > 1:
            table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        return table

    def _settings(self) -> dict:
        value = self.profile.extra_settings.get("hardware_settings", {})
        return value if isinstance(value, dict) else {}

    def _load_psu(self, settings: dict) -> None:
        try: watts = max(0, int(settings.get("psu_capacity_w", 0)))
        except (ValueError, TypeError): watts = 0
        self.psu_capacity.blockSignals(True)
        self.psu_custom_capacity.blockSignals(True)
        index = self.psu_capacity.findData(watts)
        if index < 0:
            index = self.psu_capacity.findData(-1)
            self.psu_custom_capacity.setValue(max(1, watts))
        self.psu_capacity.setCurrentIndex(index)
        self.psu_capacity.blockSignals(False)
        self.psu_custom_capacity.blockSignals(False)
        self.psu_model.setText(str(settings.get("psu_model", "")))
        self.psu_custom_capacity.setVisible(self.psu_capacity.currentData() == -1)

    def _psu_changed(self, _index: int) -> None:
        custom = self.psu_capacity.currentData() == -1
        self.psu_custom_capacity.setVisible(custom)
        self._save_hardware_settings()

    def _save_hardware_settings(self, *_args) -> None:
        settings = self._settings()
        selected = self.psu_capacity.currentData()
        settings["psu_capacity_w"] = self.psu_custom_capacity.value() if selected == -1 else int(selected or 0)
        settings["psu_model"] = self.psu_model.text().strip()
        self.profile.extra_settings["hardware_settings"] = settings
        self.profile_save_requested.emit()

    def _category_changed(self, index: int) -> None:
        for i, button in enumerate(self.category_buttons.values()):
            button.setChecked(i == index)

    @staticmethod
    def _cell(table: QTableWidget, row: int, column: int, value: object) -> None:
        item = QTableWidgetItem(str(value) if value not in (None, "") else "Unavailable")
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        table.setItem(row, column, item)

    @staticmethod
    def _gib(mib: int | None) -> str:
        return f"{mib / 1024:.1f} GiB" if mib is not None else "Unavailable"

    @staticmethod
    def _bytes(value: int | None) -> str:
        if value is None: return "Unavailable"
        return f"{value / (1024 ** 3):.1f} GiB"

    @staticmethod
    def _gpu_card(gpu, checkbox: QCheckBox) -> QGroupBox:
        card = QGroupBox(gpu.name)
        layout = QVBoxLayout(card)
        checkbox.setText("Use for benchmark fit planning")
        layout.addWidget(checkbox)
        grid = QGridLayout()
        layout.addLayout(grid)
        power = f"{gpu.power_draw_w:.1f} W" if gpu.power_draw_w is not None else "Unavailable"
        power += f" / {gpu.power_limit_w:.0f} W limit" if gpu.power_limit_w is not None else " / limit unavailable"
        props = [
            ("Identity", f"{gpu.uuid} · index {gpu.index}"),
            ("VRAM", f"{HardwarePage._gib(gpu.total_mib)} total / {HardwarePage._gib(gpu.free_mib)} free"),
            ("Architecture", gpu.architecture), ("Compute capability", gpu.compute_capability),
            ("Tensor cores", gpu.tensor_cores), ("Observed PCIe link", gpu.pcie_link),
            ("PCI bus", gpu.pci_bus_id), ("Utilization", f"{gpu.utilization_percent:.0f}%" if gpu.utilization_percent is not None else "Unavailable"),
            ("Power draw / limit", power), ("Temperature", f"{gpu.temperature_c:.0f} °C" if gpu.temperature_c is not None else "Unavailable"),
            ("Fan", f"{gpu.fan_percent:.0f}%" if gpu.fan_percent is not None else "Unavailable"), ("Driver", gpu.driver),
        ]
        for row, (name, value) in enumerate(props):
            pair_column = 0 if name == "Identity" else ((row - 1) % 2) * 2
            pair_row = 0 if name == "Identity" else 1 + (row - 1) // 2
            label = QLabel(f"<b>{name}</b>")
            data = QLabel(str(value) if value else "Unavailable")
            data.setWordWrap(True)
            data.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(label, pair_row, pair_column)
            if name == "Identity":
                grid.addWidget(data, pair_row, 1, 1, 3)
            else:
                grid.addWidget(data, pair_row, pair_column + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        grid.setColumnMinimumWidth(1, 140)
        grid.setColumnMinimumWidth(3, 140)
        return card

    def selected_gpu_uuids(self) -> list[str]:
        return [uuid for uuid, checkbox in self.gpu_checks.items() if checkbox.isChecked()]

    def apply_profile(self, profile: AppProfile) -> None:
        self.profile = profile
        self._load_psu(self._settings())
        selected = set(profile.selected_gpu_uuids)
        for uuid, checkbox in self.gpu_checks.items():
            checkbox.setChecked(uuid in selected if selected else True)

    def refresh(self) -> None:
        if self._scan_worker is not None:
            return
        previous = set(self.selected_gpu_uuids())
        self._pending_gpu_selection = previous
        worker = _HardwareScanWorker()
        self._scan_worker = worker
        self.refresh_button.setEnabled(False)
        self.scan_status.setText("Scanning hardware…")
        worker.signals.finished.connect(self._scan_finished)
        self._scan_pool.start(worker)

    def _scan_finished(self, snapshot: HardwareSnapshot | None, error: str) -> None:
        self._scan_worker = None
        self.refresh_button.setEnabled(True)
        if snapshot is None:
            self.scan_status.setText(f"Hardware scan failed; previous results were kept. {error}")
            return
        self._apply_snapshot(snapshot, self._pending_gpu_selection)

    def _apply_snapshot(self, snapshot: HardwareSnapshot, previous: set[str]) -> None:
        self.snapshot = snapshot
        self.scan_status.setText(f"Scan complete · {len(snapshot.gpus)} NVIDIA GPU(s) · sources: NVIDIA driver telemetry, Linux proc/sysfs, lsblk. Best-effort detection; unavailable fields are left blank. {snapshot.note}".strip())
        self.gpu_checks.clear()
        while self.gpu_cards_layout.count():
            item = self.gpu_cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for row, gpu in enumerate(snapshot.gpus):
            check = QCheckBox()
            check.setAccessibleName(f"Select {gpu.name} for a future fit plan")
            profile_selected = set(self.profile.selected_gpu_uuids)
            check.setChecked(gpu.uuid in previous if previous else (gpu.uuid in profile_selected if profile_selected else True))
            self.gpu_checks[gpu.uuid] = check
            card = self._gpu_card(gpu, check)
            self.gpu_cards_layout.addWidget(card)
        self.gpu_cards_layout.addStretch(1)

        host = [
            ("Computer", snapshot.computer_name, "Hostname"),
            ("Motherboard vendor", snapshot.motherboard_vendor, "Linux DMI sysfs; may be hidden by firmware"),
            ("Motherboard model", snapshot.motherboard_model, "Board name/version from Linux DMI sysfs"),
            ("CPU", snapshot.processor, "Operating system identification"),
            ("CPU cores / threads", f"{snapshot.physical_cores if snapshot.physical_cores is not None else 'Not detected'} / {snapshot.logical_cpus or 'Not detected'}", "Physical topology where exposed / logical CPUs"),
            ("CPU frequency", f"{snapshot.cpu_frequency_mhz:.0f} MHz (sampled average)" if snapshot.cpu_frequency_mhz else None, "/proc/cpuinfo when available"),
            ("Installed RAM", self._gib(snapshot.memory_total_mib), "/proc/meminfo"),
            ("Available RAM", self._gib(snapshot.memory_available_mib), "/proc/meminfo MemAvailable"),
            ("DIMM / slot details", self._slot_summary(snapshot.memory_slots), self._slot_source(snapshot.memory_slots)),
            ("PCIe capability", "Unavailable", "Board capability is not reliably separable from CPU limits on this host"),
        ]
        self.host_table.setRowCount(len(host))
        for row, data in enumerate(host):
            for col, value in enumerate(data): self._cell(self.host_table, row, col, value)

        self.storage_tree.clear()
        nodes = {}
        for device in snapshot.storage:
            description = " · ".join(filter(None, (device.kind, device.model)))
            node = QTreeWidgetItem([device.name, description, self._bytes(device.size_bytes), "Unavailable", device.filesystem or "Unavailable"])
            parent = nodes.get(device.parent_name)
            (parent.addChild if parent is not None else self.storage_tree.addTopLevelItem)(node)
            nodes[device.name] = node
            for mount in device.mounts:
                mount_node = QTreeWidgetItem([mount["path"], "Mounted filesystem", "Unavailable", self._bytes(mount["free_bytes"]), device.filesystem or "Unavailable"])
                node.addChild(mount_node)
        if not snapshot.storage:
            self.storage_tree.addTopLevelItem(QTreeWidgetItem(["No visible devices reported by lsblk", "", "Unavailable", "Unavailable", "Unavailable"]))
        self.storage_tree.expandToDepth(1)

        power_readings = []
        cooling_readings = []
        for gpu in snapshot.gpus:
            power_readings.extend([
                (f"GPU {gpu.index} draw", f"{gpu.power_draw_w:.1f} W" if gpu.power_draw_w is not None else None, "NVIDIA telemetry · component power"),
                (f"GPU {gpu.index} limit", f"{gpu.power_limit_w:.1f} W" if gpu.power_limit_w is not None else None, "NVIDIA driver telemetry"),
            ])
            cooling_readings.extend([
                (f"GPU {gpu.index} temperature", f"{gpu.temperature_c:.1f} °C" if gpu.temperature_c is not None else None, "NVIDIA driver telemetry"),
                (f"GPU {gpu.index} fan", f"{gpu.fan_percent:.0f}%" if gpu.fan_percent is not None else None, "NVIDIA driver telemetry"),
            ])
        power_readings.append(("CPU package power", f"{snapshot.cpu_package_power_w:.1f} W (sampled)" if snapshot.cpu_package_power_w is not None else None, "Linux powercap energy counter · component telemetry"))
        cooling_readings.append(("CPU temperature", f"{snapshot.cpu_temperature_c:.1f} °C" if snapshot.cpu_temperature_c is not None else None, snapshot.cpu_temperature_sensor or "Linux hwmon sensor not exposed"))
        for item in snapshot.sensors:
            row = (f"{item['kind']} · {item['label']}", item["value"], item["source"] + " · Linux hwmon")
            (power_readings if item["kind"] == "Power" else cooling_readings).append(row)
        self._fill_table(self.power_table, power_readings)
        self._fill_table(self.cooling_table, cooling_readings)

    @staticmethod
    def _slot_summary(slot_records: tuple[dict, ...]) -> str:
        if not slot_records or slot_records[0].get("total") is None:
            return "Unavailable"
        data = slot_records[0]
        if data.get("populated") is None:
            return f"{data['total']} SMBIOS memory-device slots reported; populated count unavailable"
        return f"{data['populated']} populated / {data['total']} SMBIOS memory-device slots"

    @staticmethod
    def _slot_source(slot_records: tuple[dict, ...]) -> str:
        if not slot_records:
            return "SMBIOS slot inventory was not available"
        data = slot_records[0]
        return "; ".join(filter(None, (data.get("source", ""), data.get("note", "")))) or "SMBIOS slot inventory was not available"

    @staticmethod
    def _fill_table(table: QTableWidget, rows: list[tuple[str, str | None, str]]) -> None:
        table.setRowCount(len(rows))
        for row, data in enumerate(rows):
            for col, value in enumerate(data):
                HardwarePage._cell(table, row, col, value)
