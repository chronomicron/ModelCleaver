"""Software inventory, bounded discovery, workflow preflight, and overlap review.

The page delegates probing to software_inventory.py, stores user roots, tool overrides,
workflow selections, and calibration-data paths in the profile, and sends scan/overlap
summaries to the shared RunConsole. It delegates application-menu launching to gio and
routes runtime control to Services; it does not install software or start CLI tools.
Entry point: `ToolsPage`; instantiated by `MainWindow` with service paths and readiness callbacks.
Version history: see Git history for this file."""

from pathlib import Path
import shutil
import os
import sys

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QProcess, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
    QTabWidget, QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from model_cleaver.profile import AppProfile
from model_cleaver.software_inventory import scan_software


WORKFLOWS = (
    "Basic GGUF requantization",
    "HF model to GGUF",
    "Importance-matrix requantization",
    "Runtime speed benchmark",
    "Fixed API task checks",
    "Broad lm-evaluation-harness",
    "Fine-tuning / distillation preparation",
    "Launch a home-lab application",
)


class _ScanSignals(QObject):
    finished = Signal(object, str)


class _SoftwareScanWorker(QRunnable):
    """Run bounded subprocess/filesystem discovery away from the Qt event loop."""

    def __init__(self, roots: list[str], service_paths: dict[str, str], overrides: dict[str, str]) -> None:
        super().__init__()
        self.roots = roots
        self.service_paths = service_paths
        self.overrides = overrides
        self.signals = _ScanSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(scan_software(self.roots, self.service_paths, self.overrides), "")
        except Exception as exc:  # Keep probe failures visible without taking down the page.
            self.signals.finished.emit({}, str(exc))


class ToolsPage(QWidget):
    """Display installed software and evaluate only the selected workflow's needs."""

    profile_save_requested = Signal()
    inventory_changed = Signal(dict)
    manage_service_requested = Signal(str)
    service_path_override_requested = Signal(str, str)

    def __init__(self, profile: AppProfile, log_message=None, service_paths_provider=None, server_candidates_provider=None) -> None:
        super().__init__()
        self.profile = profile
        self._log_message = log_message
        self._service_paths_provider = service_paths_provider or (lambda: dict(profile.service_paths))
        self._server_candidates_provider = server_candidates_provider or (lambda: [])
        self.inventory: dict = {"entries": [], "environments": [], "overlaps": []}
        self.entry_items: dict[str, QTreeWidgetItem] = {}
        self._entry_by_id: dict[str, dict] = {}
        self._overlap_rows: list[dict] = []
        self._scan_worker: _SoftwareScanWorker | None = None
        self._scan_pool = QThreadPool.globalInstance()
        layout = QVBoxLayout(self)
        layout.setSpacing(7)
        intro = QLabel("Home AI-lab software inventory and workflow readiness. Detection is bounded; no tools are installed or started here. Use application-owned folders or the operating system's supported installer for system tools; never use sudo pip or install Python packages into system Python from this page.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        roots_row = QHBoxLayout()
        roots_row.addWidget(QLabel("Add bounded search root"))
        self.root_entry = QLineEdit()
        self.root_entry.setPlaceholderText("Add a specific application or Python-environment folder")
        self.root_add_button = QPushButton("Add root")
        self.root_browse_button = QPushButton("Browse…")
        roots_row.addWidget(self.root_entry, 1)
        roots_row.addWidget(self.root_add_button)
        roots_row.addWidget(self.root_browse_button)
        layout.addLayout(roots_row)
        roots_controls = QHBoxLayout()
        roots_controls.addWidget(QLabel("Saved roots"))
        self.root_remove_combo = QComboBox()
        self.root_remove_button = QPushButton("Remove selected root")
        self.refresh_button = QPushButton("Scan software")
        roots_controls.addWidget(self.root_remove_combo, 1)
        roots_controls.addWidget(self.root_remove_button)
        roots_controls.addWidget(self.refresh_button)
        layout.addLayout(roots_controls)

        preflight = QVBoxLayout()
        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Workflow preflight"))
        self.workflow = QComboBox()
        self.workflow.addItems(WORKFLOWS)
        selector_row.addWidget(self.workflow, 1)
        selector_row.addWidget(QLabel("Python environment"))
        self.python_environment = QComboBox()
        self.python_environment.setMinimumWidth(190)
        selector_row.addWidget(self.python_environment, 1)
        self.calibration_path = QLineEdit()
        self.calibration_path.setPlaceholderText("Calibration data file/folder (required only for imatrix)")
        self.calibration_browse_button = QPushButton("Browse…")
        calibration_group = QVBoxLayout()
        calibration_group.addWidget(self.calibration_path)
        calibration_group.addWidget(self.calibration_browse_button)
        selector_row.addLayout(calibration_group, 2)
        preflight.addLayout(selector_row)
        self.preflight_status = QLabel("Select a workflow to see its required and optional capabilities.")
        self.preflight_status.setWordWrap(True)
        preflight.addWidget(self.preflight_status)
        self.readiness_table = QTableWidget(0, 4)
        self.readiness_table.setHorizontalHeaderLabels(["Capability", "Requirement", "Status", "Guidance / limit"])
        self.readiness_table.verticalHeader().setVisible(False)
        self.readiness_table.setMaximumHeight(105)
        self.readiness_table.setAlternatingRowColors(True)
        self.readiness_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.readiness_table.horizontalHeader().setStretchLastSection(True)
        preflight.addWidget(self.readiness_table)
        layout.addLayout(preflight)

        override_row = QHBoxLayout()
        self.override_button = QPushButton("Locate executable / folder…")
        self.clear_override_button = QPushButton("Clear selected override")
        self.select_tool_button = QPushButton("Select for workflow")
        self.launch_button = QPushButton("Launch / Open")
        self.manage_service_button = QPushButton("Manage service")
        override_note = QLabel("Detected paths and profile overrides are identified in entry details. Runtime controls remain on Services.")
        override_note.setWordWrap(True)
        override_row.addWidget(self.override_button)
        override_row.addWidget(self.clear_override_button)
        override_row.addWidget(self.select_tool_button)
        override_row.addWidget(self.launch_button)
        override_row.addWidget(self.manage_service_button)
        override_row.addWidget(override_note, 1)
        layout.addLayout(override_row)
        self.selected_entry_label = QLabel("Select an inventory entry to see its next action.")
        self.selected_entry_label.setWordWrap(True)
        layout.addWidget(self.selected_entry_label)

        self.tabs = QTabWidget()
        self.trees: dict[str, QTreeWidget] = {}
        for group in ("Test benches", "Optimization", "Home AI lab"):
            tree = QTreeWidget()
            tree.setHeaderLabels(["Status", "Software / environment", "Version / build", "Install / package path", "Python interpreter", "Dependencies, capability, source and notes"])
            tree.setAlternatingRowColors(True)
            tree.setUniformRowHeights(True)
            tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
            tree.header().setStretchLastSection(True)
            self.trees[group] = tree
            self.tabs.addTab(tree, group)

        overlap_widget = QWidget()
        overlap_layout = QVBoxLayout(overlap_widget)
        overlap_intro = QLabel("Findings are linked to inventory card IDs. Separate virtual environments are reported as isolated; versions alone are not treated as conflicts.")
        overlap_intro.setWordWrap(True)
        overlap_layout.addWidget(overlap_intro)
        self.overlap_table = QTableWidget(0, 4)
        self.overlap_table.setHorizontalHeaderLabels(["Classification", "Finding", "Related inventory cards", "Shared path / environment"])
        self.overlap_table.verticalHeader().setVisible(False)
        self.overlap_table.setAlternatingRowColors(True)
        self.overlap_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.overlap_table.horizontalHeader().setStretchLastSection(True)
        overlap_layout.addWidget(self.overlap_table)
        self.inspect_overlap_button = QPushButton("Inspect related entries")
        inspect_row = QHBoxLayout()
        self.related_entry_combo = QComboBox()
        self.related_entry_combo.setMinimumWidth(260)
        inspect_row.addWidget(self.related_entry_combo, 1)
        inspect_row.addWidget(self.inspect_overlap_button)
        overlap_layout.addLayout(inspect_row)
        self.tabs.addTab(overlap_widget, "Overlaps")
        layout.addWidget(self.tabs, 1)

        self.root_add_button.clicked.connect(self.add_search_root)
        self.root_entry.returnPressed.connect(self.add_search_root)
        self.root_browse_button.clicked.connect(self.browse_search_root)
        self.root_remove_button.clicked.connect(self.remove_search_root)
        self.refresh_button.clicked.connect(self.refresh)
        self.workflow.currentIndexChanged.connect(self._update_preflight)
        self.tabs.currentChanged.connect(self._selection_changed)
        self.python_environment.currentIndexChanged.connect(self._save_environment_choice)
        self.calibration_path.editingFinished.connect(self._save_calibration_path)
        self.calibration_browse_button.clicked.connect(self.browse_calibration_data)
        self.inspect_overlap_button.clicked.connect(self._inspect_overlap)
        self.overlap_table.itemDoubleClicked.connect(self._inspect_overlap)
        self.overlap_table.itemSelectionChanged.connect(self._select_overlap)
        self.override_button.clicked.connect(self.add_tool_override)
        self.clear_override_button.clicked.connect(self.clear_tool_override)
        self.select_tool_button.clicked.connect(self.select_for_workflow)
        self.launch_button.clicked.connect(self.launch_selected)
        self.manage_service_button.clicked.connect(self.manage_selected_service)
        for tree in self.trees.values():
            tree.itemDoubleClicked.connect(self._activate_inventory_item)
            tree.itemSelectionChanged.connect(self._selection_changed)
        self._refresh_root_choices()
        self._selection_changed()
        self.refresh()

    def _settings(self) -> dict:
        value = self.profile.extra_settings.get("software_inventory", {})
        return value if isinstance(value, dict) else {}

    def _search_roots(self) -> list[str]:
        values = self._settings().get("search_roots", [])
        return [str(item) for item in values if isinstance(item, str)] if isinstance(values, list) else []

    def _overrides(self) -> dict[str, str]:
        values = self._settings().get("overrides", {})
        return {str(key): str(value) for key, value in values.items() if isinstance(key, str) and isinstance(value, str)} if isinstance(values, dict) else {}

    def _persist_settings(self, **updates) -> None:
        settings = self._settings()
        settings.update(updates)
        self.profile.extra_settings["software_inventory"] = settings
        self.profile_save_requested.emit()

    def _refresh_root_choices(self) -> None:
        selected = self.root_remove_combo.currentData()
        self.root_remove_combo.clear()
        self.root_remove_combo.addItem("Select root…", "")
        for root in self._search_roots():
            self.root_remove_combo.addItem(root, root)
        index = self.root_remove_combo.findData(selected)
        if index >= 0:
            self.root_remove_combo.setCurrentIndex(index)

    def add_search_root(self) -> None:
        value = self.root_entry.text().strip()
        path = Path(value).expanduser()
        if not path.is_dir():
            self.preflight_status.setText("Search roots must be existing directories. The scan does not recursively search the whole disk.")
            return
        roots = self._search_roots()
        normalized = str(path.resolve())
        if normalized not in {str(Path(root).expanduser().resolve()) for root in roots}:
            roots.append(normalized)
            self._persist_settings(search_roots=roots)
        self.root_entry.clear()
        self._refresh_root_choices()
        self.refresh()

    def browse_search_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Choose a bounded software search root", str(Path.home()))
        if selected:
            self.root_entry.setText(selected)
            self.add_search_root()

    def remove_search_root(self) -> None:
        value = self.root_remove_combo.currentData()
        if not value:
            return
        roots = [root for root in self._search_roots() if root != value]
        self._persist_settings(search_roots=roots)
        self._refresh_root_choices()
        self.refresh()

    def _save_calibration_path(self) -> None:
        value = self.calibration_path.text().strip()
        self._persist_settings(calibration_data=value)
        self._update_preflight()

    def _save_environment_choice(self, *_args) -> None:
        self._persist_settings(python_environment_id=str(self.python_environment.currentData() or ""))
        self._update_preflight()

    def browse_calibration_data(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose local calibration-data folder", str(Path.home()))
        if path:
            self.calibration_path.setText(path)
            self._save_calibration_path()

    def _entry_matches(self, tool_ids: set[str]) -> list[dict]:
        return [entry for entry in self.inventory.get("entries", []) if entry.get("tool_id") in tool_ids and entry.get("status") in {"Found", "Needs checking"}]

    def _selected_package_status(self, module_name: str) -> tuple[str, dict | None]:
        environment_id = self.python_environment.currentData()
        package = next((entry for entry in self.inventory.get("entries", []) if entry.get("kind") == "python-package" and entry.get("tool_id") == module_name and entry.get("environment_id") == environment_id), None)
        if package:
            return "Found", package
        uncertain = any(entry.get("kind") == "python-environment" and entry.get("status") == "Needs checking" and entry.get("environment_id") == environment_id for entry in self.inventory.get("entries", []))
        return ("Needs checking" if uncertain else "Missing"), None

    def _selected_entry(self) -> dict | None:
        tree = self.trees.get(self.tabs.tabText(self.tabs.currentIndex()))
        item = tree.currentItem() if tree else None
        entry_id = item.data(0, Qt.ItemDataRole.UserRole) if item else ""
        return self._entry_by_id.get(entry_id)

    def _selection_changed(self) -> None:
        entry = self._selected_entry()
        if entry:
            overridden = entry.get("user_override") or entry.get("source") in {"tool override", "profile service path"}
            path_kind = "User override" if overridden else "Detected path"
            path = entry.get("path") or "Not detected"
            if entry.get("kind") == "desktop-application":
                next_action = "Launch through desktop service" if entry.get("launchable") else "Locate the executable or use the system application menu"
            elif entry.get("tool_id") in {"ollama", "bonsai"}:
                next_action = "Manage runtime state on Services"
            else:
                next_action = "Select for the chosen workflow; this does not execute the tool"
            self.selected_entry_label.setText(f"{entry.get('name')} · {entry.get('status')} · {path_kind}: {path} · Source: {entry.get('source', 'unknown')} · {next_action}")
        else:
            self.selected_entry_label.setText("Select an inventory entry to see its next action.")
        self._update_entry_actions()

    def _update_entry_actions(self) -> None:
        entry = self._selected_entry()
        service_apps = {"ollama", "bonsai", "comfyui", "a1111", "hermes", "openclaw", "openwebui"}
        self.override_button.setEnabled(bool(entry and (entry.get("kind") in {"executable", "script", "desktop-application"} or (entry.get("kind") == "application" and entry.get("tool_id") in service_apps))))
        self.clear_override_button.setEnabled(bool(entry and entry.get("tool_id") in self._overrides()))
        self.select_tool_button.setEnabled(bool(entry and entry.get("kind") in {"executable", "script", "python-package"} and entry.get("status") == "Found"))
        self.launch_button.setEnabled(bool(entry and entry.get("kind") == "desktop-application" and entry.get("launchable")))
        self.manage_service_button.setEnabled(bool(entry and entry.get("tool_id") in {"ollama", "bonsai"}))

    def select_for_workflow(self) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        settings = self._settings()
        selected = settings.get("workflow_tools", {})
        selected = dict(selected) if isinstance(selected, dict) else {}
        selected[self.workflow.currentText()] = entry["id"]
        self._persist_settings(workflow_tools=selected)
        self.preflight_status.setText(f"Selected {entry['name']} for {self.workflow.currentText()}; preference saved without starting the tool.")

    def launch_selected(self) -> None:
        entry = self._selected_entry()
        if not entry or entry.get("kind") != "desktop-application":
            return
        # Desktop Exec is untrusted. gio interprets the launcher using desktop rules;
        # a user override is a validated executable started directly, without a shell.
        if entry.get("user_override"):
            program, arguments = entry.get("path", ""), []
        else:
            program, arguments = shutil.which("gio") or "", ["launch", entry.get("desktop_entry", "")]
        process = QProcess(self)
        process.setProgram(program)
        process.setArguments(arguments)
        if not program or not process.startDetached():
            self.preflight_status.setText("Could not launch this application safely. Check its executable or open it from the system application menu.")
        elif self._log_message:
            self._log_message(f"Software launch requested: {entry['name']} via {program} {arguments}")

    def manage_selected_service(self) -> None:
        entry = self._selected_entry()
        if entry:
            self.manage_service_requested.emit(entry.get("tool_id", ""))

    def _capability_row(self, label: str, requirement: str, status: str, guidance: str) -> tuple[str, str, str, str]:
        return label, requirement, status, guidance

    def _update_preflight(self, *_args) -> None:
        choice = self.workflow.currentText()
        rows = []
        if choice == WORKFLOWS[0]:
            found = self._entry_matches({"llama-quantize"})
            rows.append(self._capability_row("GGUF quantizer", "Required", "Found" if found else "Missing", "llama-quantize presence only; model/quant format compatibility still needs a selected-model check. If missing, add a compatible user-local llama.cpp build folder or tool override."))
            rows.append(self._capability_row("Training frameworks", "Not required", "Optional", "PyTorch, TensorFlow, Transformers, and fine-tuning packages do not block plain GGUF requantization."))
            for label, ids in (("Fixed-task evaluator", {"project-quality"}), ("Speed measurement", {"llama-bench"})):
                rows.append(self._capability_row(label, "Optional", "Found" if self._entry_matches(ids) else "Missing", "Optional for this quantization-only preflight."))
        elif choice == WORKFLOWS[1]:
            found = self._entry_matches({"llama-converter"})
            rows.append(self._capability_row("HF-to-GGUF converter", "Required", "Found" if found else "Missing", "Converter presence does not prove support for a specific model architecture. If missing, use a supported local llama.cpp checkout and configure its script path or search root."))
            rows.append(self._capability_row("Quantizer", "Optional", "Found" if self._entry_matches({"llama-quantize"}) else "Missing", "Needed only if a separate requantization step is planned."))
        elif choice == WORKFLOWS[2]:
            for label, ids in (("Importance-matrix utility", {"llama-imatrix"}), ("GGUF quantizer", {"llama-quantize"})):
                rows.append(self._capability_row(label, "Required", "Found" if self._entry_matches(ids) else "Missing", "Utility must support the selected model and runtime build. If missing, add a compatible user-local llama.cpp build folder and rescan."))
            calibration = self.calibration_path.text().strip()
            rows.append(self._capability_row("Calibration data", "Required", "Found" if calibration and Path(calibration).expanduser().exists() else "Missing", "Choose an existing local text file or folder; Model Cleaver does not download calibration data."))
        elif choice == WORKFLOWS[3]:
            found = self._entry_matches({"llama-bench"})
            rows.append(self._capability_row("Speed benchmark tool", "Required", "Found" if found else "Missing", "llama-bench will use its own backend; model format and backend compatibility remain to be checked. If missing, add a compatible user-local build folder and rescan."))
            rows.append(self._capability_row("Runtime backend", "Required", "Needs checking" if found else "Missing", "Build/version presence cannot confirm device offload or architecture support."))
        elif choice == WORKFLOWS[4]:
            evaluator = self._entry_matches({"project-quality"})
            try:
                candidates = self._server_candidates_provider()
            except Exception as exc:
                candidates = []
                endpoint_detail = f"Service readiness query failed: {exc}"
            else:
                endpoint_detail = "; ".join(f"{item.get('service')} · {item.get('url')} · {item.get('model_id') or 'model ID unclear'}" for item in candidates) or "No ready managed local endpoint detected."
            rows.append(self._capability_row("Fixed task evaluator", "Required", "Found" if evaluator else "Missing", "Project runner uses deterministic checks; code output is not executed."))
            rows.append(self._capability_row("Ready API endpoint", "Required", "Found" if candidates else "Missing", endpoint_detail + (" Start/configure a local endpoint explicitly on Services, then rescan; Software will not launch it." if not candidates else "")))
        elif choice == WORKFLOWS[5]:
            status, package = self._selected_package_status("lm-eval")
            location = f"Selected environment package path: {package.get('path')}" if package else ""
            rows.append(self._capability_row("lm-evaluation-harness", "Required for selected workflow", status, location + (" Standard/task dependencies are not validated here." if package else "Install only into the selected user-owned virtual environment.")))
        elif choice == WORKFLOWS[6]:
            apps = [entry for entry in self.inventory.get("entries", []) if entry.get("kind") == "desktop-application"]
            rows.append(self._capability_row("Linux application-menu launcher", "Required", "Found" if any(item.get("launchable") for item in apps) else "Missing", "Only valid menu launchers or user-validated executable overrides are launchable; Exec text is delegated to gio, never run by a shell."))
        else:
            for label, ids in (("PyTorch", {"torch"}), ("Transformers", {"transformers"})):
                module_name = next(iter(ids))
                status, package = self._selected_package_status(module_name)
                location = f"Selected environment package path: {package.get('path')}" if package else ""
                rows.append(self._capability_row(label, "Required for selected workflow", status, location + (" GPU training compatibility still requires an architecture/backend check." if package else "Prepare a dedicated user-owned virtual environment and install there.")))
            rows.append(self._capability_row("Optional training stack", "Optional", "See inventory", "TRL, PEFT, Accelerate, and Unsloth are displayed per Python environment."))

        required = [row for row in rows if row[1].startswith("Required")]
        missing = [row for row in required if row[2] == "Missing"]
        unknown = [row for row in required if row[2] in {"Needs checking", "Incompatible/unknown"}]
        if missing:
            summary = f"Preflight: {len(missing)} required capability/capabilities missing. Optional tools do not block this selection."
        elif unknown:
            summary = "Preflight: tools are present, but compatibility or readiness still needs checking before use."
        else:
            summary = "Preflight: required tools were detected. This page does not launch the action; validate model/runtime compatibility before a campaign."
        self.preflight_status.setText(summary)
        self.readiness_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                self.readiness_table.setItem(row, col, QTableWidgetItem(value))
        self.readiness_table.resizeRowsToContents()

    def refresh(self) -> None:
        if self._scan_worker is not None:
            return
        settings = self._settings()
        self.calibration_path.blockSignals(True)
        self.calibration_path.setText(str(settings.get("calibration_data", "")))
        self.calibration_path.blockSignals(False)
        self._scan_worker = _SoftwareScanWorker(
            self._search_roots(), self._service_paths_provider(), self._overrides()
        )
        self._scan_worker.signals.finished.connect(self._scan_finished)
        self.refresh_button.setEnabled(False)
        self.refresh_button.setText("Scanning…")
        self._scan_pool.start(self._scan_worker)

    def _scan_finished(self, inventory: dict, error: str) -> None:
        self._scan_worker = None
        self.refresh_button.setEnabled(True)
        self.refresh_button.setText("Scan software")
        if error:
            self.preflight_status.setText(f"Software scan could not complete: {error}")
            if self._log_message:
                self._log_message(f"Software inventory scan failed: {error}")
            return
        self.inventory = inventory
        settings = self._settings()
        saved_environment = str(settings.get("python_environment_id", ""))
        self.python_environment.blockSignals(True)
        self.python_environment.clear()
        for entry in self.inventory.get("entries", []):
            if entry.get("kind") == "python-environment":
                self.python_environment.addItem(f"{entry['version']} · {entry['interpreter']}", entry["environment_id"])
        index = self.python_environment.findData(saved_environment)
        if index < 0 and self.python_environment.count():
            current_id = f"python-env:{Path(sys.executable).resolve()}"
            current_python = self.python_environment.findData(current_id)
            index = current_python if current_python >= 0 else 0
        self.python_environment.setCurrentIndex(index)
        self.python_environment.blockSignals(False)
        self._render_entries()
        self._update_entry_actions()
        self._render_overlaps()
        self._update_preflight()
        self._log_scan()
        self.inventory_changed.emit(dict(self.inventory))

    def _render_entries(self) -> None:
        self.entry_items.clear()
        self._entry_by_id = {entry["id"]: entry for entry in self.inventory.get("entries", [])}
        category_nodes: dict[tuple[str, str], QTreeWidgetItem] = {}
        for tree in self.trees.values():
            tree.clear()
        for entry in self.inventory.get("entries", []):
            group = entry["group"]
            if group not in self.trees:
                continue
            key = (group, entry["category"])
            parent = category_nodes.get(key)
            if parent is None:
                parent = QTreeWidgetItem(["", entry["category"], "", "", "", ""])
                parent.setFirstColumnSpanned(True)
                self.trees[group].addTopLevelItem(parent)
                category_nodes[key] = parent
            values = [entry.get("status", "Needs checking"), entry.get("name", ""), entry.get("version", ""), entry.get("path", "") or "—", entry.get("interpreter", "") or "—", f"{entry.get('details', '')} · Source: {entry.get('source', 'unknown')} · Card ID: {entry['id']}"]
            item = QTreeWidgetItem(values)
            item.setData(0, Qt.ItemDataRole.UserRole, entry["id"])
            item.setToolTip(3, entry.get("path", "") or "Not detected")
            item.setToolTip(1, f"{entry.get('name', '')}\n{entry.get('details', '')}\nSource: {entry.get('source', 'unknown')}\nPath: {entry.get('path') or 'Not detected'}")
            parent.addChild(item)
            self.entry_items[entry["id"]] = item
        for tree in self.trees.values():
            tree.expandToDepth(1)
            tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            tree.header().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

    def _render_overlaps(self) -> None:
        self._overlap_rows = list(self.inventory.get("overlaps", []))
        self.overlap_table.setRowCount(len(self._overlap_rows))
        for row, overlap in enumerate(self._overlap_rows):
            values = [overlap["kind"], overlap["summary"], ", ".join(overlap["ids"]), overlap.get("path", "")]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, overlap["ids"])
                self.overlap_table.setItem(row, col, item)
        self.overlap_table.resizeRowsToContents()
        self.related_entry_combo.clear()
        self.related_entry_combo.addItem("Select a related inventory card…", "")

    def _activate_inventory_item(self, item: QTreeWidgetItem, _column: int) -> None:
        entry_id = item.data(0, Qt.ItemDataRole.UserRole)
        if entry_id:
            self._focus_entry(entry_id)

    def _focus_entry(self, entry_id: str) -> None:
        item = self.entry_items.get(entry_id)
        entry = self._entry_by_id.get(entry_id)
        if item is None or entry is None:
            return
        self.tabs.setCurrentWidget(self.trees[entry["group"]])
        self.trees[entry["group"]].setCurrentItem(item)
        self.trees[entry["group"]].scrollToItem(item)

    def _select_overlap(self) -> None:
        row = self.overlap_table.currentRow()
        if row < 0 or row >= len(self._overlap_rows):
            return
        ids = self._overlap_rows[row]["ids"]
        self.related_entry_combo.clear()
        for entry_id in ids:
            entry = self._entry_by_id.get(entry_id, {})
            self.related_entry_combo.addItem(f"{entry.get('name', entry_id)} · {entry_id}", entry_id)

    def _inspect_overlap(self, *_args) -> None:
        entry_id = self.related_entry_combo.currentData()
        if entry_id:
            self._focus_entry(entry_id)
            self.preflight_status.setText(f"Inspecting inventory card: {entry_id}")

    def add_tool_override(self) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        if entry.get("kind") == "application" and entry.get("tool_id") in {"ollama", "bonsai", "comfyui", "a1111", "hermes", "openclaw", "openwebui"}:
            folder_services = {"bonsai", "comfyui", "a1111"}
            if entry["tool_id"] in folder_services:
                path = QFileDialog.getExistingDirectory(self, f"Locate {entry['name']} installation folder", str(Path.home()))
            else:
                path, _ = QFileDialog.getOpenFileName(self, f"Locate {entry['name']} executable or runtime", str(Path.home()))
                candidate = Path(path).expanduser() if path else None
                if candidate and (not candidate.is_file() or not os.access(candidate, os.X_OK)):
                    self.preflight_status.setText("The selected path must be an existing executable file.")
                    return
            if path:
                self.service_path_override_requested.emit(entry["tool_id"], path)
            return
        if entry.get("kind") not in {"executable", "script", "desktop-application"}:
            self.preflight_status.setText("Select a command, application folder, or Linux application-menu entry before locating a path.")
            return
        path, _ = QFileDialog.getOpenFileName(self, f"Choose {entry['name']}", str(Path.home()))
        if not path:
            return
        candidate = Path(path).expanduser()
        if not candidate.is_file() or not candidate.exists() or not os.access(candidate, os.X_OK):
            self.preflight_status.setText("The selected path must be an existing executable file.")
            return
        overrides = self._overrides()
        overrides[entry["tool_id"]] = path
        self._persist_settings(overrides=overrides)
        self.refresh()

    def clear_tool_override(self) -> None:
        entry = self._selected_entry()
        if not entry or entry["tool_id"] not in self._overrides():
            return
        overrides = self._overrides()
        del overrides[entry["tool_id"]]
        self._persist_settings(overrides=overrides)
        self.refresh()

    def _log_scan(self) -> None:
        if not self._log_message:
            return
        entries = self.inventory.get("entries", [])
        found = [entry for entry in entries if entry.get("status") == "Found"]
        self._log_message(f"Software inventory scan: {len(found)} found of {len(entries)} catalog entries; bounded roots: {', '.join(self.inventory.get('search_roots', [])) or 'PATH and known locations only'}.")
        for entry in found:
            self._log_message(f"Software [{entry['id']}]: {entry['name']} · {entry.get('version', 'version unknown')} · {entry.get('path') or 'path unavailable'} · source: {entry.get('source', 'unknown')}")
        for entry in entries:
            if entry.get("status") != "Found":
                self._log_message(f"Software [{entry.get('status', 'Needs checking')}][{entry['id']}]: {entry['name']} · {entry.get('path') or 'path not detected'} · {entry.get('details', '')}")
        for overlap in self.inventory.get("overlaps", []):
            self._log_message(f"Overlap [{overlap['kind']}] cards={', '.join(overlap['ids'])} path={overlap.get('path', 'unknown')}: {overlap['summary']}")
        if not self.inventory.get("overlaps"):
            self._log_message("Software inventory overlap scan: no duplicate paths, shared ML framework environments, or shared configured model/config directories detected.")

    def apply_profile(self, profile: AppProfile) -> None:
        self.profile = profile
        self._refresh_root_choices()
        self.refresh()
