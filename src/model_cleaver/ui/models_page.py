"""Browse model families and exact local variants, then explicitly request loading.

Filesystem recognition comes from `model_discovery.py`; profile metadata stores only
labels and user preferences. Runtime work delegates ownership and process state to
`ServicesPage`, while bounded workers probe/load through local runtime HTTP APIs. The
page never downloads, converts, or edits model artifacts.
Entry point: `ModelsPage`; constructed by `MainWindow` with the shared profile and Services page.
Version history: see Git history for this file."""

from datetime import datetime, timezone
import json
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.model_discovery import (
    ModelArtifact,
    common_model_paths,
    model_name_for_path,
    scan_model_paths,
)
from model_cleaver.profile import AppProfile
from model_cleaver.runtime_controller import RuntimeController


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 ** 2:
        return f"{size / 1024:.1f} KiB"
    if size < 1024 ** 3:
        return f"{size / (1024 ** 2):.1f} MiB"
    return f"{size / (1024 ** 3):.2f} GiB"


class _ScanSignals(QObject):
    finished = Signal(list, str)


class _ScanWorker(QRunnable):
    def __init__(self, paths: list[str]) -> None:
        super().__init__()
        self.paths = paths
        self.signals = _ScanSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(scan_model_paths(self.paths), "")
        # Surface scan failures on the page; worker exceptions cannot be allowed to kill the GUI thread.
        except Exception as exc:
            self.signals.finished.emit([], str(exc))


class _LoadSignals(QObject):
    phase = Signal(str)
    finished = Signal(dict)


class _LoadWorker(QRunnable):
    """Wait for an explicitly selected local runtime and request its exact model."""

    def __init__(self, runtime_id: str, model_id: str, timeout_seconds: int = 180) -> None:
        super().__init__()
        self.runtime_id = runtime_id
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.signals = _LoadSignals()

    @staticmethod
    def _json(url: str, body: dict | None = None) -> dict | None:
        request = Request(
            url,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urlopen(request, timeout=2.0) as response:
                payload = json.load(response)
            return payload if isinstance(payload, dict) else None
        except (OSError, URLError, TimeoutError, json.JSONDecodeError, UnicodeError, ValueError):
            return None

    def run(self) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        if self.runtime_id == "ollama":
            endpoint = "http://127.0.0.1:11434"
            self.signals.phase.emit("Waiting for Ollama to respond…")
            tags = None
            while time.monotonic() < deadline:
                tags = self._json(f"{endpoint}/api/tags")
                if tags is not None:
                    break
                time.sleep(0.5)
            if tags is None:
                self.signals.finished.emit({"ok": False, "message": "Ollama did not become ready before the 3 minute timeout."})
                return
            rows = tags.get("models", [])
            if not isinstance(rows, list):
                rows = []
            available = [str(item.get("name") or item.get("model")) for item in rows
                         if isinstance(item, dict) and (item.get("name") or item.get("model"))]
            if self.model_id not in available:
                self.signals.finished.emit({"ok": False, "message": f"Ollama does not report {self.model_id} as locally available. No pull/download was attempted."})
                return
            self.signals.phase.emit("Requesting Ollama to load the selected local model…")
            loaded = self._json(f"{endpoint}/api/generate", {"model": self.model_id, "prompt": "", "stream": False, "keep_alive": "5m"})
            if loaded is None:
                self.signals.finished.emit({"ok": False, "message": "Ollama did not return a valid load response."})
                return
            duration = loaded.get("load_duration")
            duration_text = f"; runtime-reported load duration: {duration / 1e9:.2f} s" if isinstance(duration, (int, float)) else ""
            self.signals.finished.emit({"ok": True, "message": f"Ollama loaded {self.model_id}{duration_text}.", "runtime_id": "ollama", "model_id": self.model_id, "response": loaded})
            return

        self.signals.phase.emit("Waiting for llama.cpp to load the selected GGUF and expose its health endpoint…")
        while time.monotonic() < deadline:
            health = self._json("http://127.0.0.1:8081/health")
            models = self._json("http://127.0.0.1:8081/v1/models") if health is not None else None
            if health is not None and health.get("status", "ok") == "ok":
                rows = models.get("data", []) if models else []
                if not isinstance(rows, list):
                    rows = []
                served = [str(item["id"]) for item in rows
                          if isinstance(item, dict) and item.get("id")]
                self.signals.finished.emit({"ok": True, "message": "llama.cpp reports the model server ready; startup logs provide any available loading/placement details.", "runtime_id": "llama.cpp", "model_id": served[0] if len(served) == 1 else "", "served_models": served})
                return
            time.sleep(0.5)
        self.signals.finished.emit({"ok": False, "message": "llama.cpp did not report a ready health endpoint before the 3 minute timeout. See Services and the RunConsole output for runtime details."})


class ModelsPage(QWidget):
    search_paths_changed = Signal(list)
    profile_save_requested = Signal()
    activity_started = Signal(str)
    activity_finished = Signal(str)

    def __init__(self, profile: AppProfile, runtime_controller: RuntimeController | None = None) -> None:
        super().__init__()
        self.profile = profile
        self.runtime_controller = runtime_controller
        self._scan_worker: _ScanWorker | None = None
        self._load_worker: _LoadWorker | None = None
        self._scan_pool = QThreadPool.globalInstance()
        self._entries: dict[str, dict] = {}
        self._tree_items: dict[str, QTreeWidgetItem] = {}
        self._benchmark_index_cache: dict[str, list[str]] | None = None
        self._selected_key = ""
        self._scan_again = False
        self._loading_runtime = ""
        self._placement_log_lines: list[str] = []
        self._load_pool = QThreadPool.globalInstance()
        initial = profile.model_search_paths
        self.search_paths = list(initial) if initial is not None else [str(path) for path in common_model_paths()]

        layout = QVBoxLayout(self)
        intro = QLabel("Browse local model families and exact variants. Loading is explicit and uses only an already-local runtime/model; no downloads, conversions, or artifact changes are performed.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.locations = QTableWidget(0, 1)
        self.locations.setHorizontalHeaderLabels(["Folders included in the local scan"])
        self.locations.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.locations)

        path_row = QHBoxLayout()
        self.path_entry = QLineEdit()
        self.path_entry.setPlaceholderText("Enter a model folder path")
        self.add_path_button = QPushButton("Add path")
        self.browse_button = QPushButton("Browse…")
        self.remove_button = QPushButton("Remove selected")
        self.refresh_button = QPushButton("Scan models and runtimes")
        for widget in (self.path_entry, self.add_path_button, self.browse_button, self.remove_button, self.refresh_button):
            path_row.addWidget(widget, 1 if widget is self.path_entry else 0)
        layout.addLayout(path_row)

        self.results_label = QLabel("No local model scan has been run.")
        self.results_label.setWordWrap(True)
        layout.addWidget(self.results_label)
        self.results = QTreeWidget()
        self.results.setHeaderLabels(["Family / variant", "Type", "Format / quantization", "File size", "Benchmark"])
        self.results.setAlternatingRowColors(True)
        self.results.setUniformRowHeights(True)
        self.results.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.results.header().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.results, 3)

        details = QFormLayout()
        self.family_edit = QLineEdit()
        self.variant_edit = QLineEdit()
        self.source_edit = QLineEdit()
        self.revision_edit = QLineEdit()
        self.derivation_edit = QLineEdit()
        details.addRow("Family label", self.family_edit)
        details.addRow("Variant label", self.variant_edit)
        details.addRow("Source / provenance", self.source_edit)
        details.addRow("Revision", self.revision_edit)
        details.addRow("Original / derived notes", self.derivation_edit)
        layout.addLayout(details)
        edit_row = QHBoxLayout()
        self.save_metadata_button = QPushButton("Save labels and metadata")
        edit_row.addWidget(self.save_metadata_button)
        edit_row.addWidget(QLabel("User-entered metadata is saved in the profile and does not alter model files."), 1)
        layout.addLayout(edit_row)

        load_row = QHBoxLayout()
        load_row.addWidget(QLabel("Runtime"))
        self.runtime_choice = QComboBox()
        self.runtime_choice.setMinimumWidth(240)
        load_row.addWidget(self.runtime_choice, 1)
        self.load_button = QPushButton("Load selected model")
        self.load_button.setObjectName("startButton")
        load_row.addWidget(self.load_button)
        layout.addLayout(load_row)
        self.load_status = QLabel("Select a variant. Highlighting a row does not load or change it.")
        self.load_status.setWordWrap(True)
        layout.addWidget(self.load_status)
        self.placement_status = QLabel("Placement: not reported. Artifact file size is not loaded memory.")
        self.placement_status.setWordWrap(True)
        layout.addWidget(self.placement_status)

        self.add_path_button.clicked.connect(self.add_typed_path)
        self.path_entry.returnPressed.connect(self.add_typed_path)
        self.browse_button.clicked.connect(self.browse_path)
        self.remove_button.clicked.connect(self.remove_selected_path)
        self.refresh_button.clicked.connect(self.scan)
        self.results.itemSelectionChanged.connect(self._selection_changed)
        self.save_metadata_button.clicked.connect(self.save_selected_metadata)
        self.load_button.clicked.connect(self.load_selected_model)
        self.runtime_choice.currentIndexChanged.connect(self._save_runtime_preference)
        if self.runtime_controller is not None:
            self.runtime_controller.runtime_output.connect(self._runtime_output)
            self.runtime_controller.runtime_state_changed.connect(self._runtime_state_changed)
            self.runtime_controller.runtime_configuration_changed.connect(self._runtime_configuration_changed)
            self.runtime_controller.software_inventory_changed.connect(self._software_inventory_changed)
        self._refresh_locations()
        self._show_saved_artifacts()

    def _catalog_settings(self) -> dict:
        value = self.profile.extra_settings.get("model_catalog", {})
        return value if isinstance(value, dict) else {}

    def _metadata_for(self, key: str) -> dict:
        values = self._catalog_settings().get("variants", {})
        value = values.get(key, {}) if isinstance(values, dict) else {}
        return value if isinstance(value, dict) else {}

    def _save_catalog_metadata(self, key: str, **updates) -> None:
        settings = dict(self._catalog_settings())
        variants = dict(settings.get("variants", {})) if isinstance(settings.get("variants", {}), dict) else {}
        metadata = dict(variants.get(key, {})) if isinstance(variants.get(key, {}), dict) else {}
        metadata.update(updates)
        variants[key] = metadata
        settings["variants"] = variants
        self.profile.extra_settings["model_catalog"] = settings
        self.profile_save_requested.emit()

    def set_search_paths(self, paths: list[str] | None) -> None:
        self.search_paths = list(dict.fromkeys(paths)) if paths is not None else [str(path) for path in common_model_paths()]
        self._refresh_locations()
        self.scan()

    def apply_profile(self, profile: AppProfile) -> None:
        self.profile = profile
        self.set_search_paths(profile.model_search_paths)

    def _refresh_locations(self) -> None:
        self.locations.setRowCount(len(self.search_paths))
        for row, path in enumerate(self.search_paths):
            self.locations.setItem(row, 0, QTableWidgetItem(path))
        self.profile.model_search_paths = list(self.search_paths)
        self.search_paths_changed.emit(list(self.search_paths))

    def _show_saved_artifacts(self) -> None:
        artifacts: list[ModelArtifact] = []
        for item in self.profile.discovered_models:
            try:
                artifacts.append(ModelArtifact(
                    name=str(item["name"]), format=str(item["format"]), size_bytes=int(item["size_bytes"]),
                    path=str(item["path"]), model_name=str(item.get("model_name") or model_name_for_path(item["path"])),
                    family_name=str(item.get("family_name", "")), quantization=str(item.get("quantization", "")),
                    parameter_count=str(item.get("parameter_count", "")), source=str(item.get("source", "")),
                    revision=str(item.get("revision", "")),
                ))
            except (KeyError, TypeError, ValueError):
                continue
        self._display_entries(artifacts, include_runtime=False)

    def add_typed_path(self) -> None:
        value = self.path_entry.text().strip()
        if value:
            self._add_path(value)
            self.path_entry.clear()

    def browse_path(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a model folder")
        if path:
            self._add_path(path)

    def _add_path(self, value: str) -> None:
        path = str(Path(value).expanduser())
        if not Path(path).is_dir():
            QMessageBox.warning(self, "Folder not found", f"This folder does not exist:\n{path}")
            return
        if path not in self.search_paths:
            self.search_paths.append(path)
            self._refresh_locations()
            self.scan()

    def remove_selected_path(self) -> None:
        row = self.locations.currentRow()
        if row >= 0:
            del self.search_paths[row]
            self._refresh_locations()
            self.scan()

    def scan(self) -> None:
        if self._scan_worker is not None:
            self._scan_again = True
            return
        self.refresh_button.setEnabled(False)
        self._benchmark_index_cache = None
        self.results_label.setText("Scanning selected folders for local model artifacts…")
        self.activity_started.emit("Scanning model folders")
        worker = _ScanWorker(list(self.search_paths))
        self._scan_worker = worker
        worker.signals.finished.connect(self._scan_finished)
        self._scan_pool.start(worker)

    def _scan_finished(self, artifacts: list[ModelArtifact], error: str) -> None:
        self._scan_worker = None
        self.refresh_button.setEnabled(True)
        self.activity_finished.emit("Model scan failed." if error else f"Model scan found {len(artifacts)} model file(s).")
        if error:
            self.results_label.setText(f"The model scan could not finish: {error}")
            return
        self._display_entries(artifacts, include_runtime=True)
        total_bytes = sum(item.size_bytes for item in artifacts)
        self.profile.discovered_models = [
            {"name": item.name, "format": item.format, "size_bytes": item.size_bytes, "path": item.path,
             "model_name": item.model_name, "family_name": item.family_name, "quantization": item.quantization,
             "parameter_count": item.parameter_count, "source": item.source, "revision": item.revision}
            for item in artifacts
        ]
        self.profile.model_scan_completed_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.results_label.setText(f"Found {len(artifacts)} local weight file(s), {_human_size(total_bytes)} total, plus runtime-managed entries when reported. Saving profile…")
        self.profile_save_requested.emit()
        if self._scan_again:
            self._scan_again = False
            self.scan()

    def _runtime_entries(self) -> list[dict]:
        if self.runtime_controller is None:
            return []
        try:
            state = self.runtime_controller.runtime_state("ollama")
        except Exception:
            return []
        details_by_name = {
            str(item.get("name") or item.get("model")): item
            for item in state.get("available_model_details", [])
            if isinstance(item, dict) and (item.get("name") or item.get("model"))
        }
        entries = []
        for model_id in state.get("available_models", []):
            details = details_by_name.get(model_id, {})
            model_details = details.get("details", {}) if isinstance(details.get("details"), dict) else {}
            entries.append({"key": f"ollama:{model_id}", "kind": "ollama", "name": model_id,
                            "family": model_id.split(":", 1)[0], "size_bytes": int(details.get("size", 0) or 0),
                            "format": "Ollama-managed", "quantization": str(model_details.get("quantization_level", "")),
                            "parameter_count": str(model_details.get("parameter_size", "")),
                            "path": "Ollama local registry", "source": "Ollama /api/tags", "revision": "",
                            "runtime_id": model_id, "available": True,
                            "available_current": state.get("available_models_current", False),
                            "loaded": model_id in state.get("loaded_models", [])})
        return entries

    def _benchmark_status(self, path: str) -> str:
        try:
            normalized = str(Path(path).expanduser().resolve())
        except OSError:
            normalized = path
        if self._benchmark_index_cache is None:
            index: dict[str, list[tuple[float, str]]] = {}
            roots = [Path(__file__).resolve().parents[3] / "experiments" / "inkling-2-mini" / "runs"]
            try:
                from PySide6.QtCore import QStandardPaths
                roots.append(Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "benchmarks")
            except Exception:
                pass
            files: list[Path] = []
            for root in roots:
                if root.is_dir():
                    files.extend(root.glob("*.json"))
                    files.extend(root.glob("*/run.json"))
            files = sorted(set(files), key=lambda item: item.stat().st_mtime if item.exists() else 0, reverse=True)[:200]
            for record_path in files:
                try:
                    payload = json.loads(record_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                for record in payload if isinstance(payload, list) else [payload]:
                    if not isinstance(record, dict):
                        continue
                    model = record.get("model", {})
                    recorded_path = model.get("path", "") if isinstance(model, dict) else record.get("model_filename", "")
                    if not recorded_path:
                        continue
                    recorded = Path(recorded_path)
                    if not recorded.is_absolute():
                        recorded = Path(__file__).resolve().parents[3] / recorded
                    try:
                        key = str(recorded.resolve())
                    except OSError:
                        continue
                    kind = str(record.get("kind", "llama-bench" if "model_filename" in record else "benchmark"))
                    if isinstance(record.get("avg_ts"), (int, float)):
                        workload = f"{record.get('n_prompt', '?')} prompt/{record.get('n_gen', '?')} generation"
                        status = f"{workload}: {record['avg_ts']:.2f} tok/s"
                    else:
                        status = str(record.get("status", "results recorded"))
                    index.setdefault(key, []).append((record_path.stat().st_mtime, f"{kind}: {status}"))
            self._benchmark_index_cache = {key: [label for _, label in sorted(rows, reverse=True)[:3]] for key, rows in index.items()}
        runs = self._benchmark_index_cache.get(normalized, [])
        if not runs:
            return "No exact-path benchmark record"
        return "; ".join(dict.fromkeys(runs))

    def _display_entries(self, artifacts: list[ModelArtifact], include_runtime: bool) -> None:
        entries: dict[str, dict] = {}
        for artifact in artifacts:
            key = f"file:{Path(artifact.path).expanduser().resolve()}"
            saved = self._metadata_for(key)
            family = str(saved.get("family", "") or artifact.family_name or artifact.model_name or artifact.name)
            label = str(saved.get("label", "") or artifact.name)
            entries[key] = {"key": key, "kind": "file", "name": label, "family": family,
                            "size_bytes": artifact.size_bytes, "format": artifact.format.upper(),
                            "quantization": artifact.quantization, "parameter_count": artifact.parameter_count,
                            "path": artifact.path, "source": str(saved.get("source", "") or artifact.source),
                            "revision": str(saved.get("revision", "") or artifact.revision),
                            "derivation": str(saved.get("derivation", "")),
                            "benchmark": self._benchmark_status(artifact.path)}
        if include_runtime:
            for item in self._runtime_entries():
                saved = self._metadata_for(item["key"])
                item["family"] = str(saved.get("family", "") or item["family"])
                item["name"] = str(saved.get("label", "") or item["name"])
                item["source"] = str(saved.get("source", "") or item["source"])
                item["revision"] = str(saved.get("revision", "") or item["revision"])
                item["derivation"] = str(saved.get("derivation", ""))
                item["benchmark"] = "Runtime model; benchmark status not tied to local artifact"
                entries[item["key"]] = item
        self._entries = entries
        self._tree_items.clear()
        self.results.blockSignals(True)
        self.results.clear()
        families: dict[str, QTreeWidgetItem] = {}
        for key, entry in entries.items():
            family = entry["family"]
            parent = families.get(family)
            if parent is None:
                parent = QTreeWidgetItem([family, "Family", "—", "—", "—"])
                self.results.addTopLevelItem(parent)
                families[family] = parent
            quantization = entry.get("quantization") or "Unknown"
            param = entry.get("parameter_count") or "Parameters unknown"
            runtime_state = "loaded" if entry.get("loaded") else "available" if entry.get("available_current") else "last detected"
            item_type = f"Runtime model · {runtime_state}" if entry["kind"] == "ollama" else f"Disk artifact · {entry['format']}"
            item = QTreeWidgetItem([entry["name"], item_type, f"{quantization} · {param}", _human_size(entry["size_bytes"]) if entry["size_bytes"] else "Runtime-managed", entry["benchmark"]])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            item.setToolTip(0, key)
            parent.addChild(item)
            self._tree_items[key] = item
        self.results.expandAll()
        self.results_label.setText(f"Showing {sum(entry['kind'] == 'file' for entry in entries.values())} local artifact(s) and {sum(entry['kind'] == 'ollama' for entry in entries.values())} Ollama runtime model(s). Unknown provenance and runtime state are left explicit.")
        if self._selected_key in self._tree_items:
            self.results.setCurrentItem(self._tree_items[self._selected_key])
        else:
            self._selected_key = ""
        self.results.blockSignals(False)
        if self._selected_key in self._entries:
            self._selection_changed()

    def _selection_changed(self) -> None:
        item = self.results.currentItem()
        key = item.data(0, Qt.ItemDataRole.UserRole) if item else ""
        entry = self._entries.get(key)
        if entry is None:
            self._selected_key = ""
            if self.runtime_controller is not None:
                self.runtime_controller.select_model_variant({})
            for field in (self.family_edit, self.variant_edit, self.source_edit, self.revision_edit, self.derivation_edit):
                field.clear()
            self._set_runtime_choices(None)
            return
        self._selected_key = key
        saved = self._metadata_for(key)
        self.family_edit.setText(str(saved.get("family", "") or entry["family"]))
        self.variant_edit.setText(str(saved.get("label", "") or entry["name"]))
        self.source_edit.setText(str(saved.get("source", "") or entry.get("source", "")))
        self.revision_edit.setText(str(saved.get("revision", "") or entry.get("revision", "")))
        self.derivation_edit.setText(str(saved.get("derivation", "") or entry.get("derivation", "")))
        self._set_runtime_choices(entry)
        self._publish_selection(entry)
        exact_size = f"{entry['size_bytes']:,} bytes" if entry.get("size_bytes") else "Not exposed by runtime"
        compatibility = "llama.cpp recognizes the GGUF container; model architecture/backend compatibility is not proven until the runtime starts." if entry["kind"] == "file" and entry["format"] == "GGUF" else "Runtime-managed local identifier; loaded state is separately reported." if entry["kind"] == "ollama" else "No compatible direct loader detected."
        facts = [f"Exact size: {exact_size}", f"Path: {entry['path']}", f"Source: {entry.get('source') or 'Unknown'}", f"Revision: {entry.get('revision') or 'Unknown'}", f"Derivation: {entry.get('derivation') or 'Not recorded'}", f"Benchmark: {entry.get('benchmark', 'Unknown')}", f"Compatibility: {compatibility}"]
        self.load_status.setText(" · ".join(facts))
        self._update_placement(entry)

    def _set_runtime_choices(self, entry: dict | None) -> None:
        self.runtime_choice.blockSignals(True)
        self.runtime_choice.clear()
        candidates: list[tuple[str, str]] = []
        if entry and entry["kind"] == "ollama":
            state = self.runtime_controller.runtime_state("ollama") if self.runtime_controller else {}
            if entry["runtime_id"] in state.get("available_models", []):
                candidates.append((f"Ollama · local model {entry['runtime_id']}", "ollama"))
        elif entry and entry["kind"] == "file" and entry["format"] == "GGUF":
            binaries = self.runtime_controller.llama_server_executables() if self.runtime_controller else []
            for binary in binaries:
                candidates.append((f"llama.cpp · {binary}", f"llama.cpp:{binary}"))
        if len(candidates) > 1:
            self.runtime_choice.addItem("Choose a compatible runtime…", "")
        elif candidates:
            self.runtime_choice.addItem(*candidates[0])
        else:
            self.runtime_choice.addItem("No compatible runtime detected", "")
        preferred = self._metadata_for(entry["key"]).get("preferred_runtime", "") if entry else ""
        index = self.runtime_choice.findData(preferred) if preferred else -1
        if index < 0 and len(candidates) == 1:
            index = 0
        self.runtime_choice.setCurrentIndex(index if index >= 0 else 0)
        self.runtime_choice.blockSignals(False)
        compatible = self.runtime_choice.currentData()
        self.load_button.setEnabled(bool(compatible) and self._load_worker is None)
        if entry and entry["kind"] == "file" and entry["format"] != "GGUF":
            self.load_status.setText("No supported direct loader is implemented for this artifact format. It remains discoverable; no runtime was guessed.")
        elif entry and not compatible:
            self.load_status.setText("No compatible installed runtime was detected. Add/configure a supported runtime on Services, then rescan.")

    def _runtime_state_changed(self, service_id: str, _snapshot: dict) -> None:
        if service_id == "ollama":
            state = self.runtime_controller.runtime_state("ollama")
            current_ids = {key for key, entry in self._entries.items() if entry["kind"] == "ollama"}
            latest_entries = self._runtime_entries()
            latest_ids = {entry["key"] for entry in latest_entries}
            if latest_ids != current_ids:
                artifacts = [self._artifact_from_entry(item) for item in self._entries.values() if item["kind"] == "file"]
                self._display_entries(artifacts, include_runtime=True)
                return
            for entry in latest_entries:
                existing = self._entries.get(entry["key"])
                if existing:
                    existing["loaded"] = entry["loaded"]
                    existing["available_current"] = state.get("available_models_current", False)
                    row = self._tree_items.get(entry["key"])
                    if row:
                        runtime_state = "loaded" if existing["loaded"] else "available" if existing["available_current"] else "last detected"
                        row.setText(1, f"Runtime model · {runtime_state}")
            if self._selected_key in self._entries:
                entry = self._entries[self._selected_key]
                self._set_runtime_choices(entry)
                self._publish_selection(entry)
        elif service_id == "bonsai" and self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._publish_selection(entry)

    def _runtime_configuration_changed(self, _service_id: str, _path: str) -> None:
        if self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._publish_selection(entry)

    def _software_inventory_changed(self, _inventory: dict) -> None:
        if self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._publish_selection(entry)

    def _publish_selection(self, entry: dict) -> None:
        if self.runtime_controller is not None:
            self.runtime_controller.select_model_variant({
                "variant_key": entry["key"], "family": entry["family"], "label": entry["name"],
                "kind": entry["kind"], "path": entry["path"],
                "runtime_label": self.runtime_choice.currentText() if self.runtime_choice.currentData() else "",
            })

    @staticmethod
    def _artifact_from_entry(entry: dict) -> ModelArtifact:
        return ModelArtifact(entry["name"], entry["format"].lower(), entry["size_bytes"], entry["path"],
                             entry["name"], entry["family"], entry.get("quantization", ""),
                             entry.get("parameter_count", ""), entry.get("source", ""), entry.get("revision", ""))

    def _save_runtime_preference(self, *_args) -> None:
        if self._selected_key and self.runtime_choice.currentData():
            self._save_catalog_metadata(self._selected_key, preferred_runtime=self.runtime_choice.currentData())
            entry = self._entries.get(self._selected_key, {})
            if self.runtime_controller is not None and entry:
                self._publish_selection(entry)

    def save_selected_metadata(self) -> None:
        if not self._selected_key:
            return
        self._save_catalog_metadata(self._selected_key, family=self.family_edit.text().strip(),
                                    label=self.variant_edit.text().strip(), source=self.source_edit.text().strip(),
                                    revision=self.revision_edit.text().strip(), derivation=self.derivation_edit.text().strip())
        self.scan()

    def load_selected_model(self) -> None:
        entry = self._entries.get(self._selected_key)
        runtime_id = self.runtime_choice.currentData()
        if not entry or not runtime_id or self._load_worker is not None:
            return
        if runtime_id == "ollama":
            try:
                state = self.runtime_controller.runtime_state("ollama", refresh=True)
                if entry["runtime_id"] not in state.get("available_models", []):
                    self.load_status.setText("Ollama no longer reports this model locally. Load cancelled; no download was attempted.")
                    self._publish_load_state("failed", self.load_status.text(), "ollama", entry["runtime_id"])
                    return
                if not state["state"].startswith("Running"):
                    self.runtime_controller.start_service("ollama")
            except Exception as exc:
                self.load_status.setText(f"Could not inspect Ollama state: {exc}")
                return
            model_id = entry["runtime_id"]
        else:
            executable_path = runtime_id.partition(":")[2] if runtime_id.startswith("llama.cpp:") else ""
            current = self.runtime_controller.runtime_state("bonsai", refresh=True)
            if current["state"].startswith("Running"):
                if self.runtime_controller.has_managed_process("bonsai"):
                    choice = QMessageBox.question(self, "Replace managed llama.cpp model?", "The llama.cpp process currently running on Services was launched by Model Cleaver. Stop it and load the selected artifact?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                else:
                    choice = QMessageBox.question(self, "Replace external llama.cpp service?", "A llama.cpp service already occupies this runtime endpoint and was not launched by Model Cleaver. Stop that service and load the selected artifact?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if choice != QMessageBox.StandardButton.Yes:
                    self.load_status.setText("Load cancelled. The current service was left running.")
                    return
                self.runtime_controller.stop_service("bonsai")
                self.load_status.setText("Stop requested with your confirmation. Waiting for the runtime port to become available…")
                self._publish_load_state("stopping", self.load_status.text(), "llama.cpp", entry["name"])
                self._start_after_stop(entry, executable_path)
                return
            started, message = self.runtime_controller.start_llama_server_for_model(entry["path"], executable_path, entry["name"])
            if not started:
                self.load_status.setText(message)
                self._publish_load_state("failed", message, runtime_id, "")
                return
            model_id = entry["name"]
        self._start_load_worker(runtime_id, model_id)

    def _start_after_stop(self, entry: dict, executable_path: str) -> None:
        from PySide6.QtCore import QTimer
        self.load_button.setEnabled(False)
        self.results.setEnabled(False)
        self._pending_entry = entry
        self._pending_executable_path = executable_path
        self._stop_deadline = time.monotonic() + 20
        self._stop_timer = QTimer(self)
        self._stop_timer.setInterval(500)
        self._stop_timer.timeout.connect(self._poll_stopped_service)
        self._stop_timer.start()

    def _poll_stopped_service(self) -> None:
        entry = self._pending_entry
        state = self.runtime_controller.runtime_state("bonsai", refresh=True)
        if not state["state"].startswith("Running"):
            self._stop_timer.stop()
            started, message = self.runtime_controller.start_llama_server_for_model(entry["path"], self._pending_executable_path, entry["name"])
            if not started:
                self.load_status.setText(message)
                self.results.setEnabled(True)
                self.load_button.setEnabled(bool(self.runtime_choice.currentData()))
                self._publish_load_state("failed", message, "llama.cpp", entry["name"])
                return
            self._start_load_worker("llama.cpp", entry["name"])
        elif time.monotonic() >= self._stop_deadline:
            self._stop_timer.stop()
            self.load_status.setText("The service did not stop after confirmation. No replacement runtime was started.")
            self.results.setEnabled(True)
            self.load_button.setEnabled(bool(self.runtime_choice.currentData()))
            self._publish_load_state("failed", self.load_status.text(), "llama.cpp", entry["name"])

    def _start_load_worker(self, runtime_id: str, model_id: str) -> None:
        self.load_button.setEnabled(False)
        self.results.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self._loading_variant_key = self._selected_key
        self._loading_runtime = runtime_id.partition(":")[0]
        self._placement_log_lines = []
        self._layer_log_summary = ""
        self.load_status.setText("Preparing explicit load request…")
        self._publish_load_state("waiting", self.load_status.text(), runtime_id, model_id)
        self._load_worker = _LoadWorker(runtime_id, model_id)
        self._load_worker.signals.phase.connect(self._load_phase)
        self._load_worker.signals.finished.connect(self._load_finished)
        self._load_pool.start(self._load_worker)

    def _load_phase(self, message: str) -> None:
        self.load_status.setText(message)
        self._publish_load_state("loading", message, self._loading_runtime, "")

    def _load_finished(self, result: dict) -> None:
        self._load_worker = None
        self.results.setEnabled(True)
        self.refresh_button.setEnabled(True)
        self.load_button.setEnabled(bool(self.runtime_choice.currentData()))
        self.load_status.setText(result.get("message", "Runtime load finished without a status message."))
        self._publish_load_state(
            "loaded" if result.get("ok") else "failed", self.load_status.text(),
            result.get("runtime_id", self._loading_runtime), result.get("model_id", ""),
        )
        if result.get("ok") and self.runtime_controller is not None:
            service_id = "ollama" if result.get("runtime_id") == "ollama" else "bonsai"
            self.runtime_controller.runtime_state(service_id, refresh=True)
        if result.get("ok"):
            self._update_placement(self._entries.get(self._loading_variant_key, {}), result.get("response"))
        self.scan()

    def _publish_load_state(self, status: str, message: str, runtime_id: str = "", model_id: str = "") -> None:
        if self.runtime_controller is not None:
            self.runtime_controller.publish_model_load_state({
                "status": status, "message": message, "runtime_id": runtime_id,
                "model_id": model_id, "variant_key": getattr(self, "_loading_variant_key", ""),
            })

    def _runtime_output(self, service_id: str, line: str, _is_error: bool) -> None:
        if service_id != "bonsai" or not self._loading_runtime.startswith("llama.cpp"):
            return
        if re.search(r"(load|model|offload|buffer|layer|progress)", line, re.I):
            self.load_status.setText(f"Runtime startup log: {line[:500]}")
            placement = re.search(r"((?:CUDA\d+|CPU_Mapped)\s+model buffer size\s*=\s*[^,]+)", line, re.I)
            if placement:
                self._placement_log_lines.append(placement.group(1).strip())
                self.placement_status.setText("Placement reported in llama.cpp startup log (model buffers; not a separate measurement): " + " · ".join(self._placement_log_lines[-8:]))
            layers = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", line, re.I)
            if layers:
                self._layer_log_summary = f"llama.cpp startup log reports {layers.group(1)}/{layers.group(2)} layers offloaded to GPU"
                self.placement_status.setText(self._layer_log_summary + ". Per-device model-buffer lines, when present, are shown separately; KV/compute buffers may differ.")

    def _update_placement(self, entry: dict, ollama_response: dict | None = None) -> None:
        if ollama_response:
            state = self.runtime_controller.runtime_state("ollama", refresh=True)
            details = next((item for item in state.get("loaded_model_details", []) if item.get("name", item.get("model")) == entry.get("runtime_id")), None)
            if details and isinstance(details.get("size_vram"), int):
                self.placement_status.setText(f"Ollama /api/ps reports aggregate GPU VRAM allocation of {_human_size(details['size_vram'])}; per-GPU split and CPU allocation are not exposed here. This is loaded runtime memory, distinct from artifact file size.")
            elif entry.get("runtime_id") in state.get("loaded_models", []):
                self.placement_status.setText("Ollama /api/ps reports this model loaded; per-GPU/CPU memory split is unavailable from this response.")
            else:
                self.placement_status.setText("Ollama accepted the load request; runtime loaded state has not yet appeared in /api/ps.")
        elif entry.get("kind") == "file":
            evidence = [self._layer_log_summary, *self._placement_log_lines]
            if evidence:
                self.placement_status.setText("Placement from llama.cpp startup logs (not an independent measurement): " + " · ".join(evidence[-9:]) + ". Buffer entries cover model buffers; KV/compute buffers may differ.")
            else:
                self.placement_status.setText("Placement: llama.cpp startup logs may report layers or buffer allocation. Per-GPU/CPU split is shown only when a runtime log/API exposes it; artifact size is not loaded memory.")
        else:
            self.placement_status.setText("Placement: runtime did not report a reliable per-GPU/CPU split. Artifact size is separate from loaded memory.")

    def set_profile_save_status(self, message: str) -> None:
        count = len(self.profile.discovered_models)
        self.results_label.setText(f"Found {count} local model artifact(s). {message}")
