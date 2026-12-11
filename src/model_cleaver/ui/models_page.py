"""Browse model families and exact local variants, then explicitly request loading.

Filesystem recognition comes from `model_discovery.py`; profile metadata stores only
labels and user preferences. Runtime work delegates ownership and process state to
`ServicesPage`, while bounded workers probe/load through local runtime HTTP APIs. The
page never downloads, converts, or edits model artifacts.
Entry point: `ModelsPage`; constructed by `MainWindow` with the shared profile and Services page.
Version history: see Git history for this file."""

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QToolButton,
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

    def __init__(self, runtime_id: str, model_id: str, action: str = "load", timeout_seconds: int = 600) -> None:
        super().__init__()
        self.runtime_id = runtime_id
        self.model_id = model_id
        self.action = action
        self.timeout_seconds = timeout_seconds
        self.signals = _LoadSignals()

    @staticmethod
    def _json(url: str, body: dict | None = None, timeout: float = 2.0) -> dict | None:
        request = Request(
            url,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            return payload if isinstance(payload, dict) else None
        except (OSError, URLError, TimeoutError, json.JSONDecodeError, UnicodeError, ValueError):
            return None

    def run(self) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        if self.runtime_id == "ollama":
            endpoint = "http://127.0.0.1:11434"
            if self.action == "unload":
                self.signals.phase.emit(f"Unloading {self.model_id} from Ollama…")
                unloaded = self._json(
                    f"{endpoint}/api/generate",
                    {"model": self.model_id, "keep_alive": 0, "stream": False},
                    timeout=30.0,
                )
                if unloaded is None or unloaded.get("error"):
                    message = str(unloaded.get("error")) if unloaded and unloaded.get("error") else "Ollama did not confirm the model unload."
                    self.signals.finished.emit({"ok": False, "message": message})
                else:
                    self.signals.finished.emit({"ok": True, "message": f"Unloaded {self.model_id}; Ollama and other models remain running.", "runtime_id": "ollama", "model_id": self.model_id})
                return
            self.signals.phase.emit("Waiting for Ollama to respond…")
            tags = None
            while time.monotonic() < deadline:
                tags = self._json(f"{endpoint}/api/tags")
                if tags is not None:
                    break
                time.sleep(0.5)
            if tags is None:
                self.signals.finished.emit({"ok": False, "message": "Ollama did not become ready before the 10 minute timeout."})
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
            loaded = self._json(f"{endpoint}/api/generate", {"model": self.model_id, "prompt": "READY", "stream": False, "keep_alive": "5m", "options": {"num_predict": 1}}, timeout=self.timeout_seconds)
            if loaded is None or loaded.get("error"):
                message = str(loaded.get("error")) if loaded and loaded.get("error") else "Ollama did not return a valid load response before the 10 minute timeout."
                self.signals.finished.emit({"ok": False, "message": message})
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


class _PlanSignals(QObject):
    progress = Signal(str)
    finished = Signal(dict)


def _path_identity(value: str) -> dict | None:
    if not value:
        return None
    path = Path(value).expanduser()
    try:
        resolved = path.resolve(strict=True)
        stat = resolved.stat()
    except OSError:
        return {"path": str(path), "available": False}
    return {"path": str(resolved), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "executable": os.access(resolved, os.X_OK)}


def _local_companions(entry: dict, entries: list[dict]) -> list[dict]:
    if entry.get("kind") != "file":
        return []
    path = Path(entry["path"])
    stem = path.stem
    shard_match = re.match(r"^(.*)-\d{5}-of-\d{5}$", stem, re.I)
    shard_group = shard_match.group(1).casefold() if shard_match else ""
    values = []
    for other in entries:
        if other.get("kind") != "file" or other.get("key") == entry.get("key"):
            continue
        candidate = Path(other["path"])
        try:
            if candidate.parent.resolve() != path.parent.resolve():
                continue
        except OSError:
            continue
        candidate_stem = candidate.stem
        relation = ""
        if re.search(r"-mmproj(?:[-_].*)?$", candidate_stem, re.I):
            base = re.sub(r"-mmproj(?:[-_].*)?$", "", candidate_stem, flags=re.I)
            if base.casefold() == stem.casefold():
                relation = "projector sidecar; llama.cpp uses --mmproj"
        if not relation and shard_group:
            match = re.match(r"^(.*)-\d{5}-of-\d{5}$", candidate_stem, re.I)
            if match and match.group(1).casefold() == shard_group:
                relation = "model shard in same numbered set"
        if not relation and re.search(r"-mmproj(?:[-_].*)?$", stem, re.I):
            base = re.sub(r"-mmproj(?:[-_].*)?$", "", stem, flags=re.I)
            match = re.match(r"^(.*)-\d{5}-of-\d{5}$", candidate_stem, re.I)
            other_base = match.group(1) if match else candidate_stem
            if base.casefold() == other_base.casefold():
                relation = "base model related to projector sidecar"
        if relation:
            identity = _path_identity(str(candidate)) or {}
            values.append({"path": identity.get("path", str(candidate)), "size_bytes": identity.get("size_bytes"),
                           "mtime_ns": identity.get("mtime_ns"), "relation": relation})
    return sorted(values, key=lambda item: item["path"])


def _plan_fingerprint(entry: dict, entries: list[dict], runtime_paths: dict[str, str]) -> dict:
    if entry.get("kind") == "ollama":
        runtime_id = "ollama"
    elif entry.get("kind") == "file" and entry.get("format", "").upper() == "GGUF" and runtime_paths.get("llama.cpp"):
        runtime_id = "llama.cpp"
    else:
        runtime_id = ""
    runtime_path = runtime_paths.get(runtime_id, "") if runtime_id else ""
    if entry.get("kind") == "file":
        artifact = {"path": _path_identity(str(entry.get("path", ""))),
                    "format": entry.get("format", "").upper(),
                    "companions": _local_companions(entry, entries)}
    else:
        artifact = {
            "model_id": entry.get("runtime_id", ""),
            "manifest": _path_identity(str(entry.get("manifest", ""))) if entry.get("manifest") else None,
            "manifest_config_digest": entry.get("config_digest", ""),
            "manifest_config_blob": _path_identity(str(entry.get("config_blob", ""))) if entry.get("config_blob") else None,
            "manifest_config_size": entry.get("config_size", 0),
            "manifest_config_verified": bool(entry.get("config_verified")),
            "available_current": bool(entry.get("available_current")),
            "underlying_format": entry.get("underlying_format", ""),
            "layers": [{key: layer.get(key) for key in ("media_type", "digest", "size_bytes", "blob_path", "present")}
                       for layer in entry.get("layers", []) if isinstance(layer, dict)],
            "layers_omitted": entry.get("layers_omitted", 0),
            "manifest_scan_limited": bool(entry.get("manifest_scan_limited")),
            "api_size_bytes": entry.get("size_bytes", 0),
        }
    return {"variant_key": entry.get("key", ""), "variant_label": entry.get("name", ""), "artifact": artifact,
            "runtime_id": runtime_id, "runtime_executable": _path_identity(runtime_path) if runtime_path else None}


class _LaunchPlanWorker(QRunnable):
    """Build read-only, exact-variant plans without blocking the GUI."""

    def __init__(self, entries: list[dict], runtime_paths: dict[str, str], saved: dict, force: bool,
                 targets: list[dict] | None = None) -> None:
        super().__init__()
        self.entries = entries
        self.targets = targets if targets is not None else entries
        self.runtime_paths = runtime_paths
        self.saved = saved
        self.force = force
        self.signals = _PlanSignals()

    def run(self) -> None:
        plans: dict[str, dict] = {}
        for index, entry in enumerate(self.targets, 1):
            key = str(entry.get("key", ""))
            fingerprint = _plan_fingerprint(entry, self.entries, self.runtime_paths)
            old_plan = self.saved.get(key, {}) if isinstance(self.saved.get(key, {}), dict) else {}
            if not self.force and old_plan.get("fingerprint") == fingerprint:
                continue
            self.signals.progress.emit(f"Inspecting launch plan {index}/{len(self.targets)}: {entry.get('name', key)}")
            try:
                plans[key] = self._inspect(entry, fingerprint)
            except Exception as exc:
                plans[key] = {"variant_key": key, "variant_label": str(entry.get("name", key)),
                              "status": "needs-review", "confidence": "low", "fingerprint": fingerprint,
                              "detected": {"format": entry.get("format", "Unknown"), "path": entry.get("path", "")},
                              "runtime": {"id": "Unknown", "executable_path": "Unknown"}, "arguments": [],
                              "required_companion_files": [], "evidence": [],
                              "compatibility": "The bounded launch-plan inspection could not complete.",
                              "unknowns": [str(exc)],
                              "inspected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.signals.finished.emit(plans)

    def _inspect(self, entry: dict, fingerprint: dict) -> dict:
        kind = entry.get("kind")
        key = str(entry.get("key", ""))
        runtime_id = str(fingerprint.get("runtime_id", ""))
        runtime_identity = fingerprint.get("runtime_executable")
        runtime_path = runtime_identity.get("path", "") if isinstance(runtime_identity, dict) and runtime_identity.get("available", True) else ""
        companions = _local_companions(entry, self.entries)
        arguments: object = []
        required: list[dict] = []
        evidence: list[str] = []
        unknowns: list[str] = []
        detected = {"format": entry.get("format", "Unknown"), "path": entry.get("path", ""),
                    "size_bytes": entry.get("size_bytes", 0), "source": entry.get("source", "Unknown")}
        if kind == "ollama":
            model_id = str(entry.get("runtime_id", ""))
            metadata: dict = {}
            config_verified = False
            config_blob = Path(str(entry.get("config_blob", ""))) if entry.get("config_blob") else None
            config_digest = str(entry.get("config_digest", ""))
            config_size = entry.get("config_size", 0)
            if config_blob and config_blob.is_file() and isinstance(config_size, int) and 0 <= config_size <= 64 * 1024:
                try:
                    config_bytes = config_blob.read_bytes()
                    config_verified = (
                        len(config_bytes) == config_size
                        and hashlib.sha256(config_bytes).hexdigest() == config_digest.partition(":")[2]
                    )
                    if config_verified:
                        decoded = json.loads(config_bytes)
                        metadata = decoded if isinstance(decoded, dict) else {}
                except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
                    config_verified = False
                    metadata = {}
            underlying = str(metadata.get("model_format", "")) if config_verified else ""
            current = bool(entry.get("available_current"))
            status, confidence = ("verified", "high") if current else ("likely", "medium")
            arguments = {"method": "POST", "endpoint": "/api/generate", "model": model_id,
                         "load_request": {"prompt": "READY", "stream": False, "keep_alive": "5m", "options": {"num_predict": 1}}}
            evidence.append("Exact Ollama model ID reported by the live API." if current else "Exact model ID found in a local Ollama manifest; runtime API readiness remains to be checked.")
            if config_verified:
                evidence.append(f"Small Ollama config blob digest verified; underlying format: {underlying or 'not recorded'}.")
            else:
                unknowns.append("Underlying format is unknown because the small manifest config blob was unavailable or could not be verified.")
            if entry.get("config_blob"):
                config_identity = _path_identity(str(entry["config_blob"])) or {}
                required.append({"path": config_identity.get("path", str(entry["config_blob"])),
                                 "media_type": "Ollama manifest config", "size_bytes": entry.get("config_size"),
                                 "present": bool(config_identity.get("available", False)), "required": True,
                                 "digest": entry.get("config_digest", "")})
            for layer in entry.get("layers", []):
                if isinstance(layer, dict):
                    required.append({"path": layer.get("blob_path", ""), "media_type": layer.get("media_type", "Unknown"),
                                     "size_bytes": layer.get("size_bytes"), "present": bool(layer.get("present")), "required": True,
                                     "digest": layer.get("digest", "")})
            missing_layers = [layer for layer in entry.get("layers", []) if isinstance(layer, dict) and not layer.get("present")]
            if missing_layers:
                unknowns.append(f"{len(missing_layers)} manifest blob(s) were not present at their recorded paths when inspected.")
            if entry.get("layers_omitted", 0):
                unknowns.append(f"{entry['layers_omitted']} additional manifest layers were omitted by the bounded inspection.")
            if entry.get("manifest_scan_limited"):
                unknowns.append("The bounded local manifest scan reached its 1,024-tag limit; additional Ollama IDs may not be listed until another scan strategy is used.")
            if underlying.lower() == "gguf":
                unknowns.append("GGUF is identified by verified Ollama config metadata, but this does not prove llama.cpp architecture/backend support; Ollama remains the planned runtime.")
            detected.update({"model_id": model_id, "manifest_path": entry.get("manifest", ""),
                             "underlying_format": underlying or "Unknown", "config_digest_verified": config_verified,
                             "config_digest": config_digest, "config_blob": entry.get("config_blob", ""),
                             "config_metadata": metadata})
            compatibility = "Exact Ollama route identified; model load and hardware compatibility are not tested by inspection."
        elif kind == "file" and str(entry.get("format", "")).upper() == "GGUF":
            artifact_identity = fingerprint.get("artifact", {}).get("path") or {}
            resolved = str(artifact_identity.get("path") or entry.get("path", ""))
            is_projector = bool(re.search(r"-mmproj(?:[-_].*)?$", Path(str(entry.get("path", ""))).stem, re.I))
            if not artifact_identity.get("available", True):
                status, confidence = "needs-review", "low"
                unknowns.append("The exact model path is unavailable; no start arguments are proposed.")
                compatibility = "Model path could not be revalidated during inspection."
            elif is_projector:
                status, confidence = "needs-review", "high"
                unknowns.append("This GGUF is named as a projector sidecar, not a standalone model. Select its related base model variant to build a launch plan with --mmproj.")
                compatibility = "Companion artifact only; it is not proposed as the --model input."
            elif runtime_id == "llama.cpp" and runtime_path:
                status, confidence = "likely", "medium"
                arguments = ["--model", resolved, "--alias", str(entry.get("name", "model")), "--host", "127.0.0.1", "--port", "8081"]
                for companion in companions:
                    if "--mmproj" in companion.get("relation", ""):
                        arguments.extend(["--mmproj", companion["path"]])
                evidence.extend(["Local artifact is recognized as GGUF.", f"Direct llama-server executable detected: {runtime_path}."])
                unknowns.append("GGUF container and executable presence do not prove this model architecture or backend is supported; startup is the compatibility check.")
            else:
                status, confidence = "needs-review", "low"
                unknowns.append("No directly executable llama-server was available during inspection.")
            required.extend({**companion, "required": any(token in companion.get("relation", "") for token in ("--mmproj", "shard in same numbered set"))} for companion in companions)
            if artifact_identity.get("available", True) and not is_projector:
                compatibility = "Not tested by inspection; runtime startup is required for compatibility evidence."
        else:
            status, confidence = "unsupported", "high"
            compatibility = "No direct loader is implemented for this artifact format."
            unknowns.append("The inspector does not propose or run a conversion workflow.")
        if runtime_identity is None and runtime_id:
            unknowns.append("Runtime version/build is unknown; no executable version command is run during read-only inspection.")
        elif runtime_id:
            evidence.append(f"Executable path/stat identity recorded: {runtime_path or 'path unavailable'}.")
        return {"variant_key": key, "variant_label": str(entry.get("name", key)), "status": status,
                "confidence": confidence, "fingerprint": fingerprint, "detected": detected,
                "runtime": {"id": runtime_id or "Unknown", "executable_path": runtime_path or "Unknown",
                            "executable_identity": runtime_identity, "version": "Not queried during read-only inspection"},
                "arguments": arguments, "required_companion_files": required, "evidence": evidence,
                "compatibility": compatibility, "unknowns": unknowns,
                "inspected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


class ModelsPage(QWidget):
    search_paths_changed = Signal(list)
    profile_save_requested = Signal()
    activity_started = Signal(str)
    activity_finished = Signal(str)

    def __init__(self, profile: AppProfile, runtime_controller: RuntimeController | None = None) -> None:
        super().__init__()
        self.profile = profile
        self.runtime_controller = runtime_controller
        self._inspector_snapshot = runtime_controller.model_inspector_snapshot() if runtime_controller else {}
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
        self._selected_runtime_id = ""
        self._selected_runtime_label = ""
        self._current_model_loaded = False
        self._plan_worker: _LaunchPlanWorker | None = None
        self._plan_again = False
        self._plan_force_again = False
        self._load_pool = QThreadPool.globalInstance()
        initial = profile.model_search_paths
        self.search_paths = list(initial) if initial is not None else [str(path) for path in common_model_paths()]

        layout = QVBoxLayout(self)
        intro = QLabel("Choose a model variant, then use the single START / STOP action. Model Cleaver routes Ollama models and GGUF artifacts to a detected local runtime; it does not download or modify model files.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        folders_header = QHBoxLayout()
        self.folders_toggle = QToolButton()
        self.folders_toggle.setText("Model scan folders")
        self.folders_toggle.setCheckable(True)
        self.folders_toggle.setChecked(False)
        self.folders_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.folders_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.folders_summary = QLabel()
        self.folders_summary.setWordWrap(False)
        self.refresh_button = QPushButton("Scan models and runtimes")
        self.inspect_plans_button = QPushButton("Inspect models / rebuild launch plans")
        folders_header.addWidget(self.folders_toggle)
        folders_header.addWidget(self.folders_summary, 1)
        folders_header.addWidget(self.inspect_plans_button)
        folders_header.addWidget(self.refresh_button)
        layout.addLayout(folders_header)

        self.folders_panel = QWidget()
        folders_layout = QVBoxLayout(self.folders_panel)
        folders_layout.setContentsMargins(0, 0, 0, 0)
        folders_layout.setSpacing(4)
        self.locations = QTableWidget(0, 1)
        self.locations.setHorizontalHeaderLabels(["Folders included in the local scan"])
        self.locations.horizontalHeader().setStretchLastSection(True)
        self.locations.setMaximumHeight(90)
        folders_layout.addWidget(self.locations)

        path_row = QHBoxLayout()
        self.path_entry = QLineEdit()
        self.path_entry.setPlaceholderText("Enter a model folder path")
        self.add_path_button = QPushButton("Add path")
        self.browse_button = QPushButton("Browse…")
        self.remove_button = QPushButton("Remove selected")
        for widget in (self.path_entry, self.add_path_button, self.browse_button, self.remove_button):
            path_row.addWidget(widget, 1 if widget is self.path_entry else 0)
        folders_layout.addLayout(path_row)
        self.folders_panel.setVisible(False)
        layout.addWidget(self.folders_panel)
        self.folders_toggle.toggled.connect(self._toggle_folders_panel)

        self.results_label = QLabel("No local model scan has been run.")
        self.results_label.setWordWrap(True)
        layout.addWidget(self.results_label)
        self.plan_status_label = QLabel("Launch plans have not been inspected.")
        self.plan_status_label.setWordWrap(True)
        layout.addWidget(self.plan_status_label)

        browser_splitter = QSplitter(Qt.Orientation.Horizontal)
        browser_splitter.setChildrenCollapsible(False)
        browser_splitter.setHandleWidth(7)
        self.results = QTreeWidget()
        self.results.setHeaderLabels(["Family / variant", "Type", "Format / quantization", "File size", "Benchmark", "Launch plan"])
        self.results.setAlternatingRowColors(True)
        self.results.setUniformRowHeights(True)
        self.results.setIndentation(22)
        self.results.setStyleSheet("QTreeWidget::item { padding: 5px 3px; }")
        self.results.setMinimumWidth(340)
        self.results.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3, 4, 5):
            self.results.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        browser_splitter.addWidget(self.results)

        details_panel = QWidget()
        details_panel_layout = QVBoxLayout(details_panel)
        details_panel_layout.setContentsMargins(8, 0, 0, 0)
        details_panel_layout.setSpacing(7)
        details_panel_layout.addWidget(QLabel("Selected model details"))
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
        details_panel_layout.addLayout(details)
        edit_row = QHBoxLayout()
        self.save_metadata_button = QPushButton("Save labels and metadata")
        edit_row.addWidget(self.save_metadata_button)
        details_panel_layout.addLayout(edit_row)
        metadata_note = QLabel("User-entered metadata is saved in the profile and does not alter model files.")
        metadata_note.setWordWrap(True)
        details_panel_layout.addWidget(metadata_note)
        self.selected_facts = QLabel("Select a family variant to review its path, size, provenance, and benchmark status.")
        self.selected_facts.setWordWrap(True)
        self.selected_facts.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details_panel_layout.addWidget(self.selected_facts)
        self.launch_plan_details = QLabel("Launch plan details will appear here after inspection.")
        self.launch_plan_details.setWordWrap(True)
        details_panel_layout.addWidget(self.launch_plan_details)

        load_row = QHBoxLayout()
        self.runtime_status = QLabel("Runtime is selected automatically from the model type.")
        self.runtime_status.setWordWrap(True)
        load_row.addWidget(self.runtime_status, 1)
        self.load_button = QPushButton("START")
        self.load_button.setObjectName("startButton")
        load_row.addWidget(self.load_button)
        details_panel_layout.addLayout(load_row)
        self.load_status = QLabel("Select a variant. Highlighting a row does not load or change it.")
        self.load_status.setWordWrap(True)
        details_panel_layout.addWidget(self.load_status)
        self.placement_status = QLabel("Placement: not reported. Artifact file size is not loaded memory.")
        self.placement_status.setWordWrap(True)
        details_panel_layout.addWidget(self.placement_status)
        details_panel_layout.addStretch(1)
        details_scroll = QScrollArea()
        details_scroll.setWidgetResizable(True)
        details_scroll.setMinimumWidth(300)
        details_scroll.setWidget(details_panel)
        browser_splitter.addWidget(details_scroll)
        browser_splitter.setStretchFactor(0, 2)
        browser_splitter.setStretchFactor(1, 1)
        browser_splitter.setSizes([680, 360])
        layout.addWidget(browser_splitter, 1)

        self.add_path_button.clicked.connect(self.add_typed_path)
        self.path_entry.returnPressed.connect(self.add_typed_path)
        self.browse_button.clicked.connect(self.browse_path)
        self.remove_button.clicked.connect(self.remove_selected_path)
        self.refresh_button.clicked.connect(self.scan)
        self.inspect_plans_button.clicked.connect(lambda: self._schedule_launch_plan_inspection(force=True))
        self.results.itemSelectionChanged.connect(self._selection_changed)
        self.save_metadata_button.clicked.connect(self.save_selected_metadata)
        self.load_button.clicked.connect(self.load_selected_model)
        if self.runtime_controller is not None:
            self.runtime_controller.runtime_output.connect(self._runtime_output)
            self.runtime_controller.runtime_state_changed.connect(self._runtime_state_changed)
            self.runtime_controller.model_inspector_snapshot_changed.connect(self._inspector_snapshot_changed)
            self.runtime_controller.runtime_configuration_changed.connect(self._runtime_configuration_changed)
            self.runtime_controller.software_inventory_changed.connect(self._software_inventory_changed)
        self._refresh_locations()
        self._show_saved_artifacts()

    def _catalog_settings(self) -> dict:
        value = self.profile.extra_settings.get("model_catalog", {})
        return value if isinstance(value, dict) else {}

    def _launch_plans(self) -> dict:
        value = self._catalog_settings().get("launch_plans", {})
        return value if isinstance(value, dict) else {}

    def _runtime_plan_paths(self) -> dict[str, str]:
        paths: dict[str, str] = {}
        ollama = shutil.which("ollama") or ""
        if not ollama and self.runtime_controller is not None:
            try:
                configured = str(self.runtime_controller.runtime_state("ollama").get("configured_path", ""))
                if Path(configured).is_file():
                    ollama = configured
            except Exception:
                pass
        if ollama:
            paths["ollama"] = ollama
        if self.runtime_controller is not None:
            try:
                candidates = self.runtime_controller.llama_server_executables()
                if candidates:
                    paths["llama.cpp"] = str(candidates[0])
            except Exception:
                pass
        return paths

    def _plan_is_current(self, entry: dict) -> bool:
        saved = self._launch_plans().get(entry.get("key"), {})
        if not isinstance(saved, dict) or not isinstance(saved.get("fingerprint"), dict):
            return False
        return saved["fingerprint"] == _plan_fingerprint(entry, list(self._entries.values()), self._runtime_plan_paths())

    def _schedule_launch_plan_inspection(self, force: bool = False) -> None:
        entries = list(self._entries.values())
        if not entries:
            self.plan_status_label.setText("No detected models are available to inspect.")
            return
        if self._plan_worker is not None:
            self._plan_again = True
            self._plan_force_again = self._plan_force_again or force
            return
        saved = self._launch_plans()
        runtime_paths = self._runtime_plan_paths()
        targets = entries
        new_entries = [entry for entry in entries if entry["key"] not in saved]
        if force:
            notice = f"Inspecting/rebuilding launch plans for {len(targets)} variant(s)…"
        elif new_entries:
            names = ", ".join(entry.get("name", entry["key"]) for entry in new_entries[:4])
            if len(new_entries) > 4:
                names += f" and {len(new_entries) - 4} more"
            notice = f"New models found: {names} — inspecting launch plans…"
        else:
            notice = "Checking model and runtime fingerprints for saved launch plans…"
        self.plan_status_label.setText(notice)
        self.activity_started.emit(f"Inspecting launch plans for {len(targets)} model variant(s)")
        self.inspect_plans_button.setEnabled(False)
        worker = _LaunchPlanWorker(entries, runtime_paths, saved, force, targets)
        self._plan_worker = worker
        worker.signals.progress.connect(self._launch_plan_progress)
        worker.signals.finished.connect(self._launch_plans_finished)
        self._load_pool.start(worker)

    @staticmethod
    def _plan_badge(plan: dict) -> str:
        if not isinstance(plan, dict) or not plan:
            return "Not inspected"
        status = str(plan.get("status", "needs-review"))
        runtime = plan.get("runtime", {}).get("id", "Unknown") if isinstance(plan.get("runtime"), dict) else "Unknown"
        return f"{status} · {runtime}"

    def _launch_plan_progress(self, message: str) -> None:
        self.plan_status_label.setText(message)

    def _launch_plans_finished(self, plans: dict) -> None:
        self._plan_worker = None
        self.inspect_plans_button.setEnabled(True)
        catalog = dict(self._catalog_settings())
        stored = dict(self._launch_plans())
        stored.update(plans)
        if plans:
            catalog["launch_plans"] = stored
            self.profile.extra_settings["model_catalog"] = catalog
        for key, entry in self._entries.items():
            entry["launch_plan"] = stored.get(key, {})
            item = self._tree_items.get(key)
            if item:
                item.setText(5, self._plan_badge(entry["launch_plan"]))
        status_counts: dict[str, int] = {}
        current_plans = [stored.get(entry["key"], {}) for entry in self._entries.values()]
        for plan in current_plans:
            if isinstance(plan, dict):
                status = str(plan.get("status", "needs-review"))
                status_counts[status] = status_counts.get(status, 0) + 1
        summary = ", ".join(f"{name}: {count}" for name, count in sorted(status_counts.items())) or "no plans"
        self.plan_status_label.setText(f"Launch plans current for {len(self._entries)} detected variant(s) · {summary}.")
        if plans:
            self.profile_save_requested.emit()
        self.activity_finished.emit(f"Launch plan inspection completed for {len(plans)} variant(s).")
        if self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._update_selected_plan_summary(entry)
        if self._plan_again:
            force = self._plan_force_again
            self._plan_again = False
            self._plan_force_again = False
            self._schedule_launch_plan_inspection(force=force)

    def _update_selected_plan_summary(self, entry: dict) -> None:
        plan = self._launch_plans().get(entry.get("key"), {})
        if not isinstance(plan, dict) or not plan:
            self.launch_plan_details.setText("No saved launch plan for this exact variant.")
            return
        current = self._plan_is_current(entry)
        evidence = "; ".join(str(item) for item in plan.get("evidence", [])) or "No positive evidence recorded."
        unknowns = "; ".join(str(item) for item in plan.get("unknowns", [])) or "No additional unknowns recorded."
        self.launch_plan_details.setText(
            f"Plan: {self._plan_badge(plan)} · confidence {plan.get('confidence', 'unknown')} · "
            f"{'current' if current else 'stale; reinspection queued'}\n"
            f"Compatibility: {plan.get('compatibility', 'Unknown')}\n"
            f"Evidence: {evidence}\nUnknowns: {unknowns}"
        )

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
        count = len(self.search_paths)
        names = ", ".join(Path(path).name or path for path in self.search_paths[:3])
        suffix = " …" if count > 3 else ""
        self.folders_summary.setText(f"{count} folder{'s' if count != 1 else ''} configured" + (f" · {names}{suffix}" if names else ""))
        self.profile.model_search_paths = list(self.search_paths)
        self.search_paths_changed.emit(list(self.search_paths))

    def _toggle_folders_panel(self, expanded: bool) -> None:
        self.folders_panel.setVisible(expanded)
        self.folders_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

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
        self._schedule_launch_plan_inspection()
        if self._scan_again:
            self._scan_again = False
            self.scan()

    def _runtime_entries(self) -> list[dict]:
        if self.runtime_controller is None:
            return []
        try:
            state = self.runtime_controller.runtime_state("ollama")
            manifests = self.runtime_controller.ollama_local_models()
        except Exception:
            state = {}
            manifests = []
        details_by_name = {
            str(item.get("name") or item.get("model")): item
            for item in state.get("available_model_details", [])
            if isinstance(item, dict) and (item.get("name") or item.get("model"))
        }
        manifest_by_name = {
            str(item.get("name")): item
            for item in manifests if isinstance(item, dict) and item.get("name")
        }
        model_ids = list(dict.fromkeys([
            *[str(name) for name in state.get("available_models", [])],
            *manifest_by_name.keys(),
        ]))
        entries = []
        for model_id in model_ids:
            details = details_by_name.get(model_id, {})
            manifest = manifest_by_name.get(model_id, {})
            model_details = details.get("details", {}) if isinstance(details.get("details"), dict) else {}
            size_bytes = int(details.get("size", 0) or manifest.get("size_bytes", 0) or 0)
            entries.append({"key": f"ollama:{model_id}", "kind": "ollama", "name": model_id,
                            "family": model_id.split(":", 1)[0], "size_bytes": size_bytes,
                            "format": "Ollama-managed", "quantization": str(model_details.get("quantization_level", "")),
                            "parameter_count": str(model_details.get("parameter_size", "")),
                            "path": str(manifest.get("manifest", "Ollama local registry")),
                            "source": str(manifest.get("source", "Ollama /api/tags" if model_id in state.get("available_models", []) else "Verified Ollama local manifest; runtime API confirmation required")),
                            "revision": "",
                            "runtime_id": model_id, "available": model_id in state.get("available_models", []) or model_id in manifest_by_name,
                            "manifest_detected": model_id in manifest_by_name,
                            "manifest": str(manifest.get("manifest", "")),
                            "config_digest": str(manifest.get("config_digest", "")),
                            "config_blob": str(manifest.get("config_blob", "")),
                            "config_size": int(manifest.get("config_size", 0) or 0),
                            "config_verified": False,
                            "config_metadata": {},
                            "layers": manifest.get("layers", []) if isinstance(manifest.get("layers"), list) else [],
                            "layers_omitted": int(manifest.get("layers_omitted", 0) or 0),
                            "manifest_scan_limited": bool(manifest.get("manifest_scan_limited")),
                            "underlying_format": "",
                            "available_current": model_id in state.get("available_models", []) and state.get("available_models_current", False),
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
            entry["launch_plan"] = self._launch_plans().get(key, {})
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
            item = QTreeWidgetItem([entry["name"], item_type, f"{quantization} · {param}", _human_size(entry["size_bytes"]) if entry["size_bytes"] else "Runtime-managed", entry["benchmark"], self._plan_badge(entry["launch_plan"])])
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
            self.launch_plan_details.setText("Select a model variant to view its saved launch plan.")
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
        self.selected_facts.setText("\n".join(facts))
        self._update_selected_plan_summary(entry)
        self._update_placement(entry)

    def _set_runtime_choices(self, entry: dict | None) -> None:
        self._selected_runtime_id = ""
        self._selected_runtime_label = ""
        self._current_model_loaded = False
        if not entry:
            self.runtime_status.setText("Select a model; runtime routing is automatic.")
            self.load_button.setText("START")
            self.load_button.setEnabled(False)
            return

        if entry["kind"] == "ollama":
            runtime_state = self.runtime_controller.runtime_state("ollama") if self.runtime_controller else {}
            if entry.get("available") or entry.get("manifest_detected"):
                self._selected_runtime_id = "ollama"
                self._selected_runtime_label = "Ollama"
                self._current_model_loaded = (entry.get("runtime_id") in runtime_state.get("loaded_models", [])
                                              or self._inspector_loaded_for_entry(entry))
                if entry.get("manifest_detected") and not runtime_state.get("responding"):
                    self.runtime_status.setText(f"Ollama · verified local model {entry['runtime_id']}; service will start automatically.")
                else:
                    self.runtime_status.setText(f"Ollama · exact model ID {entry['runtime_id']}.")
            else:
                self.runtime_status.setText("Ollama model availability could not be verified locally.")
        elif entry["kind"] == "file" and entry["format"] == "GGUF":
            is_projector = bool(re.search(r"-mmproj(?:[-_].*)?$", Path(entry["path"]).stem, re.I))
            binaries = self.runtime_controller.llama_server_executables() if self.runtime_controller and not is_projector else []
            if is_projector:
                self.runtime_status.setText("This GGUF is named as a projector sidecar. Select its related base model variant; the saved plan can attach it with --mmproj.")
            elif binaries:
                binary = binaries[0]
                self._selected_runtime_id = f"llama.cpp:{binary}"
                self._selected_runtime_label = f"llama.cpp · {binary}"
                runtime_state = self.runtime_controller.runtime_state("bonsai") if self.runtime_controller else {}
                aliases = {entry["name"], Path(entry["path"]).stem}
                self._current_model_loaded = (any(model in aliases for model in runtime_state.get("served_models", []))
                                              or self._inspector_loaded_for_entry(entry))
                self.runtime_status.setText(f"llama.cpp · detected executable {binary}; GGUF architecture/backend support is confirmed only by startup.")
            else:
                if self._inspector_loaded_for_entry(entry):
                    self._selected_runtime_id = "llama.cpp:active"
                    self._selected_runtime_label = "llama.cpp · active exact-path match"
                    self._current_model_loaded = True
                    self.runtime_status.setText("The inspector found this exact GGUF path in a running llama.cpp process. STOP will ask before stopping its service; starting a replacement still needs a usable server executable.")
                else:
                    self.runtime_status.setText("No usable llama-server was detected in the configured location, PATH, Software inventory, active server, or known ~/.unsloth/llama.cpp paths. The GGUF remains selectable; locate a built executable in Services/Software, then rescan.")
        else:
            self.runtime_status.setText(f"No one-click loader is available for {entry.get('format', 'this format')}; artifact remains discoverable.")

        self.load_button.setText("STOP" if self._current_model_loaded else "START")
        current_plan = self._plan_is_current(entry)
        plan = self._launch_plans().get(entry.get("key"), {})
        plan_startable = isinstance(plan, dict) and plan.get("status") in {"verified", "likely"}
        if not current_plan and self._selected_runtime_id:
            self.runtime_status.setText(self.runtime_status.text() + " Launch plan is being inspected or is out of date.")
        elif current_plan and self._selected_runtime_id and not plan_startable and not self._current_model_loaded:
            self.runtime_status.setText(self.runtime_status.text() + " This plan needs review before START.")
        self.load_button.setEnabled((self._current_model_loaded or (bool(self._selected_runtime_id) and current_plan and plan_startable)) and self._load_worker is None)

    def _runtime_state_changed(self, service_id: str, _snapshot: dict) -> None:
        if service_id == "ollama":
            state = self.runtime_controller.runtime_state("ollama")
            current_ids = {key for key, entry in self._entries.items() if entry["kind"] == "ollama"}
            latest_entries = self._runtime_entries()
            latest_ids = {entry["key"] for entry in latest_entries}
            if latest_ids != current_ids:
                artifacts = [self._artifact_from_entry(item) for item in self._entries.values() if item["kind"] == "file"]
                self._display_entries(artifacts, include_runtime=True)
                self._schedule_launch_plan_inspection()
                return
            plan_inputs_changed = False
            for entry in latest_entries:
                existing = self._entries.get(entry["key"])
                if existing:
                    for field in ("available_current", "size_bytes", "manifest", "config_digest", "config_blob", "config_size", "layers"):
                        if existing.get(field) != entry.get(field):
                            plan_inputs_changed = True
                    for field in ("loaded", "available", "available_current", "size_bytes", "source", "manifest",
                                  "manifest_detected", "config_digest", "config_blob", "config_size", "config_verified", "config_metadata",
                                  "underlying_format", "layers", "layers_omitted"):
                        existing[field] = entry.get(field, existing.get(field))
                    row = self._tree_items.get(entry["key"])
                    if row:
                        runtime_state = "loaded" if existing["loaded"] else "available" if existing["available_current"] else "last detected"
                        row.setText(1, f"Runtime model · {runtime_state}")
            if self._selected_key in self._entries:
                entry = self._entries[self._selected_key]
                self._set_runtime_choices(entry)
                self._publish_selection(entry)
                self._update_selected_plan_summary(entry)
            if plan_inputs_changed:
                self._schedule_launch_plan_inspection()
        elif service_id == "bonsai" and self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._publish_selection(entry)

    def _inspector_snapshot_changed(self, snapshot: dict) -> None:
        """Refresh selected model status from the same structured inspector data as Services."""
        self._inspector_snapshot = snapshot
        entry = self._entries.get(self._selected_key)
        if entry:
            self._set_runtime_choices(entry)
            self._update_placement(entry)

    @staticmethod
    def _same_artifact_path(left: str, right: str) -> bool:
        if not left or not right:
            return False
        try:
            return Path(left).expanduser().resolve(strict=False) == Path(right).expanduser().resolve(strict=False)
        except OSError:
            return os.path.abspath(os.path.expanduser(left)) == os.path.abspath(os.path.expanduser(right))

    def _inspector_matches_for_entry(self, entry: dict) -> tuple[list[dict], list[dict]]:
        """Return exact PID-instance and endpoint model matches; never match by family substring."""
        snapshot = self._inspector_snapshot or {}
        instances = []
        endpoint_models = []
        if entry.get("kind") == "ollama":
            exact_id = str(entry.get("runtime_id") or "")
            if exact_id:
                instances = [instance for instance in snapshot.get("instances", [])
                             if instance.get("runtime") == "ollama" and any(
                                 str(model.get("model_id") or model.get("name") or "") == exact_id
                                 for model in instance.get("loaded_models", []))]
                endpoint_models = [(endpoint, model) for endpoint in snapshot.get("endpoints", [])
                                   if endpoint.get("runtime") == "ollama"
                                   for model in endpoint.get("loaded_models", [])
                                   if str(model.get("model_id") or model.get("name") or "") == exact_id]
        elif entry.get("kind") == "file" and entry.get("format") == "GGUF":
            path = str(entry.get("path") or "")
            instances = [instance for instance in snapshot.get("instances", [])
                         if instance.get("runtime") == "llama.cpp"
                         and self._same_artifact_path(str(instance.get("model_path_candidate") or ""), path)]
        return instances, endpoint_models

    def _inspector_loaded_for_entry(self, entry: dict) -> bool:
        instances, endpoint_models = self._inspector_matches_for_entry(entry)
        return bool(instances or endpoint_models)

    def _runtime_configuration_changed(self, _service_id: str, _path: str) -> None:
        self._schedule_launch_plan_inspection()
        if self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._publish_selection(entry)
            self._update_selected_plan_summary(entry)

    def _software_inventory_changed(self, _inventory: dict) -> None:
        self._schedule_launch_plan_inspection()
        if self._selected_key in self._entries:
            entry = self._entries[self._selected_key]
            self._set_runtime_choices(entry)
            self._publish_selection(entry)
            self._update_selected_plan_summary(entry)

    def _publish_selection(self, entry: dict) -> None:
        if self.runtime_controller is not None:
            self.runtime_controller.select_model_variant({
                "variant_key": entry["key"], "family": entry["family"], "label": entry["name"],
                "kind": entry["kind"], "path": entry["path"],
                "runtime_label": self._selected_runtime_label,
            })

    @staticmethod
    def _artifact_from_entry(entry: dict) -> ModelArtifact:
        return ModelArtifact(entry["name"], entry["format"].lower(), entry["size_bytes"], entry["path"],
                             entry["name"], entry["family"], entry.get("quantization", ""),
                             entry.get("parameter_count", ""), entry.get("source", ""), entry.get("revision", ""))

    def save_selected_metadata(self) -> None:
        if not self._selected_key:
            return
        self._save_catalog_metadata(self._selected_key, family=self.family_edit.text().strip(),
                                    label=self.variant_edit.text().strip(), source=self.source_edit.text().strip(),
                                    revision=self.revision_edit.text().strip(), derivation=self.derivation_edit.text().strip())
        self.scan()

    def load_selected_model(self) -> None:
        entry = self._entries.get(self._selected_key)
        runtime_id = self._selected_runtime_id
        if not entry or not runtime_id or self._load_worker is not None:
            return
        plan = self._launch_plans().get(entry["key"], {})
        if not self._current_model_loaded and not self._plan_is_current(entry):
            self.load_status.setText("This variant's launch plan is missing or out of date. Inspecting it before START; no runtime was started.")
            self._schedule_launch_plan_inspection()
            return
        if not self._current_model_loaded and isinstance(plan, dict):
            if plan.get("status") not in {"verified", "likely"}:
                self.load_status.setText(f"Saved launch plan status is {plan.get('status', 'unknown')}; inspect/review it before START.")
                return
            planned_runtime = plan.get("runtime", {}).get("id") if isinstance(plan.get("runtime"), dict) else None
            if planned_runtime != runtime_id.partition(":")[0]:
                self.load_status.setText("The saved launch plan no longer matches the detected runtime. Reinspection is required before START.")
                self._schedule_launch_plan_inspection()
                return
        if runtime_id == "ollama":
            try:
                requested_unload = self._current_model_loaded
                state = self.runtime_controller.runtime_state("ollama", refresh=True)
                plan_arguments = plan.get("arguments", {}) if isinstance(plan, dict) else {}
                planned_model_id = str(plan_arguments.get("model", entry["runtime_id"])) if isinstance(plan_arguments, dict) else entry["runtime_id"]
                model_id = entry["runtime_id"] if requested_unload else planned_model_id
                if not requested_unload and model_id != entry["runtime_id"]:
                    self.load_status.setText("Saved plan model ID does not match the selected exact Ollama variant; reinspection is required.")
                    self._schedule_launch_plan_inspection()
                    return
                actually_loaded = model_id in state.get("loaded_models", []) or self._inspector_loaded_for_entry(entry)
                if requested_unload and not actually_loaded:
                    self._set_runtime_choices(entry)
                    self.load_status.setText(f"Ollama no longer reports {model_id} loaded; no action was needed.")
                    return
                if not requested_unload and actually_loaded:
                    self._set_runtime_choices(entry)
                    self.load_status.setText(f"{model_id} is already loaded. The button is now STOP.")
                    return
                if requested_unload:
                    self._start_load_worker("ollama", model_id, action="unload")
                    return
                currently_available = model_id in state.get("available_models", [])
                if state.get("responding") and not currently_available:
                    self.load_status.setText(f"Ollama does not currently list {model_id}; load cancelled and no download was attempted.")
                    self._publish_load_state("failed", self.load_status.text(), "ollama", model_id)
                    return
                if not state.get("responding") and not entry.get("manifest_detected"):
                    self.load_status.setText(f"No exact local Ollama installation was verified for {model_id}. The runtime was not started and no download was attempted.")
                    self._publish_load_state("failed", self.load_status.text(), "ollama", model_id)
                    return
                if not str(state.get("state", "")).startswith(("Running", "Starting")):
                    if not self.runtime_controller.start_service("ollama"):
                        self.load_status.setText("Could not start Ollama. Check the Services card and RunConsole for the service-start or authorization error.")
                        self._publish_load_state("failed", self.load_status.text(), "ollama", model_id)
                        return
            except Exception as exc:
                self.load_status.setText(f"Could not inspect Ollama state: {exc}")
                return
            self._start_load_worker("ollama", model_id)
            return
        else:
            requested_unload = self._current_model_loaded
            executable_path = str(plan.get("runtime", {}).get("executable_path", "")) if isinstance(plan, dict) else ""
            if not requested_unload and (not executable_path or not Path(executable_path).is_file() or not os.access(executable_path, os.X_OK)):
                self.load_status.setText("The saved llama-server executable is unavailable or no longer executable. Reinspect model plans; no process was started.")
                self._schedule_launch_plan_inspection()
                return
            planned_arguments = plan.get("arguments", []) if isinstance(plan, dict) else []
            extra_args = []
            if isinstance(planned_arguments, list):
                for index, token in enumerate(planned_arguments[:-1]):
                    if token == "--mmproj":
                        extra_args.extend(["--mmproj", str(planned_arguments[index + 1])])
            current = self.runtime_controller.runtime_state("bonsai", refresh=True)
            aliases = {entry["name"], Path(entry["path"]).stem}
            actually_served = (any(model in aliases for model in current.get("served_models", []))
                               or self._inspector_loaded_for_entry(entry))
            if requested_unload and not actually_served:
                self._set_runtime_choices(entry)
                self.load_status.setText("The selected GGUF is no longer reported by llama.cpp; no process was stopped.")
                return
            if not requested_unload and actually_served:
                self._set_runtime_choices(entry)
                self.load_status.setText("The selected GGUF is already served by llama.cpp. The button is now STOP.")
                return
            if requested_unload:
                if self.runtime_controller.has_managed_process("bonsai"):
                    title = "Stop loaded llama.cpp model?"
                    prompt = "Stop the llama.cpp process serving this selected model?"
                else:
                    title = "Stop external llama.cpp model?"
                    prompt = "This selected model is served by an externally launched llama.cpp process. Stop that process?"
                choice = QMessageBox.question(self, title, prompt, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if choice != QMessageBox.StandardButton.Yes:
                    self.load_status.setText("Stop cancelled. The current service was left running.")
                    return
                self.runtime_controller.stop_service("bonsai")
                self._start_after_stop(entry, executable_path, mode="stop")
                return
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
                self._start_after_stop(entry, executable_path, mode="load", extra_args=extra_args)
                return
            planned_model_path = str(plan.get("detected", {}).get("path", "")) if isinstance(plan, dict) else ""
            if not planned_model_path or Path(planned_model_path).resolve() != Path(entry["path"]).resolve():
                self.load_status.setText("Saved plan path does not match the selected GGUF variant; reinspection is required.")
                self._schedule_launch_plan_inspection()
                return
            started, message = self.runtime_controller.start_llama_server_for_model(planned_model_path, executable_path, entry["name"], extra_args)
            if not started:
                self.load_status.setText(message)
                self._publish_load_state("failed", message, runtime_id, "")
                return
            model_id = entry["name"]
            self._start_load_worker("llama.cpp", model_id)

    def _start_after_stop(self, entry: dict, executable_path: str, mode: str = "load",
                          extra_args: list[str] | None = None) -> None:
        from PySide6.QtCore import QTimer
        self.load_button.setEnabled(False)
        self.results.setEnabled(False)
        self._pending_entry = entry
        self._pending_executable_path = executable_path
        self._pending_extra_args = list(extra_args or [])
        self._pending_stop_mode = mode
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
            self.results.setEnabled(True)
            if self._pending_stop_mode == "stop":
                self._set_runtime_choices(self._pending_entry)
                self.load_status.setText("Selected llama.cpp model stopped.")
                self._publish_load_state("unloaded", self.load_status.text(), "llama.cpp", self._pending_entry["name"])
                return
            started, message = self.runtime_controller.start_llama_server_for_model(
                entry["path"], self._pending_executable_path, entry["name"], self._pending_extra_args
            )
            if not started:
                self.load_status.setText(message)
                self._set_runtime_choices(entry)
                self._publish_load_state("failed", message, "llama.cpp", entry["name"])
                return
            self._start_load_worker("llama.cpp", entry["name"])
        elif time.monotonic() >= self._stop_deadline:
            self._stop_timer.stop()
            self.load_status.setText("The service did not stop after confirmation. No replacement runtime was started.")
            self.results.setEnabled(True)
            self._set_runtime_choices(entry)
            self._publish_load_state("failed", self.load_status.text(), "llama.cpp", entry["name"])

    def _start_load_worker(self, runtime_id: str, model_id: str, action: str = "load") -> None:
        self.load_button.setEnabled(False)
        self.results.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self._operation_action = action
        self._loading_variant_key = self._selected_key
        self._loading_runtime = runtime_id.partition(":")[0]
        self._placement_log_lines = []
        self._layer_log_summary = ""
        self.load_status.setText(("Preparing model load…" if action == "load" else f"Preparing to unload {model_id}…"))
        self._publish_load_state("waiting" if action == "load" else "unloading", self.load_status.text(), runtime_id, model_id)
        self._load_worker = _LoadWorker(runtime_id, model_id, action=action)
        self._load_worker.signals.phase.connect(self._load_phase)
        self._load_worker.signals.finished.connect(self._load_finished)
        self._load_pool.start(self._load_worker)

    def _load_phase(self, message: str) -> None:
        self.load_status.setText(message)
        state = "loading" if getattr(self, "_operation_action", "load") == "load" else "unloading"
        self._publish_load_state(state, message, self._loading_runtime, "")

    def _load_finished(self, result: dict) -> None:
        action = getattr(self, "_operation_action", "load")
        self._operation_action = ""
        self._load_worker = None
        self.results.setEnabled(True)
        self.refresh_button.setEnabled(True)
        self.load_status.setText(result.get("message", "Runtime load finished without a status message."))
        self._publish_load_state(
            ("loaded" if action == "load" else "unloaded") if result.get("ok") else "failed", self.load_status.text(),
            result.get("runtime_id", self._loading_runtime), result.get("model_id", ""),
        )
        if result.get("ok") and self.runtime_controller is not None:
            service_id = "ollama" if result.get("runtime_id") == "ollama" else "bonsai"
            self.runtime_controller.runtime_state(service_id, refresh=True)
            self.runtime_controller.request_model_inspector_refresh()
        if result.get("ok") and action == "load":
            self._update_placement(self._entries.get(self._loading_variant_key, {}), result.get("response"))
        if self._selected_key in self._entries:
            self._set_runtime_choices(self._entries[self._selected_key])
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
        matched_instances, matched_endpoint_models = self._inspector_matches_for_entry(entry)
        if matched_endpoint_models:
            endpoint, model = matched_endpoint_models[0]
            fields = [f"Ollama /api/ps (high-confidence exact model ID) reports loaded at {model.get('processor_placement') or 'placement unavailable'}"]
            vram_bytes = model.get("size_vram_bytes")
            if isinstance(vram_bytes, (int, float)):
                fields.append(f"aggregate GPU allocation {_human_size(int(vram_bytes))}")
            host_estimate = model.get("host_side_remainder_estimate_bytes")
            if isinstance(host_estimate, (int, float)):
                fields.append(f"host-side remainder estimate {_human_size(int(host_estimate))}; not a CPU-layer measurement")
            context = (model.get("model_runtime_metadata") or {}).get("context_length", {}).get("value")
            if isinstance(context, int):
                fields.append(f"runtime-reported context {context:,}")
            fields.append("per-GPU split unavailable")
            if endpoint.get("mapping_confidence") == "low":
                fields.append("endpoint-reported; PID attribution uncertain")
            fields.append("process VRAM, KV, and host allocations are not substituted for weight placement")
            self.placement_status.setText("; ".join(fields) + ".")
            return
        if matched_instances:
            instance = matched_instances[0]
            placement = instance.get("placement", {})
            lines = [f"Inspector confirms an exact path match on {instance.get('harness_name') or instance.get('runtime')} PID {instance.get('pid')} (mapping confidence: {instance.get('endpoint_mapping_confidence', 'unknown')}; source: {instance.get('model_path_source', 'process command line')})."]
            weight_buffers = [item for item in placement.get("model_buffers", [])
                              if item.get("buffer_kind", "model") == "model"]
            if weight_buffers:
                lines.append("Model buffers (runtime log/journal): " + ", ".join(
                    f"{item.get('device', 'unknown')} {_human_size(item.get('bytes'))} [source: {item.get('source', 'unknown')}; confidence: {item.get('confidence', 'unknown')}]"
                    for item in weight_buffers))
                if any(str(item.get("device", "")).upper() == "CPU_MAPPED" for item in weight_buffers):
                    lines.append("CPU_MAPPED is host-mapped memory; it does not establish CPU-executed layers.")
            else:
                assessment = placement.get("assessment", {})
                if assessment.get("status") == "estimated":
                    lines.append(f"Model placement estimate*: {assessment.get('semantics') or assessment.get('source')} ({assessment.get('confidence', 'unknown')} confidence).")
                else:
                    lines.append("Model-weight buffer placement unavailable from matched runtime logs/API.")
            context_buffers = placement.get("context_compute_buffers", [])
            if context_buffers:
                lines.append("KV/compute buffers (separate): " + ", ".join(
                    f"{item.get('buffer_kind', 'context')} {item.get('device', 'unknown')} {_human_size(item.get('bytes'))}"
                    for item in context_buffers))
            else:
                lines.append("KV/compute buffer split unavailable.")
            devices = instance.get("gpu_process_memory", {}).get("devices", [])
            if devices:
                lines.append("Whole-process GPU VRAM (weights + KV/compute/other; separate metric): " + ", ".join(
                    f"GPU {item.get('gpu_index')} {_human_size(item.get('used_memory_mib') * 1024**2) if isinstance(item.get('used_memory_mib'), (int, float)) else 'unavailable'} / {_human_size(item.get('total_memory_mib') * 1024**2) if isinstance(item.get('total_memory_mib'), (int, float)) else 'unavailable'}"
                    for item in devices))
            else:
                lines.append("Whole-process per-GPU VRAM unavailable.")
            self.placement_status.setText(" ".join(lines))
            return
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
            self.placement_status.setText("Inspector has not confirmed this exact variant as loaded. Placement is unavailable; artifact size is separate from loaded memory.")

    def set_profile_save_status(self, message: str) -> None:
        count = len(self.profile.discovered_models)
        self.results_label.setText(f"Found {count} local model artifact(s). {message}")
