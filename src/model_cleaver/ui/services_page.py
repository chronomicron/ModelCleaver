"""Controls configured local inference services and related applications. Discovers
candidate executables, launches and stops processes through Qt process APIs, checks
service readiness over local HTTP, and reports output through the shared logger; it
does not install services or fetch models.
Entry point: `ServicesPage`; instantiated by `MainWindow` and queried by `BenchmarksPage` for ready endpoints.
Version history: see Git history for this file."""

from __future__ import annotations

import json
import os
from itertools import islice
from pathlib import Path
import shutil
import shlex
import signal
import subprocess
import pwd
import re
import time
from urllib.error import URLError
from urllib.request import urlopen

from PySide6.QtCore import QObject, QRunnable, QProcess, QProcessEnvironment, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.profile import AppProfile
from model_cleaver.tools.inventory.model_inspector import collect_snapshot
from model_cleaver.runtime_controller import RuntimeController


SERVICE_CATALOG = (
    {
        "id": "ollama",
        "name": "Ollama",
        "description": "Local model API used by Cline and other clients.",
        "default_path": "/usr/local/bin/ollama",
        "path_kind": "file",
        "kind": "systemd",
        "unit": "ollama",
        "url": "http://127.0.0.1:11434/api/tags",
        "chat_url": "http://127.0.0.1:11434/v1/chat/completions",
        "models_url": "http://127.0.0.1:11434/api/ps",
    },
    {
        "id": "comfyui",
        "name": "ComfyUI",
        "description": "Image and media generation workflow server.",
        "default_path": str(Path.home() / "AIML" / "ComfyUI"),
        "path_kind": "directory",
        "kind": "process",
        "url": "http://127.0.0.1:8188/system_stats",
    },
    {
        "id": "bonsai",
        "name": "Bonsai / llama.cpp",
        "description": "The llama.cpp server profile used by the local AI launcher.",
        "default_path": str(Path.home() / "AIML" / "Bonsai-demo"),
        "path_kind": "directory",
        "kind": "process",
        "url": "http://127.0.0.1:8081/health",
        "chat_url": "http://127.0.0.1:8081/v1/chat/completions",
    },
    {
        "id": "hermes",
        "name": "Hermes Agent",
        "description": "Interactive Hermes client using its saved provider and model settings.",
        "default_path": str(Path.home() / ".local" / "bin" / "hermes"),
        "path_kind": "file",
        "kind": "terminal",
    },
    {
        "id": "openclaw",
        "name": "OpenClaw Gateway",
        "description": "User systemd service managed by the local launcher.",
        "default_path": str(Path.home() / ".local" / "bin" / "openclaw"),
        "path_kind": "file",
        "kind": "user-systemd",
        "unit": "openclaw-gateway.service",
    },
    {
        "id": "openwebui",
        "name": "Open WebUI",
        "description": "Docker container named open-webui; optional companion for Ollama.",
        "default_path": "/usr/bin/docker",
        "path_kind": "file",
        "kind": "docker",
        "container": "open-webui",
        "url": "http://127.0.0.1:8080/",
    },
    {
        "id": "a1111",
        "name": "Stable Diffusion WebUI (A1111)",
        "description": "Optional install. Browse to its folder if you want Model Cleaver to manage it.",
        "default_path": str(Path.home() / "AIML" / "stable-diffusion-webui"),
        "path_kind": "directory",
        "kind": "process",
        "url": "http://127.0.0.1:7860/",
    },
)


class _InspectorSignals(QObject):
    finished = Signal(object, str)


class _InspectorWorker(QRunnable):
    """Collect one bounded runtime snapshot away from the GUI thread."""

    def __init__(self, previous: dict | None, elapsed: float | None) -> None:
        super().__init__()
        self.signals = _InspectorSignals()
        self.previous = previous
        self.elapsed = elapsed

    def run(self) -> None:
        try:
            self.signals.finished.emit(collect_snapshot(self.previous, self.elapsed), "")
        except Exception as exc:  # Keep an unavailable inspector from disturbing service controls.
            self.signals.finished.emit({}, f"{type(exc).__name__}: {exc}")


def _bounded_children(directory: Path, *, directories: bool, limit: int) -> list[Path]:
    """Return a stable, capped sample of immediate children without walking recursively."""
    try:
        with os.scandir(directory) as children:
            selected = []
            for child in islice(children, limit):
                try:
                    matches = child.is_dir(follow_symlinks=False) if directories else child.is_file(follow_symlinks=False)
                except OSError:
                    continue
                if matches:
                    selected.append(Path(child.path))
        return sorted(selected)
    except OSError:
        return []


class ServicesPage(QWidget):
    """Discover/configure local AI services and start or stop them explicitly."""

    profile_save_requested = Signal()
    runtime_output = Signal(str, str, bool)

    def __init__(self, profile: AppProfile, log_message=None, runtime_controller: RuntimeController | None = None) -> None:
        super().__init__()
        self.profile = profile
        self._log_message = log_message
        self.runtime_controller = runtime_controller
        if self.runtime_controller is not None:
            self.runtime_controller.register_service_backend(self)
            self.runtime_controller.runtime_refresh_requested.connect(self._refresh_one_service)
            self.runtime_controller.model_inspector_refresh_requested.connect(self.request_inspector_snapshot)
            self.runtime_controller.model_selection_changed.connect(self._show_model_selection)
            self.runtime_controller.model_load_state_changed.connect(self._show_model_load_state)
            self.runtime_controller.software_inventory_changed.connect(self._software_inventory_changed)
        self.service_paths = dict(profile.service_paths)
        for spec in SERVICE_CATALOG:
            self.service_paths.setdefault(spec["id"], self._detected_default_path(spec))
        self.profile.service_paths = dict(self.service_paths)
        self._processes: dict[str, QProcess] = {}
        self._path_edits: dict[str, QLineEdit] = {}
        self._status_labels: dict[str, QLabel] = {}
        self._runtime_labels: dict[str, QLabel] = {}
        self._status_lights: dict[str, QLabel] = {}
        self._action_buttons: dict[str, tuple[QPushButton, QPushButton]] = {}
        self._runtime_snapshots: dict[str, dict] = {}
        self._ollama_model_roots_cache: list[Path] | None = None
        self._inspector_pool = QThreadPool.globalInstance()
        self._inspector_worker: _InspectorWorker | None = None
        self._inspector_pending = False
        self._inspector_previous: dict | None = None
        self._inspector_previous_time: float | None = None
        self._inspector_last_signature = None
        self._inspector_last_error = ""

        outer = QVBoxLayout(self)
        intro = QLabel(
            "Control local AI software here. Paths are saved in your Model Cleaver profile. "
            "Starting a service checks whether it is already available first."
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)
        self.model_selection_label = QLabel("Models selection: none.")
        self.model_selection_label.setWordWrap(True)
        outer.addWidget(self.model_selection_label)
        self.model_load_label = QLabel("Model load operation: none requested.")
        self.model_load_label.setWordWrap(True)
        outer.addWidget(self.model_load_label)

        toolbar = QHBoxLayout()
        refresh = QPushButton("Refresh service status")
        refresh.clicked.connect(self.refresh_status)
        toolbar.addWidget(refresh)
        stop_all = QPushButton("Stop managed services…")
        stop_all.clicked.connect(self.stop_all_services)
        toolbar.addWidget(stop_all)
        inspect_runtime = QPushButton("Refresh runtime / model placement")
        inspect_runtime.clicked.connect(self.request_inspector_snapshot)
        toolbar.addWidget(inspect_runtime)
        toolbar.addStretch(1)
        outer.addLayout(toolbar)

        self.inspector_summary = QPlainTextEdit("Runtime/model instances: inspection pending.")
        self.inspector_summary.setReadOnly(True)
        self.inspector_summary.setMaximumHeight(115)
        self.inspector_summary.setObjectName("workflowCardText")
        outer.addWidget(self.inspector_summary)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(3, 3, 3, 3)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for index, spec in enumerate(SERVICE_CATALOG):
            grid.addWidget(self._make_card(spec), index // 2, index % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch((len(SERVICE_CATALOG) + 1) // 2, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        self.refresh_status()
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(4000)
        self._status_timer.timeout.connect(self.refresh_status)
        self._status_timer.start()
        self._inspector_timer = QTimer(self)
        self._inspector_timer.setInterval(15000)
        self._inspector_timer.timeout.connect(self.request_inspector_snapshot)
        self._inspector_timer.start()
        self.request_inspector_snapshot()

    @staticmethod
    def _inspector_size(value) -> str:
        if not isinstance(value, (int, float)):
            return "unavailable"
        size = float(value)
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if size < 1024 or unit == "TiB":
                return f"{size:.1f} {unit}"
            size /= 1024

    def request_inspector_snapshot(self) -> None:
        """Coalesce timer/manual requests so only one inspector probe runs at a time."""
        if self._inspector_worker is not None:
            self._inspector_pending = True
            return
        now = time.monotonic()
        elapsed = now - self._inspector_previous_time if self._inspector_previous_time is not None else None
        worker = _InspectorWorker(self._inspector_previous, elapsed)
        self._inspector_worker = worker
        worker.signals.finished.connect(self._inspector_snapshot_finished)
        self.inspector_summary.setPlainText("Runtime/model instances: refreshing read-only process and local API snapshot…")
        self._inspector_pool.start(worker)

    def _inspector_snapshot_finished(self, snapshot: dict, error: str) -> None:
        self._inspector_worker = None
        if error:
            self.inspector_summary.setPlainText(f"Runtime/model instances unavailable: {error}")
            if error != self._inspector_last_error:
                self._log(f"Runtime inspector unavailable: {error}")
            self._inspector_last_error = error
        else:
            self._inspector_last_error = ""
            self._inspector_previous = snapshot.get("_previous", snapshot)
            self._inspector_previous_time = time.monotonic()
            self.inspector_summary.setPlainText(self._format_inspector_instances(snapshot))
            if self.runtime_controller is not None:
                self.runtime_controller.publish_model_inspector_snapshot(snapshot)
            signature = json.dumps({
                "instances": [{key: item.get(key) for key in ("runtime", "pid", "executable_path", "runtime_state", "loaded_models", "placement", "gpu_process_memory")}
                              for item in snapshot.get("instances", [])],
                "endpoints": [{key: item.get(key) for key in ("runtime", "endpoint", "loaded_models")}
                              for item in snapshot.get("endpoints", [])],
            }, sort_keys=True, default=str)
            if signature != self._inspector_last_signature:
                meaningful = self._inspector_transition_summary(snapshot)
                if meaningful:
                    self._log(f"Runtime/model state changed: {meaningful}")
                self._inspector_last_signature = signature
        if self._inspector_pending:
            self._inspector_pending = False
            QTimer.singleShot(0, self.request_inspector_snapshot)

    def _format_inspector_instances(self, snapshot: dict) -> str:
        """Render compact process facts while keeping each placement category distinct."""
        lines = ["Detected runtime/model instances (read-only Linux process and local API evidence):"]
        instances = snapshot.get("instances", [])
        endpoints = snapshot.get("endpoints", [])
        if not instances and not any(item.get("loaded_models") for item in endpoints):
            lines.append("No recognized runtime process or loaded model was reported; placement is unavailable.")
        for instance in instances:
            runtime = instance.get("harness_name") or instance.get("runtime", "Runtime")
            line = f"{runtime} · PID {instance.get('pid', 'unknown')} · {instance.get('runtime_state', 'state unavailable')}"
            relationship = instance.get("instance_relationship") or {}
            if relationship.get("type") == "ollama_managed_runner":
                line += f" · Ollama runner child of PID {relationship.get('parent_pid', 'unknown')}"
            elif instance.get("model_path_candidate"):
                line += f" · {instance['model_path_candidate']}"
            if instance.get("loaded_models"):
                line += " · model " + ", ".join(str(item.get("model_id") or item.get("name") or "unknown") for item in instance["loaded_models"])
                if instance.get("runtime") == "ollama":
                    model_facts = []
                    for model in instance["loaded_models"]:
                        details = [str(model.get("processor_placement") or "placement unavailable")]
                        if isinstance(model.get("size_vram_bytes"), int):
                            details.append(f"aggregate VRAM {self._inspector_size(model['size_vram_bytes'])}")
                        if isinstance(model.get("size_bytes"), int):
                            details.append(f"model size {self._inspector_size(model['size_bytes'])}")
                        context = (model.get("model_runtime_metadata") or {}).get("context_length", {}).get("value")
                        if isinstance(context, int):
                            details.append(f"context {context:,}")
                        model_facts.append(f"{model.get('model_id') or model.get('name', 'model')}: " + ", ".join(details))
                    line += " · Ollama /api/ps " + "; ".join(model_facts)
            mapping = instance.get("endpoint_mapping_confidence")
            if mapping == "low":
                line += " · endpoint/PID mapping uncertain"
            if instance.get("runtime_state_source"):
                line += f" · state source: {instance['runtime_state_source']} ({instance.get('runtime_state_confidence', 'unknown')} confidence)"
            placement = instance.get("placement", {})
            model_buffers = placement.get("model_buffers", []) if isinstance(placement, dict) else []
            weights = [f"{item.get('device', 'unknown')} {self._inspector_size(item.get('bytes'))}" for item in model_buffers if item.get("buffer_kind", "model") == "model"]
            context_buffers = placement.get("context_compute_buffers", []) if isinstance(placement, dict) else []
            contexts = [f"{item.get('buffer_kind', 'context')} {item.get('device', 'unknown')} {self._inspector_size(item.get('bytes'))}" for item in context_buffers]
            if weights:
                sources = sorted({f"{item.get('source')} ({item.get('confidence', 'unknown')} confidence)"
                                  for item in model_buffers if item.get("buffer_kind", "model") == "model" and item.get("source")})
                line += " · model buffers " + ", ".join(weights) + (f" [source: {', '.join(sources)}]" if sources else "")
            elif instance.get("runtime") == "llama.cpp":
                line += " · model buffers unavailable"
            if contexts:
                line += " · KV/compute " + ", ".join(contexts)
            elif instance.get("runtime") == "llama.cpp":
                line += " · KV/compute unavailable"
            process_memory = instance.get("gpu_process_memory", {}).get("devices", [])
            if process_memory:
                line += " · whole-process GPU VRAM " + ", ".join(
                    f"GPU {item.get('gpu_index')} {item.get('used_memory_mib')} / {item.get('total_memory_mib')} MiB"
                    for item in process_memory
                )
            lines.append(line)
        for endpoint in endpoints:
            if endpoint.get("runtime") != "ollama" or not endpoint.get("loaded_models"):
                continue
            mapped_pids = endpoint.get("pids", [])
            confidence = endpoint.get("mapping_confidence", "unknown")
            if confidence != "low" and any(
                instance.get("runtime") == "ollama" and any(
                    str(loaded.get("model_id") or loaded.get("name") or "") == str(model.get("model_id") or model.get("name") or "")
                    for loaded in instance.get("loaded_models", []))
                for instance in instances
            ):
                continue
            note = "endpoint-reported; PID attribution uncertain" if confidence == "low" else f"endpoint-reported; PID candidates {mapped_pids or 'unavailable'}"
            for model in endpoint["loaded_models"]:
                vram = model.get("size_vram_bytes")
                total = model.get("size_bytes")
                line = f"Ollama · {model.get('model_id') or model.get('name', 'unknown')} · loaded at {model.get('processor_placement') or 'placement unavailable'}"
                if isinstance(vram, int):
                    line += f" · aggregate runtime VRAM {self._inspector_size(vram)}"
                if isinstance(total, int):
                    line += f" / reported model size {self._inspector_size(total)}"
                host_estimate = model.get("host_side_remainder_estimate_bytes")
                if isinstance(host_estimate, (int, float)):
                    line += f" · host-side remainder estimate {self._inspector_size(host_estimate)} (not CPU-layer evidence)"
                lines.append(f"{line} · {note}; no per-GPU split inferred")
        return "\n".join(lines)

    def _inspector_transition_summary(self, snapshot: dict) -> str:
        models = []
        for endpoint in snapshot.get("endpoints", []):
            for model in endpoint.get("loaded_models", []):
                models.append(f"{endpoint.get('runtime', 'runtime')} {model.get('model_id') or model.get('name', 'model')}")
        for instance in snapshot.get("instances", []):
            for model in instance.get("loaded_models", []):
                item = f"{instance.get('runtime', 'runtime')} {model.get('model_id') or model.get('name', 'model')}"
                if item not in models:
                    models.append(item)
        return "; ".join(models) if models else f"{len(snapshot.get('instances', []))} runtime process(es); loaded-model state unavailable or none reported"

    def _path_for(self, service_id: str) -> str:
        spec = self._spec(service_id)
        return self.service_paths.get(service_id, spec["default_path"])

    @staticmethod
    def _spec(service_id: str) -> dict:
        return next(item for item in SERVICE_CATALOG if item["id"] == service_id)

    @staticmethod
    def _detected_default_path(spec: dict) -> str:
        command_names = {"ollama": "ollama", "hermes": "hermes", "openclaw": "openclaw", "openwebui": "docker"}
        command = command_names.get(spec["id"])
        return shutil.which(command) if command and shutil.which(command) else spec["default_path"]

    def _make_card(self, spec: dict) -> QWidget:
        card = QFrame()
        card.setObjectName("workflowCard")
        layout = QVBoxLayout(card)
        heading = QHBoxLayout()
        name = QLabel(spec["name"])
        name.setObjectName("workflowCardTitle")
        light = QLabel("●")
        light.setObjectName("serviceStatusLight")
        light.setToolTip("Service status indicator")
        self._status_lights[spec["id"]] = light
        status = QLabel("Checking…")
        status.setWordWrap(True)
        self._status_labels[spec["id"]] = status
        heading.addWidget(name, 1)
        heading.addWidget(light)
        heading.addWidget(status)
        layout.addLayout(heading)

        runtime = QLabel("Runtime details: checking…")
        runtime.setObjectName("workflowCardText")
        runtime.setWordWrap(True)
        self._runtime_labels[spec["id"]] = runtime
        layout.addWidget(runtime)

        description = QLabel(spec["description"])
        description.setObjectName("workflowCardText")
        description.setWordWrap(True)
        layout.addWidget(description)

        path_row = QHBoxLayout()
        edit = QLineEdit(self._path_for(spec["id"]))
        edit.setToolTip("Saved service executable or installation folder")
        edit.editingFinished.connect(
            lambda sid=spec["id"], field=edit: self._save_path(sid, field.text())
        )
        self._path_edits[spec["id"]] = edit
        path_row.addWidget(edit, 1)
        browse = QPushButton("Browse…")
        browse.setObjectName("smallAction")
        browse.clicked.connect(lambda _checked=False, sid=spec["id"]: self.browse_path(sid))
        path_row.addWidget(browse)
        layout.addLayout(path_row)

        actions = QHBoxLayout()
        start = QPushButton("▶  Start / ensure running")
        start.setObjectName("startButton")
        start.clicked.connect(lambda _checked=False, sid=spec["id"]: self.start_service(sid))
        stop = QPushButton("■  Stop")
        stop.clicked.connect(lambda _checked=False, sid=spec["id"]: self.stop_service(sid))
        actions.addWidget(start)
        actions.addWidget(stop)
        self._action_buttons[spec["id"]] = (start, stop)
        if spec.get("url"):
            open_button = QPushButton("Open UI/API")
            open_button.setObjectName("smallAction")
            open_button.clicked.connect(
                lambda _checked=False, url=spec["url"]: QDesktopServices.openUrl(QUrl(url))
            )
            actions.addWidget(open_button)
        layout.addLayout(actions)
        return card

    def _save_path(self, service_id: str, value: str) -> None:
        normalized = str(Path(value).expanduser()) if value.strip() else ""
        self.service_paths[service_id] = normalized
        self.profile.service_paths = dict(self.service_paths)
        edit = self._path_edits.get(service_id)
        if edit and edit.text() != normalized:
            edit.setText(normalized)
        self.profile_save_requested.emit()
        if self.runtime_controller is not None:
            self.runtime_controller.publish_runtime_configuration(service_id, normalized)
        self._log(f"Saved {self._spec(service_id)['name']} path: {normalized or '(empty)'}")
        self.refresh_status()

    def browse_path(self, service_id: str) -> None:
        spec = self._spec(service_id)
        current = self._path_for(service_id)
        if spec["path_kind"] == "directory":
            selected = QFileDialog.getExistingDirectory(
                self, f"Select {spec['name']} folder", current if Path(current).is_dir() else str(Path.home())
            )
        else:
            selected, _ = QFileDialog.getOpenFileName(
                self, f"Locate {spec['name']} executable", current if Path(current).exists() else str(Path.home())
            )
        if selected:
            self._path_edits[service_id].setText(selected)
            self._save_path(service_id, selected)

    def apply_profile(self, profile: AppProfile) -> None:
        self.profile = profile
        self.service_paths = dict(profile.service_paths)
        for spec in SERVICE_CATALOG:
            self.service_paths.setdefault(spec["id"], self._detected_default_path(spec))
        self.profile.service_paths = dict(self.service_paths)
        if self.runtime_controller is not None:
            for service_id, path in self.service_paths.items():
                self.runtime_controller.publish_runtime_configuration(service_id, path)
        for service_id, edit in self._path_edits.items():
            edit.setText(self._path_for(service_id))
        self.refresh_status()

    def _log(self, message: str) -> None:
        if self._log_message:
            self._log_message(message)

    def _run_query(self, args: list[str], timeout: float = 2.0) -> tuple[int, str]:
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
            return result.returncode, (result.stdout or result.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 127, str(exc)

    @staticmethod
    def _url_ready(url: str) -> bool:
        try:
            with urlopen(url, timeout=0.35) as response:
                return 200 <= response.status < 400
        except (OSError, URLError, TimeoutError):
            return False

    def _service_state(self, spec: dict) -> str:
        service_id = spec["id"]
        process = self._processes.get(service_id)
        url_ready = bool(spec.get("url") and self._url_ready(spec["url"]))
        if url_ready:
            return "Running · responding"
        if process and process.state() != QProcess.ProcessState.NotRunning:
            return "Starting · Model Cleaver" if spec.get("url") else "Running · Model Cleaver"

        kind = spec["kind"]
        if kind == "systemd":
            code, output = self._run_query(["systemctl", "is-active", spec["unit"]])
            return "Running · system service" if code == 0 and output == "active" else "Stopped · system service"
        if kind == "user-systemd":
            code, output = self._run_query(["systemctl", "--user", "is-active", spec["unit"]])
            return "Running · user service" if code == 0 and output == "active" else "Stopped · user service"
        if kind == "docker":
            code, output = self._run_query([self._path_for(service_id), "inspect", "--format", "{{.State.Status}}", spec["container"]])
            if code == 0 and output == "running":
                return "Running · Docker"
            if code == 0 and output:
                return f"Stopped · Docker ({output})"
            return "Not found · Docker container"
        if self._matching_processes(service_id):
            return "Running · detected process"

        path = Path(self._path_for(service_id)).expanduser()
        if kind == "terminal":
            return "Installed · stopped" if path.is_file() and os.access(path, os.X_OK) else "Not found · configure path"
        if service_id == "comfyui":
            ready = path.is_dir() and (path / ".venv" / "bin" / "python").is_file() and (path / "main.py").is_file()
        elif service_id == "bonsai":
            ready = path.is_dir() and (path / "scripts" / "start_llama_server.sh").is_file()
        elif service_id == "a1111":
            ready = path.is_dir() and (path / "webui.sh").is_file()
        else:
            ready = path.exists()
        return "Installed · stopped" if ready else "Not found · configure path"

    @staticmethod
    def _json_endpoint(url: str) -> dict | list | None:
        """Read a local runtime endpoint with a short timeout; never sends a request body."""
        if not url:
            return None
        try:
            with urlopen(url, timeout=0.25) as response:
                return json.load(response)
        except (OSError, URLError, TimeoutError, json.JSONDecodeError, UnicodeError, TypeError):
            return None

    @staticmethod
    def _model_names(payload: dict, key: str, *fields: str) -> list[str]:
        rows = payload.get(key, [])
        if not isinstance(rows, list):
            return []
        names = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            name = next((item.get(field) for field in fields if item.get(field)), None)
            if name is not None:
                names.append(str(name))
        return names

    def runtime_state(self, service_id: str, refresh: bool = False) -> dict:
        """Return structured local runtime facts for UI consumers such as Models.

        A returned model ID is marked as served or loaded only when the runtime's own
        endpoint reports it; configured files or an open health endpoint are not treated
        as proof that a particular model is loaded.
        """
        if not refresh and service_id in self._runtime_snapshots:
            return dict(self._runtime_snapshots[service_id])
        spec = self._spec(service_id)
        state = self._service_state(spec)
        endpoint = spec.get("url", "")
        models_url = spec.get("models_url") or (
            spec["chat_url"].rsplit("/", 1)[0] + "/models" if spec.get("chat_url") else ""
        )
        available_models: list[str] = []
        available_model_details: list[dict] = []
        served_models: list[str] = []
        loaded_models: list[str] = []
        loaded_model_details: list[dict] = []
        model_source = "Runtime model endpoint unavailable"
        available_models_current = False
        if service_id == "ollama":
            available_payload = self._json_endpoint(spec.get("url", ""))
            if isinstance(available_payload, dict):
                state = "Running · responding (system service)" if state.startswith("Running") else "Running · responding (local API)"
                model_rows = available_payload.get("models", [])
                if isinstance(model_rows, list):
                    available_models_current = True
                    available_model_details = [
                        {key: row[key] for key in ("name", "model", "size", "details", "modified_at") if key in row}
                        for row in model_rows if isinstance(row, dict)
                    ]
                    available_models = self._model_names(available_payload, "models", "name", "model")
                loaded_payload = self._json_endpoint(spec.get("models_url", ""))
                if isinstance(loaded_payload, dict):
                    model_rows = loaded_payload.get("models", [])
                    if isinstance(model_rows, list):
                        loaded_model_details = [
                            {key: row[key] for key in ("name", "model", "size", "size_vram", "details") if key in row}
                            for row in model_rows if isinstance(row, dict)
                        ]
                    loaded_models = self._model_names(loaded_payload, "models", "name", "model")
                    model_source = "Ollama /api/tags and /api/ps"
                else:
                    model_source = "Ollama /api/tags; loaded model query unavailable"
            else:
                if state.startswith("Running"):
                    model_source = "Ollama service is active, but /api/tags is not responding"
                previous = self._runtime_snapshots.get(service_id, {})
                available_models = list(previous.get("available_models", []))
                available_model_details = list(previous.get("available_model_details", []))
                if available_models:
                    model_source = "Last seen from Ollama /api/tags; service is not currently responding"
        elif state.startswith("Running") and models_url:
            payload = self._json_endpoint(models_url)
            if isinstance(payload, dict):
                served_models = self._model_names(payload, "data", "id")
                model_source = f"{models_url} response; served model IDs do not establish placement"
        snapshot = {
            "service_id": service_id,
            "name": spec["name"],
            "state": state,
            "responding": state.startswith("Running · responding"),
            "configured_path": self._path_for(service_id),
            "managed_by_model_cleaver": self.has_managed_process(service_id),
            "endpoint": endpoint,
            "source": "local health endpoint, managed process/system service state, and configured profile path",
            "available_models": available_models,
            "available_models_current": available_models_current,
            "available_model_details": available_model_details,
            "served_models": served_models,
            "loaded_models": loaded_models,
            "loaded_model_details": loaded_model_details,
            "model_state_source": model_source,
        }
        self._runtime_snapshots[service_id] = snapshot
        if self.runtime_controller is not None:
            self.runtime_controller.publish_runtime_state(snapshot)
        return dict(snapshot)

    def _show_model_selection(self, selection: dict) -> None:
        if not selection:
            self.model_selection_label.setText("Models selection: none.")
            return
        self.model_selection_label.setText(
            f"Models selection (selection only; not loaded): {selection.get('family', 'Unknown family')} · "
            f"{selection.get('label', 'Unknown variant')} · runtime preference: {selection.get('runtime_label') or 'not selected'}"
        )

    def _show_model_load_state(self, state: dict) -> None:
        status = state.get("status", "idle")
        message = state.get("message", "No load requested.")
        runtime = state.get("runtime_id", "")
        model_id = state.get("model_id", "")
        details = " · ".join(str(value) for value in (runtime, model_id, message) if value)
        self.model_load_label.setText(f"Last model load operation ({status}; live state is shown on the service cards): {details}")

    def _software_inventory_changed(self, _inventory: dict) -> None:
        # Tool discovery is a fact source; service status remains based on live probes.
        self.refresh_status()

    def _refresh_one_service(self, service_id: str) -> None:
        try:
            spec = self._spec(service_id)
        except StopIteration:
            return
        snapshot = self.runtime_state(service_id, refresh=True)
        self._update_service_card(spec, snapshot)

    def has_managed_process(self, service_id: str) -> bool:
        process = self._processes.get(service_id)
        return bool(process and process.state() != QProcess.ProcessState.NotRunning)

    def llama_server_executables(self) -> list[Path]:
        """Locate configured/PATH llama-server candidates without broad filesystem scans."""
        configured = Path(self._path_for("bonsai")).expanduser()
        candidates = [
            configured if configured.is_file() else configured / "llama-server",
            configured / "build" / "bin" / "llama-server",
            configured / "bin" / "llama-server",
            configured / "llama.cpp" / "build" / "bin" / "llama-server",
            # Unsloth's packaged/local llama.cpp checkouts are fixed, bounded
            # locations; don't recursively search the home directory.
            Path.home() / ".unsloth" / "llama.cpp" / "build" / "bin" / "llama-server",
            Path.home() / ".unsloth" / "llama.cpp" / "llama-server",
        ]
        path_command = shutil.which("llama-server")
        if path_command:
            candidates.append(Path(path_command))
        if self.runtime_controller is not None:
            inventory = self.runtime_controller.software_inventory()
            for entry in inventory.get("entries", []):
                if entry.get("tool_id") == "llama-server" and entry.get("status") == "Found" and entry.get("path"):
                    candidates.append(Path(entry["path"]).expanduser())
        # A launch script can start a llama-server binary that is outside the
        # configured Bonsai project tree. While running, Linux exposes that exact
        # executable through /proc/<pid>/exe; reuse it only if its basename is the
        # actual server binary, never the shell/script launcher.
        for pid in self._matching_processes("bonsai"):
            try:
                running_exe = Path(os.readlink(f"/proc/{pid}/exe"))
            except OSError:
                continue
            if running_exe.name == "llama-server":
                candidates.append(running_exe)
        # Some launcher scripts execute a binary outside their project directory,
        # so the child command line may no longer contain the configured root.
        # A process explicitly named llama-server is a useful fallback candidate;
        # inaccessible /proc entries are expected and simply remain unknown.
        try:
            proc_entries = Path("/proc").iterdir()
        except OSError:
            proc_entries = ()
        for entry in proc_entries:
            if not entry.name.isdigit():
                continue
            try:
                process_name = (entry / "comm").read_text(errors="replace").strip()
                process_args = (entry / "cmdline").read_bytes().decode(errors="replace").replace("\0", " ")
                if process_name != "llama-server" or not any(token in process_args for token in ("--port 8081", "--port=8081", "-p 8081", "-p=8081")):
                    continue
                running_exe = Path(os.readlink(entry / "exe"))
            except OSError:
                continue
            if running_exe.name == "llama-server":
                candidates.append(running_exe)
        found = []
        seen = set()
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = candidate.resolve()
                if str(resolved) not in seen:
                    found.append(resolved)
                    seen.add(str(resolved))
        return found

    def llama_server_executable(self) -> Path | None:
        """Return the first candidate for callers that need a simple readiness check."""
        return next(iter(self.llama_server_executables()), None)

    def ollama_local_models(self) -> list[dict]:
        """Read bounded Ollama manifest names so installed models remain browsable offline.

        The default Ollama model store and an explicit OLLAMA_MODELS path are checked
        without walking outside those roots. These are installation facts only; the
        runtime API must still confirm a model before loading it.
        """
        model_roots = self._ollama_model_roots()
        models: dict[str, dict] = {}
        count = 0
        for model_root in model_roots:
            manifest_root = model_root / "manifests"
            registries = _bounded_children(manifest_root, directories=True, limit=256)[:16]
            for registry in registries:
                namespaces = _bounded_children(registry, directories=True, limit=128)
                for namespace in namespaces:
                    model_dirs = _bounded_children(namespace, directories=True, limit=256)
                    for model_dir in model_dirs:
                        tags = _bounded_children(model_dir, directories=False, limit=256)
                        for tag in tags:
                            count += 1
                            if count > 1024:
                                break
                            try:
                                if tag.stat().st_size > 256 * 1024:
                                    continue
                                manifest = json.loads(tag.read_text(encoding="utf-8"))
                            except (OSError, UnicodeError, json.JSONDecodeError):
                                continue
                            if not isinstance(manifest, dict):
                                continue
                            config = manifest.get("config")
                            layers = manifest.get("layers")
                            if manifest.get("schemaVersion") != 2 or not isinstance(config, dict) or not isinstance(layers, list):
                                continue
                            layer_sizes = [
                                layer.get("size") for layer in layers
                                if isinstance(layer, dict) and isinstance(layer.get("size"), int)
                                and re.fullmatch(r"sha256:[0-9a-fA-F]{64}", str(layer.get("digest", "")))
                            ]
                            config_size = config.get("size")
                            if len(layer_sizes) != len(layers) or not isinstance(config_size, int):
                                continue
                            model_name = model_dir.name if namespace.name == "library" else f"{namespace.name}/{model_dir.name}"
                            model_id = f"{model_name}:{tag.name}"
                            config_digest = str(config.get("digest", ""))
                            digest_type, _, digest_hex = config_digest.partition(":")
                            config_blob = model_root / "blobs" / f"sha256-{digest_hex}" if digest_type == "sha256" and re.fullmatch(r"[0-9a-fA-F]{64}", digest_hex) else None
                            layer_details = []
                            for layer in layers[:128]:
                                digest = str(layer.get("digest", ""))
                                blob_name = f"sha256-{digest.partition(':')[2]}"
                                blob_path = model_root / "blobs" / blob_name
                                layer_details.append({
                                    "media_type": str(layer.get("mediaType", "")),
                                    "digest": digest,
                                    "size_bytes": int(layer["size"]),
                                    "blob_path": str(blob_path),
                                    "present": blob_path.is_file(),
                                })
                            models.setdefault(model_id, {
                                "name": model_id,
                                "manifest": str(tag),
                                "size_bytes": config_size + sum(layer_sizes),
                                "manifest_format": str(manifest.get("format", "")),
                                "config_digest": config_digest,
                                "config_blob": str(config_blob) if config_blob else "",
                                "config_size": config_size,
                                "layers": layer_details,
                                "layers_omitted": max(0, len(layers) - len(layer_details)),
                                "source": "Verified Ollama local manifest; model availability still requires runtime API confirmation",
                            })
                        if count > 1024:
                            break
                    if count > 1024:
                        break
                if count > 1024:
                    break
            if count > 1024:
                break
        scan_limited = count > 1024
        for model in models.values():
            model["manifest_scan_limited"] = scan_limited
        return list(models.values())

    def _ollama_model_roots(self) -> list[Path]:
        """Resolve known user and systemd Ollama stores once without privileged reads."""
        if self._ollama_model_roots_cache is not None:
            return list(self._ollama_model_roots_cache)
        values: list[Path] = []
        service_home = ""
        service_env: dict[str, str] = {}
        service_user = ""
        systemctl = shutil.which("systemctl")
        if systemctl:
            try:
                result = subprocess.run(
                    [systemctl, "show", "ollama.service", "--property=User", "--property=Environment", "--no-pager"],
                    capture_output=True, text=True, timeout=1.5, check=False,
                )
                if result.returncode == 0:
                    for line in result.stdout.splitlines():
                        key, _, raw = line.partition("=")
                        if key == "User":
                            service_user = raw.strip()
                        elif key == "Environment":
                            try:
                                for assignment in shlex.split(raw):
                                    name, separator, value = assignment.partition("=")
                                    if separator:
                                        service_env[name] = value
                            except ValueError:
                                continue
            except (OSError, subprocess.TimeoutExpired):
                pass
        # systemctl may be unavailable inside a restricted desktop launch. The
        # unit and its direct drop-ins are still readable as ordinary files, so
        # consult only the standard Ollama unit paths rather than guessing folders.
        unit_files = [
            Path("/etc/systemd/system/ollama.service"),
            Path("/run/systemd/system/ollama.service"),
            Path("/usr/local/lib/systemd/system/ollama.service"),
            Path("/usr/lib/systemd/system/ollama.service"),
            Path("/lib/systemd/system/ollama.service"),
        ]
        dropin_dirs = [
            Path("/etc/systemd/system/ollama.service.d"),
            Path("/run/systemd/system/ollama.service.d"),
            Path("/usr/local/lib/systemd/system/ollama.service.d"),
            Path("/usr/lib/systemd/system/ollama.service.d"),
            Path("/lib/systemd/system/ollama.service.d"),
        ]
        config_files = [path for path in unit_files if path.is_file()]
        for directory in dropin_dirs:
            config_files.extend(path for path in _bounded_children(directory, directories=False, limit=64)
                                if path.suffix == ".conf")
        in_service_section = False
        for config_file in config_files:
            try:
                if config_file.stat().st_size > 1024 * 1024:
                    continue
                lines = config_file.read_text(errors="replace").splitlines()
            except OSError:
                continue
            in_service_section = False
            for line in lines:
                line = line.strip()
                if not line or line.startswith(("#", ";")):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    in_service_section = line == "[Service]"
                    continue
                if not in_service_section or "=" not in line:
                    continue
                key, raw = (part.strip() for part in line.split("=", 1))
                if key == "User":
                    service_user = raw
                elif key == "Environment":
                    try:
                        assignments = shlex.split(raw)
                    except ValueError:
                        continue
                    for assignment in assignments:
                        name, separator, value = assignment.partition("=")
                        if separator:
                            service_env[name] = value
        service_home = service_env.get("HOME", "")
        if not service_home and service_user:
            try:
                service_home = pwd.getpwnam(service_user).pw_dir
            except KeyError:
                pass
        configured_roots = [os.environ.get("OLLAMA_MODELS", ""), service_env.get("OLLAMA_MODELS", "")]
        for configured in configured_roots:
            if configured.strip():
                expanded = configured.strip().replace("~", service_home, 1) if configured.strip().startswith("~") and service_home else configured.strip()
                values.append(Path(expanded).expanduser())
        for home in (service_home, str(Path.home())):
            if home:
                values.append(Path(home).expanduser() / ".ollama" / "models")
        unique = []
        seen = set()
        for path in values:
            normalized = str(path)
            if normalized not in seen:
                seen.add(normalized)
                unique.append(path)
        self._ollama_model_roots_cache = unique
        return list(unique)

    def start_llama_server_for_model(self, model_path: str, executable_path: str = "", alias: str = "",
                                     extra_args: list[str] | None = None) -> tuple[bool, str]:
        """Start a managed llama-server for one exact local GGUF artifact."""
        path = Path(model_path).expanduser()
        try:
            resolved_model = path.resolve(strict=True)
        except OSError:
            resolved_model = path
        if not path.is_file() or ".gguf" not in {path.suffix.lower(), resolved_model.suffix.lower()}:
            return False, "llama.cpp direct loading requires an existing .gguf file."
        if self._service_state(self._spec("bonsai")).startswith("Running"):
            return False, "The llama.cpp endpoint is already running; resolve its current runtime before loading another artifact."
        executable = Path(executable_path).expanduser() if executable_path else self.llama_server_executable()
        if executable and (not executable.is_file() or not os.access(executable, os.X_OK)):
            return False, f"Selected llama-server executable is unavailable or not executable: {executable}"
        if executable is None:
            launcher = Path(self._path_for("bonsai")).expanduser() / "scripts" / "start_llama_server.sh"
            if launcher.is_file():
                return False, (
                    f"Bonsai launcher found at {launcher}, but no directly executable llama-server was found. "
                    "Locate the built llama-server executable in Software → Optimization and rescan; "
                    "the launcher script alone cannot be used to load a selected GGUF."
                )
            return False, (
                "No executable llama-server was found. Configure the Bonsai project folder on Services, "
                "then locate a built llama-server executable in Software → Optimization and rescan."
            )
        validated_args: list[str] = []
        extra_args = list(extra_args or [])
        index = 0
        while index < len(extra_args):
            option = extra_args[index]
            if option != "--mmproj" or index + 1 >= len(extra_args):
                return False, f"Unsupported launch-plan argument for llama-server: {option}"
            companion = Path(extra_args[index + 1]).expanduser()
            try:
                companion = companion.resolve(strict=True)
            except OSError:
                return False, f"Required projector companion is unavailable: {extra_args[index + 1]}"
            if not companion.is_file() or companion.suffix.lower() != ".gguf":
                return False, f"Required projector companion is not an existing GGUF file: {companion}"
            validated_args.extend(["--mmproj", str(companion)])
            index += 2
        self._launch_process(
            "bonsai",
            str(executable),
            ["--model", str(resolved_model), "--alias", alias or path.stem, "--host", "127.0.0.1", "--port", "8081", *validated_args],
            str(executable.parent),
        )
        return True, f"Started managed llama-server with exact artifact {resolved_model}."

    def runtime_states(self, refresh: bool = False) -> list[dict]:
        """Return the current structured state for all configured catalog services."""
        return [self.runtime_state(spec["id"], refresh=refresh) for spec in SERVICE_CATALOG]

    def benchmark_server_candidates(self) -> list[dict]:
        """Return ready local OpenAI-compatible services and their advertised model IDs."""
        candidates: list[dict[str, str]] = []
        for spec in SERVICE_CATALOG:
            chat_url = spec.get("chat_url")
            if not chat_url or not spec.get("url") or not self._url_ready(spec["url"]):
                continue
            models_url = spec.get("models_url") or chat_url.rsplit("/", 1)[0] + "/models"
            try:
                with urlopen(models_url, timeout=0.8) as response:
                    payload = json.load(response)
            except (OSError, URLError, TimeoutError, json.JSONDecodeError, TypeError):
                continue
            if spec["id"] == "ollama":
                models = payload.get("models", []) if isinstance(payload, dict) else []
                model_ids = [str(item.get("name") or item.get("model")) for item in models if isinstance(item, dict) and (item.get("name") or item.get("model"))]
            else:
                models = payload.get("data", []) if isinstance(payload, dict) else []
                model_ids = [str(item["id"]) for item in models if isinstance(item, dict) and item.get("id")]
            if not model_ids:
                continue
            candidates.append({
                "service_id": spec["id"],
                "service": spec["name"],
                "url": chat_url,
                "models_endpoint": models_url,
                "protocol": "ollama-chat" if spec["id"] == "ollama" else "openai-chat-completions",
                "model_id": model_ids[0] if len(model_ids) == 1 else "",
                "model_ids": ", ".join(model_ids),
                "models": model_ids,
            })
        return candidates

    def refresh_status(self) -> None:
        for spec in SERVICE_CATALOG:
            snapshot = self.runtime_state(spec["id"], refresh=True)
            self._update_service_card(spec, snapshot)

    def _update_service_card(self, spec: dict, snapshot: dict) -> None:
        status = snapshot["state"]
        self._status_labels[spec["id"]].setText(status)
        model_groups = []
        if snapshot["loaded_models"]:
            model_groups.append("Loaded: " + ", ".join(snapshot["loaded_models"]))
        elif snapshot["served_models"]:
            model_groups.append("Served by runtime: " + ", ".join(snapshot["served_models"]))
        if snapshot["available_models"]:
            model_groups.append("Available locally: " + ", ".join(snapshot["available_models"]))
        model_text = " · ".join(model_groups) if model_groups else snapshot["model_state_source"]
        runtime_text = f"Endpoint: {snapshot['endpoint'] or 'not exposed'} · {model_text}"
        self._runtime_labels[spec["id"]].setText(runtime_text)
        self._runtime_labels[spec["id"]].setToolTip(
            f"Source: {snapshot['source']}\nModel-state source: {snapshot['model_state_source']}"
        )
        if status.startswith("Running"):
            color = "#58e39a"
            light_hint = "Running"
        elif status.startswith("Starting"):
            color = "#f3b466"
            light_hint = "Starting"
        elif status.startswith(("Stopped", "Installed")):
            color = "#626e72"
            light_hint = "Stopped"
        else:
            color = "#e5a54e"
            light_hint = "Needs setup or detection"
        light = self._status_lights[spec["id"]]
        light.setStyleSheet(f"color: {color}; font-size: 15pt;")
        light.setToolTip(light_hint)
        start, stop = self._action_buttons[spec["id"]]
        start.setEnabled(not status.startswith("Running") and not status.startswith("Starting"))
        stop.setEnabled(status.startswith("Running") or status.startswith("Starting"))

    def _launch_process(self, service_id: str, program: str, args: list[str], cwd: str, env: dict[str, str] | None = None) -> None:
        process = QProcess(self)
        process.setWorkingDirectory(cwd)
        if env:
            environment = QProcessEnvironment.systemEnvironment()
            for key, value in env.items():
                environment.insert(key, value)
            process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(
            lambda sid=service_id, proc=process: self._read_output(sid, proc, False)
        )
        process.readyReadStandardError.connect(
            lambda sid=service_id, proc=process: self._read_output(sid, proc, True)
        )
        process.finished.connect(
            lambda code, _status, sid=service_id: self._process_finished(sid, code)
        )
        process.errorOccurred.connect(
            lambda error, proc=process, sid=service_id: self._log(
                f"{self._spec(sid)['name']} process error ({error}): {proc.errorString()}"
            )
        )
        self._processes[service_id] = process
        self._log(f"Starting {self._spec(service_id)['name']}: {program} {' '.join(args)}")
        process.start(program, args)
        self.refresh_status()

    def _read_output(self, service_id: str, process: QProcess, is_error: bool) -> None:
        data = process.readAllStandardError() if is_error else process.readAllStandardOutput()
        for line in bytes(data).decode(errors="replace").splitlines():
            self._log(f"[{self._spec(service_id)['name']}] {line}")
            self.runtime_output.emit(service_id, line, is_error)
            if self.runtime_controller is not None:
                self.runtime_controller.runtime_output.emit(service_id, line, is_error)

    def _process_finished(self, service_id: str, code: int) -> None:
        self._log(f"{self._spec(service_id)['name']} process exited with code {code}.")
        self.refresh_status()

    def start_service(self, service_id: str) -> bool:
        spec = self._spec(service_id)
        state = self._service_state(spec)
        if state.startswith("Running") or state.startswith("Starting"):
            self._log(f"{spec['name']} is already running; reusing the existing service.")
            return True
        path = Path(self._path_for(service_id)).expanduser()
        kind = spec["kind"]

        if kind in {"systemd", "user-systemd"}:
            if kind == "systemd":
                auth = shutil.which("pkexec")
                if not auth:
                    self._log("Cannot start Ollama: pkexec is unavailable for system-service authorization.")
                    return False
                self._launch_process(service_id, auth, ["systemctl", "start", spec["unit"]], str(Path.home()))
            else:
                self._launch_process(service_id, "systemctl", ["--user", "start", spec["unit"]], str(Path.home()))
            return True
        if kind == "docker":
            if not path.is_file():
                self._log(f"Docker executable not found: {path}")
                return False
            self._launch_process(service_id, str(path), ["start", spec["container"]], str(Path.home()))
            return True
        if service_id == "comfyui":
            python = path / ".venv" / "bin" / "python"
            if not python.is_file() or not (path / "main.py").is_file():
                self._log(f"ComfyUI is not configured at {path}; use Browse to select its installation folder.")
                return False
            self._launch_process(service_id, str(python), ["main.py", "--listen", "127.0.0.1", "--port", "8188"], str(path))
            return True
        if service_id == "bonsai":
            launcher = path / "scripts" / "start_llama_server.sh"
            if not launcher.is_file():
                self._log(f"Bonsai launcher not found at {launcher}; use Browse to select Bonsai-demo.")
                return False
            env = {
                "PORT": "8081",
                "BONSAI_CTX": "65536",
                "BONSAI_MMPROJ_CPU": "1",
                "LD_LIBRARY_PATH": "/usr/local/lib/ollama/cuda_v12",
            }
            if not os.access(launcher, os.X_OK):
                self._log(f"Bonsai launcher is not executable: {launcher}")
                return False
            self._launch_process(service_id, str(launcher), ["--alias", "bonsai2-27b"], str(path), env)
            return True
        if service_id == "a1111":
            launcher = path / "webui.sh"
            if not launcher.is_file():
                self._log(f"A1111 webui.sh not found under {path}; use Browse to select its installation folder.")
                return False
            self._launch_process(service_id, "/bin/bash", [str(launcher)], str(path), {"COMMANDLINE_ARGS": "--listen --port 7860"})
            return True
        if service_id == "hermes":
            if not path.is_file() or not os.access(path, os.X_OK):
                self._log(f"Hermes executable not found or not executable: {path}")
                return False
            terminal = shutil.which("x-terminal-emulator")
            if not terminal:
                self._log("No graphical terminal emulator was found for the interactive Hermes client.")
                return False
            self._launch_process(service_id, terminal, ["-e", str(path)], str(Path.home()))
            return True
        return False

    def stop_service(self, service_id: str) -> None:
        spec = self._spec(service_id)
        kind = spec["kind"]
        if kind == "systemd":
            if not self._service_state(spec).startswith("Running"):
                self._log(f"{spec['name']} is already stopped.")
                return
            auth = shutil.which("pkexec")
            if not auth:
                self._log("Cannot stop Ollama: pkexec is unavailable for system-service authorization.")
                return
            self._launch_process(service_id, auth, ["systemctl", "stop", spec["unit"]], str(Path.home()))
            return
        if kind == "user-systemd":
            if not self._service_state(spec).startswith("Running"):
                self._log(f"{spec['name']} is already stopped.")
                return
            self._launch_process(service_id, "systemctl", ["--user", "stop", spec["unit"]], str(Path.home()))
            return
        if kind == "docker":
            if not self._service_state(spec).startswith("Running"):
                self._log(f"{spec['name']} is already stopped or unavailable.")
                return
            path = Path(self._path_for(service_id)).expanduser()
            if path.is_file():
                self._launch_process(service_id, str(path), ["stop", spec["container"]], str(Path.home()))
            else:
                self._log(f"Docker executable not found: {path}")
            return

        pids = self._matching_processes(service_id)
        process = self._processes.get(service_id)
        # Managed children use QProcess; separately discovered matching processes get a graceful signal.
        if process and process.state() != QProcess.ProcessState.NotRunning:
            self._log(f"Sending terminate to {spec['name']} started by Model Cleaver.")
            process.terminate()
            QTimer.singleShot(5000, lambda proc=process: proc.kill() if proc.state() != QProcess.ProcessState.NotRunning else None)
        if not pids and (not process or process.state() == QProcess.ProcessState.NotRunning):
            self._log(f"No managed {spec['name']} process was found to stop.")
            self.refresh_status()
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
                self._log(f"Sent graceful stop to {spec['name']} process {pid}.")
            except OSError as exc:
                self._log(f"Could not stop {spec['name']} process {pid}: {exc}")
        self.refresh_status()

    def _matching_processes(self, service_id: str) -> list[int]:
        spec = self._spec(service_id)
        root = Path(self._path_for(service_id)).expanduser()
        matches: list[int] = []
        try:
            proc_entries = Path("/proc").iterdir()
        except OSError:
            return matches
        for entry in proc_entries:
            if not entry.name.isdigit():
                continue
            try:
                args = (entry / "cmdline").read_bytes().decode(errors="replace").replace("\0", " ")
            except OSError:
                continue
            try:
                process_name = (entry / "comm").read_text(errors="replace").strip()
            except OSError:
                process_name = ""
            if service_id == "hermes":
                matched = str(root) in args or ".hermes/hermes-agent" in args
            elif service_id == "comfyui":
                matched = str(root) in args and "main.py" in args
            elif service_id == "bonsai":
                matched = (
                    (str(root) in args and ("llama-server" in args or "start_llama_server.sh" in args))
                    or (process_name == "llama-server" and any(token in args for token in ("--port 8081", "--port=8081", "-p 8081", "-p=8081")))
                )
            elif service_id == "a1111":
                matched = str(root) in args and ("launch.py" in args or "webui.sh" in args)
            else:
                matched = False
            if matched:
                matches.append(int(entry.name))
        return matches

    def stop_all_services(self) -> None:
        # Restrict bulk stop to the catalog entries named in the confirmation dialog.
        answer = QMessageBox.question(
            self,
            "Stop local AI services?",
            "This stops the configured AI services: Hermes, ComfyUI, Bonsai llama.cpp, OpenClaw, Open WebUI, Ollama, and A1111 when running.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for service_id in ("hermes", "comfyui", "bonsai", "openclaw", "openwebui", "ollama", "a1111"):
            self.stop_service(service_id)

    def _log(self, message: str) -> None:
        if self._log_message:
            self._log_message(message)
