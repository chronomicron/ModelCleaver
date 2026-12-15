"""Prepare and launch standalone speed/quality evaluators from the Benchmarks page.

Speed measurements are owned by the Qt-independent ``mc-speed`` CLI; this widget
writes its config, runs it asynchronously, validates its JSON result, and keeps each
run's raw output inspectable. Saved endpoint responses can be scored through the
Qt-independent ``mc-quality`` CLI without another model request. Existing fixed-task
checks still use their current runner. The page also reads a bounded, read-only
family history from app-managed run folders; it does not infer model ancestry.
Nothing here downloads models or changes weights. GPU selection comes from the
Hardware page.
Entry point: `BenchmarksPage`; instantiated by `MainWindow` and supplied selected GPU IDs and service candidates.
Version history: see Git history for this file."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import shutil
import statistics
import sys
from threading import Event
import uuid

from PySide6.QtCore import QObject, QRunnable, QProcess, QProcessEnvironment, QStandardPaths, QThreadPool, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.profile import AppProfile
from model_cleaver.benchmark_history import (
    format_snapshot_details,
    managed_regular_file,
    managed_run_records,
    scan_history,
    validate_run_report_binding,
)
from model_cleaver.tools.benchmarks.quality_evaluator import (
    _response_records,
    _validate_manifest,
    _validate_quality_result,
    _validate_speed_identity,
)


MAX_QUALITY_SPEED_RESULT_BYTES = 8 * 1024 * 1024
MAX_QUALITY_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_SPEED_HISTORY_SCAN_DIRS = 100
MAX_SPEED_RESULT_BYTES = 8 * 1024 * 1024
VALID_SPEED_RESULT_STATUSES = frozenset({
    "completed", "partial_failed", "preflight_failed", "model_not_ready",
    "identity_changed", "identity_end_unavailable", "running", "interrupted",
})


def _signal_evaluator_tree(process: QProcess, isolated_session: bool, force: bool = False) -> None:
    """Signal only the QProcess-owned session, never a configured API service."""
    sig = getattr(signal, "SIGKILL", None) if force else getattr(signal, "SIGTERM", None)
    if sig is None:
        process.kill() if force else process.terminate()
        return
    pid = int(process.processId() if hasattr(process, "processId") else process.pid)
    if os.name == "posix" and isolated_session and pid > 0:
        try:
            os.killpg(pid, sig)
            return
        except ProcessLookupError:
            return
        except OSError:
            # Keep cancellation usable if the platform denies group signalling;
            # the evaluator itself still owns and cleans its llama-bench child.
            pass
    process.kill() if force else process.terminate()


def _configure_evaluator_session(process: QProcess) -> bool:
    """Put a GUI-launched evaluator in its own POSIX session for safe tree cleanup."""
    parameters_type = getattr(QProcess, "UnixProcessParameters", None)
    process_flags = getattr(QProcess, "UnixProcessFlag", None)
    if os.name != "posix" or parameters_type is None or process_flags is None or not hasattr(process, "setUnixProcessParameters"):
        return False
    try:
        parameters = parameters_type()
        parameters.flags = parameters.flags | process_flags.CreateNewSession
        process.setUnixProcessParameters(parameters)
        return True
    except (AttributeError, TypeError, RuntimeError):
        return False


def _cpu_thermal_throttle_counters() -> dict[str, int]:
    """Read Linux's explicit CPU thermal-throttle event counters when exposed."""
    counters: dict[str, int] = {}
    root = Path("/sys/devices/system/cpu")
    try:
        paths = list(root.glob("cpu[0-9]*/thermal_throttle/*_throttle_count"))
    except OSError:
        return counters
    for path in paths:
        if path.name not in {"core_throttle_count", "package_throttle_count"}:
            continue
        try:
            value = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
        if value >= 0:
            counters[str(path)] = value
    return counters


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_bounded_json(path: Path, limit: int, label: str) -> tuple[dict, bytes]:
    """Read one local report/config with a hard size cap before JSON decoding."""
    with path.open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{label} exceeds the {limit // (1024 * 1024)} MiB UI review limit")
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value, raw


def _quality_candidates_from_history(snapshots: list[dict]) -> list[dict]:
    """Prepare selector rows from already-validated history snapshots.

    Full manifest/source validation still runs when a user selects an entry.
    This inexpensive filter keeps obviously incomplete captures out of the
    selector without rescanning the history root or rereading their reports.
    """
    candidates: list[dict] = []
    for snapshot in snapshots:
        if (
            snapshot.get("kind") != "Speed"
            or snapshot.get("status") != "completed"
            or snapshot.get("wrapper_status") != "completed"
            or snapshot.get("evaluator_status") != "completed"
            or snapshot.get("mode") != "endpoint"
        ):
            continue
        report = snapshot.get("report")
        capture = report.get("response_capture") if isinstance(report, dict) else None
        rows = capture.get("records") if isinstance(capture, dict) else None
        if not isinstance(rows, list) or len(rows) != 10 or capture.get("status") != "completed":
            continue
        ids: set[str] = set()
        complete = True
        for row in rows:
            if not isinstance(row, dict):
                complete = False
                break
            item_id = row.get("item_id", row.get("id"))
            answer = row.get("response_text")
            digest = row.get("response_sha256")
            if (
                not isinstance(item_id, str) or not item_id or item_id in ids
                or row.get("status") != "completed" or row.get("outcome") != "completed"
                or not isinstance(answer, str) or not answer.strip()
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
                or hashlib.sha256(answer.encode("utf-8")).hexdigest() != digest.lower()
            ):
                complete = False
                break
            ids.add(item_id)
        if not complete:
            continue
        model_id = snapshot.get("model_id")
        service = snapshot.get("service")
        result_path = snapshot.get("result_path")
        record_path = snapshot.get("run_record_path")
        if not all(isinstance(value, str) and value and value != "Unavailable" for value in (model_id, result_path, record_path)):
            continue
        if not isinstance(service, str) or not service or service == "Unavailable":
            service = "local endpoint"
        folder = Path(snapshot.get("run_folder", "")).name or "run"
        candidates.append({
            "path": result_path,
            "speed_run_id": snapshot.get("run_id"),
            "folder_id": folder,
            "record_path": record_path,
            "service": service,
            "model_id": model_id,
            "label": f"{service} · {model_id} · {folder}",
        })
    return candidates


class _HistoryRefreshSignals(QObject):
    completed = Signal(int, object, object, object)


class _HistoryRefreshWorker(QRunnable):
    """Read timeline and Quality choices off the GUI thread from one scan."""

    def __init__(self, generation: int, root: Path, cancel_event: Event) -> None:
        super().__init__()
        self.generation = generation
        self.root = root
        self.cancel_event = cancel_event
        self.signals = _HistoryRefreshSignals()

    def run(self) -> None:
        try:
            records = managed_run_records(self.root, MAX_SPEED_HISTORY_SCAN_DIRS, self.cancel_event)
            if self.cancel_event.is_set():
                self.signals.completed.emit(self.generation, [], [], "cancelled")
                return
            snapshots = scan_history(self.root, records=records, cancel_event=self.cancel_event)
            if self.cancel_event.is_set():
                self.signals.completed.emit(self.generation, [], [], "cancelled")
                return
            candidates = _quality_candidates_from_history(snapshots)
            self.signals.completed.emit(self.generation, candidates, snapshots, None)
        except Exception as exc:
            self.signals.completed.emit(self.generation, [], [], f"{type(exc).__name__}: {exc}")


class BenchmarksPage(QWidget):
    """Launches standalone speed and saved-response quality runs from the GUI."""

    profile_save_requested = Signal()

    def __init__(self, profile: AppProfile, log_message, activity_started, activity_finished, selected_gpu_uuids, server_candidates=None, warning_message=None, info_message=None) -> None:
        super().__init__()
        self.profile = profile
        self._log_message = log_message
        self._warning_message = warning_message or log_message
        self._info_message = info_message or log_message
        self._activity_started = activity_started
        self._activity_finished = activity_finished
        self._selected_gpu_uuids = selected_gpu_uuids
        self._server_candidates = server_candidates
        self._auto_server_url = ""
        self._server_url_manually_edited = False
        self._process: QProcess | None = None
        self._record_path: Path | None = None
        self._log_path: Path | None = None
        self._record: dict = {}
        self._stream_buffers = {False: "", True: ""}
        self._speed_config_path: Path | None = None
        self._speed_result_path: Path | None = None
        self._speed_config_sha256 = ""
        self._latest_run_dir: Path | None = None
        self._quality_config_path: Path | None = None
        self._quality_result_path: Path | None = None
        self._latest_quality_run_dir: Path | None = None
        self._quality_config_sha256 = ""
        self._quality_source_data: dict | None = None
        self._history_snapshots: list[dict] = []
        self._selected_history_snapshot: dict | None = None
        self._history_refresh_generation = 0
        self._history_cancel_event: Event | None = None
        self._history_workers: dict[int, _HistoryRefreshWorker] = {}
        self._history_preferred_family_key = ""
        self._history_preferred_quality_path = ""
        self._activity_label = ""
        self._stop_requested = False
        self._cancel_disposition: str | None = None
        self._process_session_isolated = False
        self._cpu_throttle_timer = QTimer(self)
        self._cpu_throttle_timer.setInterval(2000)
        self._cpu_throttle_timer.timeout.connect(self._sample_cpu_thermal_throttle)
        self._cpu_throttle_previous: dict[str, int] = {}
        self._cpu_throttle_increase_samples = 0
        self._cpu_throttle_clear_samples = 0
        self._cpu_throttle_warning_active = False
        self._cpu_throttle_unavailable_reported = False

        settings = profile.extra_settings.get("benchmark_settings", {})
        if not isinstance(settings, dict):
            settings = {}
        self._preferred_quality_speed_path = str(settings.get("quality_speed_result_path", ""))
        self._preferred_speed_endpoint_service_id = str(settings.get("speed_endpoint_service_id", ""))
        self._preferred_speed_endpoint_model_id = str(settings.get("speed_endpoint_model_id", ""))

        outer_layout = QVBoxLayout(self)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(12)
        intro = QLabel(
            "Run speed measurements on a local GGUF with llama-bench, or run the fixed task checks against an already-running local server. "
            "Each run saves its exact command/settings, output log, and JSON record. No model files are changed."
        )
        intro.setWordWrap(True)
        page_header = QHBoxLayout()
        page_header.addWidget(intro, 1)
        self.detect_server_button = QPushButton("Detect current running model")
        self.detect_server_button.setObjectName("startButton")
        self.detect_server_button.setToolTip("Find the active model service and fill in its benchmark endpoint and model ID.")
        self.detect_server_button.clicked.connect(self.detect_active_server)
        page_header.addWidget(self.detect_server_button, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(page_header)
        self.server_detection_label = QLabel("Press Detect current running model to find a ready service.")
        self.server_detection_label.setWordWrap(True)
        layout.addWidget(self.server_detection_label)

        speed_box = QGroupBox("Speed benchmark · llama-bench")
        speed_layout = QVBoxLayout(speed_box)
        speed_form = QFormLayout()
        speed_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        binary_row = QHBoxLayout()
        self.llama_bench_path = QLineEdit(str(settings.get("llama_bench_path") or shutil.which("llama-bench") or ""))
        self.llama_bench_path.setPlaceholderText("Path to llama-bench")
        browse_binary = QPushButton("Browse…")
        browse_binary.clicked.connect(self._browse_binary)
        binary_row.addWidget(self.llama_bench_path, 1)
        binary_row.addWidget(browse_binary)
        speed_form.addRow("llama-bench executable", binary_row)

        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_combo.setMinimumContentsLength(38)
        refresh_models = QPushButton("Refresh list")
        refresh_models.clicked.connect(self.refresh_models)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(refresh_models)
        speed_form.addRow("GGUF model", model_row)

        self.speed_endpoint_combo = QComboBox()
        self.speed_endpoint_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.speed_endpoint_combo.setMinimumContentsLength(44)
        self.speed_endpoint_combo.setToolTip("Only endpoints whose local service and exact model ID were detected as ready are listed.")
        speed_form.addRow("Verified ready endpoint model", self.speed_endpoint_combo)

        self.run_label = QComboBox()
        self.run_label.setEditable(True)
        self.run_label.addItems(["baseline", "candidate"])
        self.run_label.setCurrentText(str(settings.get("run_label", "baseline")))
        speed_form.addRow("Run label", self.run_label)

        numbers = QHBoxLayout()
        self.prompt_tokens = self._spin(1, 32768, self._setting_int(settings, "prompt_tokens", 512))
        self.output_tokens = self._spin(1, 8192, self._setting_int(settings, "output_tokens", 128))
        self.repeats = self._spin(1, 100, self._setting_int(settings, "repeats", 3))
        self.gpu_layers = self._spin(0, 999, self._setting_int(settings, "gpu_layers", 99))
        for label, widget in (("Prompt tokens", self.prompt_tokens), ("Generation tokens", self.output_tokens), ("Repeats", self.repeats), ("GPU layers", self.gpu_layers)):
            numbers.addWidget(QLabel(label))
            numbers.addWidget(widget)
        speed_form.addRow("Workload", numbers)

        placement_row = QHBoxLayout()
        self.cuda_devices = QLineEdit(str(settings.get("cuda_devices", os.environ.get("CUDA_VISIBLE_DEVICES", ""))))
        self.cuda_devices.setPlaceholderText("blank = Hardware tab selection; e.g. 0,1, 1,0, or GPU UUIDs")
        self.tensor_split = QLineEdit(str(settings.get("tensor_split", "")))
        self.tensor_split.setPlaceholderText("optional ratios, e.g. 1,1")
        placement_row.addWidget(QLabel("CUDA devices"))
        placement_row.addWidget(self.cuda_devices, 1)
        placement_row.addWidget(QLabel("Layer split ratios"))
        placement_row.addWidget(self.tensor_split, 1)
        speed_form.addRow("Placement", placement_row)
        speed_layout.addLayout(speed_form)

        speed_note = QLabel(
            "The device list controls CUDA_VISIBLE_DEVICES for this process; a blank list uses GPUs selected on the Hardware tab, or all runtime-visible GPUs if none are selected. "
            "Split ratios follow that visible order. Verify actual placement in the saved output."
        )
        speed_note.setWordWrap(True)
        speed_layout.addWidget(speed_note)
        self.run_speed_button = QPushButton("Run speed benchmark")
        self.run_speed_button.setObjectName("startButton")
        self.run_speed_button.clicked.connect(self.run_speed_benchmark)
        speed_layout.addWidget(self.run_speed_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.run_endpoint_speed_button = QPushButton("Capture 10-question endpoint pilot")
        self.run_endpoint_speed_button.clicked.connect(self.run_endpoint_speed_capture)
        self.run_endpoint_speed_button.setToolTip("Uses mc-speed against an already-ready local endpoint and saves the same responses for offline quality scoring.")
        speed_layout.addWidget(self.run_endpoint_speed_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.speed_result_label = QLabel("No mc-speed report loaded in this session.")
        self.speed_result_label.setWordWrap(True)
        speed_layout.addWidget(self.speed_result_label)
        self.open_speed_run_button = QPushButton("Open speed run history folder")
        self.open_speed_run_button.setEnabled(False)
        self.open_speed_run_button.clicked.connect(self._open_latest_speed_run)
        speed_layout.addWidget(self.open_speed_run_button, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(speed_box)

        quality_pilot_box = QGroupBox("Quality pilot · score saved speed responses")
        quality_pilot_layout = QVBoxLayout(quality_pilot_box)
        source_row = QHBoxLayout()
        self.quality_source_combo = QComboBox()
        self.quality_source_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.quality_source_combo.setMinimumContentsLength(52)
        self.quality_source_combo.currentIndexChanged.connect(self._show_quality_source)
        self.refresh_quality_sources_button = QPushButton("Refresh")
        self.refresh_quality_sources_button.clicked.connect(self.refresh_quality_sources)
        source_row.addWidget(self.quality_source_combo, 1)
        source_row.addWidget(self.refresh_quality_sources_button)
        quality_pilot_layout.addLayout(source_row)
        self.quality_source_label = QLabel("Choose a completed ten-response mc-speed endpoint pilot. Scoring uses saved answers and sends no model requests.")
        self.quality_source_label.setWordWrap(True)
        quality_pilot_layout.addWidget(self.quality_source_label)
        self.run_quality_score_button = QPushButton("Score saved responses")
        self.run_quality_score_button.setObjectName("startButton")
        self.run_quality_score_button.clicked.connect(self.score_saved_speed_responses)
        self.run_quality_score_button.setEnabled(False)
        quality_pilot_layout.addWidget(self.run_quality_score_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.quality_result_label = QLabel("No saved-response quality report loaded in this session.")
        self.quality_result_label.setWordWrap(True)
        quality_pilot_layout.addWidget(self.quality_result_label)
        self.open_quality_run_button = QPushButton("Open latest Quality run folder")
        self.open_quality_run_button.setEnabled(False)
        self.open_quality_run_button.clicked.connect(self._open_latest_quality_run)
        quality_pilot_layout.addWidget(self.open_quality_run_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.quality_items_tree = QTreeWidget()
        self.quality_items_tree.setColumnCount(3)
        self.quality_items_tree.setHeaderLabels(["Pilot item", "Result", "Checks / review"])
        self.quality_items_tree.setRootIsDecorated(False)
        self.quality_items_tree.setAlternatingRowColors(True)
        self.quality_items_tree.setMaximumHeight(210)
        quality_pilot_layout.addWidget(self.quality_items_tree)
        layout.addWidget(quality_pilot_box)

        history_box = QGroupBox("Model family benchmark history")
        history_layout = QVBoxLayout(history_box)
        history_toolbar = QHBoxLayout()
        self.history_family_combo = QComboBox()
        self.history_family_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.history_family_combo.setMinimumContentsLength(36)
        self.history_family_combo.currentIndexChanged.connect(self._show_family_history)
        self.refresh_history_button = QPushButton("Refresh history")
        self.refresh_history_button.clicked.connect(self.refresh_family_history)
        history_toolbar.addWidget(QLabel("Saved family / exact identity"))
        history_toolbar.addWidget(self.history_family_combo, 1)
        history_toolbar.addWidget(self.refresh_history_button)
        history_layout.addLayout(history_toolbar)
        self.history_note = QLabel("History groups by saved family label. When family metadata is missing, only the same exact runtime ID, artifact path, or digest can be linked; chronological order does not establish ancestry.")
        self.history_note.setWordWrap(True)
        history_layout.addWidget(self.history_note)
        self.history_tree = QTreeWidget()
        self.history_tree.setColumnCount(9)
        self.history_tree.setHeaderLabels(["Timestamp", "Type", "Model / variant", "Artifact / size", "Parameters", "Format", "Quantization", "Status", "Headline metric"])
        self.history_tree.setAlternatingRowColors(True)
        self.history_tree.setRootIsDecorated(False)
        self.history_tree.setMinimumHeight(180)
        self.history_tree.setMaximumHeight(280)
        self.history_tree.itemSelectionChanged.connect(self._show_family_history_details)
        history_layout.addWidget(self.history_tree)
        self.history_details = QPlainTextEdit()
        self.history_details.setReadOnly(True)
        self.history_details.setPlaceholderText("Select a snapshot to inspect its exact identity, artifact, settings, linked reports, and run folder.")
        self.history_details.setMaximumHeight(220)
        history_layout.addWidget(self.history_details)
        history_actions = QHBoxLayout()
        self.open_history_folder_button = QPushButton("Open selected run folder")
        self.open_history_folder_button.setEnabled(False)
        self.open_history_folder_button.clicked.connect(self._open_history_folder)
        self.open_history_result_button = QPushButton("Open selected report")
        self.open_history_result_button.setEnabled(False)
        self.open_history_result_button.clicked.connect(self._open_history_result)
        history_actions.addStretch(1)
        history_actions.addWidget(self.open_history_folder_button)
        history_actions.addWidget(self.open_history_result_button)
        history_layout.addLayout(history_actions)
        layout.addWidget(history_box)

        quality_box = QGroupBox("Fixed task checks · active local model")
        quality_layout = QVBoxLayout(quality_box)
        quality_form = QFormLayout()
        self.server_url = QLineEdit(str(settings.get("server_url", "")))
        self.server_url.setPlaceholderText("Automatically detected from a ready service, or enter an endpoint")
        self.server_url.textEdited.connect(self._mark_server_url_manual)
        self.loaded_model_label = QLineEdit(str(settings.get("loaded_model_label", "Inkling-2-Mini baseline")))
        self.server_model_id = QLineEdit(str(settings.get("server_model_id", "")))
        self.server_model_id.setPlaceholderText("Filled from the server's /v1/models response")
        self._server_model_id_manually_edited = False
        self.server_model_id.textEdited.connect(self._mark_server_model_manual)
        self.quality_run_label = QLineEdit(str(settings.get("quality_run_label", "baseline")))
        self.quality_max_tokens = self._spin(1, 32768, self._setting_int(settings, "quality_max_tokens", 1024))
        quality_form.addRow("Chat completions URL", self.server_url)
        quality_form.addRow("Server model ID", self.server_model_id)
        quality_form.addRow("Result label", self.loaded_model_label)
        quality_form.addRow("Run label", self.quality_run_label)
        quality_form.addRow("Max response tokens", self.quality_max_tokens)
        quality_layout.addLayout(quality_form)
        quality_note = QLabel(
            "This sends the fixed task prompts to the model already loaded by the detected service. "
            "When a server exposes exactly one model ID, Model Cleaver selects it automatically. "
            "The code-generation response is saved for review and is never executed by this check."
        )
        quality_note.setWordWrap(True)
        quality_layout.addWidget(quality_note)
        self.run_quality_button = QPushButton("Run fixed task checks")
        self.run_quality_button.setObjectName("startButton")
        self.run_quality_button.clicked.connect(self.run_quality_checks)
        quality_layout.addWidget(self.run_quality_button, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(quality_box)

        self.stop_button = QPushButton("Stop current run")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_run)
        self.status_label = QLabel("No benchmark run started in this session.")
        self.status_label.setWordWrap(True)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.stop_button)
        layout.addLayout(status_row)
        layout.addStretch(1)

        self.refresh_models()
        self._refresh_speed_endpoint_choices([])
        self.refresh_benchmark_history()
        self._set_running(False)
        scroll_area.setWidget(content)
        outer_layout.addWidget(scroll_area)

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        return spin

    @staticmethod
    def _setting_int(settings: dict, key: str, default: int) -> int:
        try:
            return int(settings.get(key, default))
        except (TypeError, ValueError):
            return default

    def refresh_models(self) -> None:
        selected = self.model_combo.currentData()
        self.model_combo.clear()
        for model in self.profile.discovered_models:
            path = str(model.get("path", ""))
            if Path(path).suffix.lower() != ".gguf" or not Path(path).is_file():
                continue
            label = f"{model.get('model_name') or model.get('name', 'Model')} · {model.get('name', Path(path).name)}"
            self.model_combo.addItem(label, path)
        if selected:
            index = self.model_combo.findData(selected)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
        if self.model_combo.count() == 0:
            self.model_combo.addItem("No discovered GGUF files · scan the Models page", "")

    def apply_profile_settings(self) -> None:
        settings = self.profile.extra_settings.get("benchmark_settings", {})
        if not isinstance(settings, dict):
            return
        self.llama_bench_path.setText(str(settings.get("llama_bench_path", self.llama_bench_path.text())))
        self.run_label.setCurrentText(str(settings.get("run_label", self.run_label.currentText())))
        self.prompt_tokens.setValue(self._setting_int(settings, "prompt_tokens", self.prompt_tokens.value()))
        self.output_tokens.setValue(self._setting_int(settings, "output_tokens", self.output_tokens.value()))
        self.repeats.setValue(self._setting_int(settings, "repeats", self.repeats.value()))
        self.gpu_layers.setValue(self._setting_int(settings, "gpu_layers", self.gpu_layers.value()))
        self.cuda_devices.setText(str(settings.get("cuda_devices", self.cuda_devices.text())))
        self.tensor_split.setText(str(settings.get("tensor_split", self.tensor_split.text())))
        self._preferred_speed_endpoint_service_id = str(settings.get("speed_endpoint_service_id", ""))
        self._preferred_speed_endpoint_model_id = str(settings.get("speed_endpoint_model_id", ""))
        self._restore_speed_endpoint_choice(settings.get("speed_endpoint_service_id"), settings.get("speed_endpoint_model_id"))
        self.server_url.setText(str(settings.get("server_url", self.server_url.text())))
        self.loaded_model_label.setText(str(settings.get("loaded_model_label", self.loaded_model_label.text())))
        self.server_model_id.setText(str(settings.get("server_model_id", self.server_model_id.text())))
        self.quality_run_label.setText(str(settings.get("quality_run_label", self.quality_run_label.text())))
        self.quality_max_tokens.setValue(self._setting_int(settings, "quality_max_tokens", self.quality_max_tokens.value()))

    def _mark_server_url_manual(self, _text: str) -> None:
        self._server_url_manually_edited = True

    def _mark_server_model_manual(self, _text: str) -> None:
        self._server_model_id_manually_edited = True

    def detect_active_server(self) -> None:
        candidates = self._server_candidates() if self._server_candidates else []
        self._refresh_speed_endpoint_choices(candidates)
        if len(candidates) == 1:
            candidate = candidates[0]
            if not self._server_url_manually_edited or self.server_url.text().strip() == self._auto_server_url:
                self.server_url.setText(candidate.get("url", ""))
                self._auto_server_url = candidate.get("url", "")
            model_id = candidate.get("model_id", "")
            if model_id and (not self._server_model_id_manually_edited or not self.server_model_id.text().strip()):
                self.server_model_id.setText(model_id)
            models = candidate.get("model_ids", model_id)
            self.server_detection_label.setText(
                f"Ready: {candidate.get('service', 'Local service')} · {models or 'model ID unavailable'}"
            )
            if not self._server_url_manually_edited:
                self.loaded_model_label.setText(f"{candidate.get('service', 'Local model')} · {model_id or 'active model'}")
            return
        if len(candidates) > 1:
            names = ", ".join(
                f"{item.get('service', 'service')} ({item.get('model_ids') or 'model ID unavailable'})"
                for item in candidates
            )
            self.server_detection_label.setText(f"Several services are ready: {names}. Choose the endpoint to benchmark.")
            return
        self.server_detection_label.setText("No ready managed OpenAI-compatible model service detected. Start one on Services, or enter its endpoint.")

    def _refresh_speed_endpoint_choices(self, candidates: list[dict] | None = None) -> None:
        if candidates is None:
            candidates = self._server_candidates() if self._server_candidates else []
        previous = self.speed_endpoint_combo.currentData() if hasattr(self, "speed_endpoint_combo") else None
        self.speed_endpoint_combo.clear()
        for candidate in candidates:
            model_ids = candidate.get("models")
            if not isinstance(model_ids, list):
                model_ids = [candidate.get("model_id")] if candidate.get("model_id") else []
            for model_id in model_ids:
                if not isinstance(model_id, str) or not model_id:
                    continue
                selection = {**candidate, "selected_model_id": model_id}
                self.speed_endpoint_combo.addItem(f"{candidate.get('service', 'Local service')} · {model_id}", selection)
        if self.speed_endpoint_combo.count() == 0:
            self.speed_endpoint_combo.addItem("No verified ready endpoint model detected", None)
            self.speed_endpoint_combo.setEnabled(False)
        else:
            self.speed_endpoint_combo.setEnabled(True)
            desired = (
                previous.get("service_id"), previous.get("selected_model_id")
            ) if isinstance(previous, dict) else (
                self._preferred_speed_endpoint_service_id, self._preferred_speed_endpoint_model_id
            )
            for index in range(self.speed_endpoint_combo.count()):
                current = self.speed_endpoint_combo.itemData(index)
                if current and (current.get("service_id"), current.get("selected_model_id")) == desired:
                    self.speed_endpoint_combo.setCurrentIndex(index)
                    break
        if hasattr(self, "run_endpoint_speed_button"):
            self.run_endpoint_speed_button.setEnabled(self._process is None and self.speed_endpoint_combo.isEnabled())

    def _restore_speed_endpoint_choice(self, service_id: object, model_id: object) -> None:
        if not isinstance(service_id, str) or not isinstance(model_id, str):
            return
        self._preferred_speed_endpoint_service_id = service_id
        self._preferred_speed_endpoint_model_id = model_id
        for index in range(self.speed_endpoint_combo.count()):
            current = self.speed_endpoint_combo.itemData(index)
            if current and (current.get("service_id"), current.get("selected_model_id")) == (service_id, model_id):
                self.speed_endpoint_combo.setCurrentIndex(index)
                return

    @staticmethod
    def _speed_endpoint_runtime(selection: dict) -> dict | None:
        """Build the exact local API configuration represented by one choice."""
        service_id = selection.get("service_id")
        chat_url = selection.get("url")
        if not isinstance(service_id, str) or not isinstance(chat_url, str):
            return None
        if not chat_url.startswith("http://127.0.0.1:"):
            return None
        if service_id == "ollama":
            protocol = selection.get("protocol", "ollama-chat")
            if protocol != "ollama-chat":
                return None
            base = chat_url.split("/v1/chat/completions", 1)[0]
            return {
                "name": selection.get("service", "Ollama"),
                "endpoint": base + "/api/chat",
                "protocol": protocol,
                "models_endpoint": selection.get("models_endpoint") or base + "/api/ps",
            }
        protocol = selection.get("protocol", "openai-chat-completions")
        if protocol != "openai-chat-completions":
            return None
        return {
            "name": selection.get("service", "Local service"),
            "endpoint": chat_url,
            "protocol": protocol,
            **({"models_endpoint": selection["models_endpoint"]} if isinstance(selection.get("models_endpoint"), str) and selection["models_endpoint"] else {}),
        }

    @classmethod
    def _speed_endpoint_selection_identity(cls, selection: object) -> tuple | None:
        """Return service, source/API URLs, protocol, and exact model ID."""
        if not isinstance(selection, dict):
            return None
        service_id = selection.get("service_id")
        chat_url = selection.get("url")
        model_id = selection.get("selected_model_id")
        runtime = cls._speed_endpoint_runtime(selection)
        if not all(isinstance(value, str) and value for value in (service_id, chat_url, model_id)) or runtime is None:
            return None
        return (
            service_id,
            chat_url,
            runtime["endpoint"],
            runtime.get("models_endpoint", ""),
            runtime["protocol"],
            model_id,
        )

    def _browse_binary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose llama-bench executable", str(Path.home()))
        if path:
            self.llama_bench_path.setText(path)

    def _run_directory(self, kind: str, label: str) -> Path:
        base = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "benchmarks"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        slug = (re.sub(r"[^A-Za-z0-9._-]+", "-", label.strip()).strip("-.") or "run")[:64]
        path = base / f"{stamp}-{kind}-{slug}"
        path.mkdir(parents=True, exist_ok=False)
        return path

    def _save_record(self) -> None:
        if self._record_path is None:
            return
        temporary = self._record_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(self._record_path)

    def _begin_process(
        self,
        program: str,
        arguments: list[str],
        kind: str,
        label: str,
        environment: dict[str, str] | None = None,
        run_dir: Path | None = None,
    ) -> bool:
        if self._process is not None:
            return False
        try:
            run_dir = run_dir or self._run_directory(kind, label)
        except OSError as exc:
            self.status_label.setText(f"Could not create the benchmark output folder: {exc}")
            return False
        self._stop_requested = False
        self._cancel_disposition = None
        self._process_session_isolated = False
        self._stream_buffers = {False: "", True: ""}
        self._record_path = run_dir / "run.json"
        self._log_path = run_dir / "output.log"
        self._record = {
            "schema_version": 1,
            "run_id": run_dir.name,
            "kind": kind,
            "label": label,
            "started_utc": _utc_now(),
            "program": program,
            "arguments": arguments,
            "status": "running",
            "log_path": str(self._log_path),
            "record_path": str(self._record_path),
        }
        if environment:
            self._record["environment_overrides"] = environment
        try:
            self._save_record()
            self._log_path.write_text("", encoding="utf-8")
        except OSError as exc:
            self.status_label.setText(f"Could not initialize the benchmark record: {exc}")
            self._record_path = None
            self._log_path = None
            return False

        process = QProcess(self)
        self._process_session_isolated = _configure_evaluator_session(process)
        process.setProgram(program)
        process.setArguments(arguments)
        if environment:
            env = QProcessEnvironment.systemEnvironment()
            for key, value in environment.items():
                env.insert(key, value)
            process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(lambda p=process: self._read_output(p, False))
        process.readyReadStandardError.connect(lambda p=process: self._read_output(p, True))
        process.started.connect(lambda p=process: self._start_cpu_thermal_monitor(p))
        process.finished.connect(lambda code, status, p=process: self._process_finished(p, code, status))
        process.errorOccurred.connect(lambda error, p=process: self._process_error(p, error))
        self._process = process
        self._activity_label = f"{kind} benchmark · {label}"
        self._set_running(True)
        self.status_label.setText(f"Running. Results are being saved to {self._record_path}")
        if self._activity_started:
            self._activity_started(self._activity_label)
        if self._log_message:
            self._log_message(f"Benchmark command: {shlex.join([program, *arguments])}")
            self._log_message(f"Benchmark record: {self._record_path}")
        # Create the provenance record before starting so an interrupted run still has its configuration.
        process.start()
        return True

    def _start_cpu_thermal_monitor(self, process: QProcess) -> None:
        if process is not self._process:
            return
        self._stop_cpu_thermal_monitor()
        counters = _cpu_thermal_throttle_counters()
        self._cpu_throttle_previous = counters
        self._cpu_throttle_increase_samples = 0
        self._cpu_throttle_clear_samples = 0
        self._cpu_throttle_warning_active = False
        self._cpu_throttle_unavailable_reported = False
        if not counters:
            self._cpu_throttle_unavailable_reported = True
            if self._info_message:
                self._info_message(
                    "CPU pressure warning limits: Linux CPU thermal-throttle counters are unavailable, and this benchmark does not collect synchronized CPU saturation plus comparable inference throughput/latency samples. No CPU contention warning will be inferred."
                )
            return
        if self._info_message:
            self._info_message(
                "CPU pressure monitoring: reading explicit Linux thermal-throttle counters. CPU saturation versus inference throughput is not currently measured by this benchmark."
            )
        self._cpu_throttle_timer.start()

    def _sample_cpu_thermal_throttle(self) -> None:
        counters = _cpu_thermal_throttle_counters()
        if not counters:
            if not self._cpu_throttle_unavailable_reported and self._info_message:
                self._info_message("Linux CPU thermal-throttle counters became unavailable; thermal state is now unknown.")
            self._cpu_throttle_unavailable_reported = True
            return
        self._cpu_throttle_unavailable_reported = False
        previous = self._cpu_throttle_previous
        if not previous or set(counters) != set(previous):
            self._cpu_throttle_previous = counters
            self._cpu_throttle_increase_samples = 0
            self._cpu_throttle_clear_samples = 0
            return
        increased = any(counters[path] > previous[path] for path in counters)
        self._cpu_throttle_previous = counters
        if increased:
            self._cpu_throttle_increase_samples += 1
            self._cpu_throttle_clear_samples = 0
            if self._cpu_throttle_increase_samples >= 2 and not self._cpu_throttle_warning_active:
                self._cpu_throttle_warning_active = True
                if self._warning_message:
                    self._warning_message(
                        "CPU thermal throttling detected: Linux core/package throttle counters increased in at least two consecutive 2-second samples. Inference performance may be limited. This is an explicit thermal signal, not a CPU-utilization-only warning."
                    )
        else:
            self._cpu_throttle_increase_samples = 0
            if self._cpu_throttle_warning_active:
                self._cpu_throttle_clear_samples += 1
                if self._cpu_throttle_clear_samples >= 5:
                    self._cpu_throttle_warning_active = False
                    self._cpu_throttle_clear_samples = 0
                    if self._info_message:
                        self._info_message("CPU thermal-throttle counters remained unchanged for 10 seconds; the warning condition has cleared.")

    def _stop_cpu_thermal_monitor(self) -> None:
        if self._cpu_throttle_timer.isActive():
            self._cpu_throttle_timer.stop()

    def run_speed_benchmark(self) -> None:
        binary = Path(self.llama_bench_path.text().strip()).expanduser()
        model_path = self.model_combo.currentData()
        if not binary.is_file():
            self.status_label.setText("Choose an existing llama-bench executable. It was not found at the current path.")
            return
        if not model_path or not Path(model_path).is_file():
            self.status_label.setText("Choose a discovered GGUF model. Scan local folders on the Models page first.")
            return
        label = self.run_label.currentText().strip() or "run"
        split = self.tensor_split.text().strip()
        selected_uuids = list(self._selected_gpu_uuids()) if self._selected_gpu_uuids else []
        devices = self.cuda_devices.text().strip()
        if not devices and selected_uuids:
            devices = ",".join(selected_uuids)
        model = next((item for item in self.profile.discovered_models if str(item.get("path", "")) == str(model_path)), {})
        exact_path = str(Path(model_path).resolve())
        config = {
            "schema_version": 1,
            "mode": "llama-bench",
            "selection": {
                "kind": "file",
                "path": exact_path,
                "family": model.get("model_name") or model.get("name") or Path(model_path).stem,
                "variant": model.get("name") or Path(model_path).name,
            },
            "runtime": {"executable": str(binary.resolve())},
            "workload": {
                "prompt_tokens": self.prompt_tokens.value(),
                "generation_tokens": self.output_tokens.value(),
                "depth_tokens": 0,
                "repeats": self.repeats.value(),
                "concurrency": 1,
                "warmup": "backend-default",
            },
            "settings": {"gpu_layers": self.gpu_layers.value()},
            "run_label": "pending-run-id",
            "human_output": True,
        }
        if split:
            config["settings"]["tensor_split"] = split
        if devices:
            config["settings"]["visible_cuda_devices"] = devices
        stat = Path(model_path).stat()
        self._launch_speed_cli(
            config,
            "llama-bench",
            label,
            {
                "selection": config["selection"],
                "model": {"path": exact_path, "file_size_bytes": stat.st_size, "modified_ns": stat.st_mtime_ns},
                "profile_selected_gpu_uuids": selected_uuids,
            },
        )

    def run_endpoint_speed_capture(self) -> None:
        # Bind the action to the choice the user saw. Refresh may reorder candidates
        # or select the first remaining row when the prior one disappears, so compare
        # the complete service/API identity before allowing the run to continue.
        selected_before_refresh = self.speed_endpoint_combo.currentData()
        identity_before_refresh = self._speed_endpoint_selection_identity(selected_before_refresh)
        candidates = self._server_candidates() if self._server_candidates else []
        self._refresh_speed_endpoint_choices(candidates)
        selection = self.speed_endpoint_combo.currentData()
        identity_after_refresh = self._speed_endpoint_selection_identity(selection)
        if identity_before_refresh is None or identity_after_refresh != identity_before_refresh:
            # Do not let the combo's default first row become an implicit substitute.
            self.speed_endpoint_combo.setCurrentIndex(-1)
            if identity_before_refresh is None:
                self.status_label.setText(
                    "No endpoint/model was selected before refresh. Review the refreshed list and select the exact service, endpoint, protocol, and model ID before running."
                )
            else:
                self.status_label.setText(
                    "The selected endpoint/model disappeared or changed during refresh. "
                    "Review the refreshed list and reselect the same service, endpoint, protocol, and exact model ID before running."
                )
            return
        selected_id = selection.get("selected_model_id")
        service_id = selection.get("service_id")
        if not isinstance(selected_id, str) or not selected_id or not isinstance(service_id, str):
            self.status_label.setText("The selected endpoint does not have a verified exact model ID.")
            return
        runtime = self._speed_endpoint_runtime(selection)
        if runtime is None:
            self.status_label.setText("Only verified loopback endpoints are supported by mc-speed endpoint capture.")
            return
        manifest = Path(__file__).resolve().parents[3] / "benchmarks" / "pilots" / "qwen_deployment_pilot_v1.json"
        if not manifest.is_file():
            self.status_label.setText("The shared ten-question pilot manifest is unavailable in this checkout.")
            return
        config = {
            "schema_version": 1,
            "mode": "endpoint",
            "manifest_path": str(manifest),
            "selection": {"family": None, "variant": selected_id, "runtime_model_id": selected_id},
            "runtime": runtime,
            "timeout_seconds": 900,
            "run_label": "pending-run-id",
            "human_output": True,
        }
        self._launch_speed_cli(
            config,
            "endpoint",
            selected_id,
            {"service_id": service_id, "service": selection.get("service"), "model_id": selected_id, "endpoint": runtime["endpoint"]},
        )

    def _launch_speed_cli(self, config: dict, mode: str, label: str, metadata: dict) -> None:
        try:
            run_dir = self._run_directory("speed", label)
            self._latest_run_dir = run_dir
            self._speed_config_path = run_dir / "mc-speed-config.json"
            self._speed_result_path = run_dir / "speed-result.json"
            run_label = run_dir.name
            config["run_label"] = run_label
            config["output_path"] = str(self._speed_result_path)
            config_bytes = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            self._speed_config_path.write_bytes(config_bytes)
            self._speed_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        except (OSError, TypeError, ValueError) as exc:
            self.status_label.setText(f"Could not prepare mc-speed run configuration: {exc}")
            return
        arguments = ["-m", "model_cleaver.tools.benchmarks.speed_evaluator", "--config", str(self._speed_config_path), "--output", str(self._speed_result_path)]
        details = {
            "mode": mode,
            "config_path": str(self._speed_config_path),
            "config_sha256": self._speed_config_sha256,
            "result_path": str(self._speed_result_path),
            "run_label": run_label,
            **metadata,
        }
        if not self._begin_process(sys.executable, arguments, "mc-speed", label, run_dir=run_dir):
            return
        self._record.update(details)
        self._save_benchmark_settings()

    def _validated_speed_result(self) -> dict:
        if self._speed_result_path is None or self._speed_config_path is None:
            raise ValueError("mc-speed run paths were not recorded")
        result, _raw_result = _read_bounded_json(self._speed_result_path, MAX_SPEED_RESULT_BYTES, "mc-speed result")
        expected_schema = {"name": "model_cleaver.speed_result", "version": 1}
        if not isinstance(result, dict) or result.get("result_schema") != expected_schema or result.get("schema_version") != 1:
            raise ValueError("result schema/version is missing or unsupported")
        if result.get("status") not in VALID_SPEED_RESULT_STATUSES:
            raise ValueError("result terminal status is missing or unrecognized")
        try:
            uuid.UUID(result.get("run_id", ""))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("result run ID is missing or invalid") from exc
        config_record = result.get("config", {})
        execution = result.get("execution", {})
        selection = result.get("selection", {})
        if not all(isinstance(value, dict) for value in (config_record, execution, selection)):
            raise ValueError("result config, execution, and selection sections must be objects")
        if Path(str(config_record.get("path", ""))).resolve(strict=False) != self._speed_config_path.resolve(strict=False):
            raise ValueError("result config path does not match this run")
        if config_record.get("sha256") != self._speed_config_sha256:
            raise ValueError("result config digest does not match the saved run config")
        if execution.get("run_label") != self._record.get("run_label"):
            raise ValueError("result run label does not match this GUI run directory")
        expected_mode = self._record.get("mode")
        if execution.get("mode") != expected_mode:
            raise ValueError("result measurement mode does not match the launched mode")
        if Path(str(execution.get("result_path", ""))).resolve(strict=False) != self._speed_result_path.resolve(strict=False):
            raise ValueError("result output path does not match this GUI run")
        expected_selection = self._record.get("selection", {})
        if self._record.get("mode") == "endpoint":
            if selection.get("runtime_model_id") != self._record.get("model_id"):
                raise ValueError("result model ID does not match the selected endpoint model")
            capture = result.get("response_capture", {})
            if not isinstance(capture, dict) or not isinstance(capture.get("records"), list):
                raise ValueError("endpoint result is missing response records")
        else:
            exact_path = str(Path(expected_selection.get("path", "")).resolve(strict=False))
            if selection.get("artifact_path") != exact_path or selection.get("requested_artifact_path", execution.get("requested_artifact_path")) != exact_path:
                raise ValueError("result artifact path does not match the selected GGUF")
            if not isinstance(result.get("tests"), list) or any(not isinstance(item, dict) for item in result["tests"]):
                raise ValueError("llama-bench result has an invalid tests section")
        binding_issues = validate_run_report_binding(self._record, result, self._speed_result_path)
        if binding_issues:
            raise ValueError("run/report binding failed: " + "; ".join(binding_issues))
        return result

    @staticmethod
    def _speed_result_summary(result: dict) -> str:
        if result.get("execution", {}).get("mode") == "endpoint":
            model_id = result.get("selection", {}).get("runtime_model_id") or "model identity unavailable"
            records = [item for item in result.get("response_capture", {}).get("records", []) if item.get("status") == "completed"]
            def mean(values: list[float]) -> str:
                return f"{statistics.fmean(values):.2f}" if values else "unavailable"
            prefill = [item.get("timing", {}).get("runtime_prompt_tokens_per_second") for item in records]
            decode = [item.get("timing", {}).get("runtime_decode_tokens_per_second") for item in records]
            latency = [item.get("client_end_to_end_seconds") for item in records]
            first_content = [item.get("timing", {}).get("time_to_first_content_seconds") for item in records]
            prefill = [value for value in prefill if isinstance(value, (int, float))]
            decode = [value for value in decode if isinstance(value, (int, float))]
            latency = [value for value in latency if isinstance(value, (int, float))]
            first_content = [value for value in first_content if isinstance(value, (int, float))]
            count = result.get("summary", {}).get("pilot_requests_scheduled", 10)
            return (
                f"Endpoint model {model_id} · runtime-reported prefill: {mean(prefill)} tok/s · runtime-reported decode: {mean(decode)} tok/s. "
                f"Client end-to-end mean: {mean(latency)} s · first content mean: {mean(first_content)} s (chunk arrival; not necessarily TTFT). "
                f"Completed answers: {len(records)}/{count}."
            )
        tests = result.get("tests", [])
        artifact = result.get("selection", {}).get("artifact_path")
        model_name = Path(artifact).name if isinstance(artifact, str) and artifact else "artifact identity unavailable"
        def row_summary(test_type: str) -> str:
            row = next((item for item in tests if item.get("test_type") == test_type), None)
            row_data = row.get("summary", {}) if row else {}
            rate = row_data.get("reported_mean_tokens_per_second")
            if not isinstance(rate, (int, float)):
                rate = row_data.get("sample_mean_tokens_per_second")
            count = row.get("summary", {}).get("attempted_samples") if row else None
            return f"{rate:.2f} tok/s ({count} samples)" if isinstance(rate, (int, float)) else "unavailable"
        return f"Artifact {model_name} · Prefill: {row_summary('prompt_processing')} · decode: {row_summary('generation')} · TTFT: unavailable for llama-bench."

    def _open_latest_speed_run(self) -> None:
        if self._latest_run_dir is not None:
            history = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "benchmarks"
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(history)))

    @staticmethod
    def _benchmark_history_root() -> Path:
        return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "benchmarks"

    def _validate_speed_source_wrapper(self, selected: dict, speed: dict, result_path: Path) -> None:
        record_path = Path(str(selected.get("record_path", ""))).expanduser()
        record, _raw = _read_bounded_json(record_path, 256 * 1024, "benchmark run record")
        if record.get("kind") != "mc-speed" or record.get("mode") != "endpoint":
            raise ValueError("selected history wrapper is no longer an endpoint Speed run")
        if record.get("status") != "completed" or record.get("cli_status") != "completed":
            raise ValueError("selected history wrapper no longer accepts this evaluator result")
        expected_id = selected.get("speed_run_id")
        if expected_id and record.get("cli_run_id") != expected_id:
            raise ValueError("selected history wrapper run ID changed")
        issues = validate_run_report_binding(record, speed, result_path)
        if issues:
            raise ValueError("history wrapper/result binding failed: " + "; ".join(issues))

    def refresh_quality_sources(self) -> None:
        """Refresh both history views through the shared background scan."""
        self.refresh_benchmark_history()

    def refresh_benchmark_history(self) -> None:
        """Start one cancellable background scan for both history selectors."""
        previous = self.quality_source_combo.currentData()
        self._history_preferred_quality_path = previous.get("path") if isinstance(previous, dict) else self._preferred_quality_speed_path
        selected_key = self.history_family_combo.currentData()
        self._history_preferred_family_key = selected_key if isinstance(selected_key, str) else ""
        if self._history_cancel_event is not None:
            self._history_cancel_event.set()
        self._history_refresh_generation += 1
        generation = self._history_refresh_generation
        cancel_event = Event()
        self._history_cancel_event = cancel_event
        worker = _HistoryRefreshWorker(generation, self._benchmark_history_root(), cancel_event)
        worker.signals.completed.connect(self._history_refresh_finished)
        self._history_workers[generation] = worker
        self.history_note.setText("Scanning managed benchmark history in the background…")
        self.quality_source_label.setText("Scanning saved endpoint pilots in the background…")
        QThreadPool.globalInstance().start(worker)

    def _history_refresh_finished(self, generation: int, candidates, snapshots, error) -> None:
        self._history_workers.pop(generation, None)
        if generation != self._history_refresh_generation:
            return
        self._history_cancel_event = None
        if error == "cancelled":
            return
        if error:
            self.history_note.setText(f"History refresh failed: {error}")
            self.quality_source_label.setText(f"Saved-response source refresh failed: {error}")
            return
        self._apply_quality_sources(candidates)
        self._apply_family_history(snapshots)

    def _apply_quality_sources(self, candidates: list[dict]) -> None:
        preferred = self._history_preferred_quality_path
        self.quality_source_combo.blockSignals(True)
        self.quality_source_combo.clear()
        for candidate in candidates:
            self.quality_source_combo.addItem(candidate["label"], candidate)
        self.quality_source_combo.blockSignals(False)
        if not candidates:
            self.quality_source_combo.addItem("No completed endpoint pilot reports found", None)
            self.quality_source_combo.setEnabled(False)
            self.run_quality_score_button.setEnabled(False)
            self._quality_source_data = None
            self.quality_source_label.setText("Complete an endpoint pilot with mc-speed first. This scorer reads saved answers and makes no model requests.")
            return
        self.quality_source_combo.setEnabled(True)
        target = preferred
        selected_index = next((i for i in range(self.quality_source_combo.count()) if self.quality_source_combo.itemData(i, Qt.ItemDataRole.UserRole).get("path") == target), 0) if target else 0
        self.quality_source_combo.blockSignals(True)
        self.quality_source_combo.setCurrentIndex(selected_index)
        self.quality_source_combo.blockSignals(False)
        self._show_quality_source(selected_index)

    def _load_verified_speed_source(self, result_path: Path, expected_run_id: str | None = None) -> dict:
        speed, raw = _read_bounded_json(result_path, MAX_QUALITY_SPEED_RESULT_BYTES, "mc-speed result")
        if speed.get("status") != "completed" or speed.get("execution", {}).get("mode") != "endpoint":
            raise ValueError("source must be a completed endpoint capture")
        try:
            uuid.UUID(speed.get("run_id", ""))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("source speed run ID is missing or invalid") from exc
        if expected_run_id and speed["run_id"] != expected_run_id:
            raise ValueError("source result run ID no longer matches its run-history record")
        execution_path = Path(str(speed.get("execution", {}).get("result_path", ""))).resolve(strict=False)
        if execution_path != result_path.resolve(strict=False):
            raise ValueError("source result points to a different output path")
        selection = speed.get("selection", {})
        model_id = selection.get("runtime_model_id") if isinstance(selection, dict) else None
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("source endpoint model ID is unavailable")
        manifest_info = speed.get("manifest", {})
        manifest_path = Path(str(manifest_info.get("path", ""))).expanduser().resolve(strict=False)
        if not manifest_path.is_file() or manifest_path.stat().st_size > MAX_QUALITY_MANIFEST_BYTES:
            raise ValueError("source pilot manifest is unavailable or exceeds the read limit")
        manifest, manifest_bytes = _read_bounded_json(manifest_path, MAX_QUALITY_MANIFEST_BYTES, "pilot manifest")
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_info.get("sha256") != manifest_hash:
            raise ValueError("pilot manifest hash does not match the speed report")
        if manifest_info.get("manifest_id") != manifest.get("manifest_id"):
            raise ValueError("pilot manifest ID does not match the speed report")
        manifest_items = _validate_manifest(manifest)
        _selection, _runtime, source_config_validation = _validate_speed_identity(speed, manifest, manifest_hash)
        record_map = _response_records(speed, manifest_items)
        if len(record_map) != len(manifest_items) or any(
            record.get("status") != "completed"
            or record.get("outcome") != "completed"
            or not isinstance(record.get("response_text"), str)
            or not record["response_text"].strip()
            for record in record_map.values()
        ):
            raise ValueError("source report has incomplete responses; only completed pilots can be scored here")
        return {
            "path": str(result_path.resolve()),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "speed": speed,
            "manifest": manifest,
            "response_records": record_map,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "source_config_validation": source_config_validation,
        }

    def _revalidate_quality_preview(self, selected: dict, preview: dict) -> dict:
        """Require the selected row and on-disk report to still match its preview."""
        preview_speed = preview.get("speed")
        preview_selector = preview.get("source")
        if not isinstance(preview_speed, dict) or not isinstance(preview_selector, dict):
            raise ValueError("no verified source preview is available")
        expected_run_id = preview_speed.get("run_id")
        expected_selection = preview_speed.get("selection")
        expected_runtime = preview_speed.get("runtime")
        if not isinstance(expected_run_id, str) or not expected_run_id:
            raise ValueError("the previewed Speed report has no exact run ID")
        try:
            selected_path = Path(str(selected.get("path", ""))).expanduser().resolve(strict=False)
            preview_path = Path(str(preview.get("path", ""))).expanduser().resolve(strict=False)
            preview_selector_path = Path(str(preview_selector.get("path", ""))).expanduser().resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"the selected source path cannot be resolved: {exc}") from exc
        if selected_path != preview_path or selected_path != preview_selector_path:
            raise ValueError("the selected Speed report path differs from the preview")
        selected_run_id = selected.get("speed_run_id")
        if selected_run_id and selected_run_id != expected_run_id:
            raise ValueError("the selected history row has a different Speed run ID")
        expected_model_id = expected_selection.get("runtime_model_id") if isinstance(expected_selection, dict) else None
        if selected.get("model_id") and selected.get("model_id") != expected_model_id:
            raise ValueError("the selected history row has a different exact model ID")

        source = self._load_verified_speed_source(selected_path, expected_run_id)
        self._validate_speed_source_wrapper(selected, source["speed"], selected_path)
        speed = source["speed"]
        if source["path"] != str(preview_path):
            raise ValueError("the Speed report resolved to a different path")
        if source["sha256"] != preview.get("sha256"):
            raise ValueError("the source Speed report changed after preview")
        if speed.get("run_id") != expected_run_id:
            raise ValueError("the source Speed report run ID changed after preview")
        if speed.get("selection") != expected_selection or speed.get("runtime") != expected_runtime:
            raise ValueError("the source model/runtime identity changed after preview")
        if source.get("manifest_path") != preview.get("manifest_path") or source.get("manifest_sha256") != preview.get("manifest_sha256"):
            raise ValueError("the source pilot manifest changed after preview")
        return source

    def _invalidate_quality_preview(self, message: str) -> None:
        self._quality_source_data = None
        self.run_quality_score_button.setEnabled(False)
        self.quality_source_label.setText(f"{message} Refresh the source list and reselect a verified report before scoring.")
        self.quality_result_label.setText("Scoring was not started because the previewed source changed.")

    def _show_quality_source(self, index: int = -1) -> None:
        data = self.quality_source_combo.itemData(index) if index >= 0 else self.quality_source_combo.currentData()
        if not isinstance(data, dict):
            self._quality_source_data = None
            self.run_quality_score_button.setEnabled(False)
            self.quality_source_label.setText("Choose a completed ten-response mc-speed endpoint pilot. Scoring uses saved answers and sends no model requests.")
            return
        try:
            verified = self._load_verified_speed_source(Path(data["path"]), data.get("speed_run_id"))
            self._validate_speed_source_wrapper(data, verified["speed"], Path(data["path"]))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
            self._quality_source_data = None
            self.run_quality_score_button.setEnabled(False)
            self.quality_source_label.setText(f"Selected speed report is unavailable or invalid: {exc}")
            return
        speed = verified["speed"]
        if data.get("model_id") and speed["selection"].get("runtime_model_id") != data["model_id"]:
            self._quality_source_data = None
            self.run_quality_score_button.setEnabled(False)
            self.quality_source_label.setText("Selected speed report model ID differs from its benchmark history record.")
            return
        runtime = speed.get("runtime", {}).get("name", data.get("service", "runtime unavailable"))
        self._quality_source_data = {**verified, "source": data}
        self._preferred_quality_speed_path = verified["path"]
        self.run_quality_score_button.setEnabled(self._process is None)
        self.quality_source_label.setText(
            f"Verified completed pilot · {speed['selection']['runtime_model_id']} · {runtime} · speed run {speed['run_id']} · manifest {verified['manifest_sha256'][:12]}… "
            "Scoring reuses its ten saved answers; no requests are sent. Generated code stays unexecuted and pending manual review."
        )

    def score_saved_speed_responses(self) -> None:
        data = self.quality_source_combo.currentData()
        preview = self._quality_source_data
        if not isinstance(data, dict) or not isinstance(preview, dict):
            self.quality_result_label.setText("Select a verified completed endpoint pilot first.")
            return
        try:
            source = self._revalidate_quality_preview(data, preview)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, AttributeError) as exc:
            self._invalidate_quality_preview(f"Previewed source Speed evidence changed: {exc}")
            return
        try:
            label = self.quality_run_label.text().strip() or "saved-pilot"
            run_dir = self._run_directory("quality", label)
            self._latest_run_dir = run_dir
            self._latest_quality_run_dir = run_dir
            self._quality_config_path = run_dir / "mc-quality-config.json"
            self._quality_result_path = run_dir / "quality-result.json"
            config = {
                "schema_version": 1,
                "mode": "score-saved",
                "manifest_path": source["manifest_path"],
                "speed_result_path": source["path"],
                "output_path": str(self._quality_result_path),
                "run_label": run_dir.name,
                "human_output": True,
            }
            config_bytes = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            self._quality_config_path.write_bytes(config_bytes)
            self._quality_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, AttributeError) as exc:
            self.quality_result_label.setText(f"Could not prepare quality scoring run: {exc}")
            return
        arguments = ["-m", "model_cleaver.tools.benchmarks.quality_evaluator", "--config", str(self._quality_config_path), "--output", str(self._quality_result_path)]
        speed = source["speed"]
        details = {
            "mode": "score-saved",
            "quality_config_path": str(self._quality_config_path),
            "quality_config_sha256": self._quality_config_sha256,
            "quality_result_path": str(self._quality_result_path),
            "run_label": run_dir.name,
            "source_speed_result_path": source["path"],
            "source_speed_result_sha256": source["sha256"],
            "source_speed_run_id": speed["run_id"],
            "source_selection": speed["selection"],
            "source_runtime": speed.get("runtime", {}),
            "source_manifest_path": source["manifest_path"],
            "source_manifest_id": speed["manifest"].get("manifest_id"),
            "source_manifest_sha256": source["manifest_sha256"],
        }
        try:
            current_selection = self.quality_source_combo.currentData()
            if not isinstance(current_selection, dict):
                raise ValueError("the selected source row is no longer available")
            source = self._revalidate_quality_preview(current_selection, preview)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, AttributeError) as exc:
            try:
                self._quality_config_path.unlink(missing_ok=True)
                run_dir.rmdir()
            except OSError:
                pass
            self._latest_run_dir = None if self._latest_run_dir == run_dir else self._latest_run_dir
            self._latest_quality_run_dir = None if self._latest_quality_run_dir == run_dir else self._latest_quality_run_dir
            self._quality_config_path = None
            self._quality_result_path = None
            self._invalidate_quality_preview(f"Previewed source Speed evidence changed: {exc}")
            return
        speed = source["speed"]
        details.update({
            "source_speed_result_path": source["path"],
            "source_speed_result_sha256": source["sha256"],
            "source_speed_run_id": speed["run_id"],
            "source_selection": speed["selection"],
            "source_runtime": speed.get("runtime", {}),
            "source_manifest_path": source["manifest_path"],
            "source_manifest_id": speed["manifest"].get("manifest_id"),
            "source_manifest_sha256": source["manifest_sha256"],
        })
        if not self._begin_process(sys.executable, arguments, "mc-quality-score", label, run_dir=run_dir):
            return
        self._record.update(details)
        self._save_record()
        self.quality_items_tree.clear()
        self.quality_result_label.setText(f"Scoring saved answers; no model requests will be made. Results: {self._quality_result_path}")
        self._save_benchmark_settings()

    def _validated_quality_result(self) -> dict:
        if self._quality_result_path is None or self._quality_config_path is None:
            raise ValueError("quality run paths were not recorded")
        result, _raw = _read_bounded_json(self._quality_result_path, MAX_QUALITY_SPEED_RESULT_BYTES, "mc-quality result")
        if result.get("result_schema") != {"name": "model_cleaver.quality_result", "version": 1} or result.get("schema_version") != 1:
            raise ValueError("quality result schema/version is missing or unsupported")
        if result.get("status") not in {"completed", "needs_manual_review", "partial_missing_responses"}:
            raise ValueError("quality report status is missing or unrecognized")
        try:
            uuid.UUID(result.get("run_id", ""))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("quality report run ID is missing or invalid") from exc
        config = result.get("config", {})
        speed_ref = result.get("speed_result", {})
        manifest_ref = result.get("manifest", {})
        execution = result.get("execution", {})
        if not all(isinstance(value, dict) for value in (config, speed_ref, manifest_ref, execution)):
            raise ValueError("quality report identity sections must be JSON objects")
        if Path(str(config.get("path", ""))).resolve(strict=False) != self._quality_config_path.resolve(strict=False):
            raise ValueError("quality report config path does not match this run")
        if config.get("sha256") != self._quality_config_sha256:
            raise ValueError("quality report config digest does not match the saved config")
        _config, config_bytes = _read_bounded_json(self._quality_config_path, 256 * 1024, "mc-quality config")
        if hashlib.sha256(config_bytes).hexdigest() != self._quality_config_sha256:
            raise ValueError("saved mc-quality config changed while the run was active")
        if Path(str(execution.get("result_path", ""))).resolve(strict=False) != self._quality_result_path.resolve(strict=False):
            raise ValueError("quality report output path does not match this run")
        if execution.get("model_requests_made") != 0 or execution.get("response_source") != "saved speed_result.response_capture":
            raise ValueError("quality report does not attest to offline saved-response scoring")
        source_path = Path(self._record["source_speed_result_path"])
        source = self._load_verified_speed_source(source_path, self._record.get("source_speed_run_id"))
        if source["sha256"] != self._record.get("source_speed_result_sha256"):
            raise ValueError("source speed report changed while quality scoring was running")
        if source["manifest_sha256"] != self._record.get("source_manifest_sha256"):
            raise ValueError("source manifest changed while quality scoring was running")
        speed = source["speed"]
        config, config_bytes = _read_bounded_json(self._quality_config_path, 256 * 1024, "mc-quality config")
        config_hash = hashlib.sha256(config_bytes).hexdigest()
        _validate_quality_result(
            result,
            source["manifest"]["items"],
            source["manifest_sha256"],
            speed,
            source["sha256"],
            source["response_records"],
            str(self._quality_config_path),
            config_hash,
            str(self._quality_result_path),
            source["source_config_validation"],
            source["manifest_path"],
        )
        if speed.get("selection") != self._record.get("source_selection") or speed.get("runtime") != self._record.get("source_runtime"):
            raise ValueError("source speed model/runtime identity changed since this quality run was configured")
        if speed_ref.get("run_id") != speed.get("run_id") or speed_ref.get("path_hash") != source["sha256"]:
            raise ValueError("quality report does not link to the selected speed run and exact result hash")
        if speed_ref.get("result_schema") != speed.get("result_schema") or speed_ref.get("selection") != speed.get("selection") or speed_ref.get("runtime") != speed.get("runtime"):
            raise ValueError("quality report model/runtime identity differs from the selected speed run")
        if manifest_ref.get("sha256") != source["manifest_sha256"] or manifest_ref.get("manifest_id") != speed["manifest"].get("manifest_id"):
            raise ValueError("quality report manifest identity does not match the selected pilot")
        items = result.get("items")
        expected_ids = [item["id"] for item in source["manifest"]["items"]]
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items) or [item.get("id") for item in items] != expected_ids:
            raise ValueError("quality report items do not match the exact ordered pilot manifest")
        counts = result.get("counts", {})
        if not isinstance(counts, dict) or counts.get("scheduled") != len(expected_ids):
            raise ValueError("quality report scheduled-item count does not match the pilot")
        if any(not isinstance(item.get("scoring"), dict) or item["scoring"].get("status") not in {"scored", "pending_manual_review", "not_captured", "unscorable"} for item in items):
            raise ValueError("quality report contains an unrecognized per-item scoring status")
        if any(item["scoring"].get("status") == "scored" and type(item["scoring"].get("passed")) is not bool for item in items):
            raise ValueError("scored quality items must include a boolean pass/fail result")
        count_fields = ("scored", "passed", "failed", "pending_manual_review", "not_captured", "unscorable")
        if any(type(counts.get(field)) is not int or counts[field] < 0 for field in count_fields):
            raise ValueError("quality report contains invalid item counts")
        statuses = [item["scoring"]["status"] for item in items]
        observed = {
            "scored": statuses.count("scored"),
            "pending_manual_review": statuses.count("pending_manual_review"),
            "not_captured": statuses.count("not_captured"),
            "unscorable": statuses.count("unscorable"),
            "passed": sum(item["scoring"].get("passed") is True for item in items if item["scoring"]["status"] == "scored"),
        }
        observed["failed"] = observed["scored"] - observed["passed"]
        if any(counts.get(field) != value for field, value in observed.items()):
            raise ValueError("quality report counts do not agree with per-item outcomes")
        if result["status"] == "completed" and (counts.get("pending_manual_review") or counts.get("not_captured") or counts.get("unscorable")):
            raise ValueError("quality report status conflicts with its item counts")
        if result["status"] == "needs_manual_review" and (not counts.get("pending_manual_review") or counts.get("not_captured") or counts.get("unscorable")):
            raise ValueError("quality report status conflicts with its manual-review and missing-item counts")
        if result["status"] == "partial_missing_responses" and not (counts.get("not_captured") or counts.get("unscorable")):
            raise ValueError("quality report claims missing responses but all items are accounted for")
        binding_issues = validate_run_report_binding(self._record, result, self._quality_result_path)
        if binding_issues:
            raise ValueError("run/report binding failed: " + "; ".join(binding_issues))
        return result

    def _show_quality_result(self, result: dict) -> str:
        counts = result.get("counts", {})
        selected = result.get("speed_result", {}).get("selection", {})
        model_id = selected.get("runtime_model_id") or selected.get("variant") or "model identity unavailable"
        label = (
            f"{model_id} · Quality {result.get('status')} · passed {counts.get('passed', 0)}/{counts.get('scored', 0)} scored · "
            f"failed {counts.get('failed', 0)} · pending manual review {counts.get('pending_manual_review', 0)} · "
            f"not captured/unscorable {counts.get('not_captured', 0) + counts.get('unscorable', 0)}"
        )
        self.quality_result_label.setText(f"{label}. Report: {self._quality_result_path}")
        self.quality_items_tree.clear()
        for item in result.get("items", []):
            if not isinstance(item, dict):
                continue
            scoring = item.get("scoring", {})
            state = scoring.get("status", "unavailable")
            if state == "scored":
                checks = scoring.get("checks", [])
                passed = sum(check.get("passed") is True for check in checks if isinstance(check, dict))
                total = len(checks)
                outcome = "PASS" if scoring.get("passed") else "FAIL"
                detail = f"{passed}/{total} deterministic checks"
            elif state == "pending_manual_review":
                outcome = "Manual review pending"
                detail = "Subjective item · response retained, code not executed"
            else:
                outcome = state.replace("_", " ").capitalize()
                detail = scoring.get("reason", "No automated score available")
            row = QTreeWidgetItem([str(item.get("id", "item")), outcome, detail])
            row.setText(0, f"{item.get('id', 'item')} · {item.get('family') or 'unclassified'}")
            self.quality_items_tree.addTopLevelItem(row)
            for check in scoring.get("checks", []) if isinstance(scoring.get("checks"), list) else []:
                if isinstance(check, dict):
                    child = QTreeWidgetItem(["", "PASS" if check.get("passed") else "FAIL", str(check.get("name", "criterion"))])
                    row.addChild(child)
            rubric = scoring.get("rubric", {})
            for criterion in rubric.get("criteria", []) if isinstance(rubric, dict) else []:
                row.addChild(QTreeWidgetItem(["", "Review", str(criterion)]))
            if state == "pending_manual_review" and isinstance(item.get("response_text"), str):
                answer = item["response_text"]
                preview = " ".join(answer.split())
                response_row = QTreeWidgetItem(["", "Saved response", preview[:700] + ("…" if len(preview) > 700 else "")])
                response_row.setToolTip(2, answer)
                row.addChild(response_row)
        self.quality_items_tree.expandAll()
        return label

    def _open_latest_quality_run(self) -> None:
        if self._latest_quality_run_dir is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._latest_quality_run_dir)))

    def refresh_family_history(self) -> None:
        """Refresh both timeline and saved-response choices using one scan."""
        self.refresh_benchmark_history()

    def _apply_family_history(self, snapshots: list[dict]) -> None:
        selected_key = self._history_preferred_family_key
        self._history_snapshots = snapshots
        groups: dict[str, tuple[str, int]] = {}
        for snapshot in self._history_snapshots:
            key = snapshot["group_key"]
            label, count = groups.get(key, (snapshot["family_label"], 0))
            groups[key] = (label, count + 1)
        self.history_family_combo.blockSignals(True)
        self.history_family_combo.clear()
        self.history_family_combo.addItem(f"All recorded families ({len(self._history_snapshots)})", "")
        for key, (label, count) in sorted(groups.items(), key=lambda item: item[1][0].casefold()):
            self.history_family_combo.addItem(f"{label} · {count} snapshot(s)", key)
        self.history_family_combo.blockSignals(False)
        restored = next((index for index in range(self.history_family_combo.count()) if self.history_family_combo.itemData(index) == selected_key), 0)
        self.history_family_combo.setCurrentIndex(restored)
        self.history_note.setText(
            f"Showing {len(self._history_snapshots)} saved snapshot(s). Groups use exact saved family labels; without one, only a verified artifact SHA-256 links runs. Mutable names, paths, and runtime tags do not pair snapshots. Chronological order does not establish ancestry."
            if self._history_snapshots else
            "No recognized benchmark snapshots are recorded in the local benchmark history yet. CLI reports outside a Model Cleaver run folder are not scanned."
        )
        self._show_family_history()

    def _show_family_history(self, *_args) -> None:
        group_key = self.history_family_combo.currentData()
        selected = [item for item in self._history_snapshots if not group_key or item["group_key"] == group_key]
        self.history_tree.clear()
        self._selected_history_snapshot = None
        for snapshot in selected:
            size = snapshot.get("artifact_size_bytes")
            size_text = f"{size / (1024 ** 3):.2f} GiB" if isinstance(size, int) else "Unavailable"
            artifact_path = snapshot.get("artifact_path")
            artifact = Path(artifact_path).name if artifact_path else ("Runtime-managed" if snapshot.get("runtime_model_id") else "Unavailable")
            name = snapshot.get("model_name", "Unavailable")
            display_name = snapshot.get("display_name", "Unavailable")
            variant = snapshot.get("variant", "Variant unavailable")
            model_label = name if name != "Unavailable" else display_name
            model_variant = variant if model_label in {"Unavailable", variant} else f"{model_label} · {variant}"
            parameter_count = snapshot.get("parameter_count")
            quantization = snapshot.get("quantization")
            container_format = snapshot.get("container_format")
            row = QTreeWidgetItem([
                snapshot.get("timestamp", "Unavailable"), snapshot.get("kind", "Unavailable"),
                model_variant, f"{artifact} · {size_text}",
                str(parameter_count) if parameter_count is not None else "Unavailable",
                container_format or "Unavailable", quantization or "Unavailable",
                snapshot.get("status", "Unavailable"), snapshot.get("headline", "Unavailable"),
            ])
            row.setData(0, Qt.ItemDataRole.UserRole, snapshot)
            row.setToolTip(2, f"Model name: {name}\nDisplay name: {snapshot.get('display_name', 'Unavailable')}\nVariant: {variant}\nFamily: {snapshot.get('family') or 'Unknown'}\nGrouping basis: {snapshot.get('family_source', 'Unavailable')}")
            row.setToolTip(3, snapshot.get("artifact_path") or "Artifact path unavailable")
            row.setToolTip(4, f"Parameter count: {parameter_count if parameter_count is not None else 'Unavailable'}")
            row.setToolTip(5, f"Container format: {container_format or 'Unavailable'}\nSource: {snapshot.get('container_format_source', 'Unavailable')}")
            row.setToolTip(6, f"Weight quantization: {quantization or 'Unavailable'}")
            self.history_tree.addTopLevelItem(row)
        for column in range(self.history_tree.columnCount()):
            self.history_tree.resizeColumnToContents(column)
        if self.history_tree.topLevelItemCount():
            # The scanner sorts chronologically so the newest available point is
            # selected by default while the full family timeline remains visible.
            last_known = next((self.history_tree.topLevelItem(index) for index in range(self.history_tree.topLevelItemCount() - 1, -1, -1) if self.history_tree.topLevelItem(index).text(0) != "Unavailable"), None)
            last = last_known or self.history_tree.topLevelItem(self.history_tree.topLevelItemCount() - 1)
            self.history_tree.setCurrentItem(last)
            self.history_tree.scrollToItem(last)
        else:
            self.history_details.clear()
            self.open_history_folder_button.setEnabled(False)
            self.open_history_result_button.setEnabled(False)

    def _show_family_history_details(self) -> None:
        item = self.history_tree.currentItem()
        snapshot = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        self._selected_history_snapshot = snapshot if isinstance(snapshot, dict) else None
        if self._selected_history_snapshot is None:
            self.history_details.clear()
            self.open_history_folder_button.setEnabled(False)
            self.open_history_result_button.setEnabled(False)
            return
        self.history_details.setPlainText(format_snapshot_details(self._selected_history_snapshot))
        self.open_history_folder_button.setEnabled(bool(self._selected_history_snapshot.get("run_folder")))
        report = self._selected_history_snapshot.get("result_path")
        self.open_history_result_button.setEnabled(isinstance(report, str) and report != "Unavailable")

    def _open_history_folder(self) -> None:
        snapshot = self._selected_history_snapshot
        if snapshot and snapshot.get("run_folder"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(snapshot["run_folder"]))

    def _open_history_result(self) -> None:
        snapshot = self._selected_history_snapshot
        report = snapshot.get("result_path") if snapshot else None
        if isinstance(report, str) and report != "Unavailable":
            QDesktopServices.openUrl(QUrl.fromLocalFile(report))

    def run_quality_checks(self) -> None:
        endpoint = self.server_url.text().strip()
        if not endpoint.startswith(("http://", "https://")):
            self.status_label.setText("Enter a valid local OpenAI-compatible HTTP endpoint.")
            return
        model_id = self.server_model_id.text().strip()
        if not model_id:
            self.status_label.setText("Detect the active service or enter the API model ID shown by its /v1/models endpoint.")
            return
        runner = Path(__file__).resolve().parents[3] / "experiments" / "inkling-2-mini" / "run_quality.py"
        if not runner.is_file():
            self.status_label.setText("The Inkling smoke-check runner is not present in this checkout.")
            return
        label = self.quality_run_label.text().strip() or "run"
        model_label = self.loaded_model_label.text().strip() or "unspecified server model"
        try:
            run_dir = self._run_directory("quality", label)
        except OSError as exc:
            self.status_label.setText(f"Could not create the benchmark output folder: {exc}")
            return
        output_path = run_dir / "quality-results.json"
        arguments = [
            str(runner), "--url", endpoint,
            "--output", str(output_path),
            "--max-tokens", str(self.quality_max_tokens.value()),
            "--model-label", model_label,
            "--model-id", model_id,
            "--run-label", label,
        ]
        if not self._begin_process(sys.executable, arguments, "fixed-tasks", label, run_dir=run_dir):
            return
        self._record.update({
            "server_endpoint": endpoint,
            "server_model_label": model_label,
            "server_model_id": model_id,
            "output_path": str(output_path),
        })
        self._save_record()
        self._save_benchmark_settings()

    def _save_benchmark_settings(self) -> None:
        endpoint = self.speed_endpoint_combo.currentData()
        self.profile.extra_settings["benchmark_settings"] = {
            "llama_bench_path": self.llama_bench_path.text().strip(),
            "run_label": self.run_label.currentText(),
            "prompt_tokens": self.prompt_tokens.value(),
            "output_tokens": self.output_tokens.value(),
            "repeats": self.repeats.value(),
            "gpu_layers": self.gpu_layers.value(),
            "cuda_devices": self.cuda_devices.text().strip(),
            "tensor_split": self.tensor_split.text().strip(),
            "speed_endpoint_service_id": endpoint.get("service_id") if isinstance(endpoint, dict) else "",
            "speed_endpoint_model_id": endpoint.get("selected_model_id") if isinstance(endpoint, dict) else "",
            "quality_speed_result_path": self._preferred_quality_speed_path,
            "server_url": self.server_url.text().strip(),
            "loaded_model_label": self.loaded_model_label.text().strip(),
            "server_model_id": self.server_model_id.text().strip(),
            "quality_run_label": self.quality_run_label.text().strip(),
            "quality_max_tokens": self.quality_max_tokens.value(),
        }
        self.profile_save_requested.emit()

    def _read_output(self, process: QProcess, is_error: bool) -> None:
        data = process.readAllStandardError() if is_error else process.readAllStandardOutput()
        text = bytes(data).decode("utf-8", errors="replace")
        if not text:
            return
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as output:
                output.write(text)
        buffered = self._stream_buffers[is_error] + text
        lines = buffered.split("\n")
        self._stream_buffers[is_error] = lines.pop()
        for line in lines:
            self._display_output_line(line.rstrip("\r"), is_error)

    def _flush_output_buffers(self) -> None:
        for is_error, line in tuple(self._stream_buffers.items()):
            self._stream_buffers[is_error] = ""
            if line:
                self._display_output_line(line.rstrip("\r"), is_error)

    def _display_output_line(self, line: str, is_error: bool) -> None:
        if self._record.get("kind") == "mc-speed" and is_error:
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                event = None
            if isinstance(event, dict) and event.get("phase") in {"warmup", "pilot_request"}:
                if event.get("phase") == "warmup":
                    self.status_label.setText("mc-speed · excluded warm-up · awaiting runtime response…")
                else:
                    self.status_label.setText(
                        f"mc-speed · {event.get('item_id', 'pilot item')} · {event.get('completed', 0)}/{event.get('total', 10)} · {event.get('status', 'running')}"
                    )
        if self._log_message:
            prefix = "[benchmark stderr] " if is_error else "[benchmark] "
            if line:
                self._log_message(prefix + line)

    def _process_error(self, process: QProcess, error) -> None:
        if process is not self._process or error != QProcess.ProcessError.FailedToStart:
            return
        self._finish_record("failed_to_start", None, process.errorString())

    def _process_finished(self, process: QProcess, exit_code: int, exit_status) -> None:
        if process is not self._process:
            return
        self._read_output(process, False)
        self._read_output(process, True)
        self._flush_output_buffers()
        ok = exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0
        status = self._cancel_disposition or ("completed" if ok else "failed")
        cancelled = self._cancel_disposition is not None
        self._finish_record(status, exit_code, "" if ok or cancelled else f"Process exit status: {exit_status}")

    def _finish_record(self, status: str, exit_code: int | None, error: str) -> None:
        self._stop_cpu_thermal_monitor()
        speed_summary = ""
        if self._record.get("kind") == "mc-speed":
            try:
                result = self._validated_speed_result()
                self._record["cli_run_id"] = result["run_id"]
                self._record["cli_status"] = result["status"]
                speed_summary = self._speed_result_summary(result)
                if status == "completed" and result.get("status") == "completed":
                    self.speed_result_label.setText(f"Completed · {speed_summary} Result: {self._speed_result_path}")
                elif status in {"stopped", "interrupted_by_app_close"}:
                    self.speed_result_label.setText(f"Cancelled · partial report retained · {speed_summary} Result: {self._speed_result_path}")
                else:
                    status = "partial_report" if result.get("status") != "completed" else "invalid_completion"
                    error = error or f"mc-speed reported status {result.get('status')}; the report is retained for inspection."
                    self.speed_result_label.setText(f"Not completed · mc-speed status: {result.get('status')} · {speed_summary} Result: {self._speed_result_path}")
            except (OSError, UnicodeError, json.JSONDecodeError, AttributeError, TypeError, ValueError) as exc:
                status = "invalid_result" if status == "completed" else status
                error = f"mc-speed result could not be validated: {exc}"
                self.speed_result_label.setText(f"Result not accepted: {error} Saved run data: {self._record_path}")
            self.open_speed_run_button.setEnabled(self._latest_run_dir is not None)
        quality_summary = ""
        if self._record.get("kind") == "mc-quality-score":
            try:
                result = self._validated_quality_result()
                self._record["quality_run_id"] = result["run_id"]
                self._record["quality_status"] = result["status"]
                quality_summary = self._show_quality_result(result)
                if status == "completed" and result["status"] == "needs_manual_review":
                    status = "needs_manual_review"
                elif status == "completed" and result["status"] != "completed":
                    status = "partial_report"
                    error = f"mc-quality reported {result['status']}; partial result retained for review."
                elif status != "completed":
                    self.quality_result_label.setText(f"Run {status}; saved result status: {result['status']}. {quality_summary}")
            except (OSError, UnicodeError, json.JSONDecodeError, AttributeError, TypeError, ValueError) as exc:
                status = "invalid_result" if status == "completed" else status
                error = f"mc-quality result could not be validated: {exc}"
                self.quality_result_label.setText(f"Result not accepted: {error} Saved run data: {self._record_path}")
            self.open_quality_run_button.setEnabled(self._latest_quality_run_dir is not None)
        self._record["status"] = status
        self._record["finished_utc"] = _utc_now()
        self._record["exit_code"] = exit_code
        if error:
            self._record["error"] = error
        self._save_record()
        path = str(self._record_path) if self._record_path else ""
        summary = ""
        if status == "completed" and self._record.get("kind") == "fixed-tasks":
            result_path = Path(self._record.get("output_path", ""))
            try:
                quality = json.loads(result_path.read_text(encoding="utf-8"))
                scored = [task for task in quality.get("tasks", []) if task.get("status") == "scored"]
                passed = sum(int(task.get("passed_checks", 0)) for task in scored)
                total = sum(int(task.get("total_checks", 0)) for task in scored)
                manual = sum(task.get("status") == "manual_review" for task in quality.get("tasks", []))
                summary = f" Automated criteria: {passed}/{total}; {manual} task(s) need manual review."
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        if speed_summary and not summary:
            summary = f" {speed_summary}"
        if quality_summary and not summary:
            summary = f" {quality_summary}"
        self.status_label.setText(f"{status.replace('_', ' ').capitalize()}.{summary} Run record: {path}")
        if self._activity_finished:
            self._activity_finished(f"Benchmark {status}. Run record saved: {path}{summary}")
        elif self._log_message:
            self._log_message(f"Benchmark {status}. Record saved: {path}{summary}")
        process = self._process
        self._process = None
        self._set_running(False)
        if (
            (self._record.get("kind") == "mc-speed" and self._record.get("mode") == "endpoint")
            or self._record.get("kind") in {"mc-speed", "mc-quality-score", "fixed-tasks", "mc-fit", "load_fit"}
        ):
            self.refresh_benchmark_history()
        if process:
            process.deleteLater()
        self._cancel_disposition = None
        self._process_session_isolated = False

    def _cancel_process(self, disposition: str, wait_for_finish: bool) -> None:
        process = self._process
        if process is None:
            return
        self._stop_requested = True
        self._cancel_disposition = disposition
        self.status_label.setText("Stopping benchmark process and its owned children…")
        _signal_evaluator_tree(process, self._process_session_isolated)
        if wait_for_finish:
            if process.state() != QProcess.ProcessState.NotRunning and not process.waitForFinished(7500):
                _signal_evaluator_tree(process, self._process_session_isolated, force=True)
                process.waitForFinished(1000)
            if self._process is process and process.state() == QProcess.ProcessState.NotRunning:
                self._process_finished(process, process.exitCode(), process.exitStatus())
        else:
            QTimer.singleShot(
                7500,
                lambda p=process, isolated=self._process_session_isolated: _signal_evaluator_tree(p, isolated, force=True)
                if self._process is p else None,
            )

    def stop_run(self) -> None:
        self._cancel_process("stopped", wait_for_finish=False)

    def _set_running(self, running: bool) -> None:
        self.run_speed_button.setEnabled(not running)
        self.run_endpoint_speed_button.setEnabled(not running and self.speed_endpoint_combo.isEnabled())
        self.run_quality_score_button.setEnabled(not running and self._quality_source_data is not None)
        self.run_quality_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def stop_on_close(self) -> None:
        self._stop_cpu_thermal_monitor()
        if self._history_cancel_event is not None:
            self._history_cancel_event.set()
        self._cancel_process("interrupted_by_app_close", wait_for_finish=True)
