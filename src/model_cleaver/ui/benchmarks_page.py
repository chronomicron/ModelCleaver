"""Prepare and launch standalone speed/quality evaluators from the Benchmarks page.

Speed measurements are owned by the Qt-independent ``mc-speed`` CLI; this widget
writes its config, runs it asynchronously, validates its JSON result, and keeps each
run's raw output inspectable. Existing fixed-task checks still use their current
runner. Nothing here downloads models or changes weights. GPU selection comes from
the Hardware page.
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
import shutil
import statistics
import sys
import uuid

from PySide6.QtCore import QProcess, QProcessEnvironment, QStandardPaths, QTimer, Qt, QUrl, Signal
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
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.profile import AppProfile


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


class BenchmarksPage(QWidget):
    """Runs llama-bench and the project's fixed local quality prompt suite."""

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
        self._activity_label = ""
        self._stop_requested = False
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
        # Refresh this read-only inventory before making a choice; only verified ready
        # services and exact API-reported model IDs are eligible for the capture mode.
        candidates = self._server_candidates() if self._server_candidates else []
        self._refresh_speed_endpoint_choices(candidates)
        selection = self.speed_endpoint_combo.currentData()
        if not isinstance(selection, dict):
            self.status_label.setText("No verified ready local endpoint/model is available. Start and verify one in Services, then refresh detection.")
            return
        selected_id = selection.get("selected_model_id")
        service_id = selection.get("service_id")
        if not isinstance(selected_id, str) or not selected_id or not isinstance(service_id, str):
            self.status_label.setText("The selected endpoint does not have a verified exact model ID.")
            return
        chat_url = selection.get("url", "")
        if not isinstance(chat_url, str) or not chat_url.startswith("http://127.0.0.1:"):
            self.status_label.setText("Only verified loopback endpoints are supported by mc-speed endpoint capture.")
            return
        base = chat_url.split("/v1/chat/completions", 1)[0]
        if service_id == "ollama":
            runtime = {"name": selection.get("service", "Ollama"), "endpoint": base + "/api/chat", "protocol": "ollama-chat", "models_endpoint": base + "/api/ps"}
        else:
            runtime = {"name": selection.get("service", "Local service"), "endpoint": chat_url, "protocol": "openai-chat-completions"}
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
        arguments = ["-m", "model_cleaver.speed_evaluator", "--config", str(self._speed_config_path), "--output", str(self._speed_result_path)]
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
        result = json.loads(self._speed_result_path.read_text(encoding="utf-8"))
        expected_schema = {"name": "model_cleaver.speed_result", "version": 1}
        if not isinstance(result, dict) or result.get("result_schema") != expected_schema or result.get("schema_version") != 1:
            raise ValueError("result schema/version is missing or unsupported")
        if result.get("status") not in {"completed", "partial_failed", "preflight_failed", "identity_changed", "identity_end_unavailable", "running", "interrupted"}:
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
        status = "stopped" if self._stop_requested else ("completed" if ok else "failed")
        self._finish_record(status, exit_code, "" if ok or self._stop_requested else f"Process exit status: {exit_status}")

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
                elif status == "stopped":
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
        self.status_label.setText(f"{status.replace('_', ' ').capitalize()}.{summary} Run record: {path}")
        if self._activity_finished:
            self._activity_finished(f"Benchmark {status}. Run record saved: {path}{summary}")
        elif self._log_message:
            self._log_message(f"Benchmark {status}. Record saved: {path}{summary}")
        process = self._process
        self._process = None
        self._set_running(False)
        if process:
            process.deleteLater()

    def stop_run(self) -> None:
        process = self._process
        if process is None:
            return
        self._stop_requested = True
        self.status_label.setText("Stopping benchmark process…")
        process.terminate()
        QTimer.singleShot(8000, lambda p=process: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)

    def _set_running(self, running: bool) -> None:
        self.run_speed_button.setEnabled(not running)
        self.run_endpoint_speed_button.setEnabled(not running and self.speed_endpoint_combo.isEnabled())
        self.run_quality_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def stop_on_close(self) -> None:
        process = self._process
        if process is None:
            return
        self._stop_cpu_thermal_monitor()
        self._stop_requested = True
        self._record["status"] = "interrupted_by_app_close"
        self._record["finished_utc"] = _utc_now()
        self._save_record()
        process.kill()
