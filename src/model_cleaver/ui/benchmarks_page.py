"""Benchmark setup and execution UI for llama-bench speed runs and fixed quality tasks
against a running local chat endpoint. Uses Qt process APIs for asynchronous output,
stop handling, and run-record/log files under application data; it does not download
models or change their weights. GPU selection is supplied by the Hardware page.
Entry point: `BenchmarksPage`; instantiated by `MainWindow` and supplied selected GPU IDs and service candidates.
Version history: see Git history for this file."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, QStandardPaths, QTimer, Qt, Signal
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
        arguments = [
            "-m", str(Path(model_path).resolve()),
            "-p", str(self.prompt_tokens.value()),
            "-n", str(self.output_tokens.value()),
            "-r", str(self.repeats.value()),
            "-ngl", str(self.gpu_layers.value()),
        ]
        split = self.tensor_split.text().strip()
        if split:
            arguments.extend(["-ts", split])
        selected_uuids = list(self._selected_gpu_uuids()) if self._selected_gpu_uuids else []
        devices = self.cuda_devices.text().strip()
        if not devices and selected_uuids:
            devices = ",".join(selected_uuids)
        environment = {"CUDA_VISIBLE_DEVICES": devices} if devices else None
        stat = Path(model_path).stat()
        self._record = {
            "model": {"path": str(Path(model_path).resolve()), "file_size_bytes": stat.st_size, "modified_ns": stat.st_mtime_ns},
            "workload": {
                "prompt_tokens": self.prompt_tokens.value(),
                "generation_tokens": self.output_tokens.value(),
                "repeats": self.repeats.value(),
                "gpu_layers": self.gpu_layers.value(),
                "tensor_split": split or None,
                "visible_cuda_devices": devices or "runtime default",
                "profile_selected_gpu_uuids": selected_uuids,
            },
        }
        details = self._record.copy()
        if not self._begin_process(str(binary.resolve()), arguments, "llama-bench", label, environment):
            return
        self._record.update(details)
        self._save_record()
        self._save_benchmark_settings()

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
        self.profile.extra_settings["benchmark_settings"] = {
            "llama_bench_path": self.llama_bench_path.text().strip(),
            "run_label": self.run_label.currentText(),
            "prompt_tokens": self.prompt_tokens.value(),
            "output_tokens": self.output_tokens.value(),
            "repeats": self.repeats.value(),
            "gpu_layers": self.gpu_layers.value(),
            "cuda_devices": self.cuda_devices.text().strip(),
            "tensor_split": self.tensor_split.text().strip(),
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
        if self._log_message:
            prefix = "[benchmark stderr] " if is_error else "[benchmark] "
            for line in text.splitlines():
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
        ok = exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0
        status = "stopped" if self._stop_requested else ("completed" if ok else "failed")
        self._finish_record(status, exit_code, "" if ok or self._stop_requested else f"Process exit status: {exit_status}")

    def _finish_record(self, status: str, exit_code: int | None, error: str) -> None:
        self._stop_cpu_thermal_monitor()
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
        QTimer.singleShot(5000, lambda p=process: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)

    def _set_running(self, running: bool) -> None:
        self.run_speed_button.setEnabled(not running)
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
