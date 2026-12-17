"""Application shell that builds navigation, workflow pages, shared console, menus, and
the optimization-plan panel. Coordinates profile load/save and owns a runtime controller
that relays probe state and user actions between pages; inventory and process execution
remain in their owning modules. Closing the window stops active benchmark work and saves user settings.
Entry point: `MainWindow`; constructed by `ui.app.run()` and coordinates pages, shared state, and profile lifecycle.
Version history: see Git history for this file."""

from pathlib import Path

from PySide6.QtCore import QByteArray, QTimer, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from model_cleaver.profile import AppProfile, default_profile_path, load_profile, save_profile
from model_cleaver.runtime_controller import RuntimeController
from model_cleaver.ui.console import RunConsole
from model_cleaver.ui.benchmarks_page import BenchmarksPage
from model_cleaver.ui.diagnostics_page import DiagnosticsPage
from model_cleaver.ui.hardware_page import HardwarePage
from model_cleaver.ui.metal import RivetedFrame
from model_cleaver.ui.models_page import ModelsPage
from model_cleaver.ui.services_page import ServicesPage
from model_cleaver.ui.tools_page import ToolsPage
from model_cleaver.ui.workflow_pages import WorkflowPage


class MainWindow(QMainWindow):
    NAV_ITEMS = [
        ("Hardware", "▣", "Detected cards and system details"),
        ("Software", "⌘", "Drivers, runtimes, and tools"),
        ("Services", "◉", "Local AI services and applications"),
        ("Models", "▤", "Local model inventory"),
        ("Quantization", "◈", "Weight formats and conversion plans"),
        ("Placement", "⇄", "GPU, CPU, and memory placement"),
        ("Fit Plan", "⌖", "Prepare a repeatable optimization run"),
        ("Benchmarks", "▥", "Compare baseline and optimized results"),
        ("Diagnostics", "⚙", "Self-checks and troubleshooting"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Model Cleaver — Local AI Optimization")
        self.resize(1480, 900)
        self.setMinimumSize(1100, 720)
        self._profile_warning = ""
        try:
            self.profile = load_profile()
        except ValueError as exc:
            self.profile = AppProfile()
            self._profile_warning = str(exc)

        self._build_ui()
        self._build_menus()
        if self.profile.window_geometry:
            self.restoreGeometry(QByteArray.fromHex(self.profile.window_geometry.encode("ascii")))
        self._restore_active_page()
        self.statusBar().showMessage(
            f"Settings: {default_profile_path()}" if not self._profile_warning else self._profile_warning
        )
        self.console.write("Model Cleaver interface ready.")
        self.console.write("Benchmark commands write live output and durable run records here.")

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("appRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(10)
        root_layout.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(10)
        self.nav_scroll = QScrollArea()
        self.nav_scroll.setObjectName("navScroll")
        self.nav_scroll.setWidgetResizable(True)
        self.nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav_scroll.setMinimumWidth(214)
        self.nav_scroll.setMaximumWidth(232)
        self.nav_scroll.setWidget(self._build_navigation())
        body.addWidget(self.nav_scroll)

        center_splitter = QSplitter(Qt.Orientation.Vertical)
        center_splitter.setObjectName("centerSplitter")
        self.pages = QStackedWidget()
        self.pages.setObjectName("pageStack")
        self.console = RunConsole()
        self.runtime_controller = RuntimeController()

        self.hardware_page = HardwarePage(self.profile)
        self.hardware_page.profile_save_requested.connect(self.save_profile_settings)
        self.services_page = ServicesPage(self.profile, self.console.write, self.runtime_controller)
        self.services_page.profile_save_requested.connect(self.save_profile_settings)
        self.models_page = ModelsPage(self.profile, self.runtime_controller)
        self.models_page.profile_save_requested.connect(self.save_profile_automatically)
        self.models_page.activity_started.connect(self.console.start_activity)
        self.models_page.activity_finished.connect(self.console.stop_activity)
        self.models_page.scan()
        self.tools_page = ToolsPage(
            self.profile,
            self.console.write,
            lambda: self.services_page.service_paths,
            self.services_page.benchmark_server_candidates,
        )
        self.tools_page.profile_save_requested.connect(self.save_profile_settings)
        self.tools_page.inventory_changed.connect(self.runtime_controller.publish_software_inventory)
        self.tools_page.manage_service_requested.connect(self._manage_service_from_software)
        self.tools_page.service_path_override_requested.connect(self._save_service_path_from_software)
        self.diagnostics_page = DiagnosticsPage(self.console.write)
        self.benchmarks_page = BenchmarksPage(
            self.profile,
            self.console.write,
            self.console.start_activity,
            self.console.stop_activity,
            self.hardware_page.selected_gpu_uuids,
            self.services_page.benchmark_server_candidates,
            self.console.write_warning,
            self.console.write_info,
        )
        self.models_page.activity_finished.connect(lambda _message: self.benchmarks_page.refresh_models())
        self.benchmarks_page.profile_save_requested.connect(self.save_profile_settings)
        self.runtime_controller.model_load_state_changed.connect(self._model_load_state_changed)

        self.page_by_name: dict[str, QWidget] = {
            "Hardware": self.hardware_page,
            "Software": self.tools_page,
            "Services": self.services_page,
            "Models": self.models_page,
            "Quantization": WorkflowPage(
                "Quantization strategy",
                "Build candidate weight formats from an unchanged source model, then compare footprint and task quality.",
                [
                    ("Source", "Choose a discovered model artifact and record its revision or hash."),
                    ("Candidates", "Plan supported formats from higher to lower precision."),
                    ("Quality gate", "Keep fixed task checks alongside size, load memory, and speed."),
                ],
            ),
            "Placement": WorkflowPage(
                "Placement strategy",
                "Plan device assignments from measured memory and throughput for the selected topology.",
                [
                    ("Devices", "Use selected GPUs and record UUID, bus ID, free memory, and link topology."),
                    ("Split search", "Compare layer-based ratios first; add tensor splitting only when supported."),
                    ("Runtime buffers", "Reserve measured space for KV cache, scratch buffers, and CUDA allocations."),
                ],
            ),
            "Fit Plan": WorkflowPage(
                "Prepare an unattended optimization run",
                "The intended run captures a baseline, explores compatible quantization and placement variants, validates quality, and saves a comparison report.",
                [
                    ("1 · Baseline", "Run fixed prompts and quality checks on the current model and settings."),
                    ("2 · Explore", "Try a declared queue of weight formats, context/KV settings, and device splits."),
                    ("3 · Validate", "Keep only variants that load and meet the selected quality and memory goals."),
                    ("4 · Report", "Save all settings, logs, artifacts, and before/after measurements for review."),
                ],
            ),
            "Benchmarks": self.benchmarks_page,
            "Diagnostics": self.diagnostics_page,
        }
        for name, _glyph, _description in self.NAV_ITEMS:
            self.pages.addWidget(self.page_by_name[name])

        self.page_heading = QLabel("Hardware")
        self.page_heading.setObjectName("pageHeading")
        self.page_subtitle = QLabel("Detected devices and the system resources available for this session.")
        self.page_subtitle.setObjectName("pageSubtitle")
        page_header = QFrame()
        page_header.setObjectName("pageHeader")
        page_header_layout = QVBoxLayout(page_header)
        page_header_layout.setContentsMargins(15, 12, 15, 10)
        page_header_layout.setSpacing(3)
        page_header_layout.addWidget(self.page_heading)
        page_header_layout.addWidget(self.page_subtitle)

        self.content_frame = QFrame()
        self.content_frame.setObjectName("contentFrame")
        content_layout = QVBoxLayout(self.content_frame)
        content_layout.setContentsMargins(10, 8, 10, 10)
        content_layout.setSpacing(7)
        content_layout.addWidget(page_header)
        content_layout.addWidget(self.pages, 1)
        center_splitter.addWidget(self.content_frame)
        center_splitter.addWidget(self.console)
        center_splitter.setStretchFactor(0, 7)
        center_splitter.setStretchFactor(1, 3)
        center_splitter.setSizes([580, 220])
        body.addWidget(center_splitter, 1)

        self.plan_panel = self._build_plan_panel()
        body.addWidget(self.plan_panel)
        root_layout.addLayout(body, 1)
        self.setCentralWidget(root)

    def _build_header(self) -> QWidget:
        header = RivetedFrame()
        header.setObjectName("topChrome")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(14, 8, 10, 8)
        layout.setSpacing(12)
        brand_mark = QLabel("⬡")
        brand_mark.setObjectName("brandMark")
        layout.addWidget(brand_mark)
        title_stack = QVBoxLayout()
        title_stack.setSpacing(0)
        title = QLabel("MODEL CLEAVER")
        title.setObjectName("appTitle")
        subtitle = QLabel("LOCAL MODEL OPTIMIZATION WORKBENCH")
        subtitle.setObjectName("appSubtitle")
        title_stack.addWidget(title)
        title_stack.addWidget(subtitle)
        layout.addLayout(title_stack)
        layout.addSpacing(16)

        self.menu_buttons: list[QToolButton] = []
        for name in ("File", "Edit", "View", "Tools", "Help"):
            button = QToolButton()
            button.setText(name)
            button.setObjectName("menuButton")
            button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            button.setMenu(QMenu(button))
            layout.addWidget(button)
            self.menu_buttons.append(button)
        layout.addStretch(1)

        self.header_status = QLabel("●  READY")
        self.header_status.setObjectName("readyBadge")
        layout.addWidget(self.header_status)
        return header

    def _build_navigation(self) -> QWidget:
        holder = QWidget()
        holder.setObjectName("navHolder")
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(2, 2, 2, 6)
        layout.setSpacing(7)
        heading = QLabel("WORKSPACE")
        heading.setObjectName("sectionEyebrow")
        layout.addWidget(heading)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(7)
        self.nav_buttons: dict[str, QPushButton] = {}
        for index, (name, glyph, description) in enumerate(self.NAV_ITEMS):
            button = QPushButton(f"{glyph}\n{name}")
            button.setObjectName("navTile")
            button.setCheckable(True)
            button.setToolTip(description)
            button.setMinimumHeight(84)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda checked=False, target=name: self.show_page(target))
            self.nav_buttons[name] = button
            grid.addWidget(button, index // 2, index % 2)
        layout.addLayout(grid)
        layout.addStretch(1)
        note = QLabel("Select a workspace section. Local files are never changed by discovery scans.")
        note.setObjectName("navNote")
        note.setWordWrap(True)
        layout.addWidget(note)
        return holder

    def _build_plan_panel(self) -> QWidget:
        panel = RivetedFrame(("top_left", "bottom_left"))
        panel.setObjectName("planPanel")
        panel.setMinimumWidth(248)
        panel.setMaximumWidth(284)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(13, 15, 13, 13)
        layout.setSpacing(10)
        title = QLabel("OPTIMIZATION PLAN")
        title.setObjectName("planTitle")
        layout.addWidget(title)
        intro = QLabel("A repeatable run that can be left working unattended.")
        intro.setObjectName("planIntro")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.plan_steps: list[QLabel] = []
        step_texts = [
            "Capture baseline speed and task quality",
            "Build quantization and placement candidates",
            "Measure memory, prompt speed, and decode",
            "Validate candidates against quality checks",
            "Save a before / after report and run logs",
        ]
        for number, text in enumerate(step_texts, start=1):
            row = QHBoxLayout()
            row.setSpacing(9)
            badge = QLabel(str(number))
            badge.setObjectName("stepBadge")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label = QLabel(text)
            label.setObjectName("stepText")
            label.setWordWrap(True)
            row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label, 1)
            layout.addLayout(row)
            self.plan_steps.append(label)

        layout.addStretch(1)
        self.run_status = QLabel("RUN ENGINE NOT CONNECTED")
        self.run_status.setObjectName("runStatus")
        self.run_status.setWordWrap(True)
        layout.addWidget(self.run_status)
        self.start_button = QPushButton("▶  Start run")
        self.start_button.setObjectName("startButton")
        self.start_button.setEnabled(False)
        self.start_button.setToolTip("The optimization workflow engine will enable this control in a later milestone.")
        layout.addWidget(self.start_button)
        control_row = QHBoxLayout()
        self.pause_button = QPushButton("Ⅱ  Pause")
        self.stop_button = QPushButton("■  Stop")
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.pause_button.setToolTip("Pause becomes available when the optimization worker is connected.")
        self.stop_button.setToolTip("Stop becomes available when the optimization worker is connected.")
        control_row.addWidget(self.pause_button)
        control_row.addWidget(self.stop_button)
        layout.addLayout(control_row)
        return panel

    def _build_menus(self) -> None:
        file_menu, edit_menu, view_menu, tools_menu, help_menu = [b.menu() for b in self.menu_buttons]
        save_action = QAction("Save profile as…", self)
        save_action.triggered.connect(self.save_profile_as)
        file_menu.addAction(save_action)
        load_action = QAction("Load profile…", self)
        load_action.triggered.connect(self.load_profile_from)
        file_menu.addAction(load_action)
        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        clear_log = QAction("Clear visible run output", self)
        clear_log.triggered.connect(self.console.clear_view)
        edit_menu.addAction(clear_log)

        show_plan = QAction("Show optimization plan", self)
        show_plan.triggered.connect(lambda: self.show_page("Fit Plan"))
        view_menu.addAction(show_plan)
        show_log = QAction("Show run output", self)
        show_log.triggered.connect(self.console.focus_output)
        view_menu.addAction(show_log)

        open_logs = QAction("Open log folder", self)
        open_logs.triggered.connect(self.console.open_log_folder)
        tools_menu.addAction(open_logs)
        refresh_hardware = QAction("Refresh hardware", self)
        refresh_hardware.triggered.connect(self.hardware_page.refresh)
        tools_menu.addAction(refresh_hardware)
        refresh_models = QAction("Scan for models", self)
        refresh_models.triggered.connect(self.models_page.scan)
        tools_menu.addAction(refresh_models)
        refresh_software = QAction("Scan software inventory", self)
        refresh_software.triggered.connect(self.tools_page.refresh)
        tools_menu.addAction(refresh_software)

        about = QAction("About Model Cleaver", self)
        about.triggered.connect(self.show_about)
        help_menu.addAction(about)

    def _restore_active_page(self) -> None:
        aliases = {"Software and Tools": "Software", "Fit Plan": "Fit Plan"}
        target = aliases.get(self.profile.active_tab, self.profile.active_tab)
        if target not in self.nav_buttons:
            target = "Hardware"
        self.show_page(target)

    def _manage_service_from_software(self, service_id: str) -> None:
        """Route runtime actions to the existing Services controls."""
        self.show_page("Services")
        if service_id == "ollama":
            self.statusBar().showMessage("Ollama controls and live readiness are on Services.")
        elif service_id == "bonsai":
            self.statusBar().showMessage("llama.cpp / Bonsai runtime controls and live readiness are on Services.")

    def _save_service_path_from_software(self, service_id: str, path: str) -> None:
        """Save a located application folder through the Services path owner."""
        self.services_page._save_path(service_id, path)
        self.tools_page.refresh()

    def show_page(self, name: str) -> None:
        if name not in self.page_by_name:
            return
        self.pages.setCurrentWidget(self.page_by_name[name])
        self.page_heading.setText(name if name != "Software" else "Software and Tools")
        descriptions = {
            "Hardware": "Detected devices and system resources available for this session.",
            "Software": "Inventory the home AI lab and check software readiness for a selected workflow.",
            "Models": "Find local model files and manage the folders included in discovery.",
            "Quantization": "Compare model formats and plan quality-preserving footprint reductions.",
            "Placement": "Plan GPU, CPU, and memory placement for the selected topology.",
            "Fit Plan": "Prepare a measurable, unattended optimization workflow.",
            "Benchmarks": "Run llama-bench speed measurements and fixed task checks against a local model server.",
            "Diagnostics": "Check application dependencies and report setup guidance.",
        }
        self.page_subtitle.setText(descriptions.get(name, ""))
        for key, button in self.nav_buttons.items():
            button.setChecked(key == name)
        self.profile.active_tab = name
        if name == "Benchmarks":
            self.benchmarks_page.refresh_models()
            self.benchmarks_page.detect_active_server()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Model Cleaver",
            "Model Cleaver helps plan, compare, and reproduce local model optimization experiments.\n\n"
            "Long-running optimization workers and automated benchmark orchestration are planned next.",
        )

    def _model_load_state_changed(self, state: dict) -> None:
        if state.get("status") != "loaded":
            return

        def refresh_benchmarks() -> None:
            self.services_page.refresh_status()
            self.benchmarks_page.refresh_models()
            self.benchmarks_page.detect_active_server()

        # Let the Models worker publish its final service snapshot before Benchmarks probes endpoints.
        QTimer.singleShot(0, refresh_benchmarks)

    def _sync_profile(self) -> None:
        self.profile.model_search_paths = list(self.models_page.search_paths)
        self.profile.selected_gpu_uuids = self.hardware_page.selected_gpu_uuids()
        # Keep the legacy field round-trippable for older profiles; category pages no longer use it.
        self.profile.service_paths = dict(self.services_page.service_paths)
        self.profile.active_tab = next(
            (name for name, page in self.page_by_name.items() if page is self.pages.currentWidget()),
            "Hardware",
        )
        self.profile.window_geometry = bytes(self.saveGeometry().toHex()).decode("ascii")

    def save_profile_as(self) -> None:
        self._sync_profile()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Model Cleaver profile", "model-cleaver-profile.json", "JSON profiles (*.json)"
        )
        if not path:
            return
        try:
            saved = save_profile(self.profile, path)
            self.statusBar().showMessage(f"Profile saved: {saved}", 6000)
        except OSError as exc:
            QMessageBox.critical(self, "Could not save profile", str(exc))

    def save_profile_automatically(self) -> None:
        self._sync_profile()
        try:
            path = save_profile(self.profile)
            self.models_page.set_profile_save_status(f"Model list and settings saved to {path}.")
            self.console.write(f"Model inventory saved to profile: {path}")
        except OSError as exc:
            self.models_page.set_profile_save_status(f"Could not save the profile: {exc}")
            self.console.write(f"Profile save error: {exc}")

    def save_profile_settings(self) -> None:
        self._sync_profile()
        try:
            path = save_profile(self.profile)
            self.statusBar().showMessage(f"Settings saved: {path}", 6000)
            self.console.write(f"Profile settings saved to: {path}")
        except OSError as exc:
            self.console.write(f"Profile save error: {exc}")

    def load_profile_from(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Model Cleaver profile", str(Path.home()), "JSON profiles (*.json)"
        )
        if not path:
            return
        try:
            loaded = load_profile(path)
        except ValueError as exc:
            QMessageBox.critical(self, "Could not load profile", str(exc))
            return
        self.profile.model_search_paths = loaded.model_search_paths
        self.profile.selected_gpu_uuids = loaded.selected_gpu_uuids
        self.profile.hardware_details_collapsed = loaded.hardware_details_collapsed
        self.profile.active_tab = loaded.active_tab
        self.profile.window_geometry = loaded.window_geometry
        self.profile.discovered_models = loaded.discovered_models
        self.profile.model_scan_completed_utc = loaded.model_scan_completed_utc
        self.profile.extra_settings = loaded.extra_settings
        self.profile.service_paths = loaded.service_paths
        self.models_page.apply_profile(self.profile)
        self.hardware_page.apply_profile(self.profile)
        self.services_page.apply_profile(self.profile)
        self.tools_page.apply_profile(self.profile)
        self.benchmarks_page.apply_profile_settings()
        self._restore_active_page()
        if loaded.window_geometry:
            self.restoreGeometry(QByteArray.fromHex(loaded.window_geometry.encode("ascii")))
        self.statusBar().showMessage(f"Profile loaded: {path}", 6000)

    def closeEvent(self, event) -> None:
        self.benchmarks_page.stop_on_close()
        self._sync_profile()
        try:
            path = save_profile(self.profile)
            self.statusBar().showMessage(f"Settings saved: {path}")
        except OSError as exc:
            QMessageBox.warning(self, "Could not save settings", str(exc))
        self.console.close_log()
        super().closeEvent(event)
