"""Top-level window assembles workflow pages and profile actions."""

from pathlib import Path

from PySide6.QtGui import QAction
from PySide6.QtCore import QByteArray
from PySide6.QtWidgets import QFileDialog, QLabel, QMainWindow, QMessageBox, QTabWidget

from model_cleaver.profile import AppProfile, default_profile_path, load_profile, save_profile
from model_cleaver.ui.diagnostics_page import DiagnosticsPage
from model_cleaver.ui.hardware_page import HardwarePage
from model_cleaver.ui.models_page import ModelsPage
from model_cleaver.ui.tools_page import ToolsPage


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Model Cleaver")
        self.resize(1180, 720)
        self._profile_warning = ""
        try:
            self.profile = load_profile()
        except ValueError as exc:
            self.profile = AppProfile()
            self._profile_warning = str(exc)

        self._create_menu()
        self.tabs = QTabWidget()
        self.hardware_page = HardwarePage(self.profile)
        self.models_page = ModelsPage(self.profile)
        self.models_page.profile_save_requested.connect(self.save_profile_automatically)
        self.models_page.scan()
        self.tools_page = ToolsPage()
        self.tabs.addTab(self.hardware_page, "Hardware")
        self.tabs.addTab(self.tools_page, "Software and Tools")
        self.tabs.addTab(self.models_page, "Models")
        self.tabs.addTab(QLabel("Fit planning will use measured hardware and runtime profiles."), "Fit Plan")
        self.tabs.addTab(QLabel("Benchmarking will follow after a reproducible runtime path is selected."), "Benchmarks")
        self.tabs.addTab(DiagnosticsPage(), "Diagnostics")
        self.setCentralWidget(self.tabs)
        if self.profile.window_geometry:
            self.restoreGeometry(QByteArray.fromHex(self.profile.window_geometry.encode("ascii")))
        for index in range(self.tabs.count()):
            if self.tabs.tabText(index) == self.profile.active_tab:
                self.tabs.setCurrentIndex(index)
                break
        self.statusBar().showMessage(
            f"Saved settings: {default_profile_path()}" if not self._profile_warning else self._profile_warning
        )

    def _create_menu(self) -> None:
        file_menu = self.menuBar().addMenu("Profile")
        save_action = QAction("Save profile as…", self)
        save_action.triggered.connect(self.save_profile_as)
        file_menu.addAction(save_action)
        load_action = QAction("Load profile…", self)
        load_action.triggered.connect(self.load_profile_from)
        file_menu.addAction(load_action)

    def _sync_profile(self) -> None:
        self.profile.model_search_paths = list(self.models_page.search_paths)
        self.profile.selected_gpu_uuids = self.hardware_page.selected_gpu_uuids()
        self.profile.hardware_details_collapsed = not self.hardware_page.details_toggle.isChecked()
        self.profile.active_tab = self.tabs.tabText(self.tabs.currentIndex())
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
        except OSError as exc:
            self.models_page.set_profile_save_status(f"Could not save the profile: {exc}")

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
        self.models_page.set_search_paths(loaded.model_search_paths)
        self.hardware_page.apply_profile(self.profile)
        for index in range(self.tabs.count()):
            if self.tabs.tabText(index) == loaded.active_tab:
                self.tabs.setCurrentIndex(index)
                break
        if loaded.window_geometry:
            self.restoreGeometry(QByteArray.fromHex(loaded.window_geometry.encode("ascii")))
        self.statusBar().showMessage(f"Profile loaded: {path}", 6000)

    def closeEvent(self, event) -> None:
        self._sync_profile()
        try:
            path = save_profile(self.profile)
            self.statusBar().showMessage(f"Settings saved: {path}")
        except OSError as exc:
            QMessageBox.warning(self, "Could not save settings", str(exc))
        super().closeEvent(event)
