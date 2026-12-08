"""Local model-folder and artifact inventory UI. Scans run through a Qt worker pool and
model_discovery.py, then update profile metadata; the page never downloads, opens, or
rewrites model artifacts.
Entry point: `ModelsPage`; instantiated by `MainWindow` and delegates filesystem recognition to `model_discovery.py`.
Version history: see Git history for this file."""

from datetime import datetime, timezone

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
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


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 ** 2:
        return f"{size / 1024:.1f} KiB"
    if size < 1024 ** 3:
        return f"{size / (1024 ** 2):.1f} MiB"
    return f"{size / (1024 ** 3):.2f} GiB"


class _SizeTableItem(QTableWidgetItem):
    def __init__(self, value: str, size_bytes: int) -> None:
        super().__init__(value)
        self.size_bytes = size_bytes

    def __lt__(self, other) -> bool:
        return self.size_bytes < getattr(other, "size_bytes", -1)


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


class ModelsPage(QWidget):
    search_paths_changed = Signal(list)
    profile_save_requested = Signal()
    activity_started = Signal(str)
    activity_finished = Signal(str)

    def __init__(self, profile: AppProfile) -> None:
        super().__init__()
        self.profile = profile
        self._scan_worker: _ScanWorker | None = None
        self._scan_pool = QThreadPool.globalInstance()
        initial = profile.model_search_paths
        self.search_paths = list(initial) if initial is not None else [str(path) for path in common_model_paths()]

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel("Search local model folders only. Model Cleaver does not download or modify model files.")
        )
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
        self.refresh_button = QPushButton("Scan for models")
        path_row.addWidget(self.path_entry, 1)
        path_row.addWidget(self.add_path_button)
        path_row.addWidget(self.browse_button)
        path_row.addWidget(self.remove_button)
        path_row.addWidget(self.refresh_button)
        layout.addLayout(path_row)

        self.results_label = QLabel("No local model scan has been run.")
        layout.addWidget(self.results_label)
        self.results = QTableWidget(0, 4)
        self.results.setColumnCount(5)
        self.results.setHorizontalHeaderLabels(["Model", "Artifact", "Format", "File size", "Location"])
        self.results.horizontalHeader().setStretchLastSection(True)
        self.results.setSortingEnabled(True)
        layout.addWidget(self.results, 1)

        self.add_path_button.clicked.connect(self.add_typed_path)
        self.path_entry.returnPressed.connect(self.add_typed_path)
        self.browse_button.clicked.connect(self.browse_path)
        self.remove_button.clicked.connect(self.remove_selected_path)
        self.refresh_button.clicked.connect(self.scan)
        self._refresh_locations()
        self._show_saved_artifacts()

    def set_search_paths(self, paths: list[str] | None) -> None:
        self.search_paths = (
            list(dict.fromkeys(paths))
            if paths is not None
            else [str(path) for path in common_model_paths()]
        )
        self._refresh_locations()
        self.scan()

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
                artifacts.append(
                    ModelArtifact(
                        name=str(item["name"]),
                        format=str(item["format"]),
                        size_bytes=int(item["size_bytes"]),
                        path=str(item["path"]),
                        model_name=str(item.get("model_name") or model_name_for_path(item["path"])),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        if artifacts:
            self._display_artifacts(artifacts)
            self.results_label.setText(
                f"Showing {len(artifacts)} saved model artifact(s); refreshing the scan now."
            )

    def add_typed_path(self) -> None:
        value = self.path_entry.text().strip()
        if not value:
            return
        self._add_path(value)
        self.path_entry.clear()

    def browse_path(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a model folder")
        if path:
            self._add_path(path)

    def _add_path(self, value: str) -> None:
        from pathlib import Path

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
        if row < 0:
            return
        del self.search_paths[row]
        self._refresh_locations()
        self.scan()

    def scan(self) -> None:
        if self._scan_worker is not None:
            return
        self.refresh_button.setEnabled(False)
        self.results_label.setText("Scanning selected folders for local model artifacts…")
        self.activity_started.emit("Scanning model folders")
        worker = _ScanWorker(list(self.search_paths))
        self._scan_worker = worker
        worker.signals.finished.connect(self._scan_finished)
        self._scan_pool.start(worker)

    def _scan_finished(self, artifacts: list[ModelArtifact], error: str) -> None:
        self._scan_worker = None
        self.refresh_button.setEnabled(True)
        if error:
            self.results_label.setText(f"The model scan could not finish: {error}")
            self.activity_finished.emit(f"Model scan failed: {error}")
            return
        self._display_artifacts(artifacts)
        total_bytes = sum(item.size_bytes for item in artifacts)
        self.profile.discovered_models = [
            {
                "name": item.name,
                "format": item.format,
                "size_bytes": item.size_bytes,
                "path": item.path,
                "model_name": item.model_name,
            }
            for item in artifacts
        ]
        self.profile.model_scan_completed_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.results_label.setText(
            f"Found {len(artifacts)} model weight file(s), {_human_size(total_bytes)} total. Saving profile…"
        )
        self.activity_finished.emit(f"Model scan found {len(artifacts)} weight file(s).")
        self.profile_save_requested.emit()

    def set_profile_save_status(self, message: str) -> None:
        count = len(self.profile.discovered_models)
        self.results_label.setText(f"Found {count} model weight file(s). {message}")

    def _display_artifacts(self, artifacts: list[ModelArtifact]) -> None:
        self.results.setSortingEnabled(False)
        self.results.setRowCount(len(artifacts))
        for row, artifact in enumerate(artifacts):
            values = (
                artifact.model_name or model_name_for_path(artifact.path),
                artifact.name,
                artifact.format,
                artifact.path,
            )
            for column, value in enumerate(values[:3]):
                self.results.setItem(row, column, QTableWidgetItem(value))
            self.results.setItem(row, 3, _SizeTableItem(_human_size(artifact.size_bytes), artifact.size_bytes))
            self.results.setItem(row, 4, QTableWidgetItem(values[3]))
        self.results.setSortingEnabled(True)
