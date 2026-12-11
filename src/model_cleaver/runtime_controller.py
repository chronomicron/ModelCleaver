"""Share live runtime, model-selection, and software-discovery facts across UI pages.

`MainWindow` creates one controller and passes it to Models and Services while wiring
Software inventory updates into it. Services remains the backend owner of process and
endpoint probes; the controller relays structured snapshots/signals and distinct user
selection/load-operation state without persisting live process truth.
Entry point: `RuntimeController`; owned by `MainWindow`.
Version history: see Git history for this file.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class RuntimeController(QObject):
    """Relay service-owned runtime facts and explicit model actions between pages."""

    runtime_state_changed = Signal(str, dict)
    runtime_output = Signal(str, str, bool)
    runtime_configuration_changed = Signal(str, str)
    model_selection_changed = Signal(dict)
    model_load_state_changed = Signal(dict)
    software_inventory_changed = Signal(dict)
    runtime_refresh_requested = Signal(str)
    model_inspector_snapshot_changed = Signal(dict)
    model_inspector_refresh_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._runtime_states: dict[str, dict] = {}
        self._model_selection: dict = {}
        self._model_load_state: dict = {"status": "idle", "message": "No load requested."}
        self._software_inventory: dict = {}
        self._model_inspector_snapshot: dict = {}
        self._service_backend = None

    def register_service_backend(self, backend) -> None:
        """Attach the Services-owned process/API adapter used for explicit operations."""
        self._service_backend = backend

    def publish_runtime_state(self, snapshot: dict) -> None:
        service_id = str(snapshot.get("service_id", ""))
        if not service_id:
            return
        self._runtime_states[service_id] = dict(snapshot)
        self.runtime_state_changed.emit(service_id, dict(snapshot))

    def runtime_state(self, service_id: str, refresh: bool = False) -> dict:
        if refresh and self._service_backend is not None:
            snapshot = self._service_backend.runtime_state(service_id, refresh=True)
            return dict(snapshot)
        return dict(self._runtime_states.get(service_id, {}))

    def request_runtime_refresh(self, service_id: str) -> None:
        self.runtime_refresh_requested.emit(service_id)

    def publish_runtime_configuration(self, service_id: str, path: str) -> None:
        self.runtime_configuration_changed.emit(service_id, path)

    def select_model_variant(self, selection: dict) -> None:
        self._model_selection = dict(selection)
        self.model_selection_changed.emit(dict(selection))

    def model_selection(self) -> dict:
        return dict(self._model_selection)

    def publish_model_load_state(self, state: dict) -> None:
        self._model_load_state = dict(state)
        self.model_load_state_changed.emit(dict(state))

    def model_load_state(self) -> dict:
        return dict(self._model_load_state)

    def publish_software_inventory(self, inventory: dict) -> None:
        self._software_inventory = dict(inventory)
        self.software_inventory_changed.emit(dict(inventory))

    def software_inventory(self) -> dict:
        return dict(self._software_inventory)

    def publish_model_inspector_snapshot(self, snapshot: dict) -> None:
        """Relay the latest read-only process/API placement snapshot from Services."""
        self._model_inspector_snapshot = dict(snapshot)
        self.model_inspector_snapshot_changed.emit(dict(snapshot))

    def model_inspector_snapshot(self) -> dict:
        return dict(self._model_inspector_snapshot)

    def request_model_inspector_refresh(self) -> None:
        """Ask Services, the snapshot owner, to run one background collection."""
        self.model_inspector_refresh_requested.emit()

    def _backend_call(self, method: str, *args, **kwargs):
        if self._service_backend is None:
            return None
        operation = getattr(self._service_backend, method, None)
        return operation(*args, **kwargs) if callable(operation) else None

    def start_service(self, service_id: str):
        return self._backend_call("start_service", service_id)

    def stop_service(self, service_id: str):
        return self._backend_call("stop_service", service_id)

    def has_managed_process(self, service_id: str) -> bool:
        return bool(self._backend_call("has_managed_process", service_id))

    def llama_server_executables(self) -> list:
        return list(self._backend_call("llama_server_executables") or [])

    def ollama_local_models(self) -> list:
        return list(self._backend_call("ollama_local_models") or [])

    def start_llama_server_for_model(self, model_path: str, executable_path: str = "", alias: str = "",
                                     extra_args: list[str] | None = None):
        result = self._backend_call("start_llama_server_for_model", model_path, executable_path, alias, extra_args)
        return result if result is not None else (False, "Services is not available to start a runtime.")
