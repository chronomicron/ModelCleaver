"""Defines the user-settings profile and JSON persistence boundary. Chooses a platform
configuration directory, migrates older search-path settings, and saves through a
same-directory temporary file before replacement; profile contents are user settings,
not a hardware snapshot.
Entry points: `load_profile()` and `save_profile()`; owned and synchronized by `MainWindow`.
Version history: see Git history for this file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sys


def default_profile_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "model-cleaver" / "profile.json"


@dataclass
class AppProfile:
    model_search_paths: list[str] | None = None
    selected_gpu_uuids: list[str] = field(default_factory=list)
    hardware_details_collapsed: bool = False
    active_tab: str = "Hardware"
    window_geometry: str = ""
    discovered_models: list[dict] = field(default_factory=list)
    model_scan_completed_utc: str = ""
    service_paths: dict[str, str] = field(default_factory=dict)
    extra_settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"schema_version": 4, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "AppProfile":
        if not isinstance(data, dict):
            raise ValueError("Profile root must be a JSON object.")
        paths = (
            [str(p) for p in data.get("model_search_paths", []) if isinstance(p, str)]
            if isinstance(data.get("model_search_paths"), list)
            else None
        )
        if paths is not None and int(data.get("schema_version", 1)) < 3:
            # Add newly supported standard folders once when upgrading an older profile.
            from model_cleaver.model_discovery import common_model_paths

            for default_path in common_model_paths():
                value = str(default_path)
                if value not in paths:
                    paths.append(value)
        return cls(
            model_search_paths=paths,
            selected_gpu_uuids=[str(v) for v in data.get("selected_gpu_uuids", []) if isinstance(v, str)],
            hardware_details_collapsed=bool(data.get("hardware_details_collapsed", False)),
            active_tab=str(data.get("active_tab", "Hardware")),
            window_geometry=str(data.get("window_geometry", "")),
            discovered_models=(
                [item for item in data.get("discovered_models", []) if isinstance(item, dict)]
                if isinstance(data.get("discovered_models", []), list)
                else []
            ),
            model_scan_completed_utc=str(data.get("model_scan_completed_utc", "")),
            service_paths={str(k): str(v) for k, v in data.get("service_paths", {}).items() if isinstance(k, str) and isinstance(v, str)}
            if isinstance(data.get("service_paths", {}), dict)
            else {},
            extra_settings=data.get("extra_settings", {}) if isinstance(data.get("extra_settings", {}), dict) else {},
        )


def load_profile(path: str | Path | None = None) -> AppProfile:
    profile_path = Path(path) if path is not None else default_profile_path()
    if not profile_path.exists():
        return AppProfile()
    try:
        return AppProfile.from_dict(json.loads(profile_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read profile at {profile_path}: {exc}") from exc


def save_profile(profile: AppProfile, path: str | Path | None = None) -> Path:
    profile_path = Path(path) if path is not None else default_profile_path()
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    # The temporary file shares the target directory so replace remains atomic on that filesystem.
    temporary_path = profile_path.with_suffix(profile_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(profile_path)
    return profile_path
