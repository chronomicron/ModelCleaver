"""Read-only checks for the active Python environment and selected local tools. Uses
standard-library package metadata and bounded subprocess queries, reports missing
requirements with guidance, and never installs software or starts model workloads.
Entry points: `run_diagnostics()` and `format_report()`; called by `__main__` and the Diagnostics/Tools pages.
Version history: see Git history for this file."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata, util
from shutil import which
import platform
import subprocess
import sys

from model_cleaver import __version__


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    version: str = ""
    location: str = ""
    guidance: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in {"ready", "optional"}


def _package_check(distribution: str, import_name: str, *, required: bool) -> Check:
    try:
        package_version = metadata.version(distribution)
        location = util.find_spec(import_name)
        path = location.origin if location and location.origin else "location unavailable"
        return Check(
            name=distribution,
            status="ready",
            version=package_version,
            location=path,
        )
    except metadata.PackageNotFoundError:
        return Check(
            name=distribution,
            status="missing" if required else "optional",
            guidance=f"Install with: python -m pip install {distribution}",
            detail="not installed in the active Python environment",
        )
    except (ImportError, ValueError) as exc:
        return Check(
            name=distribution,
            status="problem",
            detail=str(exc),
            guidance="Reinstall the package in this environment.",
        )


def _nvidia_smi_check() -> Check:
    """Check that nvidia-smi can query the driver and enumerate NVIDIA GPUs."""
    path = which("nvidia-smi")
    if not path:
        return Check(
            name="nvidia-smi",
            status="optional",
            detail="not found on PATH; NVIDIA GPUs cannot be inventoried",
            guidance="Install or repair the NVIDIA driver through Linux Mint Driver Manager, then restart Model Cleaver.",
        )

    try:
        result = subprocess.run(
            [path, "--query-gpu=name,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Check(
            name="nvidia-smi",
            status="problem",
            location=path,
            detail=f"could not query the NVIDIA driver: {exc}",
            guidance="Check the NVIDIA driver installation and try the scan again.",
        )

    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exited with status {result.returncode}"
        return Check(
            name="nvidia-smi",
            status="problem",
            location=path,
            detail=detail,
            guidance=(
                "If NVIDIA packages were recently updated, reboot to load the matching kernel driver. "
                "If the error remains, check the NVIDIA driver installation in Linux Mint Driver Manager."
            ),
        )

    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        return Check(
            name="nvidia-smi",
            status="problem",
            location=path,
            detail="the command ran but returned no NVIDIA GPU records",
            guidance="Check that the NVIDIA driver is active and the GPUs are visible to this system.",
        )

    names = [row.rsplit(",", 1)[0].strip() for row in rows]
    drivers = [row.rsplit(",", 1)[-1].strip() for row in rows]
    driver_versions = ", ".join(dict.fromkeys(drivers))
    return Check(
        name="nvidia-smi",
        status="ready",
        version=f"{len(rows)} GPU(s); driver {driver_versions}",
        location=path,
        detail="Detected: " + "; ".join(names),
    )


def _command_check(command: str, version_args: tuple[str, ...] = ("--version",)) -> Check:
    path = which(command)
    if not path:
        guidance = {
            "nvidia-smi": "Install or repair the NVIDIA driver package for this operating system.",
            "nvcc": "Install a CUDA toolkit only if the selected workflow requires compilation.",
            "llama-server": "Install a compatible llama.cpp build only for llama.cpp workflows.",
        }.get(command, f"Install {command} only if the selected workflow requires it.")
        return Check(name=command, status="optional", detail="not found on PATH", guidance=guidance)
    try:
        result = subprocess.run(
            [path, *version_args], capture_output=True, text=True, timeout=4, check=False
        )
        output = (result.stdout or result.stderr).strip().splitlines()
        version = output[0] if output else f"exit code {result.returncode}"
        return Check(name=command, status="ready", version=version, location=path)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Check(
            name=command,
            status="problem",
            location=path,
            detail=f"could not query it: {exc}",
        )


def run_diagnostics() -> list[Check]:
    """Inspect the app's Python environment and selected local tool entry points."""
    python_ok = sys.version_info >= (3, 10)
    checks = [
        Check(
            name="Model Cleaver",
            status="ready",
            version=__version__,
            location=f"Python {platform.python_version()} at {sys.executable}",
        ),
        Check(
            name="Python version",
            status="ready" if python_ok else "problem",
            version=platform.python_version(),
            detail="requires Python 3.10 or newer",
            guidance="Use Python 3.10 or newer for this project.",
        ),
        _package_check("PySide6-Essentials", "PySide6", required=True),
        _nvidia_smi_check(),
        _command_check("nvcc"),
        _command_check("llama-server"),
    ]
    for module in (
        "model_cleaver.hardware",
        "model_cleaver.model_discovery",
        "model_cleaver.profile",
        "model_cleaver.ui.main_window",
    ):
        try:
            present = util.find_spec(module) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            present = False
        checks.append(
            Check(
                name=f"App module: {module.rsplit('.', 1)[-1]}",
                status="ready" if present else "problem",
                detail="module is discoverable" if present else "module is missing or cannot be discovered",
                guidance="Reinstall Model Cleaver from its checkout with: python -m pip install -e '.[gui]'",
            )
        )
    return checks


def format_report(checks: list[Check]) -> str:
    lines = ["Model Cleaver environment check"]
    for item in checks:
        lines.append(f"[{item.status.upper()}] {item.name}")
        if item.version:
            lines.append(f"  Version: {item.version}")
        if item.location:
            lines.append(f"  Location: {item.location}")
        if item.detail:
            lines.append(f"  Details: {item.detail}")
        if item.guidance:
            lines.append(f"  Next step: {item.guidance}")
    return "\n".join(lines)
