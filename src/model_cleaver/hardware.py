"""Read-only host and NVIDIA GPU discovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import platform
import socket
import subprocess


@dataclass(frozen=True)
class GPU:
    index: str
    name: str
    uuid: str
    total_mib: int
    free_mib: int
    driver: str
    pci_bus_id: str
    compute_capability: str


@dataclass(frozen=True)
class HardwareSnapshot:
    computer_name: str
    operating_system: str
    kernel: str
    processor: str
    logical_cpus: int
    physical_cores: int | None
    cpu_frequency_mhz: float | None
    memory_total_mib: int | None
    gpus: tuple[GPU, ...]
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "computer_name": self.computer_name,
            "operating_system": self.operating_system,
            "kernel": self.kernel,
            "processor": self.processor,
            "logical_cpus": self.logical_cpus,
            "physical_cores": self.physical_cores,
            "cpu_frequency_mhz": self.cpu_frequency_mhz,
            "memory_total_mib": self.memory_total_mib,
            "gpus": [asdict(gpu) for gpu in self.gpus],
            "note": self.note,
        }


def _memory_total_mib() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _cpu_details() -> tuple[int | None, float | None]:
    """Read Linux CPU core and current-frequency hints when available."""
    physical_pairs: set[tuple[str, str]] = set()
    frequencies: list[float] = []
    try:
        blocks = Path("/proc/cpuinfo").read_text().split("\n\n")
    except OSError:
        return None, None
    for block in blocks:
        fields = {}
        for line in block.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
        if "physical id" in fields and "core id" in fields:
            physical_pairs.add((fields["physical id"], fields["core id"]))
        try:
            if "cpu MHz" in fields:
                frequencies.append(float(fields["cpu MHz"]))
        except ValueError:
            pass
    cores = len(physical_pairs) or None
    frequency = sum(frequencies) / len(frequencies) if frequencies else None
    return cores, frequency


def scan_hardware() -> HardwareSnapshot:
    query = (
        "index,name,uuid,memory.total,memory.free,driver_version,pci.bus_id,compute_cap"
    )
    gpus: list[GPU] = []
    note = ""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if result.returncode != 0:
            note = (
                result.stderr.strip()
                or result.stdout.strip()
                or f"nvidia-smi exited with status {result.returncode} without diagnostic output."
            )
        else:
            for line in result.stdout.splitlines():
                fields = [part.strip() for part in line.split(",", 7)]
                if len(fields) != 8:
                    continue
                index, name, uuid, total, free, driver, pci, compute = fields
                gpus.append(
                    GPU(index, name, uuid, int(total), int(free), driver, pci, compute)
                )
            if not gpus:
                note = "nvidia-smi ran but reported no parseable NVIDIA GPUs."
    except (OSError, subprocess.TimeoutExpired) as exc:
        note = f"NVIDIA inventory unavailable: {exc}"

    physical_cores, cpu_frequency_mhz = _cpu_details()
    return HardwareSnapshot(
        computer_name=socket.gethostname(),
        operating_system=f"{platform.system()} {platform.release()}",
        kernel=platform.version(),
        processor=platform.processor() or platform.machine(),
        logical_cpus=os.cpu_count() or 0,
        physical_cores=physical_cores,
        cpu_frequency_mhz=cpu_frequency_mhz,
        memory_total_mib=_memory_total_mib(),
        gpus=tuple(gpus),
        note=note,
    )
