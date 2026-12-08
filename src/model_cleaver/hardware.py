"""Read-only host and NVIDIA GPU discovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import platform
import socket
import subprocess
import time


def _architecture(compute_capability: str) -> str:
    major_minor = compute_capability.split(".", 1)
    try:
        major, minor = int(major_minor[0]), int(major_minor[1])
    except (ValueError, IndexError):
        return "Unknown"
    if major == 5:
        return "Maxwell"
    if major == 6:
        return "Pascal"
    if major == 7 and minor == 0:
        return "Volta"
    if major == 7:
        return "Turing"
    if major == 8 and minor in (0, 6):
        return "Ampere"
    if major == 8 and minor == 9:
        return "Ada Lovelace"
    if major == 9:
        return "Hopper"
    if major == 10:
        return "Blackwell"
    return "Unknown"


def _optional_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return None


def _cpu_package_power_w(sample_seconds: float = 0.12) -> float | None:
    """Estimate CPU package watts from an exposed Linux powercap energy counter."""
    for zone in Path("/sys/class/powercap").glob("*/"):
        try:
            name = (zone / "name").read_text().strip().lower()
            if "package" not in name:
                continue
            energy_path = zone / "energy_uj"
            start = int(energy_path.read_text().strip())
            max_path = zone / "max_energy_range_uj"
            maximum = int(max_path.read_text().strip()) if max_path.exists() else None
            started = time.monotonic()
            time.sleep(sample_seconds)
            end = int(energy_path.read_text().strip())
            elapsed = time.monotonic() - started
            delta = end - start
            if delta < 0 and maximum:
                delta += maximum
            if elapsed > 0 and delta >= 0:
                return delta / 1_000_000 / elapsed
        except (OSError, ValueError, PermissionError):
            continue
    return None


def _cpu_temperature_c() -> tuple[float | None, str]:
    """Read a labeled CPU temperature from Linux hwmon when an exposed driver exists."""
    preferred_names = {"coretemp", "k10temp", "zenpower", "cpu_thermal"}
    candidates: list[tuple[int, float, str]] = []
    for device in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            device_name = (device / "name").read_text().strip().lower()
        except OSError:
            continue
        if device_name not in preferred_names:
            continue
        for input_path in device.glob("temp*_input"):
            try:
                temperature = int(input_path.read_text().strip()) / 1000
                label_path = input_path.with_name(input_path.name.replace("_input", "_label"))
                label = label_path.read_text().strip() if label_path.exists() else device_name
            except (OSError, ValueError):
                continue
            rank = 0 if "package" in label.lower() else 1 if any(tag in label.lower() for tag in ("tctl", "tdie", "cpu")) else 2
            candidates.append((rank, temperature, label))
    if not candidates:
        return None, ""
    candidates.sort(key=lambda item: item[0])
    rank = candidates[0][0]
    selected = [item for item in candidates if item[0] == rank]
    return max(item[1] for item in selected), ", ".join(item[2] for item in selected)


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
    architecture: str
    tensor_cores: str
    pcie_link: str
    power_draw_w: float | None
    power_limit_w: float | None
    temperature_c: float | None
    fan_percent: float | None


@dataclass(frozen=True)
class HardwareSnapshot:
    computer_name: str
    operating_system: str
    kernel: str
    processor: str
    logical_cpus: int
    physical_cores: int | None
    cpu_frequency_mhz: float | None
    cpu_package_power_w: float | None
    cpu_temperature_c: float | None
    cpu_temperature_sensor: str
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
            "cpu_package_power_w": self.cpu_package_power_w,
            "cpu_temperature_c": self.cpu_temperature_c,
            "cpu_temperature_sensor": self.cpu_temperature_sensor,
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
    base_fields = "index,name,uuid,memory.total,memory.free,driver_version,pci.bus_id,compute_cap"
    pcie_power_fields = "pcie.link.gen.current,pcie.link.width.current,power.draw,power.limit"
    thermal_fields = "temperature.gpu,fan.speed"
    gpus: list[GPU] = []
    note = ""
    try:
        result = None
        telemetry_level = 0
        telemetry_error = ""
        for level, fields in (
            (2, f"{base_fields},{pcie_power_fields},{thermal_fields}"),
            (1, f"{base_fields},{pcie_power_fields}"),
            (0, base_fields),
        ):
            attempt = subprocess.run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if attempt.returncode == 0:
                result = attempt
                telemetry_level = level
                break
            telemetry_error = attempt.stderr.strip() or attempt.stdout.strip()
        if result is None:
            note = telemetry_error or "nvidia-smi failed without diagnostic output."
        elif telemetry_level == 0:
            note = f"Optional PCIe, power, and temperature telemetry is unavailable: {telemetry_error}"
        elif telemetry_level == 2:
            note = f"Optional GPU temperature/fan telemetry is unavailable: {telemetry_error}"
        if result is not None:
            for line in result.stdout.splitlines():
                fields = [part.strip() for part in line.split(",")]
                expected_lengths = {0: 8, 1: 12, 2: 14}
                if len(fields) != expected_lengths[telemetry_level]:
                    continue
                index, name, uuid, total, free, driver, pci, compute = fields[:8]
                optional = fields[8:]
                pcie_gen, pcie_width, power_draw, power_limit = optional[:4] if telemetry_level >= 1 else ("", "", "", "")
                temperature, fan = optional[4:6] if telemetry_level >= 2 else ("", "")
                arch = _architecture(compute)
                tensor_cores = "None" if compute.startswith(("5.", "6.")) else (
                    "Present · count not reported" if arch != "Unknown" else "Unknown"
                )
                link = "Unknown"
                try:
                    link = f"Gen{int(pcie_gen)} ×{int(pcie_width)}"
                except ValueError:
                    pass
                gpus.append(
                    GPU(
                        index, name, uuid, int(total), int(free), driver, pci, compute,
                        arch, tensor_cores, link, _optional_float(power_draw), _optional_float(power_limit),
                        _optional_float(temperature), _optional_float(fan),
                    )
                )
            if not gpus:
                note = "nvidia-smi ran but reported no parseable NVIDIA GPUs."
    except (OSError, subprocess.TimeoutExpired) as exc:
        note = f"NVIDIA inventory unavailable: {exc}"

    physical_cores, cpu_frequency_mhz = _cpu_details()
    cpu_package_power_w = _cpu_package_power_w()
    cpu_temperature_c, cpu_temperature_sensor = _cpu_temperature_c()
    return HardwareSnapshot(
        computer_name=socket.gethostname(),
        operating_system=f"{platform.system()} {platform.release()}",
        kernel=platform.version(),
        processor=platform.processor() or platform.machine(),
        logical_cpus=os.cpu_count() or 0,
        physical_cores=physical_cores,
        cpu_frequency_mhz=cpu_frequency_mhz,
        cpu_package_power_w=cpu_package_power_w,
        cpu_temperature_c=cpu_temperature_c,
        cpu_temperature_sensor=cpu_temperature_sensor,
        memory_total_mib=_memory_total_mib(),
        gpus=tuple(gpus),
        note=note,
    )
