"""Read-only host, GPU, sensor, and visible-storage inventory. Linux procfs/sysfs and
DMI provide host details; nvidia-smi, lsblk, optional dmidecode, hwmon, and powercap
provide hardware-specific values when exposed. Probes are bounded and best-effort;
CPU power sampling briefly waits between energy-counter reads, and unavailable data
is represented as missing rather than estimated.
Entry point: `scan_hardware()`; called by the Hardware page and serialized through `HardwareSnapshot.to_dict()`.
Version history: see Git history for this file."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import platform
import re
import socket
import json
import shutil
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


def _optional_int(value: str) -> int | None:
    """Parse integer telemetry without turning unavailable data into zero."""
    try:
        parsed = int(value.strip())
    except (ValueError, AttributeError):
        return None
    return parsed if parsed >= 0 else None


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
            # powercap exposes cumulative energy, so a short pair of reads is needed for watts.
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
    total_mib: int | None
    free_mib: int | None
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
    utilization_percent: float | None


@dataclass(frozen=True)
class StorageDevice:
    name: str
    parent_name: str
    model: str
    kind: str
    size_bytes: int | None
    filesystem: str
    mount_points: str
    free_bytes: int | None
    mounts: tuple[dict, ...]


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
    memory_available_mib: int | None
    motherboard_vendor: str
    motherboard_model: str
    memory_slots: tuple[dict, ...]
    storage: tuple[StorageDevice, ...]
    sensors: tuple[dict, ...]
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
            "memory_available_mib": self.memory_available_mib,
            "motherboard_vendor": self.motherboard_vendor,
            "motherboard_model": self.motherboard_model,
            "memory_slots": list(self.memory_slots),
            "storage": [asdict(item) for item in self.storage],
            "sensors": list(self.sensors),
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


def _memory_values() -> tuple[int | None, int | None]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(rest.split()[0]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return values.get("MemTotal"), values.get("MemAvailable")


def _dmi(name: str) -> str:
    for path in (Path("/sys/class/dmi/id") / name, Path("/sys/devices/virtual/dmi/id") / name):
        try:
            value = path.read_text().strip()
            if value and value.lower() not in {"none", "default string", "to be filled by o.e.m."}:
                return value
        except OSError:
            continue
    return ""


def _storage_inventory() -> tuple[StorageDevice, ...]:
    devices: list[StorageDevice] = []
    try:
        result = subprocess.run(["lsblk", "--json", "--bytes", "--output", "NAME,MODEL,TYPE,SIZE,FSTYPE,MOUNTPOINTS"], capture_output=True, text=True, timeout=5, check=False)
        if result.returncode == 0:
            # Keep lsblk's parent-child relationship so the UI can render drives and partitions.
            def walk(items, parent_name=""):
                for item in items:
                    mounts = [m for m in (item.get("mountpoints") or [item.get("mountpoint")]) if m]
                    mount_info = []
                    for mount in mounts:
                        try: free = shutil.disk_usage(mount).free
                        except OSError: free = None
                        mount_info.append({"path": mount, "free_bytes": free})
                    free = mount_info[0]["free_bytes"] if mount_info else None
                    name = str(item.get("name") or "")
                    devices.append(StorageDevice(name, parent_name, str(item.get("model") or "").strip(), str(item.get("type") or ""), item.get("size"), str(item.get("fstype") or ""), ", ".join(mounts), free, tuple(mount_info)))
                    walk(item.get("children") or [], name)
            walk(json.loads(result.stdout).get("blockdevices", []))
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError):
        pass
    return tuple(devices)


def _memory_slot_inventory() -> dict:
    """Read memory-device slot counts from unprivileged SMBIOS decoding when allowed."""
    try:
        # Do not elevate: dmidecode may fail for an ordinary user, which is a supported outcome.
        result = subprocess.run(
            ["dmidecode", "--type", "17"], capture_output=True, text=True,
            timeout=3, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"total": None, "populated": None, "source": "", "note": "dmidecode unavailable; SMBIOS slot data not read"}
    if result.returncode != 0:
        return {"total": None, "populated": None, "source": "", "note": "SMBIOS Type 17 data unavailable without additional permissions or firmware support"}
    records = [block for block in result.stdout.split("\n\n") if "DMI type 17" in block and "Memory Device" in block]
    if not records:
        return {"total": None, "populated": None, "source": "dmidecode SMBIOS Type 17", "note": "No memory-device slot records reported"}
    sizes = []
    for record in records:
        match = re.search(r"^\s*Size:\s*(.+?)\s*$", record, re.MULTILINE)
        sizes.append(match.group(1).strip() if match else None)
    populated_values = [size for size in sizes if size is not None]
    populated = None
    if len(populated_values) == len(sizes):
        populated = sum(size.lower() not in {"no module installed", "unknown", "not installed"} for size in populated_values)
    return {
        "total": len(records),
        "populated": populated,
        "source": "dmidecode SMBIOS Type 17",
        "note": "SMBIOS reports firmware-defined memory-device records; counts can be incomplete or inaccurate on some systems",
    }


def _hwmon_sensors() -> tuple[dict, ...]:
    sensors = []
    for device in Path("/sys/class/hwmon").glob("hwmon*"):
        try: source = (device / "name").read_text().strip()
        except OSError: continue
        for path in device.glob("temp*_input"):
            try:
                label_path = path.with_name(path.name.replace("_input", "_label"))
                label = label_path.read_text().strip() if label_path.exists() else path.stem.replace("_input", "")
                sensors.append({"kind": "Temperature", "label": label, "value": f"{int(path.read_text().strip()) / 1000:.1f} °C", "source": source})
            except (OSError, ValueError): pass
        for path in device.glob("fan*_input"):
            try:
                label_path = path.with_name(path.name.replace("_input", "_label"))
                label = label_path.read_text().strip() if label_path.exists() else path.stem.replace("_input", "")
                sensors.append({"kind": "Fan", "label": label, "value": f"{int(path.read_text().strip())} RPM", "source": source})
            except (OSError, ValueError): pass
    return tuple(sensors)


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
        # Drivers expose different query fields; retry with smaller field sets instead of losing the GPU inventory.
        for level, fields in (
            (2, f"{base_fields},{pcie_power_fields},{thermal_fields},utilization.gpu"),
            (1, f"{base_fields},{pcie_power_fields},utilization.gpu"),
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
                expected_lengths = {0: 8, 1: 13, 2: 15}
                if len(fields) != expected_lengths[telemetry_level]:
                    continue
                index, name, uuid, total, free, driver, pci, compute = fields[:8]
                optional = fields[8:]
                pcie_gen, pcie_width, power_draw, power_limit = optional[:4] if telemetry_level >= 1 else ("", "", "", "")
                temperature, fan = optional[4:6] if telemetry_level >= 2 else ("", "")
                utilization = optional[-1] if telemetry_level >= 1 else ""
                total_mib = _optional_int(total)
                free_mib = _optional_int(free)
                if total_mib is None or free_mib is None:
                    note = " ".join(filter(None, (note, f"GPU {index} memory telemetry unavailable or invalid.")))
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
                        index, name, uuid, total_mib, free_mib, driver, pci, compute,
                        arch, tensor_cores, link, _optional_float(power_draw), _optional_float(power_limit),
                        _optional_float(temperature), _optional_float(fan), _optional_float(utilization),
                    )
                )
            if not gpus:
                note = "nvidia-smi ran but reported no parseable NVIDIA GPUs."
    except (OSError, subprocess.TimeoutExpired) as exc:
        note = f"NVIDIA inventory unavailable: {exc}"

    physical_cores, cpu_frequency_mhz = _cpu_details()
    cpu_package_power_w = _cpu_package_power_w()
    cpu_temperature_c, cpu_temperature_sensor = _cpu_temperature_c()
    memory_total, memory_available = _memory_values()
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
        memory_total_mib=memory_total,
        memory_available_mib=memory_available,
        motherboard_vendor=_dmi("board_vendor"),
        motherboard_model=" ".join(filter(None, (_dmi("board_name"), _dmi("board_version")))),
        memory_slots=(_memory_slot_inventory(),),
        storage=_storage_inventory(),
        sensors=_hwmon_sensors(),
        gpus=tuple(gpus),
        note=note,
    )
