"""Pure, offline planning for a requested llama.cpp layer split.

This module consumes caller-supplied artifact, hardware-snapshot, and runtime
capability references. It does not inspect model weights, probe hardware, or
contact a runtime. Its output is a requested plan, never observed placement or
proof that a model fits.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import uuid


CONFIG_SCHEMA = {"name": "model_cleaver.placement_config", "version": 1}
HARDWARE_SCHEMA = {"name": "model_cleaver.hardware_snapshot", "version": 1}
CAPABILITY_SCHEMA = {"name": "model_cleaver.runtime_capability_fixture", "version": 1}
RESULT_SCHEMA = {"name": "model_cleaver.placement_result", "version": 1}
MAX_INPUT_BYTES = 2 * 1024 * 1024


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _nonnegative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _sha256(value: Any, label: str) -> str | None:
    if value is None:
        return None
    digest = _string(value, label).lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{label} must be a 64-character hexadecimal SHA-256 digest")
    return digest


def _canonical_json_digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    """Read one bounded UTF-8 JSON object and return it with its exact bytes."""
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise OSError(f"cannot read {label} {path}: {exc}") from exc
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError(f"{label} exceeds the {MAX_INPUT_BYTES // (1024 * 1024)} MiB input limit")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {exc}") from exc
    return _object(value, label), raw


def resolve_reference(value: Any, label: str, base_dir: Path) -> Path:
    raw = Path(_string(value, label)).expanduser()
    if not raw.is_absolute():
        raw = base_dir / raw
    try:
        return raw.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot safely resolve {label}: {exc}") from exc


def _validate_timestamp(value: Any, label: str) -> datetime:
    text = _string(value, label)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO-8601 timestamp with a timezone") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _largest_remainder(total: int, shares: list[float]) -> list[int]:
    exact = [total * share / 100.0 for share in shares]
    counts = [int(value) for value in exact]
    remaining = total - sum(counts)
    order = sorted(range(len(shares)), key=lambda index: (-(exact[index] - counts[index]), index))
    for index in order[:remaining]:
        counts[index] += 1
    if any(count == 0 for count in counts):
        raise ValueError(
            "each selected GPU must receive at least one layer; adjust shares or use fewer GPUs"
        )
    return counts


def _normalized_plan(
    config: dict[str, Any],
    hardware: dict[str, Any],
    capabilities: dict[str, Any],
    base_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    if config.get("config_schema") != CONFIG_SCHEMA:
        raise ValueError(f"config_schema must equal {CONFIG_SCHEMA!r}")

    artifact = _object(config.get("artifact"), "artifact")
    artifact_ref = _string(artifact.get("artifact_ref"), "artifact.artifact_ref")
    component_values = artifact.get("components")
    if not isinstance(component_values, list) or not component_values:
        raise ValueError("artifact.components must be a non-empty array of artifact file references")
    components: list[dict[str, Any]] = []
    for index, raw_component in enumerate(component_values):
        component = _object(raw_component, f"artifact.components[{index}]")
        path = resolve_reference(component.get("path"), f"artifact.components[{index}].path", base_dir)
        components.append({
            "role": _string(component.get("role"), f"artifact.components[{index}].role"),
            "path": str(path),
            "sha256": _sha256(component.get("sha256"), f"artifact.components[{index}].sha256"),
        })
    total_layers = _positive_int(artifact.get("total_layers"), "artifact.total_layers")
    layer_source = _string(artifact.get("total_layers_source"), "artifact.total_layers_source")

    if hardware.get("snapshot_schema") != HARDWARE_SCHEMA:
        raise ValueError(f"hardware snapshot snapshot_schema must equal {HARDWARE_SCHEMA!r}")
    generated = _validate_timestamp(hardware.get("generated_utc"), "hardware snapshot generated_utc")
    provenance = _object(hardware.get("provenance"), "hardware snapshot provenance")
    provenance_source = _string(provenance.get("source"), "hardware snapshot provenance.source")
    hardware_devices = hardware.get("devices")
    if not isinstance(hardware_devices, list):
        raise ValueError("hardware snapshot devices must be an array")
    inventory: dict[str, dict[str, Any]] = {}
    for index, raw_device in enumerate(hardware_devices):
        device = _object(raw_device, f"hardware snapshot devices[{index}]")
        device_uuid = _string(device.get("uuid"), f"hardware snapshot devices[{index}].uuid")
        _positive_int(device.get("total_memory_bytes"), f"hardware snapshot devices[{index}].total_memory_bytes")
        if device.get("free_memory_bytes") is not None:
            _nonnegative_int(device.get("free_memory_bytes"), f"hardware snapshot devices[{index}].free_memory_bytes")
        if device_uuid in inventory:
            raise ValueError(f"hardware snapshot has duplicate GPU UUID {device_uuid!r}")
        inventory[device_uuid] = device

    if capabilities.get("capability_schema") != CAPABILITY_SCHEMA:
        raise ValueError(f"capability fixture capability_schema must equal {CAPABILITY_SCHEMA!r}")
    runtime = _object(config.get("runtime"), "runtime")
    runtime_name = _string(runtime.get("name"), "runtime.name")
    runtime_build = _string(runtime.get("build"), "runtime.build")
    if runtime_name != "llama.cpp":
        raise ValueError("this first plan-only adapter supports only runtime.name 'llama.cpp'")
    capability_runtime = _object(capabilities.get("runtime"), "capability fixture runtime")
    if capability_runtime.get("name") != runtime_name:
        raise ValueError("config runtime.name does not match the capability fixture")
    if capability_runtime.get("build") != runtime_build:
        raise ValueError("config runtime.build must exactly match the pinned capability fixture build")

    placement = _object(config.get("placement"), "placement")
    if placement.get("method") != "layer_split":
        raise ValueError("placement.method must be 'layer_split' in this first milestone")
    requests = placement.get("devices")
    if not isinstance(requests, list) or not requests:
        raise ValueError("placement.devices must be a non-empty ordered array")
    shares: list[float] = []
    requested_devices: list[dict[str, Any]] = []
    selected_uuids: set[str] = set()
    for index, raw_request in enumerate(requests):
        request = _object(raw_request, f"placement.devices[{index}]")
        device_uuid = _string(request.get("gpu_uuid"), f"placement.devices[{index}].gpu_uuid")
        if device_uuid in selected_uuids:
            raise ValueError(f"placement.devices repeats GPU UUID {device_uuid!r}")
        selected_uuids.add(device_uuid)
        if device_uuid not in inventory:
            raise ValueError(f"GPU UUID {device_uuid!r} is not present in the saved hardware snapshot")
        share = request.get("share_percent")
        if (
            type(share) not in (int, float)
            or isinstance(share, bool)
            or share <= 0
            or share > 100
            or not math.isfinite(share)
        ):
            raise ValueError(f"placement.devices[{index}].share_percent must be greater than 0 and at most 100")
        reserve = _nonnegative_int(request.get("reserve_bytes"), f"placement.devices[{index}].reserve_bytes")
        shares.append(float(share))
        requested_devices.append({"gpu_uuid": device_uuid, "share_percent": float(share), "reserve_bytes": reserve})
    if abs(sum(shares) - 100.0) > 1e-8:
        raise ValueError("placement.devices share_percent values must sum to 100")
    if total_layers < len(requests):
        raise ValueError("artifact.total_layers must be at least the number of selected GPUs")

    options = _object(config.get("requested_options", {}), "requested_options")
    unknown_options = set(options) - {"split_mode"}
    if unknown_options:
        raise ValueError(f"unsupported requested_options field(s): {', '.join(sorted(unknown_options))}")
    if options.get("split_mode", "layer") != "layer":
        raise ValueError("requested_options.split_mode must be 'layer'")
    features = _object(capabilities.get("features", {}), "capability fixture features")
    split_capability = features.get("layer_split")
    compatibility = "unknown"
    if split_capability is not None:
        split_capability = _object(split_capability, "capability fixture features.layer_split")
        supported = split_capability.get("supported")
        if supported is not None and type(supported) is not bool:
            raise ValueError("capability fixture features.layer_split.supported must be true, false, or null")
        if supported is False:
            evidence = split_capability.get("evidence")
            suffix = f" Evidence: {evidence}" if isinstance(evidence, str) and evidence else ""
            raise ValueError(f"pinned llama.cpp build is marked as not supporting layer split.{suffix}")
        if supported is True and isinstance(split_capability.get("evidence"), str) and split_capability["evidence"].strip():
            compatibility = "fixture_reports_supported"

    layer_counts = _largest_remainder(total_layers, shares)
    cursor = 0
    planned_devices = []
    for request, count in zip(requested_devices, layer_counts, strict=True):
        snapshot_device = inventory[request["gpu_uuid"]]
        start = cursor
        cursor += count
        planned_devices.append({
            **request,
            "gpu_name": snapshot_device.get("name"),
            "snapshot_total_memory_bytes": snapshot_device.get("total_memory_bytes"),
            "layer_range": {"start_inclusive": start, "end_exclusive": cursor},
            "layer_count": count,
            "placement_source": "requested split; not observed runtime placement",
        })

    hardware_age = (datetime.now(timezone.utc) - generated).total_seconds()
    normalized_hardware = {
        "snapshot_schema": HARDWARE_SCHEMA,
        "generated_utc": hardware.get("generated_utc"),
        "provenance": provenance,
        "devices": sorted(
            (
                {
                    "uuid": device_uuid,
                    "name": device.get("name"),
                    "total_memory_bytes": device.get("total_memory_bytes"),
                    "free_memory_bytes": device.get("free_memory_bytes"),
                }
                for device_uuid, device in inventory.items()
            ),
            key=lambda device: device["uuid"],
        ),
    }
    canonical_inputs = {
        "artifact": {
            "artifact_ref": artifact_ref,
            "family": artifact.get("family"),
            "variant": artifact.get("variant"),
            "components": components,
            "total_layers": total_layers,
            "total_layers_source": layer_source,
        },
        "hardware_snapshot_identity_sha256": _canonical_json_digest(normalized_hardware),
        "capability_fixture_identity_sha256": _canonical_json_digest(capabilities),
        "runtime": {"name": runtime_name, "build": runtime_build},
        "ordered_devices": requested_devices,
        "requested_options": {"split_mode": "layer"},
        "capability_status": compatibility,
    }
    normalized = json.loads(json.dumps(canonical_inputs, sort_keys=True, separators=(",", ":")))
    return normalized, planned_devices, [
        f"Hardware snapshot source: {provenance_source}.",
        f"Hardware snapshot age at planning: {hardware_age:.3f} seconds.",
        f"Layer allocation was calculated from requested shares and {layer_source}; it is not runtime evidence.",
        "A saved memory snapshot does not establish that the model fits during load, prefill, or generation.",
    ]


def make_plan(
    config: dict[str, Any],
    hardware: dict[str, Any],
    capabilities: dict[str, Any],
    *,
    config_path: Path,
    hardware_path: Path,
    capability_path: Path,
    hardware_bytes: bytes,
    capability_bytes: bytes,
) -> dict[str, Any]:
    """Validate supplied inputs and create a stable, non-applicable plan report."""
    base_dir = config_path.parent
    normalized, devices, evidence = _normalized_plan(
        config,
        hardware,
        capabilities,
        base_dir,
    )
    identity_bytes = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    plan_id = hashlib.sha256(identity_bytes).hexdigest()
    generated_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    unknowns = []
    if normalized["capability_status"] == "unknown":
        unknowns.append("The capability fixture does not provide cited evidence establishing layer-split support for this build.")

    artifact = normalized["artifact"]
    return {
        "schema_version": 1,
        "result_schema": RESULT_SCHEMA,
        "run_id": str(uuid.uuid4()),
        "plan_id": plan_id,
        "generated_utc": generated_utc,
        "status": "planned",
        "eligible_for_apply": False,
        "artifact": artifact,
        "inputs": {
            "hardware_snapshot": {
                "path": str(hardware_path),
                "sha256": hashlib.sha256(hardware_bytes).hexdigest(),
                "generated_utc": hardware.get("generated_utc"),
                "age_seconds": round((datetime.now(timezone.utc) - _validate_timestamp(hardware.get("generated_utc"), "hardware snapshot generated_utc")).total_seconds(), 3),
                "provenance": hardware.get("provenance"),
            },
            "capability_fixture": {
                "path": str(capability_path),
                "sha256": hashlib.sha256(capability_bytes).hexdigest(),
                "runtime": normalized["runtime"],
                "layer_split": capabilities.get("features", {}).get("layer_split")
                if isinstance(capabilities.get("features"), dict) else None,
            },
        },
        "requested": {
            "method": "contiguous_layer_split",
            "ordered_devices": normalized["ordered_devices"],
            "options": normalized["requested_options"],
        },
        "resolved": {
            "method": "contiguous_layer_split",
            "layer_assignment": "largest_remainder_from_requested_shares",
            "devices": devices,
        },
        "planned": {
            "compatibility": normalized["capability_status"],
            "observed_placement": None,
            "peak_vram_bytes": None,
            "throughput_tokens_per_second": None,
            "quality": None,
        },
        "evidence": evidence,
        "unknowns": unknowns + [
            "Plan-only output does not confirm runtime support, successful loading, memory fit, speed, or quality."
        ],
    }
