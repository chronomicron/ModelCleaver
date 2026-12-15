"""Run a standalone, read-only load-and-fit evaluator from JSON setup to JSON result.

The evaluator accepts a versioned JSON config or direct CLI arguments, consumes
structured ``model_inspector.collect_snapshot()`` data or bounded ``mc-models --json``
input, and always writes a versioned JSON result. It never starts runtimes or inspects
model files. Bounded Linux host memory facts supplement inspector data.
GPU/process, model-buffer, KV/compute, host-mapped, and host RSS figures stay separate;
missing evidence remains unavailable. Linux process collection is delegated to the
inspector; the config/result contract is independent of GUI widgets and reusable by
scripts. Config-relative paths are resolved against the config file's directory.

Entry points: ``evaluate_load_fit()``, ``collect_supplementary_fit_details()``,
``format_summary()``, and ``main()``. Run with
``python -m model_cleaver.tools.benchmarks.load_fit_evaluator`` / ``mc-fit``.
Version history: see Git history for this file.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from model_cleaver.tools.shared.output_safety import validate_output_destinations


SCHEMA_VERSION = 3
CONFIG_SCHEMA_VERSION = 1
SUPPORTED_INSPECTOR_SCHEMA_VERSION = "1.3"
EVALUATOR_DISTRIBUTION = "model-cleaver"
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
MAX_CONFIG_BYTES = 1024 * 1024


def _evaluator_version() -> dict[str, Any]:
    try:
        value = package_version(EVALUATOR_DISTRIBUTION)
    except PackageNotFoundError:
        return {"value": None, "source": None, "confidence": "unknown", "status": "unavailable"}
    return {"value": value, "source": f"installed {EVALUATOR_DISTRIBUTION} distribution metadata", "confidence": "high", "status": "reported"}


def _same_path(left: str, right: str) -> bool:
    if not left or not right:
        return False
    try:
        return Path(left).expanduser().resolve(strict=False) == Path(right).expanduser().resolve(strict=False)
    except OSError:
        return os.path.abspath(os.path.expanduser(left)) == os.path.abspath(os.path.expanduser(right))


def _model_record(model: dict) -> dict:
    return model if isinstance(model, dict) else {}


def _find_exact(snapshot: dict, selection: dict) -> tuple[list[dict], list[dict]]:
    runtime = "ollama" if selection.get("kind") == "ollama" else "llama.cpp"
    instances: list[dict] = []
    endpoint_matches: list[dict] = []
    if runtime == "ollama":
        model_id = str(selection.get("runtime_id") or selection.get("model_id") or "")
        if not model_id:
            return instances, endpoint_matches
        for instance in snapshot.get("instances", []):
            if instance.get("runtime") == "ollama" and any(
                str(_model_record(model).get("model_id") or _model_record(model).get("name") or "") == model_id
                for model in instance.get("loaded_models", [])
            ):
                instances.append(instance)
        for endpoint in snapshot.get("endpoints", []):
            if endpoint.get("runtime") != "ollama":
                continue
            for model in endpoint.get("loaded_models", []):
                if str(_model_record(model).get("model_id") or _model_record(model).get("name") or "") == model_id:
                    endpoint_matches.append({"endpoint": endpoint, "model": model})
    else:
        model_path = str(selection.get("path") or selection.get("model_path") or "")
        if not model_path:
            return instances, endpoint_matches
        for instance in snapshot.get("instances", []):
            if instance.get("runtime") != "llama.cpp":
                continue
            loaded_models = [item for item in instance.get("loaded_models", []) if isinstance(item, dict)]
            reported_paths = [str(item.get("artifact_path")) for item in loaded_models if item.get("artifact_path")]
            # If the endpoint adapter supplies an artifact path, it must agree with
            # argv's candidate. Do not let a mismatched served record inherit argv's path.
            if reported_paths:
                selected_records = [item for item in loaded_models if item.get("artifact_path") and _same_path(str(item["artifact_path"]), model_path)]
                if not selected_records:
                    continue
            elif not _same_path(str(instance.get("model_path_candidate") or ""), model_path):
                continue
            else:
                selected_records = []
            selected_model_id = str(selection.get("runtime_id") or selection.get("model_id") or "")
            if selected_model_id:
                selected_records = [
                    item for item in selected_records
                    if str(item.get("model_id") or item.get("name") or "") == selected_model_id
                ]
                if not selected_records:
                    continue
            matched = dict(instance)
            matched["_selected_model_records"] = selected_records
            matched["_selected_model_ambiguous"] = len(selected_records) > 1
            instances.append(matched)

    selected_pid = selection.get("pid")
    selected_endpoint = selection.get("endpoint")
    if selected_pid is not None:
        instances = [item for item in instances if item.get("pid") == selected_pid]
        endpoint_matches = [
            item for item in endpoint_matches
            if selected_pid in (item.get("endpoint", {}).get("pids") or [])
        ]
    if selected_endpoint:
        instances = [item for item in instances if any(
            candidate.get("url") == selected_endpoint
            for candidate in item.get("endpoint_candidates", []) if isinstance(candidate, dict)
        )]
        endpoint_matches = [item for item in endpoint_matches if item.get("endpoint", {}).get("url") == selected_endpoint]
    return instances, endpoint_matches


def _runtime_identity(instances: list[dict], endpoints: list[dict], selection: dict) -> dict:
    identity = {
        "runtime": None,
        "model_id": str(selection.get("runtime_id") or selection.get("model_id") or "") or None,
        "model_path": (str(selection.get("path") or selection.get("model_path") or "") or None)
                      if selection.get("kind") != "ollama" else None,
        "digest": None,
        "digest_source": None,
        "digest_confidence": "unknown",
        "revision": None,
        "revision_source": None,
        "revision_confidence": "unknown",
        "model_id_source": None,
        "model_path_source": None,
        "state_source": None,
        "model_metadata": {},
        "pid": None,
        "candidate_pids": [],
        "executable_path": None,
        "runtime_version": None,
        "runtime_version_source": None,
        "runtime_version_confidence": "unknown",
        "endpoint": None,
        "candidate_endpoints": [],
        "state": "not_confirmed_loaded",
        "source": None,
        "confidence": "unknown",
        "pid_mapping": "unavailable",
        "identity_status": "unavailable",
    }
    identity_candidates = len(endpoints) if endpoints else len(instances)
    if identity_candidates > 1:
        # Never borrow identity from the first row while placement is collected
        # from every matching process. The selected artifact remains in `selection`.
        identity.update({
            "runtime": "ollama" if selection.get("kind") == "ollama" else "llama.cpp",
            "model_id": None,
            "model_path": None,
            "pid": None,
            "endpoint": None,
            "candidate_pids": sorted({
                pid for pid in (
                    [item.get("pid") for item in instances]
                    + [pid for item in endpoints for pid in item.get("endpoint", {}).get("pids", [])]
                ) if pid is not None
            }),
            "candidate_endpoints": sorted({
                str(item.get("endpoint", {}).get("url")) for item in endpoints
                if item.get("endpoint", {}).get("url")
            }),
            "state": "ambiguous: multiple matching runtime instances/endpoints",
            "source": "mc-models exact path/model-ID matches",
            "confidence": "ambiguous",
            "pid_mapping": "ambiguous",
            "identity_status": "ambiguous",
        })
        return identity
    if len(instances) == 1 and instances[0].get("_selected_model_ambiguous"):
        instance = instances[0]
        identity.update({
            "runtime": instance.get("runtime"),
            "pid": instance.get("pid"),
            "candidate_pids": [instance.get("pid")] if instance.get("pid") is not None else [],
            "candidate_endpoints": [item.get("url") for item in instance.get("endpoint_candidates", []) if isinstance(item, dict) and item.get("url")],
            "executable_path": instance.get("executable_path"),
            "runtime_version": instance.get("runtime_version"),
            "endpoint": None,
            "model_id": None,
            "model_path": None,
            "candidate_model_ids": [
                str(item.get("model_id") or item.get("name"))
                for item in instance.get("_selected_model_records", [])
                if item.get("model_id") or item.get("name")
            ],
            "state": "ambiguous: multiple served model records match the selected path",
            "source": "llama.cpp /v1/models plus process command-line path candidate",
            "confidence": "ambiguous",
            "pid_mapping": instance.get("endpoint_mapping_confidence", "unknown"),
            "identity_status": "ambiguous model identity within one process",
        })
        return identity
    if instances:
        instance = instances[0]
        identity.update({
            "runtime": instance.get("runtime"),
            "pid": instance.get("pid"),
            "executable_path": instance.get("executable_path"),
            "runtime_version": instance.get("runtime_version"),
            "runtime_version_source": instance.get("runtime_version_source"),
            "runtime_version_confidence": instance.get("runtime_version_confidence", "unknown"),
            "endpoint": ((instance.get("endpoint_candidates") or [{}])[0]).get("url"),
            "state": instance.get("runtime_state", "process_detected; model readiness unknown"),
            "source": instance.get("runtime_state_source") or instance.get("model_path_source"),
            "state_source": instance.get("runtime_state_source"),
            "model_path_source": instance.get("model_path_source"),
            "confidence": instance.get("runtime_state_confidence", "unknown"),
            "pid_mapping": instance.get("endpoint_mapping_confidence", "unknown"),
            "candidate_pids": [instance.get("pid")] if instance.get("pid") is not None else [],
            "candidate_endpoints": [item.get("url") for item in instance.get("endpoint_candidates", []) if isinstance(item, dict) and item.get("url")],
            "identity_status": "instance-matched" if instance.get("pid") is not None else "instance PID unavailable",
        })
        loaded = instance.get("_selected_model_records")
        if loaded is None:
            loaded = instance.get("loaded_models", [])
        if loaded:
            model = loaded[0]
            identity["model_id"] = model.get("model_id") or model.get("name") or identity["model_id"]
            identity["model_path"] = model.get("artifact_path") or identity["model_path"]
            identity["digest"] = model.get("digest")
            identity["digest_source"] = model.get("digest_source")
            identity["digest_confidence"] = model.get("digest_confidence", "unknown")
            identity["revision"] = model.get("revision")
            identity["revision_source"] = model.get("revision_source")
            identity["revision_confidence"] = model.get("revision_confidence", "unknown")
            identity["model_metadata"] = model.get("model_metadata", {})
            identity["state"] = model.get("state", "loaded")
            identity["source"] = model.get("model_state_source") or identity["source"]
            identity["state_source"] = model.get("model_state_source") or identity["state_source"]
            identity["model_id_source"] = model.get("exact_model_id_source")
            identity["model_path_source"] = model.get("artifact_path_source") or identity["model_path_source"]
            identity["confidence"] = model.get("model_state_confidence", identity["confidence"])
    if endpoints:
        endpoint_record = endpoints[0]
        endpoint = endpoint_record["endpoint"]
        model = endpoint_record["model"]
        identity.update({
            "runtime": endpoint.get("runtime", "ollama"),
            "model_id": model.get("model_id") or model.get("name") or identity["model_id"],
            "digest": model.get("digest"),
            "digest_source": model.get("digest_source"),
            "digest_confidence": model.get("digest_confidence", "unknown"),
            "revision": model.get("revision"),
            "revision_source": model.get("revision_source"),
            "revision_confidence": model.get("revision_confidence", "unknown"),
            "model_metadata": model.get("model_metadata", {}),
            "endpoint": endpoint.get("url"),
            "state": model.get("state", "loaded (endpoint-reported)"),
            "source": model.get("model_state_source") or "Ollama /api/ps",
            "state_source": model.get("model_state_source") or "Ollama /api/ps",
            "model_id_source": model.get("exact_model_id_source") or "Ollama /api/ps",
            "confidence": model.get("model_state_confidence", "high"),
            "runtime_version": (endpoint.get("api") or {}).get("version"),
            "runtime_version_source": (endpoint.get("api") or {}).get("version_source"),
            "runtime_version_confidence": (endpoint.get("api") or {}).get("version_confidence") or (
                "high" if (endpoint.get("api") or {}).get("version") else "unknown"
            ),
            "pid_mapping": endpoint.get("mapping_confidence", "unknown"),
            "candidate_pids": list(endpoint.get("pids", [])),
            "candidate_endpoints": [endpoint.get("url")] if endpoint.get("url") else [],
            "identity_status": "endpoint-reported",
        })
        pids = endpoint.get("pids", [])
        if identity["pid"] is None and len(pids) == 1 and endpoint.get("mapping_confidence") == "high":
            identity["pid"] = pids[0]
    elif not instances:
        # Runtime is a selection fact; process presence/readiness remains unconfirmed.
        identity["runtime"] = "ollama" if selection.get("kind") == "ollama" else "llama.cpp"
    return identity


def _gpu_device_provenance(device: Any, gpus: list[dict[str, Any]]) -> dict[str, Any]:
    """Join CUDA log labels to the inspector's UUID-backed device inventory."""
    label = str(device or "").upper()
    if not label.startswith("CUDA") or not label[4:].isdigit():
        return {"gpu_index": None, "gpu_name": None, "gpu_uuid": None}
    index = int(label[4:])
    gpu = next((item for item in gpus if str(item.get("index")) == str(index)), None)
    return {
        "gpu_index": index,
        "gpu_name": gpu.get("name") if gpu else None,
        "gpu_uuid": gpu.get("uuid") if gpu else None,
    }


def _model_buffers(instances: list[dict], gpus: list[dict[str, Any]] | None = None) -> list[dict]:
    result = []
    for instance in instances:
        for item in (instance.get("placement") or {}).get("model_buffers", []):
            if item.get("buffer_kind", "model") != "model":
                continue
            result.append({key: item.get(key) for key in (
                "device", "buffer_kind", "bytes", "share_of_reported_model_buffers", "source", "confidence", "semantics"
            )} | _gpu_device_provenance(item.get("device"), gpus or []) | _instance_provenance(instance))
    return result


def _context_buffers(instances: list[dict], gpus: list[dict[str, Any]] | None = None) -> tuple[list[dict], list[dict]]:
    kv, other = [], []
    for instance in instances:
        for item in (instance.get("placement") or {}).get("context_compute_buffers", []):
            record = {key: item.get(key) for key in ("device", "buffer_kind", "bytes", "source", "confidence", "semantics")}
            record.update(_gpu_device_provenance(item.get("device"), gpus or []))
            record.update(_instance_provenance(instance))
            (kv if "kv" in str(item.get("buffer_kind", "")).lower() else other).append(record)
    return kv, other


def _instance_provenance(instance: dict[str, Any]) -> dict[str, Any]:
    """Keep allocation rows attached to the process and path evidence that produced them."""
    endpoints = [item.get("url") for item in instance.get("endpoint_candidates", []) if isinstance(item, dict)]
    return {
        "runtime": instance.get("runtime"),
        "pid": instance.get("pid"),
        "endpoint_candidates": endpoints,
        "endpoint_mapping_confidence": instance.get("endpoint_mapping_confidence", "unknown"),
        "model_path": instance.get("model_path_candidate"),
        "model_path_source": instance.get("model_path_source"),
        "model_path_confidence": instance.get("model_path_confidence", "unknown"),
        "identity_basis": "process/runtime instance record; path is candidate evidence, not file-content verification",
    }


def _instance_observations(instances: list[dict[str, Any]], selection: dict[str, Any], gpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return separate per-process evidence without aggregating across instances."""
    observations = []
    for instance in instances:
        provenance = _instance_provenance(instance)
        pid_exact = isinstance(instance.get("pid"), int) and instance.get("pid") > 0
        selected_path = str(selection.get("path") or selection.get("model_path") or "")
        selected_records = instance.get("_selected_model_records")
        served_selected_path = selection.get("kind") == "ollama" or (
            not instance.get("_selected_model_ambiguous") and any(
            _same_path(str(model.get("artifact_path") or ""), selected_path)
            for model in (selected_records if selected_records is not None else instance.get("loaded_models", []))
            if isinstance(model, dict)
            )
        )
        attributable = pid_exact and served_selected_path
        placement = instance.get("placement") or {}
        model_buffers = _model_buffers([instance], gpus) if attributable else []
        kv_buffers, other_buffers = _context_buffers([instance], gpus) if attributable else ([], [])
        process_memory = []
        if attributable:
            for item in (instance.get("gpu_process_memory") or {}).get("devices", []):
                process_memory.append({
                    "pid": instance.get("pid"),
                    "runtime": instance.get("runtime"),
                    "model_path": instance.get("model_path_candidate"),
                    "model_path_source": instance.get("model_path_source"),
                    "model_path_confidence": instance.get("model_path_confidence", "unknown"),
                    "endpoint_candidates": provenance["endpoint_candidates"],
                    "endpoint_mapping_confidence": provenance["endpoint_mapping_confidence"],
                    **{key: item.get(key) for key in (
                        "gpu_index", "gpu_name", "gpu_uuid", "used_memory_mib", "total_memory_mib",
                        "capacity_percent", "source", "confidence", "semantics",
                    )},
                })
        observations.append({
            "instance": {
                **provenance,
                "executable_path": instance.get("executable_path"),
                "runtime_version": instance.get("runtime_version"),
                "runtime_state": instance.get("runtime_state"),
                "runtime_state_source": instance.get("runtime_state_source"),
                "loaded_model_ids": [
                    str(model.get("model_id") or model.get("name"))
                    for model in (instance.get("_selected_model_records") or instance.get("loaded_models", []))
                    if isinstance(model, dict) and (model.get("model_id") or model.get("name"))
                ],
            },
            "identity_status": (
                "ambiguous: multiple served model records match selected path" if instance.get("_selected_model_ambiguous") else
                "process-and-served-path scoped" if attributable else
                "process candidate; selected path not runtime-confirmed" if pid_exact else
                "unavailable: exact PID missing"
            ),
            "placement": {
                "model_buffers": model_buffers,
                "kv_buffers": kv_buffers,
                "other_context_compute_buffers": other_buffers,
                "process_gpu_memory": process_memory,
                "status": "reported" if attributable and (model_buffers or kv_buffers or other_buffers or process_memory) else "unavailable",
                "reason": None if attributable else (
                    "Multiple served model records match this path; no single model identity is selected." if instance.get("_selected_model_ambiguous") else
                    "The snapshot did not expose an exact owning PID; allocation attribution is withheld." if not pid_exact
                    else "The selected GGUF path was not confirmed by the runtime served-model record; process buffers remain candidate evidence only."
                ),
                "runtime_placement_status": placement.get("status"),
            },
        })
    return observations


def _related_ollama_runners(snapshot: dict[str, Any], endpoint_matches: list[dict]) -> tuple[list[dict], bool]:
    """Find an Ollama service's child runners and whether their placement is attributable."""
    if not endpoint_matches:
        return [], False
    endpoint = endpoint_matches[0]["endpoint"]
    all_instances = snapshot.get("instances", [])
    ollama_pids = {item.get("pid") for item in all_instances if item.get("runtime") == "ollama"}
    parent_pids = set(endpoint.get("pids", [])) & ollama_pids
    if not parent_pids and len(ollama_pids) == 1:
        parent_pids = ollama_pids
    related = []
    for item in all_instances:
        relation = item.get("instance_relationship") or {}
        if (item.get("runtime") == "ollama" and item.get("pid") in parent_pids) or (
            relation.get("type") == "ollama_managed_runner" and relation.get("parent_pid") in parent_pids
        ):
            related.append(item)
    runners = [item for item in related if item.get("runtime") == "llama.cpp"]
    sources = runners[0].get("placement", {}).get("sources", []) if len(runners) == 1 else []
    journal_match = any("runner association matched by PID/model identity and time" in str(source) for source in sources)
    attributable = (
        len(endpoint.get("loaded_models", [])) == 1 and len(parent_pids) == 1 and len(runners) == 1
        and (runners[0].get("instance_relationship") or {}).get("parent_pid") in parent_pids
        and (endpoint.get("mapping_confidence") != "low" or journal_match)
    )
    return related, attributable


def _canonical_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return str(Path(value).expanduser().resolve(strict=False))
    except OSError:
        return os.path.abspath(os.path.expanduser(value))


def _load_config(path: Path) -> tuple[dict[str, Any], Path, bytes]:
    """Read and validate a small, versioned setup file."""
    resolved = path.expanduser().resolve(strict=False)
    with resolved.open("rb") as config_file:
        raw = config_file.read(MAX_CONFIG_BYTES + 1)
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError(f"config exceeds the {MAX_CONFIG_BYTES // (1024 * 1024)} MiB input limit")
    config = json.loads(raw.decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config root must be a JSON object")
    if type(config.get("schema_version")) is not int or config.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise ValueError(f"config schema_version must be {CONFIG_SCHEMA_VERSION}")
    allowed = {"schema_version", "selection", "requested_context", "requested_placement", "snapshot_path", "output_path", "human_output"}
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown config field(s): {', '.join(unknown)}")
    selection = config.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("config.selection must be a JSON object")
    selection_fields = {
        "kind", "format", "family", "family_source", "name", "name_source", "variant", "variant_source",
        "revision", "revision_source", "revision_confidence", "runtime_id", "model_id", "path", "model_path",
        "variant_key", "requested_context", "requested_context_source", "requested_placement", "pid", "endpoint",
    }
    unknown_selection_fields = sorted(set(selection) - selection_fields)
    if unknown_selection_fields:
        raise ValueError(f"unknown selection field(s): {', '.join(unknown_selection_fields)}")
    kind = selection.get("kind")
    if not isinstance(kind, str) or kind not in {"ollama", "file", "gguf"}:
        raise ValueError("selection.kind must be 'ollama', 'file', or 'gguf'")
    if kind == "ollama" and not (selection.get("runtime_id") or selection.get("model_id")):
        raise ValueError("Ollama selection requires an exact runtime_id")
    if kind in {"file", "gguf"} and not (selection.get("path") or selection.get("model_path")):
        raise ValueError("file selection requires an exact artifact path")
    for field in ("family", "name", "variant", "revision", "runtime_id", "model_id", "path", "model_path"):
        if selection.get(field) is not None and not isinstance(selection[field], str):
            raise ValueError(f"selection.{field} must be a string")
    if selection.get("pid") is not None and (type(selection["pid"]) is not int or selection["pid"] <= 0):
        raise ValueError("selection.pid must be a positive process ID")
    if selection.get("endpoint") is not None and (not isinstance(selection["endpoint"], str) or not selection["endpoint"]):
        raise ValueError("selection.endpoint must be a non-empty URL string")
    for owner, field in ((selection, "requested_placement"), (config, "requested_placement")):
        values = owner.get(field)
        if values is not None and (not isinstance(values, list) or any(not isinstance(item, dict) for item in values)):
            raise ValueError(f"{field} must be a JSON array of objects")
    selected_context = selection.get("requested_context")
    if selected_context is not None and (type(selected_context) is not int or selected_context <= 0):
        raise ValueError("selection.requested_context must be a positive integer")
    for field in ("snapshot_path", "output_path"):
        value = config.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"config.{field} must be a path string")
        if value == "":
            raise ValueError(f"config.{field} must not be an empty path")
    if config.get("human_output") is not None and type(config.get("human_output")) is not bool:
        raise ValueError("config.human_output must be a boolean")
    if config.get("requested_context") is not None and (type(config["requested_context"]) is not int or config["requested_context"] <= 0):
        raise ValueError("config.requested_context must be a positive integer")
    if config.get("requested_placement") is not None and not isinstance(config["requested_placement"], list):
        raise ValueError("config.requested_placement must be a JSON array")
    base = resolved.parent
    return config, base, raw


def _relative_to(base: Path | None, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() and base is not None:
        path = base / path
    return path.resolve(strict=False)


def _validate_inspector_snapshot(snapshot: Any) -> dict[str, Any]:
    """Validate the exact mc-models JSON contract consumed by this evaluator."""
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot root must be a JSON object")
    version = snapshot.get("schema_version")
    if version != SUPPORTED_INSPECTOR_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported mc-models snapshot schema_version {version!r}; "
            f"expected {SUPPORTED_INSPECTOR_SCHEMA_VERSION!r}"
        )
    if not isinstance(snapshot.get("instances"), list) or not isinstance(snapshot.get("endpoints"), list):
        raise ValueError("snapshot must contain instances and endpoints arrays")
    if not isinstance(snapshot.get("gpu_telemetry"), dict):
        raise ValueError("snapshot must contain a gpu_telemetry object")
    return snapshot


def collect_supplementary_fit_details() -> dict[str, Any]:
    """Read bounded Linux RAM/swap counters omitted from runtime instance snapshots."""
    details: dict[str, Any] = {
        "observed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "current host at evaluator collection time",
        "system_memory": {"status": "unavailable", "source": "/proc/meminfo", "confidence": "unknown"},
        "swap": {"status": "unavailable", "source": "/proc/meminfo", "confidence": "unknown"},
        "memory_pressure": {"status": "unavailable", "source": "/proc/pressure/memory", "confidence": "unknown"},
    }
    if not sys.platform.startswith("linux"):
        return details
    try:
        with Path("/proc/meminfo").open("r", encoding="ascii") as meminfo:
            text = meminfo.read(65536)
    except (OSError, UnicodeError):
        text = ""
    values: dict[str, int] = {}
    for line in text.splitlines():
        name, separator, remainder = line.partition(":")
        if not separator or name not in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            continue
        parts = remainder.split()
        if not parts:
            continue
        try:
            value = int(parts[0])
        except ValueError:
            continue
        values[name] = value * 1024 if len(parts) > 1 and parts[1] == "kB" else value
    total = values.get("MemTotal")
    available = values.get("MemAvailable")
    if total is not None or available is not None:
        details["system_memory"] = {
            "status": "reported" if total is not None and available is not None else "partial",
            "total_bytes": total,
            "available_bytes": available,
            "used_estimate_bytes": max(0, total - available) if total is not None and available is not None else None,
            "used_estimate_semantics": "Derived as MemTotal minus kernel MemAvailable; not a model-specific allocation.",
            "source": "/proc/meminfo MemTotal/MemAvailable",
            "confidence": "high for kernel-reported counters; medium for derived used estimate",
        }
    swap_total = values.get("SwapTotal")
    swap_free = values.get("SwapFree")
    if swap_total is not None or swap_free is not None:
        details["swap"] = {
            "status": "reported" if swap_total is not None and swap_free is not None else "partial",
            "total_bytes": swap_total,
            "free_bytes": swap_free,
            "source": "/proc/meminfo SwapTotal/SwapFree",
            "confidence": "high for kernel-reported counters",
            "semantics": "System-wide swap state; not guaranteed usable model capacity.",
        }
    try:
        with Path("/proc/pressure/memory").open("r", encoding="ascii") as pressure_file:
            pressure_text = pressure_file.read(8192)
    except (OSError, UnicodeError):
        pressure_text = ""
    some = next((line for line in pressure_text.splitlines() if line.startswith("some ")), "")
    pressure_values = {}
    for part in some.split()[1:]:
        key, separator, value = part.partition("=")
        if separator and key in {"avg10", "avg60", "avg300", "total"}:
            try:
                pressure_values[key] = float(value) if key != "total" else int(value)
            except ValueError:
                pass
    if pressure_values:
        details["memory_pressure"] = {
            "status": "reported", "some": pressure_values, "source": "/proc/pressure/memory some",
            "confidence": "high", "semantics": "System-wide stall pressure; not attributed to the selected model.",
        }
    return details


def unavailable_supplementary_fit_details(reason: str) -> dict[str, Any]:
    """Represent absent host RAM telemetry without substituting the replay host."""
    return {
        "observed_utc": None,
        "scope": "not captured in the supplied runtime snapshot",
        "system_memory": {"status": "unavailable", "source": None, "confidence": "unknown", "reason": reason},
        "swap": {"status": "unavailable", "source": None, "confidence": "unknown", "reason": reason},
        "memory_pressure": {"status": "unavailable", "source": None, "confidence": "unknown", "reason": reason},
    }


def evaluate_load_fit(
    snapshot: dict[str, Any],
    selection: dict[str, Any],
    load_state: dict[str, Any] | None = None,
    supplementary: dict[str, Any] | None = None,
    snapshot_source: str = "model_cleaver.model_inspector.collect_snapshot",
    execution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a stable, evidence-labeled load-and-fit report for one selected variant."""
    load_state = load_state or {}
    supplementary = supplementary or {}
    instances, endpoint_matches = _find_exact(snapshot, selection)
    identity = _runtime_identity(instances, endpoint_matches, selection)
    ambiguous_instance = (len(endpoint_matches) > 1 if endpoint_matches else len(instances) > 1) or any(
        item.get("_selected_model_ambiguous") for item in instances
    )
    llama_instance_serves_selected_path = (
        bool(instances) and selection.get("kind") == "ollama"
        or len(instances) == 1 and not instances[0].get("_selected_model_ambiguous") and any(
            _same_path(str(model.get("artifact_path") or ""), str(selection.get("path") or selection.get("model_path") or ""))
            for model in (instances[0].get("_selected_model_records") or instances[0].get("loaded_models", []))
            if isinstance(model, dict)
        )
    )
    exact_instance = (
        len(instances) == 1 and not ambiguous_instance and isinstance(instances[0].get("pid"), int)
        and instances[0].get("pid") > 0 and llama_instance_serves_selected_path
    )
    evidence_instances = list(instances)
    placement_instances = list(instances) if exact_instance else []
    ollama_process_mapping = "not applicable"
    if selection.get("kind") == "ollama" and endpoint_matches:
        related, placement_attributable = _related_ollama_runners(snapshot, endpoint_matches) if len(endpoint_matches) == 1 else ([], False)
        if related:
            evidence_instances = related
            ollama_process_mapping = "runner-linked" if placement_attributable else "process association uncertain"
        runners = [item for item in related if item.get("runtime") == "llama.cpp"]
        placement_instances = runners if placement_attributable else []
        exact_instance = placement_attributable and len(runners) == 1 and isinstance(runners[0].get("pid"), int)
    now = time.time()
    generated_epoch = snapshot.get("generated_at_epoch")
    age = max(0.0, now - generated_epoch) if isinstance(generated_epoch, (int, float)) else None

    telemetry = snapshot.get("gpu_telemetry", {})
    gpu_inventory = telemetry.get("gpus", [])
    model_buffers = _model_buffers(placement_instances, gpu_inventory)
    kv_buffers, other_buffers = _context_buffers(placement_instances, gpu_inventory)
    instance_observations = _instance_observations(
        placement_instances if selection.get("kind") == "ollama" else evidence_instances, selection, gpu_inventory
    )
    process_vram = []
    for instance in placement_instances:
        for item in (instance.get("gpu_process_memory") or {}).get("devices", []):
            process_vram.append({
                **_instance_provenance(instance), "pid": instance.get("pid"),
                **{key: item.get(key) for key in (
                    "gpu_index", "gpu_name", "gpu_uuid", "used_memory_mib", "total_memory_mib",
                    "capacity_percent", "source", "confidence", "semantics"
                )},
            })
    gpu_devices = []
    for gpu in telemetry.get("gpus", []):
        used = gpu.get("memory_used_mib")
        total = gpu.get("memory_total_mib")
        free = max(0.0, total - used) if isinstance(total, (int, float)) and isinstance(used, (int, float)) else None
        gpu_devices.append({
            "index": gpu.get("index"), "name": gpu.get("name"),
            "device_memory_used_mib": used, "capacity_mib": total,
            "device_headroom_mib": free,
            "device_headroom_percent": (free / total * 100) if free is not None and total else None,
            "source": gpu.get("source") or telemetry.get("source"),
            "confidence": gpu.get("confidence", "unknown"),
            "semantics": "Device-wide used/free capacity; includes all processes, not only this model.",
        })

    # A llama-server argv path is only a process candidate. Require /v1/models' exact
    # served path before claiming that selected artifact is loaded.
    confirmed_instances = [instance for instance in instances if selection.get("kind") == "ollama" or any(
        _same_path(str(model.get("artifact_path") or instance.get("model_path_candidate") or ""),
                   str(selection.get("path") or selection.get("model_path") or ""))
        for model in (instance.get("_selected_model_records") or instance.get("loaded_models", []))
    )]
    loaded = bool(endpoint_matches or confirmed_instances)
    runtime_model = endpoint_matches[0]["model"] if len(endpoint_matches) == 1 else None
    if runtime_model is None and not ambiguous_instance:
        for instance in instances:
            runtime_model = next((item for item in (instance.get("_selected_model_records") or instance.get("loaded_models", []))
                                  if str(item.get("model_id") or item.get("name") or "") == str(identity.get("model_id") or "")
                                  or (selection.get("kind") != "ollama" and _same_path(str(item.get("artifact_path") or ""), str(identity.get("model_path") or "")))), None)
            if runtime_model:
                break
    runtime_metadata = (runtime_model or {}).get("model_runtime_metadata", {})
    reported_context = runtime_metadata.get("context_length", {}) if isinstance(runtime_metadata, dict) else {}
    requested_context = selection.get("requested_context")
    app_model_id = str(load_state.get("model_id") or "")
    same_load = bool(
        (app_model_id and app_model_id == str(identity.get("model_id") or ""))
        or (load_state.get("variant_key") and load_state.get("variant_key") == selection.get("variant_key"))
    )
    measurement_applies = same_load and load_state.get("status") in {"loaded", "loading"}
    duration_ns = load_state.get("load_duration_ns") if measurement_applies else None
    duration = {
        "value_seconds": duration_ns / 1e9 if isinstance(duration_ns, (int, float)) and duration_ns >= 0 else None,
        "source": load_state.get("load_duration_source") if isinstance(duration_ns, (int, float)) else None,
        "confidence": "high" if isinstance(duration_ns, (int, float)) else "unknown",
        "status": "reported" if isinstance(duration_ns, (int, float)) else "unavailable",
        "application_load_state": load_state.get("status", "unavailable"),
        "applies_to_selected_variant": measurement_applies,
    }

    placement_estimates = []
    for instance in placement_instances:
        assessment = (instance.get("placement") or {}).get("assessment", {})
        if assessment.get("status") == "estimated":
            placement_estimates.append(assessment)
    ollama_allocation = None
    if runtime_model and runtime_model.get("size_vram_bytes") is not None:
        ollama_allocation = {
            "size_vram_bytes": runtime_model.get("size_vram_bytes"),
            "processor_placement": runtime_model.get("processor_placement"),
            "source": "Ollama /api/ps", "confidence": runtime_model.get("confidence", "high"),
            "semantics": "Aggregate reported runtime allocation; not a per-GPU model-weight split.",
        }
    host_mapped = [item for item in model_buffers if str(item.get("device", "")).upper() in {"CPU_MAPPED", "CPU", "HOST"}]
    def rss_record(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "pid": item.get("pid"), "runtime": item.get("runtime"), "rss_bytes": item.get("rss_bytes"),
            "model_path": item.get("model_path_candidate"), "model_path_source": item.get("model_path_source"),
            "endpoint_candidates": [candidate.get("url") for candidate in item.get("endpoint_candidates", []) if isinstance(candidate, dict)],
            "relationship": item.get("instance_relationship"),
            "source": item.get("field_evidence", {}).get("rss_bytes", {}).get("source", item.get("source")),
            "confidence": item.get("field_evidence", {}).get("rss_bytes", {}).get("confidence", "unknown"),
            "semantics": "Whole process RSS; not model weights or CPU-executed layers.",
        }
    process_rss = [rss_record(item) for item in placement_instances]
    placed_pids = {item.get("pid") for item in placement_instances}
    unattributed_process_rss = [rss_record(item) for item in evidence_instances if item.get("pid") not in placed_pids]
    host_remainders = []
    if runtime_model and runtime_model.get("host_side_remainder_estimate_bytes") is not None:
        host_remainders.append({
            "bytes": runtime_model.get("host_side_remainder_estimate_bytes"),
            "source": "Ollama /api/ps size minus size_vram", "confidence": "low",
            "semantics": runtime_model.get("host_side_remainder_semantics") or "Estimate only; does not identify CPU execution.",
        })

    if ambiguous_instance:
        fit = {
            "status": "loaded_instance_ambiguous" if loaded else "instance_ambiguous",
            "summary": "More than one runtime instance matches this model identity. Per-instance evidence is listed separately; no combined fit or placement claim is made.",
            "source": "mc-models per-instance PID/path/endpoint correlation",
            "confidence": "ambiguous",
        }
    elif loaded:
        fit = {
            "status": "loaded_observed_partial_fit",
            "summary": "The exact selected variant is reported loaded/responding in this snapshot. Load fit is observed for this configuration; workload stability, context ceiling, and quality are not evaluated.",
            "source": identity.get("state_source"),
            "confidence": "partial",
        }
    elif load_state.get("status") == "loaded" and same_load:
        fit = {
            "status": "load_action_succeeded_snapshot_unconfirmed",
            "summary": "The application reports a successful load action, but this inspector snapshot does not confirm the exact loaded instance. Fit confirmation is unavailable.",
            "source": "Model Cleaver model-load state; exact inspector match unavailable",
            "confidence": "low",
        }
    else:
        fit = {
            "status": "not_observed",
            "summary": "The exact selected variant was not confirmed loaded in this snapshot; available capacity alone is insufficient for a fit conclusion.",
            "source": "model_inspector snapshot exact-identity match",
            "confidence": "unknown",
        }

    exact_model_id = identity.get("model_id")
    exact_artifact_path = identity.get("model_path") or selection.get("path") or selection.get("model_path")
    display_variant = selection.get("variant") or selection.get("name")
    if display_variant:
        variant_source = selection.get("variant_source") or selection.get("name_source") or (
            "user-provided variant label" if selection.get("variant") else "display label source unavailable"
        )
        if selection.get("variant") or str(selection.get("name_source") or "").startswith("user-provided") or "user-provided" in str(selection.get("name_source") or ""):
            variant_confidence = "label; not a verified revision"
        elif exact_model_id and display_variant == exact_model_id:
            variant_confidence = identity.get("confidence", "unknown")
        else:
            variant_confidence = "display label; revision unavailable"
    elif exact_model_id:
        display_variant = exact_model_id
        variant_source = identity.get("model_id_source") or "selected exact runtime model ID"
        variant_confidence = identity.get("confidence", "unknown")
    elif exact_artifact_path:
        display_variant = Path(exact_artifact_path).name
        variant_source = identity.get("model_path_source") or "selected artifact path"
        variant_confidence = "exact path; revision unavailable"
    else:
        display_variant = None
        variant_source = None
        variant_confidence = "unknown"
    selected_revision = selection.get("revision")
    selected_revision_source = selection.get("revision_source")
    revision_value = selected_revision or identity.get("revision")
    revision_source = selected_revision_source or identity.get("revision_source")
    revision_confidence = (
        selection.get("revision_confidence", "user-provided; not independently verified")
        if selected_revision else identity.get("revision_confidence", "unknown")
    )
    digest = identity.get("digest")
    model_identity = {
        "family": {
            "value": selection.get("family"),
            "source": selection.get("family_source") or ("user-provided family label" if selection.get("family") else None),
            "confidence": "user-provided label" if selection.get("family") else "unavailable",
        },
        "variant": {"value": display_variant, "source": variant_source, "confidence": variant_confidence},
        "runtime_model_id": {
            "value": exact_model_id,
            "source": identity.get("model_id_source") or ("CLI exact model ID" if selection.get("runtime_id") else None),
            "confidence": identity.get("confidence", "unknown") if exact_model_id else "unavailable",
        },
        "artifact_path": {
            "value": exact_artifact_path,
            "canonical_path": _canonical_path(exact_artifact_path),
            "source": identity.get("model_path_source") or ("CLI selected artifact path; runtime instance attribution ambiguous" if exact_artifact_path and ambiguous_instance else "CLI selected artifact path" if exact_artifact_path else None),
            "confidence": "selected path; runtime instance attribution ambiguous" if exact_artifact_path and ambiguous_instance else "path identity; content revision not established" if exact_artifact_path else "unavailable",
        },
        "revision": {
            "value": revision_value,
            "source": revision_source,
            "confidence": revision_confidence if revision_value else "unavailable",
        },
        "digest": {
            "value": digest,
            "source": identity.get("digest_source"),
            "confidence": identity.get("digest_confidence", "unknown") if digest else "unavailable",
            "verification": "runtime-reported; not independently verified" if digest and identity.get("digest_source") else "unavailable",
        },
        "runtime": {
            "name": identity.get("runtime") or "unknown",
            "version": identity.get("runtime_version"),
            "version_source": identity.get("runtime_version_source"),
            "version_confidence": identity.get("runtime_version_confidence", "unknown") if identity.get("runtime_version") else "unavailable",
        },
        "evaluator": {"name": EVALUATOR_DISTRIBUTION, **_evaluator_version()},
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.load_fit_result", "version": SCHEMA_VERSION},
        "evaluator": "model_cleaver.load_fit_evaluator",
        "evaluation_kind": "load_and_fit",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot": {
            "schema_version": snapshot.get("schema_version"),
            "generated_at_epoch": generated_epoch,
            "age_seconds": round(age, 3) if age is not None else None,
            "source": snapshot_source,
        },
        "execution": execution or {
            "config_schema_version": None,
            "config_source": "direct function call",
            "result_path": None,
        },
        "selection": {key: selection.get(key) for key in (
            "family", "family_source", "name", "name_source", "variant", "variant_source", "revision", "revision_source", "kind", "format", "runtime_id", "model_id", "path", "variant_key", "requested_context", "pid", "endpoint"
        )},
        "model_identity": model_identity,
        "runtime_model": identity,
        "instance_attribution": {
            "status": "ambiguous" if ambiguous_instance else "exact_instance" if exact_instance else "unavailable",
            "selected_pid": selection.get("pid"),
            "selected_endpoint": selection.get("endpoint"),
            "matched_instance_count": len(instances),
            "matched_endpoint_count": len(endpoint_matches),
            "observations": instance_observations,
            "reason": (
                "Multiple matching runtime instances/endpoints; select a PID or endpoint to produce singular placement."
                if ambiguous_instance else
                "Exact process identity was not available, so process-specific placement is withheld."
                if not exact_instance else None
            ),
        },
        "load_measurement": duration,
        "context": {
            "requested": {"value": requested_context, "source": selection.get("requested_context_source"), "confidence": "high" if requested_context is not None else "unknown"},
            "runtime_reported": {"value": reported_context.get("value") if isinstance(reported_context, dict) else None,
                                 "source": reported_context.get("source") if isinstance(reported_context, dict) else None,
                                 "confidence": reported_context.get("confidence", "unknown") if isinstance(reported_context, dict) else "unknown"},
        },
        "requested_placement": {
            "status": "available" if selection.get("requested_placement") else "unavailable",
            "records": selection.get("requested_placement") or [],
            "semantics": "Requested/configured launch settings, not proof of runtime placement.",
        },
        "placement": {
            "exact_model_buffers": {"status": "reported" if model_buffers else "ambiguous" if ambiguous_instance else "unavailable", "records": model_buffers,
                                    "reason": "Multiple matching instances; see separate instance observations." if ambiguous_instance else None},
            "placement_estimates": placement_estimates,
            "ollama_aggregate_allocation": ollama_allocation or {"status": "unavailable", "reason": "No matching Ollama /api/ps aggregate was reported."},
            "kv_buffers": {"status": "reported" if kv_buffers else "unavailable", "records": kv_buffers},
            "other_context_compute_buffers": {"status": "reported" if other_buffers else "unavailable", "records": other_buffers},
            "host_mapped_model_buffers": {"status": "reported" if host_mapped else "unavailable", "records": host_mapped,
                                           "semantics": "Host-mapped memory is not proof of CPU-executed layers."},
            "process_gpu_memory": {
                "status": "reported" if process_vram else "ambiguous" if ambiguous_instance else "unavailable",
                "records": process_vram,
                "ollama_runner_mapping": ollama_process_mapping,
                "semantics": "Whole process allocation. For Ollama, child-runner process memory is included only when process relationships are discoverable; this is not a model-weight-only allocation.",
            },
            "gpu_device_capacity": {"status": "reported" if gpu_devices else "unavailable", "records": gpu_devices,
                                    "semantics": "Device-wide capacity/headroom includes other processes and is not a model-specific allocation."},
        },
        "host_memory": {
            "supplementary_observed_utc": supplementary.get("observed_utc"),
            "supplementary_scope": supplementary.get("scope", "unavailable"),
            "process_rss": {"status": "reported" if any(item["rss_bytes"] is not None for item in process_rss) else "unavailable", "records": process_rss,
                            "reason": None if process_rss else "No exact model-to-process RSS attribution was available in this snapshot."},
            "unattributed_process_rss": {
                "status": "unattributed" if any(item["rss_bytes"] is not None for item in unattributed_process_rss) else "unavailable",
                "records": unattributed_process_rss,
                "reason": "These are related/candidate runtime processes; no exact model-to-process RSS link was established." if unattributed_process_rss else None,
            },
            "ollama_host_remainder_estimates": {"status": "estimated" if host_remainders else "unavailable", "records": host_remainders},
            "system_memory": supplementary.get("system_memory", {"status": "unavailable", "source": "/proc/meminfo", "reason": "Supplementary host RAM collection was not provided."}),
            "swap": supplementary.get("swap", {"status": "unavailable", "source": "/proc/meminfo", "reason": "Supplementary swap collection was not provided."}),
            "memory_pressure": supplementary.get("memory_pressure", {"status": "unavailable", "source": "/proc/pressure/memory", "reason": "Supplementary memory pressure collection was not provided."}),
        },
        "fit_assessment": fit,
        "limitations": [
            "This evaluation covers observed loading and memory evidence only; it does not run speed, quality, or sustained stability checks.",
            "CPU_MAPPED/host-mapped buffers and process RSS do not establish CPU-executed model layers.",
            "Per-GPU model weight placement, KV memory, or context limits remain unavailable unless the selected runtime reports them.",
        ],
    }


def _human_bytes(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "unavailable"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024


def _write_result_atomic(path: Path, encoded: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def format_summary(report: dict[str, Any]) -> str:
    """Return a short terminal/UI summary without hiding unknown evidence."""
    selection = report.get("selection", {})
    identity = report.get("runtime_model", {})
    model_info = report.get("model_identity", {})
    family = model_info.get("family", {})
    variant = model_info.get("variant", {})
    runtime_id = model_info.get("runtime_model_id", {})
    artifact = model_info.get("artifact_path", {})
    revision = model_info.get("revision", {})
    digest = model_info.get("digest", {})
    runtime = model_info.get("runtime", {})
    evaluator = model_info.get("evaluator", {})
    lines = [f"Load-and-fit · {variant.get('value') or 'Selected variant'}"]
    lines.append(f"Family: {family.get('value') or 'unavailable'} ({family.get('source') or 'source unavailable'})")
    lines.append(f"Variant: {variant.get('value') or 'unavailable'} ({variant.get('confidence') or 'unknown'})")
    lines.append(f"Exact runtime model ID: {runtime_id.get('value') or 'unavailable'} ({runtime_id.get('source') or 'source unavailable'})")
    lines.append(f"Canonical artifact path: {artifact.get('canonical_path') or 'unavailable'}")
    revision_text = f"{revision.get('value')} ({revision.get('source') or 'source unavailable'}; {revision.get('confidence') or 'unknown'})" if revision.get("value") else "unavailable"
    lines.append(f"Model revision: {revision_text}")
    digest_text = f"{digest.get('value')} ({digest.get('verification')}; {digest.get('source')})" if digest.get("value") else "unavailable"
    lines.append(f"Model digest: {digest_text}")
    lines.append(f"Runtime/harness: {runtime.get('name') or identity.get('runtime') or 'unknown'} · version {runtime.get('version') or 'unavailable'} ({runtime.get('version_source') or 'source unavailable'})")
    lines.append(f"Evaluator: {evaluator.get('name') or 'unknown'} · version {evaluator.get('value') or 'unavailable'} ({evaluator.get('source') or 'source unavailable'})")
    lines.append(f"Runtime state: {identity.get('state', 'state unavailable')}")
    if identity.get("pid") is not None:
        lines[-1] += f" · PID {identity['pid']}"
    if identity.get("endpoint"):
        lines[-1] += f" · {identity['endpoint']}"
    attribution = report.get("instance_attribution", {})
    attribution_status = attribution.get("status", "unavailable")
    candidate_pids = identity.get("candidate_pids") or []
    candidate_endpoints = identity.get("candidate_endpoints") or []
    candidates = []
    if candidate_pids:
        candidates.append("PIDs " + ", ".join(str(pid) for pid in candidate_pids))
    if candidate_endpoints:
        candidates.append("endpoints " + ", ".join(str(url) for url in candidate_endpoints))
    suffix = f" ({'; '.join(candidates)})" if candidates else ""
    if attribution_status == "ambiguous":
        suffix += "; inspect per-instance JSON observations"
    lines.append(f"Runtime instance attribution: {attribution_status}{suffix}")
    duration = report.get("load_measurement", {})
    duration_text = f"{duration['value_seconds']:.2f} s ({duration.get('source')})" if isinstance(duration.get("value_seconds"), (int, float)) else "unavailable"
    lines.append(f"Load duration: {duration_text}")
    context = report.get("context", {})
    requested = context.get("requested", {}).get("value")
    reported = context.get("runtime_reported", {}).get("value")
    lines.append(f"Context: requested {requested if requested is not None else 'unavailable'} · runtime reported {reported if reported is not None else 'unavailable'}")
    requested_placement = report.get("requested_placement", {}).get("records", [])
    lines.append("Requested placement: " + ("; ".join(f"{item.get('setting')}={item.get('value')} (configured; not measured)" for item in requested_placement) if requested_placement else "unavailable"))
    placement = report.get("placement", {})
    process_records = placement.get("process_gpu_memory", {}).get("records", [])
    if process_records:
        lines.append("Per-process GPU VRAM: " + "; ".join(
            f"GPU {item.get('gpu_index')} {_human_bytes(item.get('used_memory_mib') * 1024**2) if isinstance(item.get('used_memory_mib'), (int, float)) else 'unavailable'} / {_human_bytes(item.get('total_memory_mib') * 1024**2) if isinstance(item.get('total_memory_mib'), (int, float)) else 'unavailable'} ({item.get('capacity_percent'):.1f}% capacity)"
            if isinstance(item.get("capacity_percent"), (int, float)) else f"GPU {item.get('gpu_index')} allocation/capacity unavailable"
            for item in process_records))
    else:
        lines.append("Per-process GPU VRAM: unavailable")
    weight_records = placement.get("exact_model_buffers", {}).get("records", [])
    estimates = placement.get("placement_estimates", [])
    ollama = placement.get("ollama_aggregate_allocation", {})
    if ollama.get("size_vram_bytes") is not None or ollama.get("processor_placement"):
        lines.append(
            "Ollama aggregate allocation: "
            f"{ollama.get('processor_placement') or 'placement unavailable'} · "
            f"{_human_bytes(ollama.get('size_vram_bytes'))} runtime-reported (not per-GPU weights)"
        )
    else:
        lines.append("Ollama aggregate allocation: unavailable")
    if weight_records:
        model_buffer_text = "; ".join(f"{item.get('device')} {_human_bytes(item.get('bytes'))} (reported)" for item in weight_records)
    elif estimates:
        model_buffer_text = "unavailable; estimate* " + "; ".join(str(item.get("semantics") or item.get("source") or "basis unavailable") for item in estimates)
    else:
        model_buffer_text = "unavailable"
    lines.append("Model buffers: " + model_buffer_text)
    kv_records = placement.get("kv_buffers", {}).get("records", [])
    lines.append("KV buffers: " + ("; ".join(f"{item.get('device')} {_human_bytes(item.get('bytes'))} (reported)" for item in kv_records) if kv_records else "unavailable"))
    other_buffers = placement.get("other_context_compute_buffers", {}).get("records", [])
    lines.append("Other context/compute buffers: " + ("; ".join(f"{item.get('buffer_kind')} {item.get('device')} {_human_bytes(item.get('bytes'))} (reported)" for item in other_buffers) if other_buffers else "unavailable"))
    lines.append("Host-mapped buffers: " + ("; ".join(f"{item.get('device')} {_human_bytes(item.get('bytes'))} (reported; not CPU-layer evidence)" for item in placement.get("host_mapped_model_buffers", {}).get("records", [])) or "unavailable"))
    host_rss = report.get("host_memory", {}).get("process_rss", {}).get("records", [])
    lines.append("Runtime process RSS: " + ("; ".join(f"PID {item.get('pid')} {_human_bytes(item.get('rss_bytes'))} (whole process; not model weights)" for item in host_rss) if host_rss else "unavailable"))
    host_remainders = report.get("host_memory", {}).get("ollama_host_remainder_estimates", {}).get("records", [])
    lines.append("Ollama host-side remainder: " + ("; ".join(f"{_human_bytes(item.get('bytes'))} (estimated; not CPU-layer evidence)" for item in host_remainders) if host_remainders else "unavailable"))
    host_memory = report.get("host_memory", {})
    system_memory = host_memory.get("system_memory", {})
    if system_memory.get("available_bytes") is not None or system_memory.get("total_bytes") is not None:
        lines.append(f"System RAM: {_human_bytes(system_memory.get('available_bytes'))} available / {_human_bytes(system_memory.get('total_bytes'))} total (system-wide)")
    else:
        lines.append("System RAM: unavailable")
    swap = host_memory.get("swap", {})
    if swap.get("free_bytes") is not None or swap.get("total_bytes") is not None:
        lines.append(f"System swap: {_human_bytes(swap.get('free_bytes'))} free / {_human_bytes(swap.get('total_bytes'))} total (not guaranteed model capacity)")
    else:
        lines.append("System swap: unavailable")
    pressure = host_memory.get("memory_pressure", {})
    some = pressure.get("some", {})
    lines.append(f"System memory pressure: some avg10 {some['avg10']:.2f}% (system-wide)" if isinstance(some.get("avg10"), (int, float)) else "System memory pressure: unavailable")
    device_headroom = placement.get("gpu_device_capacity", {}).get("records", [])
    lines.append("GPU device headroom (whole device): " + ("; ".join(
        f"GPU {item.get('index')} {_human_bytes(item.get('device_headroom_mib') * 1024**2) if isinstance(item.get('device_headroom_mib'), (int, float)) else 'unavailable'} / {_human_bytes(item.get('capacity_mib') * 1024**2) if isinstance(item.get('capacity_mib'), (int, float)) else 'unavailable'} ({item.get('device_headroom_percent'):.1f}% free)"
        if isinstance(item.get("device_headroom_percent"), (int, float)) else f"GPU {item.get('index')} capacity/headroom unavailable"
        for item in device_headroom)) or "unavailable")
    assessment = report.get("fit_assessment", {})
    lines.append(f"Fit assessment ({assessment.get('confidence', 'unknown')}): {assessment.get('summary', 'unavailable')}")
    snapshot_age = report.get("snapshot", {}).get("age_seconds")
    lines.append(f"Evidence age: {snapshot_age:.1f} s" if isinstance(snapshot_age, (int, float)) else "Evidence age: unavailable")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mc-fit",
        description="Run a read-only load-and-fit evaluation from a versioned JSON config and write a JSON result.",
        epilog="Exit codes: 0=result written; 2=invalid input/config; 3=runtime evidence collection failed; 4=result write failed; 5=result written but --require-loaded was not met.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, help="Versioned JSON setup file (config schema 1)")
    group.add_argument("--model-id", help="Exact locally loaded Ollama model ID (including tag), e.g. qwen3.5:9b")
    group.add_argument("--model-path", help="Exact GGUF model path served by llama.cpp")
    parser.add_argument("--snapshot", type=str, help="Read a bounded mc-models --json snapshot file, or '-' for stdin; otherwise collect a fresh snapshot")
    parser.add_argument("--name", default=None, help="Optional display name (CLI mode)")
    parser.add_argument("--family", default=None, help="Optional family label (CLI mode)")
    parser.add_argument("--variant", default=None, help="Optional catalog variant label; it does not verify a revision (CLI mode)")
    parser.add_argument("--revision", default=None, help="Optional recorded source/revision identifier (CLI mode)")
    parser.add_argument("--requested-context", type=int, help="Context size requested for this load, if known")
    parser.add_argument("--gpu-layers", type=int, help="Configured llama.cpp GPU-layer request, if known")
    parser.add_argument("--tensor-split", help="Configured llama.cpp tensor-split ratios, if known")
    parser.add_argument("--json", action="store_true", help="Also print the machine-readable result JSON to stdout")
    parser.add_argument("--quiet", action="store_true", help="Write the result file without terminal summary output")
    parser.add_argument("--output", type=Path, help="Override the result JSON path (otherwise config path or timestamped file)")
    parser.add_argument("--require-loaded", action="store_true", help="Return exit code 5 after writing result if the exact variant was not observed loaded")
    args = parser.parse_args(argv)
    if args.json and args.quiet:
        parser.error("--json and --quiet cannot be used together")
    if sys.platform != "linux":
        parser.error("the current runtime inspector adapter supports Linux only")

    config: dict[str, Any] | None = None
    config_base: Path | None = None
    config_bytes: bytes | None = None
    config_source = "direct CLI arguments"
    if args.config:
        direct_only = (args.name, args.family, args.variant, args.revision, args.requested_context, args.gpu_layers, args.tensor_split)
        if any(value is not None for value in direct_only):
            parser.error("model labels and requested settings belong in the config when --config is used")
        try:
            config, config_base, config_bytes = _load_config(args.config)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            print(f"mc-fit: invalid config: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        config_source = str(args.config.expanduser().resolve(strict=False))
        selection = dict(config["selection"])
        if config.get("requested_context") is not None:
            selection["requested_context"] = config["requested_context"]
            selection.setdefault("requested_context_source", "versioned mc-fit config")
        if config.get("requested_placement") is not None:
            selection["requested_placement"] = config["requested_placement"]
        path_key = "path" if selection.get("kind") in {"file", "gguf"} and selection.get("path") else "model_path"
        if selection.get(path_key):
            selection[path_key] = str(_relative_to(config_base, selection[path_key]))
    else:
        selection = (
            {"kind": "ollama", "runtime_id": args.model_id, "name": args.name or args.model_id,
             "name_source": "CLI --name (user-provided display label)" if args.name else "exact CLI --model-id"}
            if args.model_id else
            {"kind": "file", "format": "GGUF", "path": args.model_path,
             "name": args.name or Path(args.model_path).name,
             "name_source": "CLI --name (user-provided display label)" if args.name else "basename of exact CLI --model-path"}
        )
        if args.family:
            selection.update(family=args.family, family_source="CLI --family (user-provided label)")
        if args.variant:
            selection.update(variant=args.variant, variant_source="CLI --variant (user-provided label)")
        if args.revision:
            selection.update(revision=args.revision, revision_source="CLI --revision (user-provided; not independently verified)")
        if args.requested_context is not None:
            selection.update(requested_context=args.requested_context, requested_context_source="CLI --requested-context")
        requested_placement = []
        if args.gpu_layers is not None:
            requested_placement.append({"setting": "gpu_layers", "value": args.gpu_layers, "source": "CLI --gpu-layers", "confidence": "user-provided"})
        if args.tensor_split:
            requested_placement.append({"setting": "tensor_split", "value": args.tensor_split, "source": "CLI --tensor-split", "confidence": "user-provided"})
        if requested_placement:
            selection["requested_placement"] = requested_placement

    snapshot_arg = args.snapshot or (config.get("snapshot_path") if config else None)
    snapshot_source = "model_cleaver.model_inspector.collect_snapshot"
    snapshot_path_record = None
    if snapshot_arg:
        snapshot_source = "mc-models --json input"
        try:
            if snapshot_arg == "-":
                snapshot_path_record = "stdin"
                raw = sys.stdin.buffer.read(MAX_SNAPSHOT_BYTES + 1)
            else:
                snapshot_path = _relative_to(config_base if config and not args.snapshot else None, snapshot_arg)
                snapshot_path_record = str(snapshot_path)
                with snapshot_path.open("rb") as source_file:
                    raw = source_file.read(MAX_SNAPSHOT_BYTES + 1)
            if len(raw) > MAX_SNAPSHOT_BYTES:
                raise ValueError(f"snapshot exceeds the {MAX_SNAPSHOT_BYTES // (1024 * 1024)} MiB input limit")
            snapshot = json.loads(raw.decode("utf-8"))
            snapshot = _validate_inspector_snapshot(snapshot)
        except Exception as exc:
            print(f"mc-fit: invalid snapshot input: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            from model_cleaver.tools.inventory.model_inspector import collect_snapshot
            snapshot = _validate_inspector_snapshot(collect_snapshot())
        except Exception as exc:
            print(f"mc-fit: runtime evidence collection failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 3

    if args.output:
        result_path = args.output.expanduser().resolve(strict=False)
    elif config and config.get("output_path"):
        result_path = _relative_to(config_base, config["output_path"])
    else:
        result_path = Path.cwd() / f"mc-fit-result-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    input_paths = [("config", args.config if config is not None else None)]
    if snapshot_path_record and snapshot_path_record != "stdin":
        input_paths.append(("replay snapshot", snapshot_path_record))
    selected_artifact = selection.get("path") or selection.get("model_path")
    if selected_artifact:
        input_paths.append(("selected model artifact", selected_artifact))
    try:
        validate_output_destinations([("result JSON", result_path)], input_paths)
    except ValueError as exc:
        print(f"mc-fit: unsafe output path: {exc}", file=sys.stderr)
        return 2
    execution = {
        "config_schema_version": CONFIG_SCHEMA_VERSION if config is not None else None,
        "config_source": config_source,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest() if config_bytes is not None else hashlib.sha256(
            json.dumps({"selection": selection, "snapshot": snapshot_path_record}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "invocation_id": str(uuid.uuid4()),
        "snapshot_source": snapshot_source,
        "snapshot_path": snapshot_path_record,
        "result_path": str(result_path),
        "evaluator_version": _evaluator_version(),
    }
    try:
        supplementary = (
            unavailable_supplementary_fit_details(
                "Historical mc-models replay does not include host RAM/swap/pressure; current-host values were omitted to avoid mixing observations."
            )
            if snapshot_arg else collect_supplementary_fit_details()
        )
        report = evaluate_load_fit(
            snapshot, selection, supplementary=supplementary,
            snapshot_source=snapshot_source, execution=execution,
        )
    except Exception as exc:
        print(f"mc-fit: evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    encoded = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    try:
        _write_result_atomic(result_path, encoded)
    except OSError as exc:
        print(f"mc-fit: could not write result JSON: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(encoded, end="")
    elif not args.quiet and (config is None or config.get("human_output", True)):
        print(format_summary(report))
        print(f"Result JSON: {result_path}")
    if args.require_loaded and report["fit_assessment"]["status"] != "loaded_observed_partial_fit":
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
