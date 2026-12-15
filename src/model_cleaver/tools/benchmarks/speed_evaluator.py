"""Capture local endpoint pilot responses or normalize/run llama-bench data.

Endpoint mode sends the shared manifest's excluded warm-up and exact prompts in
order, checkpointing response/timing records for offline ``mc-quality``. The
llama-bench importer and owned-child adapter remain separate measurement modes.
The module is independent of Qt and does not start or stop model services.

Entry point: ``python -m model_cleaver.tools.benchmarks.speed_evaluator`` / ``mc-speed``.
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
import signal
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import uuid
from typing import Any

from model_cleaver.tools.shared.output_safety import validate_output_destinations

CONFIG_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 16 * 1024 * 1024
MAX_STREAM_BYTES = 1024 * 1024
MAX_ANSWER_BYTES = 128 * 1024
MAX_STREAM_LINE_BYTES = 1024 * 1024
MAX_HTTP_REQUEST_BYTES = 1024 * 1024


class _EndpointStreamError(Exception):
    def __init__(self, message: str, partial: dict[str, Any]):
        super().__init__(message)
        self.partial = partial


def _read_json(path: Path, limit: int, kind: str) -> tuple[Any, bytes, Path]:
    resolved = path.expanduser().resolve(strict=False)
    with resolved.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{kind} exceeds the {limit // (1024 * 1024)} MiB limit")
    return json.loads(raw.decode("utf-8")), raw, resolved


def _load_config(path: Path) -> tuple[dict[str, Any], bytes, Path]:
    config, raw, resolved = _read_json(path, MAX_CONFIG_BYTES, "config")
    if not isinstance(config, dict) or type(config.get("schema_version")) is not int or config["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise ValueError("config must be an object with integer schema_version 1")
    allowed = {"schema_version", "mode", "input_path", "manifest_path", "selection", "runtime", "workload", "settings", "auth", "timeout_seconds", "output_path", "human_output", "run_label"}
    extra = sorted(set(config) - allowed)
    if extra:
        raise ValueError(f"unknown config field(s): {', '.join(extra)}")
    mode = config.get("mode", "import")
    if mode not in {"import", "llama-bench", "endpoint"}:
        raise ValueError("config.mode must be 'import', 'llama-bench', or 'endpoint'")
    config["mode"] = mode
    selection = config.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError("config.selection must be an object")
    if any(selection.get(key) is not None and not isinstance(selection[key], str) for key in ("family", "variant", "revision")):
        raise ValueError("selection family, variant, and revision values must be strings")
    if config.get("output_path") is not None and (not isinstance(config["output_path"], str) or not config["output_path"]):
        raise ValueError("config.output_path must be a non-empty string")
    if config.get("human_output") is not None and type(config["human_output"]) is not bool:
        raise ValueError("config.human_output must be boolean")
    if mode == "import" and (not isinstance(config.get("input_path"), str) or not config["input_path"]):
        raise ValueError("import mode requires input_path")
    if mode == "llama-bench":
        runtime = config.get("runtime")
        workload = config.get("workload")
        if not isinstance(runtime, dict) or not isinstance(runtime.get("executable"), str):
            raise ValueError("llama-bench mode requires runtime.executable")
        if not isinstance(selection.get("path"), str) or not selection["path"]:
            raise ValueError("llama-bench mode requires selection.path")
        if not isinstance(workload, dict):
            raise ValueError("llama-bench mode requires a workload object")
        workload_extra = sorted(set(workload) - {"prompt_tokens", "generation_tokens", "depth_tokens", "repeats", "concurrency", "warmup"})
        if workload_extra:
            raise ValueError(f"unsupported workload field(s): {', '.join(workload_extra)}")
        for key, minimum, maximum in (("prompt_tokens", 0, 32768), ("generation_tokens", 0, 8192), ("repeats", 1, 100)):
            value = workload.get(key)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"workload.{key} must be an integer between {minimum} and {maximum}")
        if workload["prompt_tokens"] == 0 and workload["generation_tokens"] == 0:
            raise ValueError("workload requires prompt_tokens or generation_tokens greater than zero")
        if type(workload.get("depth_tokens", 0)) is not int or not 0 <= workload.get("depth_tokens", 0) <= 32768:
            raise ValueError("workload.depth_tokens must be an integer from 0 to 32768")
        if type(workload.get("concurrency", 1)) is not int or workload.get("concurrency", 1) != 1:
            raise ValueError("llama-bench phase 1 supports concurrency 1 only")
        if workload.get("warmup", "backend-default") != "backend-default":
            raise ValueError("llama-bench phase 1 only supports warmup='backend-default'")
        timeout = config.get("timeout_seconds", 1800)
        if type(timeout) is not int or not 1 <= timeout <= 3600:
            raise ValueError("timeout_seconds must be an integer from 1 to 3600")
        settings = config.get("settings", {})
        if not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        allowed_settings = {"gpu_layers", "n_batch", "n_ubatch", "threads", "cache_k", "cache_v", "split_mode", "tensor_split", "visible_cuda_devices"}
        settings_extra = sorted(set(settings) - allowed_settings)
        if settings_extra:
            raise ValueError(f"unsupported setting(s): {', '.join(settings_extra)}")
        for key in ("gpu_layers", "n_batch", "n_ubatch", "threads"):
            minimum = 0 if key == "gpu_layers" else 1
            if key in settings and (type(settings[key]) is not int or settings[key] < minimum):
                raise ValueError(f"settings.{key} must be an integer of at least {minimum}")
        for key in ("cache_k", "cache_v", "split_mode", "tensor_split", "visible_cuda_devices"):
            if key in settings and (not isinstance(settings[key], str) or not settings[key]):
                raise ValueError(f"settings.{key} must be a non-empty string")
        config["timeout_seconds"] = timeout
    if mode == "endpoint":
        runtime = config.get("runtime")
        if not isinstance(runtime, dict) or not isinstance(runtime.get("endpoint"), str) or not isinstance(runtime.get("protocol"), str):
            raise ValueError("endpoint mode requires runtime.endpoint and runtime.protocol")
        runtime_extra = sorted(set(runtime) - {"name", "endpoint", "protocol", "version", "models_endpoint"})
        if runtime_extra:
            raise ValueError(f"unsupported runtime field(s): {', '.join(runtime_extra)}")
        selection_extra = sorted(set(selection) - {"family", "variant", "revision", "runtime_model_id"})
        if selection_extra:
            raise ValueError(f"unsupported selection field(s): {', '.join(selection_extra)}")
        if "workload" in config or "settings" in config:
            raise ValueError("workload/settings apply only to llama-bench mode")
        if runtime["protocol"] not in {"openai-chat-completions", "ollama-chat"}:
            raise ValueError("runtime.protocol must be openai-chat-completions or ollama-chat")
        parsed = urlparse(runtime["endpoint"])
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or not parsed.port or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("endpoint mode requires an explicit HTTP loopback endpoint with a port and no embedded credentials")
        if not parsed.path or parsed.path == "/":
            raise ValueError("runtime.endpoint must include the API path")
        if not isinstance(runtime.get("name", "Local model endpoint"), str):
            raise ValueError("runtime.name must be a string")
        if runtime.get("version") is not None and not isinstance(runtime["version"], str):
            raise ValueError("runtime.version must be a string when supplied")
        if runtime.get("models_endpoint") is not None:
            models_url = urlparse(runtime["models_endpoint"]) if isinstance(runtime["models_endpoint"], str) else None
            if models_url is None or models_url.scheme != "http" or models_url.hostname not in {"127.0.0.1", "localhost", "::1"} or not models_url.port or models_url.username or models_url.password or models_url.query or models_url.fragment:
                raise ValueError("runtime.models_endpoint must be a credential-free loopback HTTP URL")
        if not isinstance(selection.get("runtime_model_id"), str) or not selection["runtime_model_id"] or "REPLACE_WITH" in selection["runtime_model_id"]:
            raise ValueError("endpoint mode requires selection.runtime_model_id set to the exact local model identifier")
        if not isinstance(config.get("manifest_path"), str) or not config["manifest_path"]:
            raise ValueError("endpoint mode requires manifest_path")
        timeout = config.get("timeout_seconds", 900)
        if type(timeout) is not int or not 1 <= timeout <= 1800:
            raise ValueError("timeout_seconds must be an integer from 1 to 1800")
        config["timeout_seconds"] = timeout
        auth = config.get("auth", {})
        if not isinstance(auth, dict) or set(auth) - {"env_var_name", "key_file", "header_name", "prefix"}:
            raise ValueError("auth may contain env_var_name, key_file, header_name, and prefix only")
        if auth.get("env_var_name") and auth.get("key_file"):
            raise ValueError("configure only one credential source: env_var_name or key_file")
        if auth.get("env_var_name") is not None and (not isinstance(auth["env_var_name"], str) or not auth["env_var_name"].isidentifier()):
            raise ValueError("auth.env_var_name must be an environment variable name")
        if auth.get("key_file") is not None and (not isinstance(auth["key_file"], str) or not auth["key_file"]):
            raise ValueError("auth.key_file must be a path")
        for key in ("header_name", "prefix"):
            if auth.get(key) is not None and not isinstance(auth[key], str):
                raise ValueError(f"auth.{key} must be a string")
        if auth.get("prefix", "Bearer ") not in {"", "Bearer ", "Token "}:
            raise ValueError("auth.prefix must be empty, 'Bearer ', or 'Token '")
        if config.get("run_label") is not None and not isinstance(config["run_label"], str):
            raise ValueError("run_label must be a string")
    for field in ("input_path", "manifest_path", "output_path"):
        if config.get(field):
            target = Path(config[field]).expanduser()
            if not target.is_absolute():
                target = resolved.parent / target
            config[field] = str(target.resolve(strict=False))
    if mode == "llama-bench":
        for field, owner in (("executable", config["runtime"]), ("path", config["selection"])):
            target = Path(owner[field]).expanduser()
            if not target.is_absolute():
                target = resolved.parent / target
            owner[field] = str(target.resolve(strict=False))
    if mode == "endpoint" and config.get("auth", {}).get("key_file"):
        target = Path(config["auth"]["key_file"]).expanduser()
        if not target.is_absolute():
            target = resolved.parent / target
        config["auth"]["key_file"] = str(target.resolve(strict=False))
    return config, raw, resolved


def _validate_rows(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict) and isinstance(value.get("results"), list):
        value = value["results"]
    if not isinstance(value, list) or not value or any(not isinstance(row, dict) for row in value):
        raise ValueError("source must be a non-empty array of llama-bench result objects")
    for index, row in enumerate(value):
        if type(row.get("n_prompt")) is not int or type(row.get("n_gen")) is not int:
            raise ValueError(f"row {index} must include integer n_prompt and n_gen fields")
        for key in ("model_filename", "model_type"):
            if row.get(key) is not None and not isinstance(row[key], str):
                raise ValueError(f"row {index} {key} must be a string when present")
        for key in ("model_size", "model_n_params"):
            if key in row and row[key] is not None and (type(row[key]) is not int or row[key] < 0):
                raise ValueError(f"row {index} {key} must be a non-negative integer when present")
        for key in ("samples_ns", "samples_ts"):
            samples = row.get(key)
            if samples is not None and (not isinstance(samples, list) or any(not isinstance(x, (int, float)) for x in samples)):
                raise ValueError(f"row {index} {key} must be a numeric array")
    def identity_value(row: dict[str, Any], field: str) -> Any:
        value = row.get(field)
        return value.strip() or None if field in {"model_filename", "model_type"} and isinstance(value, str) else value

    identity_fields = ("model_filename", "model_type", "model_size", "model_n_params")
    for field in identity_fields:
        values = [identity_value(row, field) for row in value]
        present = [item for item in values if item is not None]
        if present and (len(present) != len(value) or any(item != present[0] for item in present[1:])):
            raise ValueError(
                f"mixed or incomplete model identity across llama-bench rows ({field}); "
                "import one model artifact per report"
            )
    filenames = [identity_value(row, "model_filename") for row in value]
    if filenames and all(isinstance(item, str) for item in filenames):
        canonical = [str(Path(item).expanduser().resolve(strict=False)) for item in filenames]
        if any(item != canonical[0] for item in canonical[1:]):
            raise ValueError("mixed model_filename paths across llama-bench rows; import one model artifact per report")
    return value


def _test_type(row: dict[str, Any]) -> str:
    has_prompt = row.get("n_prompt", 0) > 0
    has_generation = row.get("n_gen", 0) > 0
    if has_prompt and has_generation:
        return "prompt_and_generation"
    if has_prompt:
        return "prompt_processing"
    if has_generation:
        return "generation"
    if row.get("n_depth", 0) > 0:
        return "depth"
    return "unknown"


def _normalize_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    times = row.get("samples_ns") or []
    rates = row.get("samples_ts") or []
    samples = []
    for sample_index in range(max(len(times), len(rates))):
        duration = times[sample_index] if sample_index < len(times) else None
        rate = rates[sample_index] if sample_index < len(rates) else None
        samples.append({
            "sample_index": sample_index + 1,
            "duration_seconds": duration / 1e9 if isinstance(duration, (int, float)) else None,
            "tokens_per_second": rate,
            "duration_source": "llama-bench samples_ns" if duration is not None else None,
            "rate_source": "llama-bench samples_ts" if rate is not None else None,
        })
    setting_keys = (
        "n_batch", "n_ubatch", "n_threads", "type_k", "type_v", "n_gpu_layers", "n_cpu_moe",
        "split_mode", "main_gpu", "devices", "tensor_split", "flash_attn", "fit_target", "fit_min_ctx",
    )
    rates_for_mean = row.get("samples_ts") or []
    kind = _test_type(row)
    hardware = {key: row.get(key) for key in ("cpu_info", "gpu_info", "backends") if key in row}
    runtime_build = {key: row.get(key) for key in ("build_commit", "build_number") if key in row}
    model_filename = row.get("model_filename")
    model_type = row.get("model_type")
    model_filename = model_filename.strip() or None if isinstance(model_filename, str) else model_filename
    model_type = model_type.strip() or None if isinstance(model_type, str) else model_type
    return {
        "test_id": f"{kind}-pp{row['n_prompt']}-tg{row['n_gen']}-d{row.get('n_depth', 0)}-{index + 1}",
        "test_type": kind,
        "dimensions": {"prompt_tokens": row["n_prompt"], "generation_tokens": row["n_gen"], "depth_tokens": row.get("n_depth", 0)},
        "settings": {key: row[key] for key in setting_keys if key in row},
        "environment": {
            "hardware": hardware,
            "runtime_build": runtime_build,
            "source": "this llama-bench JSON row",
        },
        "samples": samples,
        "summary": {
            "attempted_samples": max(len(times), len(rates)),
            "reported_mean_tokens_per_second": row.get("avg_ts"),
            "reported_stddev_tokens_per_second": row.get("stddev_ts"),
            "sample_mean_tokens_per_second": statistics.fmean(rates_for_mean) if rates_for_mean else None,
            "reported_mean_duration_ns": row.get("avg_ns"),
            "reported_stddev_duration_ns": row.get("stddev_ns"),
            "source": "llama-bench JSON row",
        },
        "raw_identity": {
            "model_filename": model_filename,
            "model_type": model_type,
            "runtime_reported_model_size_bytes": row.get("model_size"),
            "runtime_reported_model_size_source": "llama-bench JSON model_size" if row.get("model_size") is not None else None,
            "parameter_count": row.get("model_n_params"),
            "test_time": row.get("test_time"),
        },
        "warnings": ["samples_ns/samples_ts counts differ; unmatched values remain null"] if len(times) != len(rates) else [],
    }


def normalize_speed_json(
    rows: list[dict[str, Any]], input_path: str, input_hash: str, selection: dict[str, Any],
    config_path: str, config_hash: str, output_path: str, run_id: str | None = None,
) -> dict[str, Any]:
    rows = _validate_rows(rows)
    first = rows[0]
    raw_model_filename = first.get("model_filename")
    model_path = raw_model_filename.strip() or None if isinstance(raw_model_filename, str) else raw_model_filename
    configured_path = selection.get("path")
    if not model_path and isinstance(configured_path, str) and configured_path.strip():
        model_path = configured_path.strip()
    raw_model_type = first.get("model_type")
    model_type = raw_model_type.strip() or None if isinstance(raw_model_type, str) else raw_model_type
    hardware_keys = ("cpu_info", "gpu_info", "backends")
    hardware_common = {
        key: rows[0].get(key) if all(row.get(key) == rows[0].get(key) for row in rows) else None
        for key in hardware_keys
    }
    runtime_common = {
        key: rows[0].get(key) if all(row.get(key) == rows[0].get(key) for row in rows) else None
        for key in ("build_commit", "build_number")
    }
    setting_keys = ("n_batch", "n_ubatch", "n_threads", "type_k", "type_v", "n_gpu_layers", "split_mode", "main_gpu", "devices", "tensor_split", "flash_attn")
    common_settings = {
        key: rows[0][key] for key in setting_keys
        if key in rows[0] and all(row.get(key) == rows[0][key] for row in rows)
    }
    hardware_status = "common" if all(
        all(row.get(key) == rows[0].get(key) for row in rows) for key in hardware_keys
    ) else "varies_by_test"
    runtime_status = "common" if all(
        all(row.get(key) == rows[0].get(key) for row in rows) for key in ("build_commit", "build_number")
    ) else "varies_by_test"
    settings_status = "common" if all(
        all(row.get(key) == rows[0].get(key) for row in rows) for key in setting_keys
    ) else "varies_by_test"
    try:
        evaluator_version = package_version("model-cleaver")
        evaluator_source = "installed model-cleaver distribution metadata"
        evaluator_confidence = "high"
    except PackageNotFoundError:
        evaluator_version = evaluator_source = None
        evaluator_confidence = "unknown"
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.speed_result", "version": RESULT_SCHEMA_VERSION},
        "run_id": run_id or str(uuid.uuid4()),
        "status": "completed",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "evaluator": {"name": "model_cleaver.speed_evaluator", "version": evaluator_version, "version_source": evaluator_source, "version_confidence": evaluator_confidence},
        "config": {"schema_version": CONFIG_SCHEMA_VERSION, "path": config_path, "sha256": config_hash},
        "source": {"format": "llama-bench JSON", "path": input_path, "sha256": input_hash},
        "selection": {
            "family": selection.get("family"),
            "variant": selection.get("variant") or (Path(model_path).name if isinstance(model_path, str) else None),
            "variant_source": "user-provided label" if selection.get("variant") else "basename from raw model_filename",
            "revision": selection.get("revision"),
            "revision_source": "user-provided; not independently verified" if selection.get("revision") else None,
            "artifact_path": model_path,
            "artifact_path_source": "llama-bench JSON model_filename" if model_path and isinstance(raw_model_filename, str) and raw_model_filename.strip() else "user-provided config path; not confirmed by source rows" if model_path else None,
            "artifact_path_confidence": "reported path; file contents not independently verified" if model_path and isinstance(raw_model_filename, str) and raw_model_filename.strip() else "configured path; row identity unavailable" if model_path else "unavailable",
            "artifact_size_bytes": None,
            "runtime_reported_model_size_bytes": first.get("model_size"),
            "runtime_reported_model_size_source": "llama-bench JSON model_size" if first.get("model_size") is not None else None,
            "parameter_count": first.get("model_n_params"),
            "model_type": model_type,
        },
        "runtime": {
            "name": "llama.cpp llama-bench",
            "build_commit": runtime_common["build_commit"],
            "build_number": runtime_common["build_number"],
            "version_source": "common llama-bench JSON build fields" if runtime_status == "common" and (runtime_common["build_commit"] or runtime_common["build_number"]) else "varies by test; see row environment" if runtime_status == "varies_by_test" else None,
            "version_confidence": "reported" if runtime_status == "common" and (runtime_common["build_commit"] or runtime_common["build_number"]) else "ambiguous" if runtime_status == "varies_by_test" else "unavailable",
            "build_status": runtime_status,
        },
        "hardware": {**hardware_common, "status": hardware_status, "source": "common llama-bench JSON fields; row-specific values are retained under each test environment"},
        "settings": common_settings,
        "settings_status": settings_status,
        "tests": [_normalize_row(row, index) for index, row in enumerate(rows)],
        "response_capture": {
            "status": "unavailable_for_this_source",
            "records": [],
            "reason": "llama-bench microbenchmarks do not save task answers. Endpoint speed mode will populate this section for offline mc-quality scoring.",
        },
        "timing_limits": {
            "time_to_first_token": {"value": None, "reason": "No per-request stream in llama-bench JSON."},
            "end_to_end_request_latency": {"value": None, "reason": "The source contains benchmark durations, not client request timing."},
        },
        "execution": {"result_path": output_path, "runtime_lifecycle_actions": "none; offline import"},
        "limitations": [
            "This CLI imports measurements and does not run llama-bench or contact a model endpoint.",
            "A filename/model type is not proof of an immutable model revision.",
            "TTFT and answer quality are unavailable in this source format.",
        ],
    }


def _write_atomic(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _interrupted_result(
    config: dict[str, Any], config_bytes: bytes, config_path: Path, output_path: Path,
    run_id: str, checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Finalize the same run, preserving a matching durable checkpoint if present."""
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    if checkpoint is None:
        try:
            saved, _saved_bytes, _saved_path = _read_json(output_path, MAX_SOURCE_BYTES, "speed checkpoint")
            saved_config = saved.get("config") if isinstance(saved, dict) else None
            saved_execution = saved.get("execution") if isinstance(saved, dict) else None
            if (
                isinstance(saved, dict)
                and saved.get("run_id") == run_id
                and isinstance(saved_config, dict)
                and saved_config.get("sha256") == config_hash
                and isinstance(saved_execution, dict)
                and Path(str(saved_execution.get("result_path", ""))).resolve(strict=False) == output_path.resolve(strict=False)
            ):
                checkpoint = saved
        except (OSError, RuntimeError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
            checkpoint = None
    if checkpoint is not None:
        result = checkpoint
        result["status"] = "interrupted"
        result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        result["generated_utc"] = result["finished_utc"]
        execution = result.get("execution")
        if isinstance(execution, dict):
            execution["cancellation"] = "owned run interrupted; last durable checkpoint and retained raw output are preserved"
        capture = result.get("response_capture")
        if isinstance(capture, dict):
            capture["status"] = "interrupted"
        limitations = result.get("limitations")
        if not isinstance(limitations, list):
            limitations = result["limitations"] = []
        note = "The run was interrupted; completed checkpoint data and retained raw output are preserved."
        if note not in limitations:
            limitations.append(note)
        return result

    selection = config.get("selection", {})
    recorded_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    execution: dict[str, Any] = {
        "mode": config.get("mode"),
        "run_label": config.get("run_label"),
        "result_path": str(output_path),
        "cancellation": "owned run interrupted; any partial raw output remains beside the result",
    }
    if config.get("mode") == "llama-bench":
        execution["requested_artifact_path"] = selection.get("path")
        execution["raw_stdout_path"] = str(output_path.with_name(output_path.name + ".llama-bench.stdout.json"))
        execution["raw_stderr_path"] = str(output_path.with_name(output_path.name + ".llama-bench.stderr.log"))
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.speed_result", "version": RESULT_SCHEMA_VERSION},
        "run_id": run_id,
        "status": "interrupted",
        # This fallback is created after the interruption, so it cannot claim
        # a trustworthy run start time. Keep only timestamps for this record.
        "generated_utc": recorded_utc,
        "finished_utc": recorded_utc,
        "config": {"schema_version": CONFIG_SCHEMA_VERSION, "path": str(config_path), "sha256": config_hash},
        "selection": {
            "runtime_model_id": selection.get("runtime_model_id"),
            "artifact_path": selection.get("path"),
            "requested_artifact_path": selection.get("path"),
            "family": selection.get("family"),
            "variant": selection.get("variant"),
        },
        "runtime": {"name": (config.get("runtime") or {}).get("name", "llama.cpp llama-bench"), "status": "interrupted"},
        "execution": execution,
        "tests": [],
        "response_capture": {"status": "interrupted", "records": [], "warmup": None},
        "timing_limits": {"time_to_first_token": {"value": None, "reason": "Run was interrupted before a complete report was produced."}},
        "limitations": ["The run was interrupted; only completed checkpoint data and retained raw output are available."],
    }


def _load_endpoint_auth(config: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve credentials for a request without returning the secret as metadata."""
    auth = config.get("auth", {})
    value = None
    source = "none"
    if auth.get("env_var_name"):
        value = os.environ.get(auth["env_var_name"])
        source = f"environment variable {auth['env_var_name']}"
        if not value:
            raise ValueError(f"credential environment variable {auth['env_var_name']} is unset or empty")
    elif auth.get("key_file"):
        path = Path(auth["key_file"])
        try:
            info = path.stat()
        except OSError as exc:
            raise ValueError("credential key file could not be read") from exc
        if not path.is_file() or info.st_size > 8192:
            raise ValueError("credential key file must be a regular file no larger than 8 KiB")
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            raise ValueError("credential key file must be owned by the current user")
        if info.st_mode & 0o077:
            raise ValueError("credential key file permissions must exclude group and other access (for example chmod 600)")
        try:
            value = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise ValueError("credential key file could not be read as UTF-8") from exc
        source = "protected local key file"
        if not value:
            raise ValueError("credential key file is empty")
    if value is None:
        return {}, {"source": source, "header_name": None}
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("credential contains control characters and cannot be used as an HTTP header")
    header_name = auth.get("header_name", "Authorization")
    prefix = auth.get("prefix", "Bearer ")
    if not header_name or not all(char.isascii() and (char.isalnum() or char in "!#$%&'*+-.^_`|~") for char in header_name) or any(ord(char) < 32 or ord(char) == 127 for char in prefix):
        raise ValueError("credential header settings contain invalid characters")
    return {header_name: prefix + value}, {"source": source, "header_name": header_name}


def _endpoint_manifest(config: dict[str, Any]) -> tuple[dict[str, Any], bytes, Path]:
    try:
        manifest, raw, path = _read_json(Path(config["manifest_path"]), MAX_SOURCE_BYTES, "pilot manifest")
    except OSError as exc:
        raise ValueError(f"could not read pilot manifest ({type(exc).__name__})") from exc
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("pilot manifest must use integer schema_version 1")
    protocol = manifest.get("protocol")
    warmup = protocol.get("warmup") if isinstance(protocol, dict) else None
    items = manifest.get("items")
    if not isinstance(protocol, dict) or not isinstance(warmup, dict) or not isinstance(warmup.get("user_prompt"), str):
        raise ValueError("pilot manifest must define a warm-up user_prompt")
    if warmup.get("included_in_quality_score") is not False or warmup.get("included_in_pilot_timing_summary") is not False:
        raise ValueError("warm-up must be explicitly excluded from quality and pilot timing summaries")
    if not isinstance(protocol.get("system_prompt"), str) or not isinstance(protocol.get("answer_budget_tokens"), int):
        raise ValueError("pilot manifest must define system_prompt and answer_budget_tokens")
    if not isinstance(items, list) or len(items) != 10 or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("user_prompt"), str) for item in items):
        raise ValueError("endpoint pilot requires exactly 10 manifest items with ids and user_prompt text")
    if len({item["id"] for item in items}) != 10:
        raise ValueError("pilot item IDs must be unique")
    return manifest, raw, path


def _decode_endpoint_stream(response: Any, protocol: str, started: float, timeout: int) -> dict[str, Any]:
    text_parts: list[str] = []
    usage = None
    runtime = {}
    finish_reason = None
    done = False
    first_content_seconds = None
    last_content_seconds = None
    chunk_gaps: list[float] = []
    content_bytes = 0
    stream_bytes = 0
    event_count = 0
    deadline = started + timeout

    def partial_result() -> dict[str, Any]:
        reported_usage = usage
        if protocol == "ollama-chat" and any(key in runtime for key in ("prompt_eval_count", "eval_count")):
            reported_usage = {"prompt_tokens": runtime.get("prompt_eval_count"), "completion_tokens": runtime.get("eval_count"), "source": "Ollama chat response token counts"}
        return {
            "response_text": "".join(text_parts), "usage": reported_usage, "runtime_timings": runtime,
            "finish_reason": finish_reason, "protocol_complete": done, "stream_event_count": event_count,
            "stream_bytes": stream_bytes,
            "timing": {
                "time_to_first_content_seconds": first_content_seconds,
                "time_to_first_content_source": "client monotonic timestamp of first non-empty content chunk" if first_content_seconds is not None else None,
                "inter_chunk_gaps_seconds": chunk_gaps,
                "inter_chunk_gap_semantics": "arrival gaps between content chunks; chunks may contain multiple tokens",
            },
        }

    while True:
        try:
            line = response.readline(MAX_STREAM_LINE_BYTES + 1)
        except (URLError, TimeoutError, OSError) as exc:
            raise _EndpointStreamError(type(exc).__name__, partial_result()) from exc
        if not line:
            break
        now = time.monotonic()
        if now > deadline:
            raise _EndpointStreamError("request deadline exceeded", partial_result())
        stream_bytes += len(line)
        if len(line) > MAX_STREAM_LINE_BYTES or stream_bytes > MAX_STREAM_BYTES:
            raise _EndpointStreamError("response size limit exceeded", partial_result())
        line = line.strip()
        if not line:
            continue
        if protocol == "openai-chat-completions":
            if not line.startswith(b"data:"):
                continue
            payload_bytes = line[5:].strip()
            if payload_bytes == b"[DONE]":
                done = True
                break
        else:
            payload_bytes = line
        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise _EndpointStreamError(type(exc).__name__, partial_result()) from exc
        event_count += 1
        if not isinstance(payload, dict):
            raise _EndpointStreamError("stream event was not a JSON object", partial_result())
        if payload.get("error"):
            raise _EndpointStreamError("endpoint returned an error event", partial_result())
        if protocol == "openai-chat-completions":
            choices = payload.get("choices") or []
            if choices:
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    event_time = time.monotonic() - started
                    if first_content_seconds is None:
                        first_content_seconds = event_time
                    if last_content_seconds is not None and len(chunk_gaps) < 10000:
                        chunk_gaps.append(event_time - last_content_seconds)
                    last_content_seconds = event_time
                    content_bytes += len(content.encode("utf-8"))
                    if content_bytes > MAX_ANSWER_BYTES:
                        raise _EndpointStreamError("answer size limit exceeded", partial_result())
                    text_parts.append(content)
            if isinstance(payload.get("usage"), dict):
                usage = payload["usage"]
            for key in ("prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "total_duration", "load_duration"):
                if type(payload.get(key)) in (int, float):
                    runtime[key] = payload[key]
            if isinstance(payload.get("timings"), dict):
                runtime["timings"] = payload["timings"]
            if finish_reason is not None:
                done = True
        else:
            message = payload.get("message") or {}
            content = message.get("content")
            if isinstance(content, str) and content:
                event_time = time.monotonic() - started
                if first_content_seconds is None:
                    first_content_seconds = event_time
                if last_content_seconds is not None and len(chunk_gaps) < 10000:
                    chunk_gaps.append(event_time - last_content_seconds)
                last_content_seconds = event_time
                content_bytes += len(content.encode("utf-8"))
                if content_bytes > MAX_ANSWER_BYTES:
                    raise _EndpointStreamError("answer size limit exceeded", partial_result())
                text_parts.append(content)
            for key in ("prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "total_duration", "load_duration"):
                if type(payload.get(key)) in (int, float):
                    runtime[key] = payload[key]
            finish_reason = payload.get("done_reason") or finish_reason
            if payload.get("done") is True:
                done = True
                break
    return partial_result()


def _endpoint_one_request(config: dict[str, Any], manifest: dict[str, Any], user_prompt: str, headers: dict[str, str]) -> dict[str, Any]:
    runtime = config["runtime"]
    selection = config["selection"]
    protocol = runtime["protocol"]
    messages = [{"role": "system", "content": manifest["protocol"]["system_prompt"]}, {"role": "user", "content": user_prompt}]
    if protocol == "openai-chat-completions":
        body = {"model": selection["runtime_model_id"], "messages": messages, "temperature": manifest["protocol"].get("temperature", 0), "max_tokens": manifest["protocol"]["answer_budget_tokens"], "stream": True}
    else:
        body = {"model": selection["runtime_model_id"], "messages": messages, "stream": True, "options": {"temperature": manifest["protocol"].get("temperature", 0), "num_predict": manifest["protocol"]["answer_budget_tokens"]}}
    request_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    if len(request_bytes) > MAX_HTTP_REQUEST_BYTES:
        return {"status": "failed", "error": "request exceeded the configured size limit", "response_text": ""}
    request = Request(runtime["endpoint"], data=request_bytes, headers={"Content-Type": "application/json", "Accept": "text/event-stream, application/x-ndjson", **headers}, method="POST")
    start_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    started = time.monotonic()
    partial = {"response_text": "", "usage": None, "runtime_timings": {}, "finish_reason": None, "protocol_complete": False, "stream_event_count": 0, "stream_bytes": 0, "timing": {"time_to_first_content_seconds": None, "time_to_first_content_source": None, "inter_chunk_gaps_seconds": [], "inter_chunk_gap_semantics": "arrival gaps between content chunks; chunks may contain multiple tokens"}}
    try:
        with urlopen(request, timeout=config["timeout_seconds"]) as response:
            partial = _decode_endpoint_stream(response, protocol, started, config["timeout_seconds"])
        elapsed = time.monotonic() - started
        if not partial["protocol_complete"]:
            raise ValueError("endpoint stream ended before its completion marker")
        timing = partial["timing"]
        timing["client_end_to_end_seconds"] = elapsed
        timing["client_timing_source"] = "monotonic client measurement"
        runtime_stats = partial["runtime_timings"]
        prompt_seconds = runtime_stats.get("prompt_eval_duration") / 1e9 if runtime_stats.get("prompt_eval_duration", 0) > 0 else None
        decode_seconds = runtime_stats.get("eval_duration") / 1e9 if runtime_stats.get("eval_duration", 0) > 0 else None
        timing["runtime_prompt_eval_seconds"] = prompt_seconds
        timing["runtime_prompt_tokens_per_second"] = runtime_stats.get("prompt_eval_count") / prompt_seconds if prompt_seconds and runtime_stats.get("prompt_eval_count") is not None else None
        timing["runtime_decode_seconds"] = decode_seconds
        timing["runtime_decode_tokens_per_second"] = runtime_stats.get("eval_count") / decode_seconds if decode_seconds and runtime_stats.get("eval_count") is not None else None
        timing["runtime_timing_source"] = "Ollama chat response fields" if protocol == "ollama-chat" else ("OpenAI-compatible streaming usage" if partial["usage"] else None)
        timing["runtime_prompt_tokens_per_second_source"] = "runtime-reported prompt_eval_count / prompt_eval_duration" if timing["runtime_prompt_tokens_per_second"] is not None else None
        timing["runtime_decode_tokens_per_second_source"] = "runtime-reported eval_count / eval_duration" if timing["runtime_decode_tokens_per_second"] is not None else None
        finish_reason = partial.get("finish_reason")
        capped = finish_reason in {"length", "max_tokens"}
        return {**partial, "status": "completed", "outcome": "capped" if capped else "completed", "timing": timing, "started_utc": start_utc, "client_end_to_end_seconds": elapsed, "response_sha256": hashlib.sha256(partial["response_text"].encode("utf-8")).hexdigest()}
    except _EndpointStreamError as exc:
        partial = exc.partial
        return {**partial, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)}", "started_utc": start_utc, "client_end_to_end_seconds": time.monotonic() - started}
    except HTTPError as exc:
        return {**partial, "status": "failed", "error": f"HTTP status {exc.code}", "started_utc": start_utc, "client_end_to_end_seconds": time.monotonic() - started}
    except (URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        # Avoid serializing exception text that could echo a credential or URL.
        return {**partial, "status": "failed", "error": f"{type(exc).__name__}: endpoint request/stream failed", "started_utc": start_utc, "client_end_to_end_seconds": time.monotonic() - started}


def _endpoint_json_get(url: str, headers: dict[str, str], timeout: int) -> dict[str, Any]:
    request = Request(url, headers={"Accept": "application/json", **headers}, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("endpoint identity response exceeded 1 MiB")
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("endpoint identity response must be an object")
        return value
    except HTTPError as exc:
        raise ValueError(f"endpoint identity check returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"endpoint identity check failed ({type(exc).__name__})") from exc


def _endpoint_models_url(runtime: dict[str, Any]) -> str:
    if runtime.get("models_endpoint"):
        return runtime["models_endpoint"]
    endpoint = urlparse(runtime["endpoint"])
    if runtime["protocol"] == "ollama-chat":
        path = endpoint.path.rsplit("/", 1)[0] + "/ps"
    else:
        path = endpoint.path.rstrip("/")
        if path.endswith("/chat/completions"):
            path = path[: -len("/chat/completions")] + "/models"
        else:
            raise ValueError("set runtime.models_endpoint when the OpenAI chat endpoint path is not /.../chat/completions")
    return endpoint._replace(path=path, query="", fragment="").geturl()


def _probe_endpoint_identity(config: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    runtime = config["runtime"]
    expected = config["selection"]["runtime_model_id"]
    models = _endpoint_json_get(_endpoint_models_url(runtime), headers, config["timeout_seconds"])
    if runtime["protocol"] == "ollama-chat":
        entries = models.get("models")
        identifiers = [entry.get("name") or entry.get("model") for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
        exact = expected in identifiers
        version = runtime.get("version")
        version_source = "user-provided" if version else None
        api_version = None
        if not version:
            origin = urlparse(runtime["endpoint"])
            version_url = origin._replace(path="/api/version", query="", fragment="").geturl()
            try:
                version_data = _endpoint_json_get(version_url, headers, config["timeout_seconds"])
                api_version = version_data.get("version") if isinstance(version_data.get("version"), str) else None
            except ValueError:
                api_version = None
            if api_version:
                version = api_version
                version_source = "Ollama /api/version"
        return {"status": "ready" if exact else "model_not_loaded", "source": "Ollama /api/ps", "reported_model_ids": identifiers, "expected_model_id": expected, "exact_id_match": exact, "version": version, "version_source": version_source}
    entries = models.get("data")
    identifiers = [entry.get("id") for entry in entries if isinstance(entry, dict) and isinstance(entry.get("id"), str)] if isinstance(entries, list) else []
    exact = expected in identifiers
    return {"status": "ready" if exact else "model_id_not_served", "source": "OpenAI-compatible models endpoint", "reported_model_ids": identifiers, "expected_model_id": expected, "exact_id_match": exact, "version": runtime.get("version"), "version_source": "user-provided" if runtime.get("version") else None}


def _endpoint_record(request_id: str, user_prompt: str, capture: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": request_id,
        "id": request_id,
        "status": capture["status"],
        "outcome": capture.get("outcome", capture["status"]),
        "prompt": user_prompt,
        "response_text": capture.get("response_text", ""),
        "response_sha256": capture.get("response_sha256"),
        "finish_reason": capture.get("finish_reason"),
        "usage": capture.get("usage"),
        "runtime_timings": capture.get("runtime_timings", {}),
        "timing": capture.get("timing", {}),
        "started_utc": capture.get("started_utc"),
        "client_end_to_end_seconds": capture.get("client_end_to_end_seconds"),
        "stream_event_count": capture.get("stream_event_count", 0),
        "stream_bytes": capture.get("stream_bytes", 0),
        "error": capture.get("error"),
    }


def _run_endpoint(
    config: dict[str, Any], config_bytes: bytes, config_path: Path, output_path: Path,
    run_id: str | None = None,
) -> tuple[dict[str, Any], int]:
    manifest, manifest_bytes, manifest_path = _endpoint_manifest(config)
    headers, auth_metadata = _load_endpoint_auth(config)
    runtime = config["runtime"]
    selection = config["selection"]
    protocol = manifest["protocol"]
    run_id = run_id or str(uuid.uuid4())
    started_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    try:
        evaluator_version = package_version("model-cleaver")
        evaluator_source = "installed distribution metadata"
    except PackageNotFoundError:
        evaluator_version = None
        evaluator_source = None
    credential_config = {key: value for key, value in config.get("auth", {}).items() if key != "key_file"}
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.speed_result", "version": RESULT_SCHEMA_VERSION},
        "run_id": run_id,
        "status": "running",
        "started_utc": started_utc,
        "generated_utc": started_utc,
        "evaluator": {"name": "model_cleaver.speed_evaluator", "version": evaluator_version, "version_source": evaluator_source, "version_confidence": "high" if evaluator_version else "unknown"},
        "config": {"schema_version": CONFIG_SCHEMA_VERSION, "path": str(config_path), "sha256": hashlib.sha256(config_bytes).hexdigest(), "credential_settings": credential_config, "credential_source": auth_metadata},
        "source": {"format": "versioned pilot manifest", "path": str(manifest_path), "sha256": hashlib.sha256(manifest_bytes).hexdigest()},
        "manifest": {"manifest_id": manifest.get("manifest_id"), "schema_version": manifest["schema_version"], "path": str(manifest_path), "sha256": hashlib.sha256(manifest_bytes).hexdigest()},
        "selection": {
            "family": selection.get("family"),
            "variant": selection.get("variant"),
            "revision": selection.get("revision"),
            "revision_source": "user-provided; not independently verified" if selection.get("revision") else None,
            "runtime_model_id": selection["runtime_model_id"],
            "runtime_model_id_source": "user-configured exact endpoint model ID; server digest/revision is not asserted",
        },
        "runtime": {
            "name": runtime.get("name", "Local model endpoint"),
            "protocol": runtime["protocol"],
            "endpoint": runtime["endpoint"],
            "version": runtime.get("version"),
            "version_source": "user-provided" if runtime.get("version") else None,
            "version_confidence": "user-provided" if runtime.get("version") else "unavailable",
        },
        "hardware": {"status": "not collected by endpoint capture", "source": None},
        "settings": {
            "temperature": protocol.get("temperature", 0),
            "answer_budget_tokens": protocol["answer_budget_tokens"],
            "concurrency": 1,
            "request_order": "manifest order",
            "streaming": True,
        },
        "warmup": {"status": "pending", "included_in_timed_summary": False, "included_in_quality_score": False},
        "tests": [],
        "response_capture": {"status": "running", "records": [], "warmup": None, "reason": "Endpoint mode captures each answer once for offline mc-quality scoring."},
        "timing_limits": {
            "time_to_first_token": {"value": None, "reason": "The client measures first non-empty content arrival; chunk boundaries may contain multiple tokens."},
            "end_to_end_request_latency": {"value": None, "reason": "Per-item client timings are stored in response_capture.records."},
        },
        "execution": {"result_path": str(output_path), "mode": "endpoint", "model_requests_made": 0, "identity_probe_requests": 0, "service_lifecycle_actions": "none; uses the configured endpoint and does not start or stop services", "timeout_seconds": config["timeout_seconds"], "run_label": config.get("run_label")},
        "limitations": [
            "The endpoint must already be running; this CLI never starts or stops a service.",
            "Configured model ID and runtime version are not an independent model digest/revision verification.",
            "First content arrival is a client chunk measurement, not necessarily a single-token TTFT.",
            "Per-GPU placement and fit are separate mc-fit measurements.",
        ],
    }
    def checkpoint() -> None:
        result["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        _write_atomic(output_path, result)

    def progress(phase: str, item_id: str, completed: int, total: int, status: str) -> None:
        print(json.dumps({"run_id": run_id, "sequence": completed, "phase": phase, "item_id": item_id, "completed": completed, "total": total, "status": status}), file=sys.stderr, flush=True)

    checkpoint()
    try:
        identity_start = _probe_endpoint_identity(config, headers)
        result["execution"]["identity_probe_requests"] = 1 + (1 if runtime["protocol"] == "ollama-chat" and identity_start.get("version_source") == "Ollama /api/version" else 0)
    except ValueError as exc:
        result["runtime"]["identity_start"] = {"status": "unavailable", "reason": str(exc)}
        result["status"] = "preflight_failed"
        result["response_capture"]["status"] = "preflight_failed"
        result["warmup"] = {"status": "not_run", "included_in_timed_summary": False, "included_in_quality_score": False}
        result["response_capture"]["warmup"] = {"id": protocol["warmup"].get("id", "excluded-warmup"), "status": "not_run", "response_text": "", "reason": "Endpoint identity could not be established."}
        result["response_capture"]["records"] = [{"item_id": item["id"], "id": item["id"], "status": "not_run", "outcome": "not_run", "prompt": item["user_prompt"], "response_text": "", "reason": "Endpoint identity could not be established."} for item in manifest["items"]]
        result["execution"]["not_run"] = len(manifest["items"])
        result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        checkpoint()
        return result, 3
    result["runtime"]["identity_start"] = identity_start
    if identity_start.get("version"):
        result["runtime"]["version"] = identity_start["version"]
        result["runtime"]["version_source"] = identity_start["version_source"]
        result["runtime"]["version_confidence"] = "reported" if identity_start["version_source"] == "Ollama /api/version" else "user-provided"
    if identity_start.get("status") != "ready":
        result["status"] = "model_not_ready"
        result["response_capture"]["status"] = "model_not_ready"
        result["warmup"] = {"status": "not_run", "included_in_timed_summary": False, "included_in_quality_score": False}
        result["response_capture"]["warmup"] = {"id": protocol["warmup"].get("id", "excluded-warmup"), "status": "not_run", "response_text": "", "reason": "Configured exact model ID was not reported as loaded/served."}
        result["response_capture"]["records"] = [{"item_id": item["id"], "id": item["id"], "status": "not_run", "outcome": "not_run", "prompt": item["user_prompt"], "response_text": "", "reason": "Configured exact model ID was not reported as loaded/served."} for item in manifest["items"]]
        result["execution"]["not_run"] = len(manifest["items"])
        result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        checkpoint()
        return result, 3
    checkpoint()
    warmup_def = protocol["warmup"]
    warmup_id = warmup_def.get("id", "excluded-warmup")
    try:
        warmup_capture = _endpoint_one_request(config, manifest, warmup_def["user_prompt"], headers)
    except KeyboardInterrupt:
        warmup_capture = {"status": "interrupted", "error": "KeyboardInterrupt", "response_text": ""}
    result["execution"]["model_requests_made"] += 1
    result["warmup"] = {"status": warmup_capture["status"], "included_in_timed_summary": False, "included_in_quality_score": False, "record": _endpoint_record(warmup_id, warmup_def["user_prompt"], warmup_capture)}
    result["response_capture"]["warmup"] = result["warmup"]["record"]
    progress("warmup", warmup_id, 0, len(manifest["items"]), warmup_capture["status"])
    checkpoint()
    if warmup_capture["status"] != "completed":
        for item in manifest["items"]:
            result["response_capture"]["records"].append({"item_id": item["id"], "id": item["id"], "status": "not_run", "outcome": "not_run", "prompt": item["user_prompt"], "response_text": "", "reason": "Warm-up did not complete."})
        was_interrupted = warmup_capture["status"] == "interrupted"
        result["status"] = "interrupted" if was_interrupted else "partial_failed"
        result["response_capture"]["status"] = result["status"]
        result["execution"]["not_run"] = len(manifest["items"])
        result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        checkpoint()
        return result, 130 if was_interrupted else 3

    failed = False
    for index, item in enumerate(manifest["items"]):
        try:
            capture = _endpoint_one_request(config, manifest, item["user_prompt"], headers)
        except KeyboardInterrupt:
            capture = {"status": "interrupted", "error": "KeyboardInterrupt", "response_text": ""}
        result["execution"]["model_requests_made"] += 1
        record = _endpoint_record(item["id"], item["user_prompt"], capture)
        result["response_capture"]["records"].append(record)
        if capture["status"] != "completed":
            failed = True
            for remaining in manifest["items"][index + 1:]:
                result["response_capture"]["records"].append({"item_id": remaining["id"], "id": remaining["id"], "status": "not_run", "outcome": "not_run", "prompt": remaining["user_prompt"], "response_text": "", "reason": "Earlier endpoint request failed or was interrupted."})
            result["execution"]["not_run"] = len(manifest["items"]) - index - 1
        else:
            result["tests"].append({
                "test_id": item["id"], "test_type": "pilot_request", "phase": "measured_request",
                "summary": {
                    "client_end_to_end_seconds": capture.get("client_end_to_end_seconds"),
                    "time_to_first_content_seconds": capture.get("timing", {}).get("time_to_first_content_seconds"),
                    "prompt_tokens_per_second": capture.get("timing", {}).get("runtime_prompt_tokens_per_second"),
                    "decode_tokens_per_second": capture.get("timing", {}).get("runtime_decode_tokens_per_second"),
                    "timing_source": capture.get("timing", {}).get("runtime_timing_source"),
                },
                "runtime_timings": capture.get("runtime_timings", {}),
                "usage": capture.get("usage"),
                "outcome": capture.get("outcome"),
            })
        progress("pilot_request", item["id"], index + 1, len(manifest["items"]), record["status"])
        checkpoint()
        if failed:
            break
    interrupted = any(record.get("status") == "interrupted" for record in result["response_capture"]["records"])
    result["status"] = "interrupted" if interrupted else ("partial_failed" if failed else "completed")
    result["response_capture"]["status"] = result["status"]
    result["summary"] = {
        "pilot_requests_scheduled": len(manifest["items"]),
        "pilot_responses_completed": sum(record.get("status") == "completed" for record in result["response_capture"]["records"]),
        "pilot_capped_responses": sum(record.get("outcome") == "capped" for record in result["response_capture"]["records"]),
        "warmup_included": False,
        "client_end_to_end_seconds_mean": statistics.fmean([test["summary"]["client_end_to_end_seconds"] for test in result["tests"] if isinstance(test["summary"].get("client_end_to_end_seconds"), (int, float))]) if any(isinstance(test["summary"].get("client_end_to_end_seconds"), (int, float)) for test in result["tests"]) else None,
    }
    if interrupted:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        checkpoint()
        return result, 130

    identity_problem = False
    try:
        identity_end = _probe_endpoint_identity(config, headers)
        result["execution"]["identity_probe_requests"] += 1 + (1 if runtime["protocol"] == "ollama-chat" and identity_end.get("version_source") == "Ollama /api/version" else 0)
        result["runtime"]["identity_end"] = identity_end
        version_changed = identity_start.get("version") and identity_end.get("version") and identity_start.get("version") != identity_end.get("version")
        if identity_end.get("status") != "ready" or version_changed:
            result["status"] = "identity_changed"
            result["response_capture"]["status"] = "identity_changed"
            result["limitations"].append("The endpoint's reported model identity/list changed during the pilot; do not treat this run as a stable paired measurement.")
            identity_problem = True
            failed = True
    except ValueError as exc:
        result["runtime"]["identity_end"] = {"status": "unavailable", "reason": str(exc)}
        result["status"] = "identity_end_unavailable"
        result["response_capture"]["status"] = "identity_end_unavailable"
        result["limitations"].append("The endpoint identity could not be confirmed after the pilot.")
        identity_problem = True
        failed = True
    if not identity_problem:
        result["status"] = "partial_failed" if failed else "completed"
        result["response_capture"]["status"] = result["status"]
    result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    checkpoint()
    return result, 3 if failed else 0


def _endpoint_summary(result: dict[str, Any]) -> str:
    summary = result.get("summary", {})
    return "\n".join([
        f"Speed endpoint · {result['selection'].get('family') or 'family unavailable'} / {result['selection'].get('variant') or 'variant unavailable'}",
        f"Runtime: {result['runtime']['name']} · model ID {result['selection']['runtime_model_id']}",
        f"Pilot: {summary.get('pilot_responses_completed', 0)}/{summary.get('pilot_requests_scheduled', 10)} replies · capped {summary.get('pilot_capped_responses', 0)} · warm-up excluded",
        f"Result JSON: {result['execution']['result_path']}",
    ])


def _run_llama_bench(config: dict[str, Any], result_path: Path) -> tuple[bytes, dict[str, Any]]:
    executable = Path(config["runtime"]["executable"])
    model_path = Path(config["selection"]["path"])
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"llama-bench executable is missing or not executable: {executable}")
    if not model_path.is_file():
        raise ValueError(f"model artifact is missing: {model_path}")
    workload = config["workload"]
    settings = config.get("settings", {})
    # This build's help defines -o as stdout and -oe as stderr; JSON is parsed
    # from the stdout file while stderr remains a separate diagnostic log.
    command = [
        str(executable), "-m", str(model_path),
        "-p", str(workload["prompt_tokens"]), "-n", str(workload["generation_tokens"]),
        "-r", str(workload["repeats"]), "-o", "json",
    ]
    if workload.get("depth_tokens", 0):
        command.extend(["-d", str(workload["depth_tokens"])])
    option_map = (
        ("gpu_layers", "-ngl"), ("n_batch", "-b"), ("n_ubatch", "-ub"),
        ("threads", "-t"), ("cache_k", "-ctk"), ("cache_v", "-ctv"),
        ("split_mode", "-sm"), ("tensor_split", "-ts"),
    )
    for key, flag in option_map:
        if settings.get(key) is not None and settings.get(key) != "":
            command.extend([flag, str(settings[key])])
    env = os.environ.copy()
    visible_devices = settings.get("visible_cuda_devices")
    if visible_devices is not None:
        if not isinstance(visible_devices, str):
            raise ValueError("settings.visible_cuda_devices must be a string")
        env["CUDA_VISIBLE_DEVICES"] = visible_devices
    stdout_path = result_path.with_name(result_path.name + ".llama-bench.stdout.json")
    stderr_path = result_path.with_name(result_path.name + ".llama-bench.stderr.log")
    started = time.monotonic()
    exit_code = None
    timed_out = False
    with stdout_path.open("wb") as stdout_stream, stderr_path.open("wb") as stderr_stream:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout_stream, stderr=stderr_stream, env=env, shell=False)
        except OSError as exc:
            raise RuntimeError(f"could not start llama-bench at {executable}: {exc}") from exc
        try:
            exit_code = process.wait(timeout=config["timeout_seconds"])
        except subprocess.TimeoutExpired:
            timed_out = True
            process.terminate()
            try:
                exit_code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                exit_code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    elapsed = time.monotonic() - started
    with stdout_path.open("rb") as stream:
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    stderr_hash = hashlib.sha256()
    with stderr_path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            stderr_hash.update(chunk)
        stream.seek(0, os.SEEK_END)
        stderr_size = stream.tell()
        stream.seek(max(0, stderr_size - 8192), os.SEEK_SET)
        stderr_tail = stream.read()
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError(f"llama-bench JSON output exceeds the {MAX_SOURCE_BYTES // (1024 * 1024)} MiB limit; raw output retained at {stdout_path}")
    run = {
        "mode": "llama-bench",
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_seconds": elapsed,
        "raw_stdout_path": str(stdout_path),
        "raw_stdout_sha256": hashlib.sha256(raw).hexdigest(),
        "raw_stderr_path": str(stderr_path),
        "raw_stderr_sha256": stderr_hash.hexdigest(),
        "raw_stderr_sha256_scope": "entire file",
        "visible_cuda_devices": visible_devices,
    }
    if timed_out:
        raise RuntimeError(f"llama-bench timed out after {config['timeout_seconds']} seconds; raw output retained at {stdout_path}")
    if exit_code != 0:
        diagnostic = stderr_tail[-8192:].decode("utf-8", errors="replace")
        raise RuntimeError(f"llama-bench exited {exit_code}; raw stdout/stderr retained; stderr tail: {diagnostic}")
    return raw, run


def _summary(result: dict[str, Any]) -> str:
    lines = [
        f"Speed {result['execution'].get('mode', 'import')} · {result['selection'].get('variant') or 'variant unavailable'}",
        f"Runtime: {result['runtime']['name']} · build {result['runtime'].get('build_commit') or 'unavailable'}",
        f"Source: {result['source']['path']} · sha256 {result['source']['sha256']}",
    ]
    for row in result["tests"]:
        rate = row["summary"].get("reported_mean_tokens_per_second")
        label = f"{row['test_type']} pp{row['dimensions']['prompt_tokens']} tg{row['dimensions']['generation_tokens']} depth {row['dimensions']['depth_tokens']}"
        lines.append(f"{label}: {rate:.3f} tokens/s" if isinstance(rate, (int, float)) else f"{label}: unavailable")
    lines.append(f"Result JSON: {result['execution']['result_path']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    # QProcess.terminate() sends SIGTERM on Linux. Convert it to the same controlled
    # cancellation path as Ctrl-C so an owned llama-bench child is stopped cleanly.
    if hasattr(signal, "SIGTERM"):
        def cancel_on_sigterm(_signum, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, cancel_on_sigterm)
    parser = argparse.ArgumentParser(prog="mc-speed", description="Capture a local endpoint pilot, run llama-bench, or import saved llama-bench JSON.", epilog="Exit codes: 0=completed report; 2=invalid config/source; 3=endpoint/benchmark failure with partial evidence; 4=result write failed; 130=interrupted with checkpoint.")
    parser.add_argument("--config", required=True, type=Path, help="Version 1 JSON setup file")
    parser.add_argument("--input", type=Path, help="Override source JSON path")
    parser.add_argument("--output", type=Path, help="Override result JSON path")
    parser.add_argument("--json", action="store_true", help="Also print normalized JSON to stdout")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary; still write result JSON")
    args = parser.parse_args(argv)
    if args.json and args.quiet:
        parser.error("--json and --quiet cannot be used together")
    try:
        config, config_bytes, config_path = _load_config(args.config)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"mc-speed: invalid config: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.output:
        output_path = args.output.expanduser().resolve(strict=False)
    elif config.get("output_path"):
        output_path = Path(config["output_path"])
    else:
        output_path = Path.cwd() / f"mc-speed-result-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    input_paths: list[tuple[str, str | Path | None]] = [("config", config_path)]
    if config.get("input_path"):
        input_paths.append(("configured llama-bench source JSON", config["input_path"]))
    if args.input:
        input_paths.append(("imported llama-bench source JSON", args.input))
    if config.get("manifest_path"):
        input_paths.append(("pilot manifest", config["manifest_path"]))
    selection_config = config.get("selection")
    if isinstance(selection_config, dict) and selection_config.get("path"):
        input_paths.append(("selected model artifact", selection_config["path"]))
    runtime_config = config.get("runtime")
    if isinstance(runtime_config, dict) and runtime_config.get("executable"):
        input_paths.append(("configured llama-bench executable", runtime_config["executable"]))
    auth_config = config.get("auth")
    key_file = auth_config.get("key_file") if isinstance(auth_config, dict) else None
    if key_file:
        input_paths.append(("configured credential key file", key_file))
    output_paths: list[tuple[str, str | Path | None]] = [("result/checkpoint JSON", output_path)]
    if config["mode"] == "llama-bench":
        output_paths.extend([
            ("llama-bench raw stdout", output_path.with_name(output_path.name + ".llama-bench.stdout.json")),
            ("llama-bench raw stderr", output_path.with_name(output_path.name + ".llama-bench.stderr.log")),
        ])
    try:
        validate_output_destinations(output_paths, input_paths)
    except ValueError as exc:
        print(f"mc-speed: unsafe output path: {exc}", file=sys.stderr)
        return 2
    run_id = str(uuid.uuid4())
    if config["mode"] == "endpoint":
        if args.input:
            parser.error("--input applies only to import mode")
        try:
            result, exit_code = _run_endpoint(config, config_bytes, config_path, output_path, run_id)
        except OSError as exc:
            print(f"mc-speed: result checkpoint write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 4
        except (UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            print(f"mc-speed: endpoint setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            result = _interrupted_result(config, config_bytes, config_path, output_path, run_id)
            try:
                _write_atomic(output_path, result)
            except OSError as exc:
                print(f"mc-speed: interruption report write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 4
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
            print(f"mc-speed: interrupted; partial data is retained at {output_path}", file=sys.stderr)
            return 130
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
        elif not args.quiet and config.get("human_output", True):
            print(_endpoint_summary(result))
        if exit_code != 0:
            print(f"mc-speed: {result['status']}; checkpoint saved at {output_path}", file=sys.stderr)
        return exit_code
    manifest_link = None
    if config.get("manifest_path"):
        try:
            manifest_value, manifest_bytes, manifest_path = _read_json(
                Path(config["manifest_path"]), MAX_SOURCE_BYTES, "pilot manifest"
            )
            if not isinstance(manifest_value, dict) or manifest_value.get("schema_version") != 1 or not isinstance(manifest_value.get("items"), list):
                raise ValueError("pilot manifest must use schema_version 1 and include items")
            manifest_link = {
                "manifest_id": manifest_value.get("manifest_id"),
                "schema_version": manifest_value["schema_version"],
                "path": str(manifest_path),
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "role": "provenance link; imported llama-bench rows are not pilot responses",
            }
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            print(f"mc-speed: invalid manifest: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    run_info = None
    if config["mode"] == "llama-bench":
        if args.input:
            parser.error("--input applies only to import mode")
        try:
            running_checkpoint = _interrupted_result(config, config_bytes, config_path, output_path, run_id)
            running_checkpoint["status"] = "running"
            running_checkpoint.pop("finished_utc", None)
            running_checkpoint["runtime"]["status"] = "running"
            running_checkpoint["response_capture"]["status"] = "not_applicable"
            running_checkpoint["execution"].pop("cancellation", None)
            running_checkpoint["limitations"] = ["llama-bench has not completed; any raw output is provisional."]
            _write_atomic(output_path, running_checkpoint)
            source_bytes, run_info = _run_llama_bench(config, output_path)
            raw_value = json.loads(source_bytes.decode("utf-8"))
            rows = _validate_rows(raw_value)
            source_path = Path(run_info["raw_stdout_path"])
        except KeyboardInterrupt:
            result = _interrupted_result(config, config_bytes, config_path, output_path, run_id)
            try:
                _write_atomic(output_path, result)
            except OSError as exc:
                print(f"mc-speed: interruption report write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 4
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
            print(f"mc-speed: interrupted; partial raw output is retained beside {output_path}", file=sys.stderr)
            return 130
        except OSError as exc:
            print(f"mc-speed: could not run or save llama-bench output: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 4
        except (RuntimeError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            print(f"mc-speed: llama-bench run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 3
    else:
        try:
            input_path = args.input.expanduser().resolve(strict=False) if args.input else Path(config["input_path"])
            raw_value, source_bytes, source_path = _read_json(input_path, MAX_SOURCE_BYTES, "llama-bench JSON")
            rows = _validate_rows(raw_value)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            print(f"mc-speed: invalid input: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    result = normalize_speed_json(
        rows, str(source_path), hashlib.sha256(source_bytes).hexdigest(), config.get("selection", {}),
        str(config_path), hashlib.sha256(config_bytes).hexdigest(), str(output_path), run_id,
    )
    if manifest_link is not None:
        result["manifest"] = manifest_link
    if run_info is not None:
        result["execution"].update(run_info)
        result["execution"]["run_label"] = config.get("run_label")
        result["execution"]["runtime_lifecycle_actions"] = "runs an owned llama-bench child; does not control external runtime services"
        result["execution"]["effective_workload"] = {"depth_tokens": 0, "concurrency": 1, "warmup": "backend-default", **config["workload"]}
        result["execution"]["effective_settings"] = config.get("settings", {})
        result["runtime"]["executable_path"] = config["runtime"]["executable"]
        result["selection"]["requested_artifact_path"] = config["selection"]["path"]
        result["limitations"] = [
            "This mode runs llama-bench only; it does not contact a model-serving endpoint.",
            "A filename/model type is not proof of an immutable model revision.",
            "TTFT and answer quality are unavailable in this source format.",
        ]
    try:
        _write_atomic(output_path, result)
    except OSError as exc:
        print(f"mc-speed: result write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    elif not args.quiet and config.get("human_output", True):
        print(_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
