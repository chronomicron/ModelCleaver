"""Read benchmark run folders into a conservative model-family timeline.

The scanner is read-only and limited to immediate folders in Model Cleaver's
benchmark history. It recognizes the versioned ``mc-fit``, ``mc-speed`` and
``mc-quality`` reports plus the legacy fixed-task report, but never derives
family ancestry from loose name matches. ``scan_history()`` is consumed by the
Benchmarks page; report schemas remain owned by their standalone evaluators.
"""

from __future__ import annotations

import heapq
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
import stat
from threading import Event
from typing import Any


MAX_RUN_DIRECTORIES = 100
MAX_RUN_RECORD_BYTES = 256 * 1024
MAX_REPORT_BYTES = 8 * 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_TOTAL_REPORT_BYTES = 32 * 1024 * 1024
_LEGACY_KINDS_WITH_CONVENTIONAL_RESULTS = {"fixed-tasks"}


def _read_object(path: Path, limit: int) -> dict[str, Any] | None:
    try:
        with path.open("rb") as source:
            raw = source.read(limit + 1)
        if len(raw) > limit:
            return None
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _read_regular_json(path: Path, limit: int) -> tuple[dict[str, Any] | None, int]:
    """Read a bounded regular file without following a final symlink.

    Return the number of bytes actually consumed. The history budget charges
    that amount even when decoding or later report validation fails.
    """
    consumed = 0
    fd = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            return None, consumed
        with os.fdopen(fd, "rb") as source:
            fd = None
            raw = source.read(max(0, limit))
            after = os.fstat(source.fileno())
        consumed = len(raw)
        if after.st_size > consumed:
            return None, consumed
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None, consumed
    finally:
        if fd is not None:
            os.close(fd)
    return (value, consumed) if isinstance(value, dict) else (None, consumed)


def _read_evidence_bytes(path: Path, limit: int, read_tracker: list[int] | None) -> bytes | None:
    """Read bounded config/manifest/source evidence, charging scan budget when supplied."""
    fd = None
    consumed = 0
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(path, flags)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            return None
        allowed = limit
        if read_tracker is not None:
            remaining = max(0, MAX_TOTAL_REPORT_BYTES - read_tracker[0])
            if before.st_size > remaining:
                return None
            allowed = min(allowed, remaining)
        with os.fdopen(fd, "rb") as source:
            fd = None
            raw = source.read(allowed)
            consumed = len(raw)
            after = os.fstat(source.fileno())
        if after.st_size > consumed:
            return None
        return raw
    except OSError:
        return None
    finally:
        if fd is not None:
            os.close(fd)
        if read_tracker is not None:
            read_tracker[0] += consumed


def _canonical_directory(path: str | Path) -> Path | None:
    try:
        canonical = Path(path).expanduser().resolve(strict=True)
        return canonical if canonical.is_dir() else None
    except (OSError, RuntimeError, ValueError):
        return None


def managed_regular_file(folder: str | Path, value: Any, max_bytes: int) -> Path | None:
    """Resolve a regular file contained in one canonical managed run folder."""
    canonical_folder = _canonical_directory(folder)
    if canonical_folder is None or not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    try:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = canonical_folder / candidate
        # Reject a final symlink even when it resolves back into the run.
        if stat.S_ISLNK(candidate.lstat().st_mode):
            return None
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(canonical_folder):
            return None
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            return None
        return resolved
    except (OSError, RuntimeError, ValueError):
        return None


def managed_run_records(
    root: str | Path, max_directories: int = MAX_RUN_DIRECTORIES,
    cancel_event: Event | None = None,
) -> list[tuple[Path, Path, dict[str, Any]]]:
    """Read bounded wrapper records from real immediate children of ``root``.

    Invalid folders and records are skipped independently. Both timeline and
    GUI source discovery use this boundary so symlinked/outside runs cannot be
    trusted by one consumer while rejected by the other.
    """
    canonical_root = _canonical_directory(root)
    if canonical_root is None:
        return []
    try:
        limit = max(0, min(int(max_directories), MAX_RUN_DIRECTORIES))
    except (TypeError, ValueError, OverflowError):
        return []
    folders: list[Path] = []
    try:
        for entry in canonical_root.iterdir():
            if cancel_event is not None and cancel_event.is_set():
                return []
            try:
                mode = entry.lstat().st_mode
                if not stat.S_ISDIR(mode):
                    continue
                resolved = entry.resolve(strict=True)
                if resolved.parent != canonical_root:
                    continue
                folders.append(resolved)
            except (OSError, RuntimeError, ValueError):
                continue
    except OSError:
        return []
    if cancel_event is not None and cancel_event.is_set():
        return []
    folders = heapq.nlargest(limit, folders, key=lambda path: path.name)
    records: list[tuple[Path, Path, dict[str, Any]]] = []
    for folder in folders:
        if cancel_event is not None and cancel_event.is_set():
            return []
        try:
            record_path = managed_regular_file(folder, "run.json", MAX_RUN_RECORD_BYTES)
            if record_path is None:
                continue
            record, _bytes_read = _read_regular_json(record_path, MAX_RUN_RECORD_BYTES)
            if record is not None:
                records.append((folder, record_path, record))
        except (OSError, RuntimeError, ValueError, TypeError):
            continue
    return records


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _nonempty(*values: Any) -> str | None:
    return next((value.strip() for value in values if isinstance(value, str) and value.strip()), None)


def _result_path(folder: Path, run: dict[str, Any], byte_limit: int) -> Path | None:
    declared = _primary_result_path(run)
    candidates = [declared] if declared is not None else []
    # Current wrappers declare the exact output path. Falling back to a
    # conventional filename can bind a stale report from another attempt.
    # Only pre-schema records use the legacy filename lookup.
    if declared is None and "schema_version" not in run and run.get("kind") in _LEGACY_KINDS_WITH_CONVENTIONAL_RESULTS:
        candidates.append(folder / "quality-results.json")
    for value in candidates:
        if not isinstance(value, (str, Path)) or not str(value):
            continue
        try:
            candidate = managed_regular_file(folder, value, min(MAX_REPORT_BYTES, byte_limit))
            if candidate is None:
                continue
        except (OSError, RuntimeError, ValueError, TypeError):
            continue
        return candidate
    return None


def _declared_result_paths(run: dict[str, Any]) -> list[Any]:
    return [
        run.get("result_path"), run.get("quality_result_path"), run.get("fit_result_path"),
        run.get("output_path"),
    ]


def _primary_result_path(run: dict[str, Any]) -> Any:
    fields = {
        "mc-speed": ("result_path", "output_path"),
        "mc-quality-score": ("quality_result_path", "result_path", "output_path"),
        "mc-fit": ("fit_result_path", "result_path", "output_path"),
        "fixed-tasks": ("output_path", "result_path"),
    }.get(run.get("kind"), ("result_path", "quality_result_path", "fit_result_path", "output_path"))
    return next((run.get(field) for field in fields if isinstance(run.get(field), (str, Path)) and str(run.get(field)).strip()), None)


def _resolved(value: Any, folder: Path | None = None) -> Path | None:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    try:
        path = Path(value).expanduser()
        if not path.is_absolute() and folder is not None:
            path = folder / path
        return path.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None


def validate_run_report_binding(
    run: dict[str, Any], report: dict[str, Any], result_path: str | Path,
    read_tracker: list[int] | None = None,
) -> list[str]:
    """Return binding problems between a GUI run wrapper and its evaluator report.

    This Qt-free validator is shared by history, GUI completion, and saved
    report selection. It checks only identities the wrapper actually recorded;
    unavailable legacy evidence remains unavailable rather than guessed.
    """
    issues: list[str] = []
    folder = _resolved(run.get("record_path"))
    folder = folder.parent if folder else None
    actual_result = _resolved(result_path, folder)
    declarations = [path for path in (_resolved(item, folder) for item in _declared_result_paths(run)) if path]
    if len(set(declarations)) > 1:
        issues.append("run wrapper contains conflicting declared result paths")
    if declarations and actual_result not in declarations:
        issues.append("result path differs from the path declared by the run wrapper")
    elif type(run.get("schema_version")) is int and not declarations:
        issues.append("current-format run wrapper has no declared result path")

    execution = _dict(report.get("execution"))
    reported_result = _resolved(execution.get("result_path"), folder)
    if actual_result is None or reported_result != actual_result:
        issues.append("report execution path does not identify this result file")

    config = _dict(report.get("config"))
    expected_label = _nonempty(run.get("run_label"))
    reported_label = _nonempty(execution.get("run_label"), config.get("run_label"))
    if expected_label and reported_label and reported_label != expected_label:
        issues.append("report run label differs from the wrapper")

    expected_config_path = _resolved(run.get("quality_config_path") or run.get("config_path"), folder)
    expected_config_hash = _nonempty(run.get("quality_config_sha256"), run.get("config_sha256"))
    saved_config: dict[str, Any] = {}
    if expected_config_path and _resolved(config.get("path"), folder) != expected_config_path:
        issues.append("report config path differs from the wrapper")
    if expected_config_hash and config.get("sha256") != expected_config_hash:
        issues.append("report config digest differs from the wrapper")
    if expected_config_path and expected_config_hash:
        try:
            if not expected_config_path.is_file() or expected_config_path.stat().st_size > MAX_RUN_RECORD_BYTES:
                issues.append("declared config is missing or exceeds the validation limit")
            else:
                config_bytes = _read_evidence_bytes(expected_config_path, MAX_RUN_RECORD_BYTES, read_tracker)
                if config_bytes is None:
                    issues.append("declared config could not be read within the size and history budgets")
                else:
                    digest = hashlib.sha256(config_bytes).hexdigest()
                    if digest != expected_config_hash:
                        issues.append("saved config no longer matches the wrapper digest")
                    try:
                        decoded = json.loads(config_bytes.decode("utf-8"))
                        saved_config = decoded if isinstance(decoded, dict) else {}
                        if not saved_config:
                            issues.append("saved config is not a JSON object")
                    except (UnicodeError, json.JSONDecodeError):
                        issues.append("saved config is not readable JSON")
        except OSError:
            issues.append("declared config could not be revalidated")
    if saved_config:
        configured_label = _nonempty(saved_config.get("run_label"))
        if expected_label and configured_label and configured_label != expected_label:
            issues.append("saved config run label differs from the wrapper")
        if run.get("mode") and saved_config.get("mode") != run.get("mode"):
            issues.append("saved config mode differs from the run wrapper")
        configured_output = _resolved(saved_config.get("output_path"), folder)
        if configured_output and configured_output != actual_result:
            issues.append("saved config output path differs from the run wrapper")

    report_run_id = _nonempty(report.get("run_id"))
    expected_run_id = _nonempty(run.get("quality_run_id"), run.get("cli_run_id"))
    if expected_run_id and report_run_id != expected_run_id:
        issues.append("report run ID differs from the wrapper")
    elif type(run.get("schema_version")) is int and run.get("status") in {"completed", "needs_manual_review"} and not expected_run_id:
        issues.append("completed current-format wrapper has no evaluator run ID")
    if type(run.get("schema_version")) is int and run.get("status") in {"completed", "needs_manual_review"} and not (expected_config_path and expected_config_hash):
        issues.append("completed current-format wrapper has no config path and digest")

    kind = run.get("kind")
    selection = _dict(report.get("selection"))
    if kind == "mc-speed":
        configured_selection = _dict(saved_config.get("selection"))
        configured_runtime = _dict(saved_config.get("runtime"))
        expected_selection = _dict(run.get("selection"))
        expected_artifact = _nonempty(expected_selection.get("path"), expected_selection.get("artifact_path"), configured_selection.get("path"), configured_selection.get("artifact_path"))
        reported_artifact = _nonempty(selection.get("artifact_path"), selection.get("requested_artifact_path"))
        if expected_artifact and _resolved(expected_artifact) != _resolved(reported_artifact):
            issues.append("report artifact selection differs from the wrapper/config")
        expected_model_id = _nonempty(run.get("model_id"))
        configured_model_id = _nonempty(configured_selection.get("runtime_model_id"))
        expected_model_id = expected_model_id or configured_model_id
        if expected_model_id and selection.get("runtime_model_id") != expected_model_id:
            issues.append("report runtime model ID differs from the wrapper/config")
        expected_endpoint = _nonempty(run.get("endpoint"), configured_runtime.get("endpoint"))
        runtime = _dict(report.get("runtime"))
        expected_mode = _nonempty(run.get("mode"), saved_config.get("mode"))
        if expected_mode and execution.get("mode") != expected_mode:
            issues.append("report execution mode differs from the wrapper/config")
        if expected_endpoint and _nonempty(runtime.get("endpoint"), runtime.get("api_base_url")) != expected_endpoint:
            issues.append("report endpoint differs from the wrapper/config")
        expected_protocol = _nonempty(configured_runtime.get("protocol"))
        if expected_protocol and runtime.get("protocol") != expected_protocol:
            issues.append("report protocol differs from the saved config")
    elif kind == "mc-quality-score":
        speed_ref = _dict(report.get("speed_result"))
        expected_source_id = _nonempty(run.get("source_speed_run_id"))
        expected_source_hash = _nonempty(run.get("source_speed_result_sha256"))
        if expected_source_id and speed_ref.get("run_id") != expected_source_id:
            issues.append("quality report source run ID differs from the wrapper")
        if expected_source_hash and speed_ref.get("path_hash") != expected_source_hash:
            issues.append("quality report source digest differs from the wrapper")
        if run.get("source_selection") is not None and speed_ref.get("selection") != run.get("source_selection"):
            issues.append("quality report source model selection differs from the wrapper")
        if run.get("source_runtime") is not None and speed_ref.get("runtime") != run.get("source_runtime"):
            issues.append("quality report source runtime differs from the wrapper")
        expected_manifest_path = _resolved(run.get("source_manifest_path"), folder)
        expected_manifest_hash = _nonempty(run.get("source_manifest_sha256"))
        configured_speed_path = _resolved(saved_config.get("speed_result_path"), folder)
        expected_speed_path = _resolved(run.get("source_speed_result_path"), folder)
        configured_manifest_path = _resolved(saved_config.get("manifest_path"), folder)
        if expected_speed_path and configured_speed_path != expected_speed_path:
            issues.append("quality config Speed-result path differs from the wrapper")
        if expected_manifest_path and configured_manifest_path != expected_manifest_path:
            issues.append("quality config manifest path differs from the wrapper")
        if type(run.get("schema_version")) is int and run.get("status") in {"completed", "needs_manual_review"}:
            if not expected_speed_path or not expected_manifest_path:
                issues.append("completed current-format quality wrapper lacks source paths")
        report_manifest = _dict(report.get("manifest"))
        if expected_manifest_hash and report_manifest.get("sha256") != expected_manifest_hash:
            issues.append("quality report manifest digest differs from the wrapper")
        if expected_manifest_path and expected_manifest_hash:
            try:
                if not expected_manifest_path.is_file() or expected_manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
                    issues.append("source manifest is missing or exceeds the validation limit")
                else:
                    manifest_bytes = _read_evidence_bytes(expected_manifest_path, MAX_MANIFEST_BYTES, read_tracker)
                    if manifest_bytes is None:
                        issues.append("source manifest could not be read within the size and history budgets")
                    elif hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_hash:
                        issues.append("source manifest no longer matches the wrapper digest")
            except OSError:
                issues.append("source manifest could not be revalidated")
        source_path = _resolved(run.get("source_speed_result_path"), folder)
        if expected_source_hash and source_path:
            try:
                if not source_path.is_file() or source_path.stat().st_size > MAX_REPORT_BYTES:
                    issues.append("source Speed report is missing or exceeds the validation limit")
                else:
                    source_bytes = _read_evidence_bytes(source_path, MAX_REPORT_BYTES, read_tracker)
                    if source_bytes is None:
                        issues.append("source Speed report could not be read within the size and history budgets")
                    elif hashlib.sha256(source_bytes).hexdigest() != expected_source_hash:
                        issues.append("source Speed report no longer matches the wrapper digest")
            except OSError:
                issues.append("source Speed report could not be revalidated")
    manifest = _dict(report.get("manifest"))
    manifest_path = _resolved(manifest.get("path"), folder)
    manifest_hash = _nonempty(manifest.get("sha256"))
    if manifest_path and manifest_hash:
        try:
            if not manifest_path.is_file() or manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
                issues.append("declared manifest is missing or exceeds the validation limit")
            else:
                manifest_bytes = _read_evidence_bytes(manifest_path, MAX_MANIFEST_BYTES, read_tracker)
                if manifest_bytes is None:
                    issues.append("declared manifest could not be read within the size and history budgets")
                elif hashlib.sha256(manifest_bytes).hexdigest() != manifest_hash:
                    issues.append("manifest no longer matches the report digest")
        except OSError:
            issues.append("declared manifest could not be revalidated")
    return issues


def _kind_for(report: dict[str, Any] | None, run_kind: str) -> str | None:
    schema = _dict(report.get("result_schema")) if report else {}
    name = schema.get("name")
    hint_map = {
        "mc-fit": "Load & Fit", "mc_fit": "Load & Fit", "load_fit": "Load & Fit", "load-and-fit": "Load & Fit",
        "mc-speed": "Speed", "speed": "Speed",
        "mc-quality-score": "Quality", "quality": "Quality", "fixed-tasks": "Quality",
    }
    if name == "model_cleaver.load_fit_result":
        return "Load & Fit" if run_kind not in hint_map or hint_map[run_kind] == "Load & Fit" else None
    if name == "model_cleaver.speed_result":
        return "Speed" if run_kind not in hint_map or hint_map[run_kind] == "Speed" else None
    if name == "model_cleaver.quality_result":
        return "Quality" if run_kind not in hint_map or hint_map[run_kind] == "Quality" else None
    if run_kind in {"mc-fit", "mc_fit", "load_fit", "load-and-fit"}:
        return "Load & Fit"
    if run_kind in {"mc-speed", "speed"}:
        return "Speed"
    if run_kind in {"mc-quality-score", "quality", "fixed-tasks"}:
        return "Quality"
    if report and isinstance(report.get("tasks"), list):
        return "Quality"
    return None


def _identity(run: dict[str, Any], report: dict[str, Any] | None, kind: str) -> dict[str, Any]:
    report = report or {}
    speed_ref = _dict(report.get("speed_result"))
    selection = _dict(report.get("selection")) or _dict(speed_ref.get("selection"))
    model_identity = _dict(report.get("model_identity"))
    family_obj = _dict(model_identity.get("family"))
    runtime_model_obj = _dict(model_identity.get("runtime_model_id"))
    artifact_obj = _dict(model_identity.get("artifact_path"))
    source_selection = _dict(run.get("source_selection")) or _dict(speed_ref.get("selection"))
    lineage = _dict(run.get("lineage")) or _dict(report.get("lineage"))

    family_values = [value for value in (
        selection.get("family"), family_obj.get("value"), source_selection.get("family"), run.get("family"),
    ) if isinstance(value, str) and value.strip()]
    family_keys = {value.strip().casefold() for value in family_values}
    family = family_values[0].strip() if family_values else None
    family_conflict = len(family_keys) > 1
    runtime_model_id = _nonempty(
        selection.get("runtime_model_id"), runtime_model_obj.get("value"),
        source_selection.get("runtime_model_id"), run.get("server_model_id"),
        run.get("model_id"),
    )
    artifact_path = _nonempty(
        selection.get("artifact_path"), selection.get("path"), artifact_obj.get("canonical_path"),
        artifact_obj.get("value"), _dict(run.get("selection")).get("path"),
    )
    variant = _nonempty(
        selection.get("variant"),
        _dict(model_identity.get("variant")).get("value"), source_selection.get("variant"),
        run.get("server_model_label"), runtime_model_id,
    )
    if not variant and artifact_path:
        variant = Path(artifact_path).name
    digest = _nonempty(_dict(model_identity.get("digest")).get("value"), selection.get("sha256"))
    digest_obj = _dict(model_identity.get("digest"))
    digest_source = _nonempty(digest_obj.get("source"), selection.get("digest_source"), "saved selection SHA-256 field" if selection.get("sha256") else None) or "Unavailable"
    digest_confidence = _nonempty(digest_obj.get("confidence"), digest_obj.get("verification")) or "Unavailable"
    artifact_path_source = _nonempty(artifact_obj.get("source"), selection.get("artifact_path_source"), "saved selection path" if selection.get("artifact_path") or selection.get("path") else "run record model path" if _dict(run.get("model")).get("path") else None) or "Unavailable"
    revision_obj = _dict(model_identity.get("revision"))
    model_name = _nonempty(selection.get("model_name"), _dict(model_identity.get("model_name")).get("value"))
    display_name = _nonempty(selection.get("name"), _dict(model_identity.get("name")).get("value"))
    artifact_size_bytes = next((value for value in (
        selection.get("artifact_size_bytes"), selection.get("file_size_bytes"), _dict(report.get("model")).get("file_size_bytes"), _dict(run.get("model")).get("file_size_bytes"),
    ) if type(value) is int and value >= 0), None)
    artifact_size_source = (
        "result selection.artifact_size_bytes" if type(selection.get("artifact_size_bytes")) is int else
        "result selection.file_size_bytes" if type(selection.get("file_size_bytes")) is int else
        "result model.file_size_bytes" if type(_dict(report.get("model")).get("file_size_bytes")) is int else
        "benchmark run record model.file_size_bytes" if type(_dict(run.get("model")).get("file_size_bytes")) is int else
        "Unavailable"
    )
    parameter_count = next((value for value in (
        selection.get("parameter_count"), _dict(report.get("model")).get("parameter_count"),
    ) if value is not None), None)
    container_format = _nonempty(
        selection.get("container_format"), _dict(model_identity.get("container_format")).get("value"),
        selection.get("format"),
    )
    quantization = _nonempty(
        selection.get("quantization"), selection.get("quantization_level"),
        _dict(model_identity.get("quantization")).get("value"), selection.get("model_type"),
    )
    identity_sources = {
        "model_name": _nonempty(selection.get("model_name_source"), _dict(model_identity.get("model_name")).get("source"), "saved model-name field" if model_name else None) or "Unavailable",
        "artifact_size": artifact_size_source,
        "parameter_count": "saved result metadata: selection/model parameter field" if parameter_count is not None else "Unavailable",
        "quantization": _nonempty(selection.get("quantization_source"), selection.get("format_source"), "saved result model_type/format field" if selection.get("model_type") and quantization == selection.get("model_type") else "saved selection metadata" if quantization else None) or "Unavailable",
    }

    if family_conflict:
        # Multiple independent saved family fields disagree. Preserve both in
        # the displayed selection details but do not group them together.
        family = None
    if family:
        group_key = f"family:{family}"
        family_label = family
        grouping = _nonempty(family_obj.get("source"), selection.get("family_source"), "saved base-model/family label")
    else:
        # Mutable runtime tags/paths and display names are useful labels, not
        # stable artifact identities. Without an explicit family, only a
        # verified artifact digest can link separate snapshots.
        digest_verified = (
            isinstance(digest, str)
            and len(digest) == 64
            and all(char in "0123456789abcdefABCDEF" for char in digest)
            and "verified" in digest_confidence.casefold()
        )
        unique_run = str(run.get("run_id") or run.get("cli_run_id") or "unidentified")
        if digest_verified:
            group_key = f"artifact-sha256:{digest.lower()}"
            identity_label = f"verified artifact SHA-256 {digest[:12]}…"
            grouping = "verified artifact SHA-256; exact artifact identity, not family ancestry"
        else:
            group_key = f"unlinked-run:{unique_run}"
            identity_label = runtime_model_id or artifact_path or unique_run
            grouping = "unlinked run; no explicit family or verified artifact digest"
        if family_conflict:
            conflicting_labels = " / ".join(dict.fromkeys(value.strip() for value in family_values))
            family_label = f"Conflicting saved family labels · {conflicting_labels} · {identity_label} · run {unique_run[:8]}"
            group_key = f"unlinked-conflict:{unique_run}"
            grouping = "conflicting saved family fields; no cross-run pairing"
        elif digest_verified:
            family_label = f"Verified artifact · SHA-256 {digest[:12]}… · exact artifact, not a family"
        else:
            family_label = f"Unlinked · {display_name + ' · ' if display_name else ''}{identity_label} · run {unique_run[:8]}"

    return {
        "family": family,
        "family_label": family_label,
        "family_source": grouping,
        "group_key": group_key,
        "variant": variant or "Variant unavailable",
        "variant_source": _nonempty(selection.get("variant_source"), _dict(model_identity.get("variant")).get("source"), "exact runtime ID" if runtime_model_id and variant == runtime_model_id else "basename from exact artifact path" if artifact_path and variant == Path(artifact_path).name else "saved variant label" if variant else None) or "Unavailable",
        "model_name": model_name or "Unavailable",
        "display_name": display_name or "Unavailable",
        "artifact_size_bytes": artifact_size_bytes,
        "parameter_count": parameter_count,
        "quantization": quantization,
        "container_format": container_format,
        "container_format_source": _nonempty(
            selection.get("container_format_source"), _dict(model_identity.get("container_format")).get("source"),
            selection.get("format_source") if container_format else None,
            "saved explicit container format" if container_format else None,
        ) or "Unavailable",
        "identity_sources": identity_sources,
        "runtime_model_id": runtime_model_id,
        "artifact_path": artifact_path,
        "artifact_path_source": artifact_path_source,
        "artifact_digest": digest,
        "artifact_digest_source": digest_source,
        "artifact_digest_confidence": digest_confidence,
        "revision": _nonempty(selection.get("revision"), revision_obj.get("value")),
        "revision_source": _nonempty(selection.get("revision_source"), revision_obj.get("source")) or "Unavailable",
        "revision_confidence": _nonempty(revision_obj.get("confidence"), selection.get("revision_confidence")) or "Unavailable",
        "selection": selection or source_selection or _dict(run.get("selection")),
        "runtime": _dict(report.get("runtime")) or _dict(report.get("runtime_model")) or _dict(speed_ref.get("runtime")) or _dict(run.get("source_runtime")),
        "settings": _dict(report.get("settings")),
        "context": _dict(report.get("context")),
        "placement": _dict(report.get("placement")),
        "model_identity": model_identity,
        "lineage_id": _nonempty(lineage.get("lineage_id")),
        "candidate_id": _nonempty(lineage.get("candidate_id")),
        "parent_candidate_id": _nonempty(lineage.get("parent_candidate_id"), lineage.get("parent_variant_id")),
    }


def _number_values(values: list[Any]) -> list[float]:
    return [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]


def _mean_text(values: list[Any], unit: str) -> str:
    known = _number_values(values)
    return f"{fmean(known):.2f} {unit}" if known else "Unavailable"


def _headline(kind: str, report: dict[str, Any] | None) -> str:
    report = report or {}
    if kind == "Load & Fit":
        fit = _dict(report.get("fit_assessment"))
        state = fit.get("status") or "Fit status unavailable"
        placement = _dict(report.get("placement"))
        buffers = _dict(placement.get("exact_model_buffers"))
        records = buffers.get("records", [])
        known = [item.get("bytes", item.get("size_bytes")) for item in records if isinstance(item, dict) and isinstance(item.get("bytes", item.get("size_bytes")), (int, float))] if isinstance(records, list) else []
        total = sum(known) if known else None
        label = "reported model buffers"
        if total is None:
            aggregate = _dict(placement.get("ollama_aggregate_allocation"))
            total = aggregate.get("size_vram_bytes") if isinstance(aggregate.get("size_vram_bytes"), (int, float)) else None
            label = "Ollama aggregate VRAM"
        size = f" · {label} {total / (1024 ** 3):.2f} GiB" if total is not None else " · model buffers unavailable"
        return f"{state}{size}"
    if kind == "Quality":
        counts = _dict(report.get("counts"))
        if counts:
            def count(name: str) -> str:
                value = counts.get(name)
                return str(value) if type(value) is int and value >= 0 else "Unavailable"
            passed = count("passed")
            scored = count("scored")
            failed = count("failed")
            manual = count("pending_manual_review")
            missing_values = [counts.get(key) for key in ("not_captured", "unscorable")]
            missing = str(sum(missing_values)) if all(type(value) is int and value >= 0 for value in missing_values) else "Unavailable"
            return f"Pass {passed}/{scored} scored · fail {failed} · manual {manual} · missing {missing}"
        tasks = report.get("tasks")
        if isinstance(tasks, list):
            scored = [task for task in tasks if isinstance(task, dict) and task.get("status") == "scored"]
            passed_values = [task.get("passed_checks") for task in scored]
            total_values = [task.get("total_checks") for task in scored]
            passed = str(sum(passed_values)) if scored and all(type(value) is int and value >= 0 for value in passed_values) else "Unavailable"
            total = str(sum(total_values)) if scored and all(type(value) is int and value >= 0 for value in total_values) else "Unavailable"
            manual = sum(isinstance(task, dict) and task.get("status") == "manual_review" for task in tasks)
            return f"Automated checks {passed}/{total} · manual review {manual}"
        return "Quality metrics unavailable"

    tests = report.get("tests")
    execution = _dict(report.get("execution"))
    if execution.get("mode") == "endpoint":
        completed = [item for item in tests if isinstance(item, dict) and item.get("test_type") == "pilot_request"] if isinstance(tests, list) else []
        def endpoint_value(item: dict[str, Any], key: str) -> Any:
            return _dict(item.get("summary")).get(key)
        prefill = [endpoint_value(item, "prompt_tokens_per_second") for item in completed]
        decode = [endpoint_value(item, "decode_tokens_per_second") for item in completed]
        first_content = [endpoint_value(item, "time_to_first_content_seconds") for item in completed]
        end_to_end = [endpoint_value(item, "client_end_to_end_seconds") for item in completed]
        return (
            f"Endpoint · runtime prefill {_mean_text(prefill, 'tok/s')} · runtime decode {_mean_text(decode, 'tok/s')} · "
            f"first content {_mean_text(first_content, 's')} · client end-to-end {_mean_text(end_to_end, 's')}"
        )
    if isinstance(tests, list):
        prompt = next((item for item in tests if isinstance(item, dict) and item.get("test_type") == "prompt_processing"), {})
        generation = next((item for item in tests if isinstance(item, dict) and item.get("test_type") == "generation"), {})
        def speed(item: dict[str, Any]) -> Any:
            summary = _dict(item.get("summary"))
            value = summary.get("reported_mean_tokens_per_second")
            return value if isinstance(value, (int, float)) else summary.get("sample_mean_tokens_per_second")
        return f"Prefill {_mean_text([speed(prompt)], 'tok/s')} · decode {_mean_text([speed(generation)], 'tok/s')}"
    capture = _dict(report.get("response_capture"))
    records = capture.get("records", [])
    if isinstance(records, list):
        prompt_rates = [_dict(_dict(item).get("timing")).get("runtime_prompt_tokens_per_second") for item in records]
        decode_rates = [_dict(_dict(item).get("timing")).get("runtime_decode_tokens_per_second") for item in records]
        return f"Runtime prefill {_mean_text(prompt_rates, 'tok/s')} · runtime decode {_mean_text(decode_rates, 'tok/s')}"
    return "Speed metrics unavailable"


def _parse_report(path: Path | None, byte_limit: int) -> tuple[dict[str, Any] | None, int]:
    return _read_regular_json(path, min(MAX_REPORT_BYTES, max(0, byte_limit))) if path is not None else (None, 0)


def _snapshot(
    folder: Path,
    record_path: Path,
    run: dict[str, Any],
    byte_limit: int,
    read_tracker: list[int] | None = None,
) -> tuple[dict[str, Any] | None, int]:
    kind_hint = str(run.get("kind", ""))
    result_path = _result_path(folder, run, byte_limit)
    report, report_bytes_read = _parse_report(result_path, byte_limit)
    if read_tracker is not None:
        read_tracker[0] += report_bytes_read
    report_was_read = report is not None
    report_issue = None
    binding_issues: list[str] = []
    if report is not None:
        schema = _dict(report.get("result_schema"))
        expected_version = {"model_cleaver.load_fit_result": 3, "model_cleaver.speed_result": 1, "model_cleaver.quality_result": 1}.get(schema.get("name"))
        legacy_quality = kind_hint == "fixed-tasks" and isinstance(report.get("tasks"), list)
        if expected_version is not None and (type(schema.get("version")) is not int or schema.get("version") != expected_version or type(report.get("schema_version")) is not int or report.get("schema_version") != expected_version):
            report_issue = f"Unsupported {schema.get('name')} schema version; metrics unavailable."
            report = None
        elif expected_version is None and legacy_quality:
            report_issue = "Legacy fixed-task report; it has no standalone result schema version."
        elif expected_version is None:
            report_issue = "Unrecognized or unversioned result report; metrics unavailable."
            report = None
        if report is not None and type(run.get("schema_version")) is int:
            binding_issues = validate_run_report_binding(run, report, result_path, read_tracker)
            if binding_issues:
                report_issue = "Run/report binding rejected: " + "; ".join(binding_issues) + "."
    wrapper_status = _nonempty(run.get("status")) or "Unavailable"
    evaluator_status = _nonempty(_dict(report).get("status"), run.get("quality_status"), run.get("cli_status")) or "Unavailable"
    current_wrapper = type(run.get("schema_version")) is int
    accepted_dispositions = {"completed", "needs_manual_review"}
    binding_ok = not binding_issues
    if current_wrapper and report is not None and (wrapper_status not in accepted_dispositions or not binding_ok):
        # Keep failed, stopped, rejected, and mismatched attempts visible, but
        # never let a valid-looking report reverse the GUI's launch disposition.
        trusted_report = None
        status = wrapper_status if wrapper_status not in accepted_dispositions else "report_rejected"
        if wrapper_status not in accepted_dispositions:
            report_issue = f"Wrapper disposition {wrapper_status!r} rejects evaluator metrics for this attempt."
        if wrapper_status in accepted_dispositions and not binding_ok:
            report_issue = report_issue or "Run/report binding rejected; report metrics are not accepted."
    elif current_wrapper and report is None and wrapper_status in accepted_dispositions:
        trusted_report = None
        status = "report_rejected" if report_was_read else "report_missing"
        if not report_issue:
            report_issue = "Current-format run wrapper has no readable report at its declared result path; no fallback report was used."
    else:
        trusted_report = report
        status = evaluator_status if report is not None else wrapper_status
    if current_wrapper and report is None and not report_issue:
        report_issue = "Current-format run wrapper has no readable report at its declared result path; no fallback report was used."
    kind = _kind_for(report, kind_hint)
    if kind is None and current_wrapper:
        wrapper_kind = _kind_for(None, kind_hint)
        if wrapper_kind is not None:
            kind = wrapper_kind
            trusted_report = None
            status = "report_rejected"
            report_issue = "Evaluator report type does not match the run wrapper kind; metrics are not accepted."
    # A supported run record can still appear when its report was lost; retain
    # the attempt with unavailable metrics and exact identity from the wrapper.
    if kind is None:
        return None, read_tracker[0] if read_tracker is not None else report_bytes_read
    identity = _identity(run, trusted_report, kind)
    trusted_data = _dict(trusted_report)
    timestamp = _nonempty(_dict(trusted_report).get("generated_utc"), run.get("finished_utc"), run.get("started_utc")) or "Unavailable"
    run_uuid = _nonempty(_dict(trusted_report).get("run_id"), run.get("quality_run_id"), run.get("cli_run_id"), run.get("run_id")) or "Unavailable"
    result_path_text = str(result_path) if result_path is not None else "Unavailable"
    family_parent = _nonempty(identity.get("parent_candidate_id"), _dict(trusted_report).get("parent_candidate_id"), _dict(trusted_report).get("parent_variant_id"))
    if kind == "Load & Fit":
        identity["artifact_path"] = identity["artifact_path"] or _nonempty(_dict(identity["model_identity"].get("artifact_path")).get("value"))
    return {
        **identity,
        "kind": kind,
        "timestamp": timestamp,
        "status": status,
        "wrapper_status": wrapper_status,
        "evaluator_status": evaluator_status,
        "wrapper_error": _nonempty(run.get("error")) or "Unavailable",
        "run_id": run_uuid,
        "mode": _nonempty(run.get("mode"), _dict(_dict(trusted_report).get("execution")).get("mode")) or "Unavailable",
        "service": _nonempty(run.get("service"), _dict(_dict(trusted_report).get("runtime")).get("name")) or "Unavailable",
        "endpoint": _nonempty(run.get("endpoint"), _dict(_dict(trusted_report).get("runtime")).get("endpoint")) or "Unavailable",
        "model_id": _nonempty(run.get("model_id"), _dict(_dict(trusted_report).get("selection")).get("runtime_model_id")) or "Unavailable",
        "run_folder": str(folder.resolve()),
        "run_record_path": str(record_path.resolve()),
        "result_path": result_path_text,
        "log_path": _nonempty(run.get("log_path")) or "Unavailable",
        "config_path": _nonempty(run.get("config_path"), run.get("quality_config_path")) or _nonempty(_dict(trusted_data.get("config")).get("path")) or "Unavailable",
        "config_sha256": _nonempty(run.get("config_sha256"), run.get("quality_config_sha256"), _dict(trusted_data.get("config")).get("sha256")) or "Unavailable",
        "source_speed_path": _nonempty(run.get("source_speed_result_path")) or "Unavailable",
        "source_speed_sha256": _nonempty(run.get("source_speed_result_sha256"), _dict(trusted_data.get("speed_result")).get("path_hash")) or "Unavailable",
        "source_manifest_path": _nonempty(run.get("source_manifest_path"), _dict(trusted_data.get("manifest")).get("path")) or "Unavailable",
        "source_manifest_id": _nonempty(run.get("source_manifest_id"), _dict(trusted_data.get("manifest")).get("manifest_id")) or "Unavailable",
        "source_manifest_sha256": _nonempty(run.get("source_manifest_sha256"), _dict(trusted_data.get("manifest")).get("sha256")) or "Unavailable",
        "parent": family_parent or "Ancestry not recorded; timeline order does not imply parentage.",
        "headline": _headline(kind, trusted_report) if trusted_report is not None else ("Report not accepted · " + status if report is not None else "Metrics unavailable · report not found or unreadable"),
        "report_issue": report_issue or ("Report is unavailable, unreadable, oversized, or has an unsupported schema." if result_path is not None and report is None else None),
        "report": trusted_report or {},
        "_report_size_bytes": read_tracker[0] if read_tracker is not None else report_bytes_read,
    }, read_tracker[0] if read_tracker is not None else report_bytes_read


def scan_history(
    root: str | Path, max_directories: int = MAX_RUN_DIRECTORIES,
    records: list[tuple[Path, Path, dict[str, Any]]] | None = None,
    cancel_event: Event | None = None,
) -> list[dict[str, Any]]:
    """Read newest direct run folders under ``root``, capped to ``max_directories``."""
    snapshots: list[dict[str, Any]] = []
    remaining_bytes = MAX_TOTAL_REPORT_BYTES
    source_records = records if records is not None else managed_run_records(root, max_directories, cancel_event)
    for folder, record_path, run in source_records:
        if cancel_event is not None and cancel_event.is_set():
            return []
        report_read = [0]
        try:
            snapshot, bytes_read = _snapshot(folder, record_path, run, remaining_bytes, report_read)
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError):
            # A malformed nested report or path in one run must not hide its
            # healthy neighbors. Charge its bytes even if normalization fails.
            remaining_bytes = max(0, remaining_bytes - report_read[0])
            continue
        remaining_bytes = max(0, remaining_bytes - bytes_read)
        if snapshot is not None:
            snapshots.append(snapshot)
    return sorted(snapshots, key=lambda item: (item["timestamp"] == "Unavailable", item["timestamp"], item["run_id"]))


def format_snapshot_details(snapshot: dict[str, Any]) -> str:
    """Render traceability fields without hiding unavailable provenance."""
    identity = snapshot.get("model_identity", {})
    runtime = snapshot.get("runtime", {})
    report = snapshot.get("report", {})
    settings = snapshot.get("settings", {})
    context = snapshot.get("context", {})
    placement = snapshot.get("placement", {})
    source = _dict(report.get("source"))
    selection = _dict(snapshot.get("selection"))
    lines = [
        f"Run type: {snapshot.get('kind', 'Unavailable')}",
        f"Recorded timestamp: {snapshot.get('timestamp', 'Unavailable')}",
        f"Status: {snapshot.get('status', 'Unavailable')}",
        f"Wrapper disposition: {snapshot.get('wrapper_status', 'Unavailable')} · evaluator disposition: {snapshot.get('evaluator_status', 'Unavailable')}",
        f"Wrapper diagnostic: {snapshot.get('wrapper_error', 'Unavailable')}",
        f"Saved family: {snapshot.get('family') or 'Unknown'} · grouping basis: {snapshot.get('family_source', 'Unavailable')}",
        f"Variant label: {snapshot.get('variant', 'Unavailable')}",
        f"Variant label source: {snapshot.get('variant_source', 'Unavailable')}",
        f"Model name: {snapshot.get('model_name', 'Unavailable')} · source: {_dict(snapshot.get('identity_sources')).get('model_name', 'Unavailable')}",
        f"Display name: {snapshot.get('display_name', 'Unavailable')}",
        f"Artifact/file size: {snapshot.get('artifact_size_bytes') if snapshot.get('artifact_size_bytes') is not None else 'Unavailable'} bytes · source: {_dict(snapshot.get('identity_sources')).get('artifact_size', 'Unavailable')}",
        f"Parameter count: {snapshot.get('parameter_count') if snapshot.get('parameter_count') is not None else 'Unavailable'} · source: {_dict(snapshot.get('identity_sources')).get('parameter_count', 'Unavailable')}",
        f"Container format: {snapshot.get('container_format') or 'Unavailable'} · source: {snapshot.get('container_format_source', 'Unavailable')}",
        f"Weight quantization: {snapshot.get('quantization') or 'Unavailable'} · source: {_dict(snapshot.get('identity_sources')).get('quantization', 'Unavailable')}",
        f"Exact runtime model ID: {snapshot.get('runtime_model_id') or 'Unavailable'}",
        f"Artifact path: {snapshot.get('artifact_path') or 'Unavailable'} · source: {snapshot.get('artifact_path_source', 'Unavailable')}",
        f"Artifact digest: {snapshot.get('artifact_digest') or 'Unavailable'} · source: {snapshot.get('artifact_digest_source', 'Unavailable')} · confidence/verification: {snapshot.get('artifact_digest_confidence', 'Unavailable')}",
        f"Revision: {snapshot.get('revision') or 'Unavailable'} · source: {snapshot.get('revision_source', 'Unavailable')} · confidence: {snapshot.get('revision_confidence', 'Unavailable')}",
        f"Runtime: {_nonempty(runtime.get('name'), runtime.get('runtime')) or 'Unavailable'} · version: {runtime.get('version') or runtime.get('build_commit') or 'Unavailable'}",
        f"Run folder: {snapshot.get('run_folder', 'Unavailable')}",
        f"Run record: {snapshot.get('run_record_path', 'Unavailable')}",
        f"Result report: {snapshot.get('result_path', 'Unavailable')}",
        f"Report note: {snapshot.get('report_issue') or 'Report schema recognized or no report-specific issue recorded.'}",
        f"Output log: {snapshot.get('log_path', 'Unavailable')}",
        f"Config: {snapshot.get('config_path', 'Unavailable')} · SHA-256: {snapshot.get('config_sha256', 'Unavailable')}",
        f"Source report: {_nonempty(source.get('path')) or snapshot.get('source_speed_path', 'Unavailable')} · SHA-256: {_nonempty(source.get('sha256')) or snapshot.get('source_speed_sha256', 'Unavailable')}",
        f"Recorded input snapshot/source: {json.dumps(_dict(report.get('snapshot')), ensure_ascii=False, sort_keys=True) if report.get('snapshot') else 'Unavailable'}",
        f"Pilot manifest: {snapshot.get('source_manifest_id', 'Unavailable')} · {snapshot.get('source_manifest_path', 'Unavailable')} · SHA-256: {snapshot.get('source_manifest_sha256', 'Unavailable')}",
        f"Recorded ancestry: {snapshot.get('parent', 'Ancestry not recorded.')}",
        f"Lineage link: {snapshot.get('lineage_id') or 'Unavailable'} · candidate: {snapshot.get('candidate_id') or 'Unavailable'}",
        f"Exact selection: {json.dumps(selection, ensure_ascii=False, sort_keys=True) if selection else 'Unavailable'}",
        f"Recorded settings: {json.dumps(settings, ensure_ascii=False, sort_keys=True) if settings else 'Unavailable'}",
        f"Context: {json.dumps(context, ensure_ascii=False, sort_keys=True) if context else 'Unavailable'}",
        f"Placement evidence: {json.dumps(placement, ensure_ascii=False, sort_keys=True) if placement else 'Unavailable'}",
        f"Headline: {snapshot.get('headline', 'Unavailable')}",
    ]
    return "\n".join(lines)
