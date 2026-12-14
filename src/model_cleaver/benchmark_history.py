"""Read benchmark run folders into a conservative model-family timeline.

The scanner is read-only and limited to immediate folders in Model Cleaver's
benchmark history. It recognizes the versioned ``mc-fit``, ``mc-speed`` and
``mc-quality`` reports plus the legacy fixed-task report, but never derives
family ancestry from loose name matches. ``scan_history()`` is consumed by the
Benchmarks page; report schemas remain owned by their standalone evaluators.
"""

from __future__ import annotations

import heapq
import json
from pathlib import Path
from statistics import fmean
from typing import Any


MAX_RUN_DIRECTORIES = 100
MAX_RUN_RECORD_BYTES = 256 * 1024
MAX_REPORT_BYTES = 8 * 1024 * 1024
MAX_TOTAL_REPORT_BYTES = 32 * 1024 * 1024
_REPORT_FILENAMES = (
    "load-fit-result.json", "fit-result.json", "speed-result.json",
    "quality-result.json", "quality-results.json",
)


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


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _nonempty(*values: Any) -> str | None:
    return next((value.strip() for value in values if isinstance(value, str) and value.strip()), None)


def _result_path(folder: Path, run: dict[str, Any], byte_limit: int) -> Path | None:
    candidates = [
        run.get("result_path"), run.get("quality_result_path"), run.get("fit_result_path"),
        run.get("output_path"),
    ]
    candidates.extend(folder / name for name in _REPORT_FILENAMES)
    for value in candidates:
        if not isinstance(value, (str, Path)) or not str(value):
            continue
        try:
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                candidate = folder / candidate
            candidate = candidate.resolve(strict=False)
            if not candidate.is_relative_to(folder.resolve()) or not candidate.is_file():
                continue
            if candidate.stat().st_size > min(MAX_REPORT_BYTES, byte_limit):
                continue
        except OSError:
            continue
        return candidate
    return None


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

    family = _nonempty(
        selection.get("family"), family_obj.get("value"), source_selection.get("family"),
        run.get("family"),
    )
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
        selection.get("variant"), selection.get("name"),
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
    model_name = _nonempty(
        selection.get("model_name"), _dict(model_identity.get("model_name")).get("value"),
        selection.get("family"), family_obj.get("value"), selection.get("name"),
    )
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
    quantization = _nonempty(selection.get("quantization"), selection.get("quantization_level"), selection.get("format"), selection.get("model_type"))
    identity_sources = {
        "model_name": _nonempty(selection.get("model_name_source"), selection.get("name_source"), "saved family/model-name field" if model_name else None) or "Unavailable",
        "artifact_size": artifact_size_source,
        "parameter_count": "saved result metadata: selection/model parameter field" if parameter_count is not None else "Unavailable",
        "quantization": _nonempty(selection.get("quantization_source"), selection.get("format_source"), "saved result model_type/format field" if selection.get("model_type") and quantization == selection.get("model_type") else "saved selection metadata" if quantization else None) or "Unavailable",
    }

    explicit_family = family
    if family and model_name and family.casefold() != model_name.casefold():
        # Two saved identity labels disagree. Do not silently fold this report
        # into either family; retain only exact-variant linkage for this record.
        family = None
        family_conflict = True
    else:
        family_conflict = False
    if family:
        group_key = f"family:{family}"
        family_label = family
        grouping = _nonempty(family_obj.get("source"), selection.get("family_source"), "saved base-model/family label")
    else:
        # An unknown family can still repeat the exact same runtime ID, path, or
        # digest across reports. A display label alone is too weak to link runs.
        if digest:
            exact = ("digest", digest)
        elif artifact_path:
            exact = ("artifact-path", str(Path(artifact_path).expanduser().resolve(strict=False)))
        elif runtime_model_id:
            exact = ("runtime-id", runtime_model_id)
        else:
            exact = ("run", str(run.get("run_id") or "unidentified"))
        group_key = f"unlinked:{exact[0]}:{exact[1]}"
        identity_label = runtime_model_id or artifact_path or digest or str(run.get("run_id") or "unidentified snapshot")
        if family_conflict:
            family_label = f"Conflicting saved family/model labels · {explicit_family} / {model_name} · exact identity: {identity_label}"
            grouping = "conflicting saved family and model-name metadata; linked by exact identity only"
        elif model_name:
            # Model names in run results are preserved verbatim as family tags;
            # no token/substring matching is used to connect different labels.
            family = model_name
            group_key = f"saved-model-name:{model_name}"
            family_label = model_name
            grouping = _nonempty(selection.get("model_name_source"), selection.get("name_source"), "exact saved model name used as family tag")
        else:
            family_label = f"Unknown family · exact identity: {identity_label}"
            grouping = "exact saved identity only; family relationship unavailable"

    return {
        "family": family,
        "family_label": family_label,
        "family_source": grouping,
        "group_key": group_key,
        "variant": variant or "Variant unavailable",
        "variant_source": _nonempty(selection.get("variant_source"), _dict(model_identity.get("variant")).get("source"), "exact runtime ID" if runtime_model_id and variant == runtime_model_id else "basename from exact artifact path" if artifact_path and variant == Path(artifact_path).name else "saved variant label" if variant else None) or "Unavailable",
        "model_name": model_name or "Unavailable",
        "artifact_size_bytes": artifact_size_bytes,
        "parameter_count": parameter_count,
        "quantization": quantization,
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


def _parse_report(path: Path | None) -> dict[str, Any] | None:
    return _read_object(path, MAX_REPORT_BYTES) if path is not None else None


def _snapshot(folder: Path, record_path: Path, run: dict[str, Any], byte_limit: int) -> dict[str, Any] | None:
    kind_hint = str(run.get("kind", ""))
    result_path = _result_path(folder, run, byte_limit)
    report_size = 0
    if result_path is not None:
        try:
            report_size = result_path.stat().st_size
        except OSError:
            result_path = None
    report = _parse_report(result_path) if result_path is not None else None
    report_issue = None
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
    kind = _kind_for(report, kind_hint)
    # A supported run record can still appear when its report was lost; retain
    # the attempt with unavailable metrics and exact identity from the wrapper.
    if kind is None:
        return None
    identity = _identity(run, report, kind)
    status = _nonempty(_dict(report).get("status"), run.get("quality_status"), run.get("cli_status"), run.get("status")) or "Unavailable"
    timestamp = _nonempty(_dict(report).get("generated_utc"), run.get("finished_utc"), run.get("started_utc")) or "Unavailable"
    run_uuid = _nonempty(_dict(report).get("run_id"), run.get("quality_run_id"), run.get("cli_run_id"), run.get("run_id")) or "Unavailable"
    result_path_text = str(result_path) if result_path is not None else "Unavailable"
    family_parent = _nonempty(identity.get("parent_candidate_id"), _dict(report).get("parent_candidate_id"), _dict(report).get("parent_variant_id"))
    if kind == "Load & Fit":
        identity["artifact_path"] = identity["artifact_path"] or _nonempty(_dict(identity["model_identity"].get("artifact_path")).get("value"))
    return {
        **identity,
        "kind": kind,
        "timestamp": timestamp,
        "status": status,
        "run_id": run_uuid,
        "run_folder": str(folder.resolve()),
        "run_record_path": str(record_path.resolve()),
        "result_path": result_path_text,
        "log_path": _nonempty(run.get("log_path")) or "Unavailable",
        "config_path": _nonempty(run.get("config_path"), run.get("quality_config_path")) or _nonempty(_dict(_dict(report).get("config")).get("path")) or "Unavailable",
        "config_sha256": _nonempty(run.get("config_sha256"), run.get("quality_config_sha256"), _dict(_dict(report).get("config")).get("sha256")) or "Unavailable",
        "source_speed_path": _nonempty(run.get("source_speed_result_path")) or "Unavailable",
        "source_speed_sha256": _nonempty(run.get("source_speed_result_sha256"), _dict(_dict(report).get("speed_result")).get("path_hash")) or "Unavailable",
        "source_manifest_path": _nonempty(run.get("source_manifest_path"), _dict(_dict(report).get("manifest")).get("path")) or "Unavailable",
        "source_manifest_id": _nonempty(run.get("source_manifest_id"), _dict(_dict(report).get("manifest")).get("manifest_id")) or "Unavailable",
        "source_manifest_sha256": _nonempty(run.get("source_manifest_sha256"), _dict(_dict(report).get("manifest")).get("sha256")) or "Unavailable",
        "parent": family_parent or "Ancestry not recorded; timeline order does not imply parentage.",
        "headline": _headline(kind, report) if report is not None else "Metrics unavailable · report not found or unreadable",
        "report_issue": report_issue or ("Report is unavailable, unreadable, oversized, or has an unsupported schema." if result_path is not None and report is None else None),
        "report": report or {},
        "_report_size_bytes": report_size,
    }


def scan_history(root: str | Path, max_directories: int = MAX_RUN_DIRECTORIES) -> list[dict[str, Any]]:
    """Read newest direct run folders under ``root``, capped to ``max_directories``."""
    root_path = Path(root).expanduser()
    limit = max(0, min(int(max_directories), MAX_RUN_DIRECTORIES))
    try:
        folders = heapq.nlargest(limit, (path for path in root_path.iterdir() if path.is_dir()), key=lambda path: path.name)
    except OSError:
        return []
    snapshots: list[dict[str, Any]] = []
    remaining_bytes = MAX_TOTAL_REPORT_BYTES
    for folder in folders:
        record_path = folder / "run.json"
        run = _read_object(record_path, MAX_RUN_RECORD_BYTES)
        if run is None:
            continue
        snapshot = _snapshot(folder, record_path, run, remaining_bytes)
        if snapshot is not None:
            remaining_bytes = max(0, remaining_bytes - snapshot.pop("_report_size_bytes", 0))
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
        f"Saved family: {snapshot.get('family') or 'Unknown'} · grouping basis: {snapshot.get('family_source', 'Unavailable')}",
        f"Variant label: {snapshot.get('variant', 'Unavailable')}",
        f"Variant label source: {snapshot.get('variant_source', 'Unavailable')}",
        f"Model name: {snapshot.get('model_name', 'Unavailable')} · source: {_dict(snapshot.get('identity_sources')).get('model_name', 'Unavailable')}",
        f"Artifact/file size: {snapshot.get('artifact_size_bytes') if snapshot.get('artifact_size_bytes') is not None else 'Unavailable'} bytes · source: {_dict(snapshot.get('identity_sources')).get('artifact_size', 'Unavailable')}",
        f"Parameter count: {snapshot.get('parameter_count') if snapshot.get('parameter_count') is not None else 'Unavailable'} · source: {_dict(snapshot.get('identity_sources')).get('parameter_count', 'Unavailable')}",
        f"Quantization/format: {snapshot.get('quantization') or 'Unavailable'} · source: {_dict(snapshot.get('identity_sources')).get('quantization', 'Unavailable')}",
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
