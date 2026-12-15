"""Run the local quality smoke suite or score saved pilot responses offline.

Smoke mode sends bounded requests to an explicitly configured loopback endpoint
and checkpoints each outcome. ``score-saved`` reads captured responses, applies
manifest checks, and leaves subjective items pending review without model calls.
The module is independent of Qt; it does not start or stop model services, and
generated code in responses is never executed.

Entry point: ``python -m model_cleaver.tools.benchmarks.quality_evaluator`` / ``mc-quality``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import uuid
from typing import Any

from model_cleaver.tools.shared.output_safety import validate_output_destinations


CONFIG_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 1024 * 1024
MAX_INPUT_BYTES = 16 * 1024 * 1024


def _read_json(path: Path, limit: int, name: str) -> tuple[Any, bytes, Path]:
    resolved = path.expanduser().resolve(strict=False)
    with resolved.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{name} exceeds the {limit // (1024 * 1024)} MiB limit")
    return json.loads(raw.decode("utf-8")), raw, resolved


def _evaluator_version() -> dict[str, Any]:
    try:
        value = package_version("model-cleaver")
        return {"version": value, "version_source": "installed distribution metadata", "version_confidence": "high"}
    except PackageNotFoundError:
        return {"version": None, "version_source": None, "version_confidence": "unknown"}


def _load_config(path: Path) -> tuple[dict[str, Any], bytes, Path]:
    config, raw, resolved = _read_json(path, MAX_CONFIG_BYTES, "config")
    if not isinstance(config, dict) or type(config.get("schema_version")) is not int or config["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise ValueError("config must be an object with integer schema_version 1")
    allowed = {"schema_version", "mode", "manifest_path", "speed_result_path", "endpoint", "model_id", "model_label", "runtime_name", "max_tokens", "timeout_seconds", "run_label", "output_path", "human_output"}
    extra = sorted(set(config) - allowed)
    if extra:
        raise ValueError(f"unknown config field(s): {', '.join(extra)}")
    if config.get("output_path") is not None and (not isinstance(config["output_path"], str) or not config["output_path"]):
        raise ValueError("config.output_path must be a non-empty string")
    if config.get("human_output") is not None and type(config["human_output"]) is not bool:
        raise ValueError("config.human_output must be boolean")
    mode = config.get("mode", "score-saved")
    if mode not in {"score-saved", "smoke"}:
        raise ValueError("config.mode must be 'score-saved' or 'smoke'")
    config["mode"] = mode
    if mode == "score-saved":
        for key in ("manifest_path", "speed_result_path"):
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError(f"score-saved mode requires {key}")
    else:
        for key in ("endpoint", "model_id"):
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError(f"smoke mode requires {key}")
        parsed = urlparse(config["endpoint"])
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or not parsed.port or parsed.username or parsed.password:
            raise ValueError("smoke mode endpoint must be an explicit HTTP loopback URL with a port")
        if not isinstance(config.get("model_label", config["model_id"]), str):
            raise ValueError("model_label must be a string")
        if config.get("runtime_name") is not None and not isinstance(config["runtime_name"], str):
            raise ValueError("runtime_name must be a string")
        if config.get("run_label") is not None and not isinstance(config["run_label"], str):
            raise ValueError("run_label must be a string")
        if type(config.get("max_tokens", 1024)) is not int or not 1 <= config.get("max_tokens", 1024) <= 8192:
            raise ValueError("max_tokens must be an integer from 1 to 8192")
        if type(config.get("timeout_seconds", 900)) not in (int, float) or not 1 <= config.get("timeout_seconds", 900) <= 1800:
            raise ValueError("timeout_seconds must be from 1 to 1800")
    for field in ("manifest_path", "speed_result_path", "output_path"):
        if config.get(field):
            target = Path(config[field]).expanduser()
            if not target.is_absolute():
                target = resolved.parent / target
            config[field] = str(target.resolve(strict=False))
    return config, raw, resolved


def _exact_integer(answer: str, expected: Any) -> list[dict[str, Any]]:
    match = re.fullmatch(r"\s*([+-]?\d+)\s*", answer)
    parsed = int(match.group(1)) if match else None
    return [{"name": "response is exactly the expected integer", "passed": type(expected) is int and parsed == expected, "observed": parsed, "expected": expected}]


def _exact_text(answer: str, expected: Any) -> list[dict[str, Any]]:
    observed = answer.strip()
    return [{"name": "trimmed response equals expected text", "passed": isinstance(expected, str) and observed == expected, "observed": observed, "expected": expected}]


def _exact_choice(answer: str, expected: Any) -> list[dict[str, Any]]:
    observed = answer.strip().casefold()
    target = expected.casefold() if isinstance(expected, str) else None
    return [{"name": "response equals expected choice", "passed": observed == target, "observed": observed, "expected": target}]


def _json_object(answer: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _json_exact_object(answer: str, expected: Any) -> list[dict[str, Any]]:
    observed = _json_object(answer)
    passed = isinstance(expected, dict) and observed is not None and set(observed) == set(expected)
    if passed:
        passed = all(type(observed[key]) is type(expected[key]) and observed[key] == expected[key] for key in expected)
    return [{"name": "response is exactly the expected JSON object", "passed": bool(passed), "observed": observed, "expected": expected}]


def _exact_bullet_list(answer: str, expected: Any) -> list[dict[str, Any]]:
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    observed = []
    valid_format = True
    for line in lines:
        match = re.fullmatch(r"-\s+([A-Za-z]+)", line)
        if not match:
            valid_format = False
            break
        observed.append(match.group(1))
    passed = valid_format and isinstance(expected, list) and observed == expected
    return [{"name": "exact ordered bullet list with one word per line", "passed": bool(passed), "observed": observed if valid_format else None, "expected": expected}]


def _score(item: dict[str, Any], answer: str) -> dict[str, Any]:
    scoring = item.get("scoring")
    if not isinstance(scoring, dict):
        return {"status": "unscorable", "score": None, "reason": "Manifest scorer definition is missing or malformed.", "automated_score": None}
    mode = scoring.get("mode")
    if mode == "manual_review":
        reason = _manual_rubric_issue(scoring)
        if reason:
            return {"status": "unscorable", "score": None, "reason": reason, "automated_score": None}
        return {
            "status": "pending_manual_review",
            "score": None,
            "rubric": {"scale": scoring.get("scale"), "criteria": scoring.get("criteria", []), "critical_errors": scoring.get("critical_errors", [])},
            "automated_score": None,
        }
    checker = scoring.get("checker")
    expected = scoring.get("expected")
    functions = {
        "exact_integer": _exact_integer,
        "exact_text": _exact_text,
        "exact_choice": _exact_choice,
        "json_exact_object": _json_exact_object,
        "exact_bullet_list": _exact_bullet_list,
    }
    if mode != "deterministic" or checker not in functions:
        return {"status": "unscorable", "score": None, "checker": checker, "reason": "Unsupported scorer definition; no automated score was produced.", "automated_score": None}
    reason = _deterministic_scorer_issue(scoring)
    if reason:
        return {"status": "unscorable", "score": None, "checker": checker, "reason": reason, "automated_score": None}
    checks = functions[checker](answer, expected)
    passed = all(check.get("passed") for check in checks)
    return {
        "status": "scored",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "checker": checker,
        "checks": checks,
        "automated_score": True,
    }


def _manual_rubric_issue(scoring: dict[str, Any]) -> str | None:
    scale = scoring.get("scale")
    criteria = scoring.get("criteria")
    critical = scoring.get("critical_errors", [])
    if not isinstance(scale, dict) or type(scale.get("min")) is not int or type(scale.get("max")) is not int or scale["min"] >= scale["max"]:
        return "Manual-review rubric has an invalid score scale."
    if not isinstance(criteria, list) or not criteria or any(not isinstance(value, str) or not value.strip() for value in criteria):
        return "Manual-review rubric has missing or malformed criteria."
    if not isinstance(critical, list) or any(not isinstance(value, str) for value in critical):
        return "Manual-review rubric has malformed critical-error guidance."
    return None


def _deterministic_scorer_issue(scoring: dict[str, Any]) -> str | None:
    expected = scoring.get("expected")
    types = {
        "exact_integer": lambda value: type(value) is int,
        "exact_text": lambda value: isinstance(value, str),
        "exact_choice": lambda value: isinstance(value, str),
        "json_exact_object": lambda value: isinstance(value, dict),
        "exact_bullet_list": lambda value: isinstance(value, list) and all(isinstance(item, str) for item in value),
    }
    checker = scoring.get("checker")
    if checker not in types:
        return "Unsupported scorer definition; no automated score was produced."
    if "expected" not in scoring or not types[checker](expected):
        return f"Scorer {checker!r} has a missing or malformed expected value."
    return None


def _validate_manifest(manifest: Any) -> list[dict[str, Any]]:
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("manifest must be an object with integer schema_version 1")
    if not isinstance(manifest.get("manifest_id"), str) or not manifest["manifest_id"].strip():
        raise ValueError("manifest must include a non-empty manifest_id")
    items = manifest.get("items")
    if not isinstance(items, list) or len(items) != 10:
        raise ValueError("pilot manifest must contain exactly 10 item objects")
    ids: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"manifest item {index} must be an object")
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"manifest item {index} must have a non-empty string ID")
        if not isinstance(item.get("user_prompt"), str) or not item["user_prompt"].strip():
            raise ValueError(f"manifest item {item_id!r} must have a non-empty user_prompt")
        if not isinstance(item.get("scoring"), dict):
            raise ValueError(f"manifest item {item_id!r} must have a scorer object")
        if not isinstance(item["scoring"].get("mode"), str):
            raise ValueError(f"manifest item {item_id!r} scorer mode must be a string")
        ids.append(item_id)
    if len(set(ids)) != len(ids):
        raise ValueError("pilot manifest item IDs must be unique")
    return items


def _validate_speed_identity(
    speed: Any, manifest: dict[str, Any], manifest_hash: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    if not _is_sha256(manifest_hash):
        raise ValueError("supplied manifest digest is malformed")
    if not isinstance(speed, dict) or type(speed.get("schema_version")) is not int or speed.get("schema_version") != 1 or speed.get("result_schema") != {"name": "model_cleaver.speed_result", "version": 1}:
        raise ValueError("speed input must use model_cleaver.speed_result schema version 1")
    try:
        uuid.UUID(speed.get("run_id", ""))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("source Speed run ID is missing or invalid") from exc
    if speed.get("status") not in {"completed", "partial_failed"}:
        raise ValueError(f"source Speed run status {speed.get('status')!r} is not eligible for saved-answer scoring")
    execution = speed.get("execution")
    selection = speed.get("selection")
    runtime = speed.get("runtime")
    if not isinstance(execution, dict) or execution.get("mode") != "endpoint":
        raise ValueError("source must be a Speed endpoint capture")
    if not isinstance(selection, dict) or not isinstance(selection.get("runtime_model_id"), str) or not selection["runtime_model_id"].strip():
        raise ValueError("source Speed report lacks an exact runtime model ID")
    if not isinstance(runtime, dict) or any(not isinstance(runtime.get(field), str) or not runtime[field].strip() for field in ("name", "protocol", "endpoint")):
        raise ValueError("source Speed report lacks exact runtime identity")
    for edge in ("identity_start", "identity_end"):
        identity = runtime.get(edge)
        if not isinstance(identity, dict) or identity.get("status") != "ready" or identity.get("exact_id_match") is not True or identity.get("expected_model_id") != selection["runtime_model_id"]:
            raise ValueError(f"source Speed {edge} does not verify the selected exact model ID")
    if speed.get("status") == "identity_changed":
        raise ValueError("source Speed run changed model identity; its answers are ineligible for same-model scoring")
    if speed.get("status") != "partial_failed" and runtime["identity_start"].get("version") and runtime["identity_end"].get("version") and runtime["identity_start"]["version"] != runtime["identity_end"]["version"]:
        raise ValueError("source Speed runtime version changed during the capture")

    manifest_ref = speed.get("manifest")
    if not isinstance(manifest_ref, dict):
        raise ValueError("source Speed report has no manifest identity")
    if manifest_ref.get("manifest_id") != manifest.get("manifest_id") or type(manifest_ref.get("schema_version")) is not int or manifest_ref.get("schema_version") != manifest["schema_version"]:
        raise ValueError("source Speed manifest ID/schema does not match the supplied manifest")
    if manifest_ref.get("sha256") != manifest_hash:
        raise ValueError("source Speed manifest hash does not match the supplied manifest bytes")

    config = speed.get("config")
    if not isinstance(config, dict) or not isinstance(config.get("path"), str) or not config["path"].strip() or not _is_sha256(config.get("sha256")):
        raise ValueError("source Speed config path/digest identity is missing or malformed")
    config_path = Path(config["path"]).expanduser()
    config_validation = "unavailable"
    try:
        with config_path.open("rb") as stream:
            raw = stream.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ValueError("source Speed config exceeds the validation limit")
        if hashlib.sha256(raw).hexdigest() != config["sha256"]:
            raise ValueError("source Speed config file no longer matches its recorded digest")
        config_validation = "verified"
    except OSError as exc:
        if isinstance(exc, FileNotFoundError):
            config_validation = "file unavailable; report path/digest retained"
        else:
            raise ValueError("source Speed config could not be revalidated") from exc

    capture = speed.get("response_capture")
    if not isinstance(capture, dict) or not isinstance(capture.get("records"), list):
        raise ValueError("source Speed response_capture.records must be a list")
    if capture.get("status") != speed.get("status"):
        raise ValueError("source Speed and response-capture dispositions do not match")
    warmup = capture.get("warmup")
    if not isinstance(warmup, dict) or warmup.get("status") != "completed":
        raise ValueError("source Speed excluded warm-up did not complete; answers are not eligible")
    return selection, runtime, config_validation


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _response_records(speed: dict[str, Any], manifest_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    section = speed.get("response_capture")
    records = section["records"]
    expected = {item["id"]: item for item in manifest_items}
    result: dict[str, dict[str, Any]] = {}
    observed_order: list[str] = []
    allowed_statuses = {"completed", "failed", "interrupted", "not_run"}
    allowed_outcomes = {"completed", "capped", "failed", "interrupted", "not_run"}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"source Speed response record {index} must be an object")
        item_id = record.get("item_id")
        alias_id = record.get("id")
        if item_id is None:
            item_id = alias_id
        elif alias_id is not None and alias_id != item_id:
            raise ValueError(f"source Speed response record {index} has conflicting item_id/id values")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"source Speed response record {index} has no valid item ID")
        if item_id not in expected:
            raise ValueError(f"source Speed response contains unknown item ID {item_id!r}")
        if item_id in result:
            raise ValueError(f"source Speed response contains duplicate item ID {item_id!r}")
        observed_order.append(item_id)
        if not isinstance(record.get("prompt"), str) or record["prompt"] != expected[item_id]["user_prompt"]:
            raise ValueError(f"source Speed prompt for {item_id!r} does not match the manifest")
        status = record.get("status")
        if not isinstance(status, str) or status not in allowed_statuses:
            raise ValueError(f"source Speed response {item_id!r} has an unsupported status")
        outcome = record.get("outcome", status)
        if not isinstance(outcome, str) or outcome not in allowed_outcomes:
            raise ValueError(f"source Speed response {item_id!r} has an unsupported outcome")
        response = record.get("response")
        answer = record.get("response_text")
        if answer is None and isinstance(response, dict):
            answer = response.get("text")
        elif isinstance(response, dict) and "text" in response and answer != response.get("text"):
            raise ValueError(f"source Speed response text aliases disagree for {item_id!r}")
        if answer is not None and not isinstance(answer, str):
            raise ValueError(f"source Speed response text for {item_id!r} must be a string")
        recorded_hash = record.get("response_sha256")
        if status == "completed" and outcome == "completed" and recorded_hash is None:
            raise ValueError(f"source Speed response hash is required for completed answer {item_id!r}")
        if recorded_hash is not None:
            if not _is_sha256(recorded_hash) or not isinstance(answer, str) or hashlib.sha256(answer.encode("utf-8")).hexdigest() != recorded_hash.lower():
                raise ValueError(f"source Speed response hash does not match answer {item_id!r}")
        if status == "completed" and outcome not in {"completed", "capped"}:
            raise ValueError(f"source Speed response {item_id!r} has inconsistent status/outcome")
        if status != "completed" and outcome == "completed":
            raise ValueError(f"source Speed response {item_id!r} has inconsistent status/outcome")
        result[item_id] = {**record, "response_text": answer, "outcome": outcome}
    positions_by_id = {item["id"]: index for index, item in enumerate(manifest_items)}
    positions = [positions_by_id[item_id] for item_id in observed_order]
    if positions != sorted(positions):
        raise ValueError("source Speed response records are not in manifest order")
    return result


def _write_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def evaluate_saved_responses(
    manifest: dict[str, Any], manifest_hash: str, speed: dict[str, Any], speed_hash: str,
    config_path: str, config_hash: str, output_path: str, manifest_path: str | None = None,
) -> dict[str, Any]:
    if not _is_sha256(manifest_hash) or not _is_sha256(speed_hash) or not _is_sha256(config_hash):
        raise ValueError("manifest, source Speed, and scorer config digests must be SHA-256 hex values")
    if not isinstance(config_path, str) or not config_path or not isinstance(output_path, str) or not output_path:
        raise ValueError("scorer config and output paths must be non-empty strings")
    manifest_items = _validate_manifest(manifest)
    selection, runtime, source_config_validation = _validate_speed_identity(speed, manifest, manifest_hash)
    response_map = _response_records(speed, manifest_items)
    scored_items = []
    for item in manifest_items:
        record = response_map.get(item["id"])
        response_text = record.get("response_text") if record else None
        if record is None:
            score = {"status": "not_captured", "score": None, "reason": "No saved response for this manifest item.", "automated_score": None}
        elif record.get("status") != "completed":
            score = {"status": "unscorable", "score": None, "reason": f"The saved response was {record.get('status')!r} and was not complete.", "automated_score": None}
        elif record.get("outcome") == "capped":
            score = {"status": "unscorable", "score": None, "reason": "The saved response was capped by its generation limit.", "automated_score": None}
        elif not isinstance(response_text, str) or not response_text.strip():
            score = {"status": "unscorable", "score": None, "reason": "The saved speed result has no non-empty completed response text.", "automated_score": None}
        else:
            score = _score(item, response_text)
        scored_items.append({
            "id": item["id"],
            "family": item.get("family"),
            "response_text": response_text,
            "speed_record_status": record.get("status") if record else None,
            "timing_reference": {key: record.get(key) for key in ("timing", "usage", "runtime_timings", "outcome") if record and key in record},
            "scoring": score,
        })
    counts = {
        "scheduled": len(scored_items),
        "scored": sum(item["scoring"]["status"] == "scored" for item in scored_items),
        "passed": sum(item["scoring"].get("passed") is True for item in scored_items),
        "failed": sum(item["scoring"].get("passed") is False for item in scored_items),
        "pending_manual_review": sum(item["scoring"]["status"] == "pending_manual_review" for item in scored_items),
        "not_captured": sum(item["scoring"]["status"] == "not_captured" for item in scored_items),
        "unscorable": sum(item["scoring"]["status"] == "unscorable" for item in scored_items),
    }
    family_summary = {}
    for item in scored_items:
        family = item.get("family") or "unspecified"
        summary = family_summary.setdefault(family, {"scheduled": 0, "scored": 0, "passed": 0, "failed": 0, "pending_manual_review": 0, "not_captured": 0, "unscorable": 0})
        summary["scheduled"] += 1
        status = item["scoring"]["status"]
        if status in summary:
            summary[status] += 1
        if status == "scored":
            summary["passed" if item["scoring"].get("passed") else "failed"] += 1
    if counts["not_captured"] or counts["unscorable"]:
        status = "partial_missing_responses"
    elif counts["pending_manual_review"]:
        status = "needs_manual_review"
    else:
        status = "completed"
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.quality_result", "version": RESULT_SCHEMA_VERSION},
        "run_id": str(uuid.uuid4()),
        "status": status,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "evaluator": {"name": "model_cleaver.quality_evaluator", **_evaluator_version()},
        "manifest": {"manifest_id": manifest.get("manifest_id"), "schema_version": manifest.get("schema_version"), "path": manifest_path, "sha256": manifest_hash},
        "speed_result": {
            "run_id": speed.get("run_id"), "path_hash": speed_hash, "result_schema": speed.get("result_schema"),
            "selection": selection, "runtime": runtime,
            "config": {"path": speed["config"]["path"], "sha256": speed["config"]["sha256"], "file_validation": source_config_validation},
        },
        "config": {"schema_version": CONFIG_SCHEMA_VERSION, "path": config_path, "sha256": config_hash},
        "counts": counts,
        "family_summary": family_summary,
        "items": scored_items,
        "execution": {"result_path": output_path, "model_requests_made": 0, "response_source": "saved speed_result.response_capture"},
        "limitations": [
            "This evaluator scores saved answers only and makes no model requests.",
            "Manual-review items remain pending until a reviewer supplies a score.",
            "An absent response is not scored as an incorrect answer.",
        ],
    }
    _validate_quality_result(result, manifest_items, manifest_hash, speed, speed_hash, response_map, config_path, config_hash, output_path, source_config_validation, manifest_path)
    return result


def _validate_quality_result(
    result: Any, manifest_items: list[dict[str, Any]], manifest_hash: str, speed: dict[str, Any], speed_hash: str,
    response_map: dict[str, dict[str, Any]], config_path: str, config_hash: str, output_path: str, source_config_validation: str,
    manifest_path: str | None = None,
) -> None:
    """Reject malformed scorer output before any aggregate is reported or saved."""
    if not isinstance(result, dict) or type(result.get("schema_version")) is not int or result.get("schema_version") != RESULT_SCHEMA_VERSION or result.get("result_schema") != {"name": "model_cleaver.quality_result", "version": RESULT_SCHEMA_VERSION}:
        raise ValueError("scorer produced an unsupported result schema")
    try:
        uuid.UUID(result.get("run_id", ""))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("scorer result run ID is missing or invalid") from exc
    manifest_ref = result.get("manifest")
    if not isinstance(manifest_ref, dict) or manifest_ref.get("manifest_id") != speed["manifest"]["manifest_id"] or manifest_ref.get("schema_version") != speed["manifest"]["schema_version"] or manifest_ref.get("sha256") != manifest_hash or (manifest_path is not None and manifest_ref.get("path") != manifest_path):
        raise ValueError("scorer result manifest identity does not match the source")
    speed_ref = result.get("speed_result")
    if not isinstance(speed_ref, dict) or speed_ref.get("run_id") != speed.get("run_id") or speed_ref.get("path_hash") != speed_hash or speed_ref.get("result_schema") != speed.get("result_schema") or speed_ref.get("selection") != speed.get("selection") or speed_ref.get("runtime") != speed.get("runtime"):
        raise ValueError("scorer result source Speed identity/hash does not match the selected run")
    if speed_ref.get("config") != {"path": speed["config"]["path"], "sha256": speed["config"]["sha256"], "file_validation": source_config_validation}:
        raise ValueError("scorer result source Speed config identity is missing or mismatched")
    if result.get("config") != {"schema_version": CONFIG_SCHEMA_VERSION, "path": config_path, "sha256": config_hash}:
        raise ValueError("scorer result config identity is missing or mismatched")
    execution = result.get("execution")
    if not isinstance(execution, dict) or execution.get("result_path") != output_path or execution.get("model_requests_made") != 0 or execution.get("response_source") != "saved speed_result.response_capture":
        raise ValueError("scorer result execution provenance is invalid")

    expected_ids = [item["id"] for item in manifest_items]
    output_items = result.get("items")
    if not isinstance(output_items, list) or any(not isinstance(item, dict) for item in output_items):
        raise ValueError("scorer result items must be an object list")
    output_ids = [item.get("id") for item in output_items]
    if output_ids != expected_ids or len(set(output_ids)) != len(expected_ids):
        raise ValueError("scorer result item IDs/order do not exactly match the manifest")
    bucket_names = ("scored", "passed", "failed", "pending_manual_review", "not_captured", "unscorable")
    totals = {key: 0 for key in bucket_names}
    family_summary: dict[str, dict[str, int]] = {}
    for item, manifest_item in zip(output_items, manifest_items):
        item_id = manifest_item["id"]
        record = response_map.get(item_id)
        expected_text = record.get("response_text") if record else None
        if item.get("family") != manifest_item.get("family") or item.get("response_text") != expected_text or item.get("speed_record_status") != (record.get("status") if record else None):
            raise ValueError(f"scorer answer provenance does not match source record {item_id!r}")
        scoring = item.get("scoring")
        if not isinstance(scoring, dict):
            raise ValueError(f"scorer result for {item_id!r} lacks a scoring object")
        state = scoring.get("status")
        if not isinstance(state, str) or state not in {"scored", "pending_manual_review", "not_captured", "unscorable"}:
            raise ValueError(f"scorer result for {item_id!r} has an unknown scoring status")
        if state == "scored":
            if not isinstance(record, dict) or record.get("status") != "completed" or record.get("outcome") != "completed" or not isinstance(expected_text, str) or not expected_text.strip():
                raise ValueError(f"scorer accepted incomplete answer evidence for {item_id!r}")
            expected_score = _score(manifest_item, expected_text)
            if scoring != expected_score:
                raise ValueError(f"scorer output for {item_id!r} does not match its configured scorer")
            if type(scoring.get("passed")) is not bool or type(scoring.get("score")) not in (int, float) or scoring["score"] != (1.0 if scoring["passed"] else 0.0):
                raise ValueError(f"scorer output for {item_id!r} has malformed score fields")
            checks = scoring.get("checks")
            if scoring.get("checker") != manifest_item["scoring"].get("checker") or not isinstance(checks, list) or not checks or any(not isinstance(check, dict) or not isinstance(check.get("name"), str) or type(check.get("passed")) is not bool for check in checks):
                raise ValueError(f"scorer output for {item_id!r} has malformed or mismatched checks")
            if all(check["passed"] for check in checks) != scoring["passed"]:
                raise ValueError(f"scorer checks for {item_id!r} disagree with its aggregate pass/fail")
            totals["scored"] += 1
            totals["passed" if scoring["passed"] else "failed"] += 1
        elif state == "pending_manual_review":
            rubric = scoring.get("rubric")
            rubric_expected = manifest_item["scoring"]
            if not isinstance(record, dict) or record.get("status") != "completed" or record.get("outcome") != "completed" or not isinstance(expected_text, str) or not expected_text.strip() or manifest_item["scoring"].get("mode") != "manual_review" or scoring.get("score") is not None or not isinstance(rubric, dict) or rubric.get("scale") != rubric_expected.get("scale") or rubric.get("criteria") != rubric_expected.get("criteria") or rubric.get("critical_errors") != rubric_expected.get("critical_errors", []):
                raise ValueError(f"scorer result for {item_id!r} has invalid manual-review disposition")
            totals[state] += 1
        elif state == "not_captured":
            if record is not None or scoring.get("score") is not None or not isinstance(scoring.get("reason"), str) or not scoring["reason"].strip():
                raise ValueError(f"scorer marked captured evidence {item_id!r} as not captured")
            totals[state] += 1
        else:
            if record is None or scoring.get("score") is not None or not isinstance(scoring.get("reason"), str) or not scoring["reason"].strip():
                raise ValueError(f"scorer marked item {item_id!r} unscorable without a clear unresolved reason")
            totals[state] += 1
        family = manifest_item.get("family") or "unspecified"
        group = family_summary.setdefault(family, {"scheduled": 0, **{key: 0 for key in totals}})
        group["scheduled"] += 1
        if state == "scored":
            group["scored"] += 1
            group["passed" if scoring["passed"] else "failed"] += 1
        else:
            group[state] += 1

    totals["scheduled"] = len(manifest_items)
    counts = result.get("counts")
    count_keys = ("scheduled", *bucket_names)
    if not isinstance(counts, dict) or any(type(counts.get(key)) is not int or counts[key] != totals[key] for key in count_keys):
        raise ValueError("scorer aggregate counts do not match per-item outcomes")
    if result.get("family_summary") != family_summary:
        raise ValueError("scorer family aggregates do not match per-item outcomes")
    expected_status = "partial_missing_responses" if totals["not_captured"] or totals["unscorable"] else "needs_manual_review" if totals["pending_manual_review"] else "completed"
    if result.get("status") != expected_status:
        raise ValueError("scorer result status does not match per-item dispositions")


def _summary(result: dict[str, Any]) -> str:
    counts = result["counts"]
    return "\n".join([
        f"Quality pilot · {result['manifest'].get('manifest_id')}",
        f"Status: {result['status']} · passed {counts['passed']}/{counts['scored']} scored · manual review {counts['pending_manual_review']} · missing {counts['not_captured'] + counts['unscorable']}",
        f"Speed run: {result['speed_result'].get('run_id') or 'identity unavailable'}",
        f"Result JSON: {result['execution']['result_path']}",
    ])


def _smoke_summary(result: dict[str, Any]) -> str:
    counts = result["counts"]
    return "\n".join([
        f"Quality smoke · {result['model'].get('label')}",
        f"Status: {result['status']} · passed {counts['passed']}/{counts['scored']} scored · manual review {counts['pending_manual_review']} · not run {counts['not_run']}",
        f"Model ID: {result['model'].get('model_id')} · runtime: {result['runtime'].get('name')}",
        f"Result JSON: {result['execution']['result_path']}",
    ])


def _smoke_score(task_id: str, answer: str) -> dict[str, Any]:
    """Apply the maintained five-task smoke checks; generated code is never run."""
    checks: list[dict[str, Any]] = []
    parsed = _json_object(answer)
    if task_id == "arithmetic_exact":
        checks = [
            {"name": "valid JSON object", "passed": parsed is not None},
            {"name": "answer is integer 517", "passed": parsed is not None and type(parsed.get("answer")) is int and parsed["answer"] == 517},
        ]
    elif task_id == "instruction_following":
        lines = answer.splitlines()
        checks = [
            {"name": "exactly three nonempty lines", "passed": len(lines) == 3 and all(line.strip() for line in lines)},
            {"name": "exact lines ALPHA, 42, DONE", "passed": lines == ["ALPHA", "42", "DONE"]},
        ]
    elif task_id == "reading_recall":
        checks = [
            {"name": "valid JSON object", "passed": parsed is not None},
            {"name": "day is Sunday", "passed": parsed is not None and parsed.get("day") == "Sunday"},
            {"name": "time is 8:30 pm", "passed": parsed is not None and parsed.get("time") == "8:30 pm"},
            {"name": "ticket_color is red", "passed": parsed is not None and parsed.get("ticket_color") == "red"},
            {"name": "reason mentions roof repairs and one more day", "passed": parsed is not None and "roof repair" in str(parsed.get("reason", "")).lower() and "one more day" in str(parsed.get("reason", "")).lower()},
        ]
    elif task_id == "multi_step_reasoning":
        checks = [
            {"name": "valid JSON object", "passed": parsed is not None},
            {"name": "per_kit is integer 19", "passed": parsed is not None and type(parsed.get("per_kit")) is int and parsed["per_kit"] == 19},
            {"name": "leftover is integer 2", "passed": parsed is not None and type(parsed.get("leftover")) is int and parsed["leftover"] == 2},
        ]
    elif task_id == "code_generation":
        return {"status": "pending_manual_review", "score": None, "checks": [], "reason": "Code is retained for human review and is never executed."}
    else:
        return {"status": "unsupported_scorer", "score": None, "checks": []}
    passed = sum(check["passed"] is True for check in checks)
    return {"status": "scored", "passed": passed == len(checks), "score": passed / len(checks) if checks else None, "passed_checks": passed, "total_checks": len(checks), "checks": checks}


def _smoke_manifest() -> tuple[dict[str, Any], bytes]:
    path = Path(__file__).parent / "data" / "inkling_smoke_v1.json"
    raw = path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("tasks"), list) or len(manifest["tasks"]) != 5:
        raise ValueError("packaged Inkling smoke manifest is invalid")
    return manifest, raw


def _run_smoke(config: dict[str, Any], config_bytes: bytes, config_path: Path, output_path: Path) -> tuple[dict[str, Any], int]:
    manifest, manifest_bytes = _smoke_manifest()
    run_id = str(uuid.uuid4())
    started_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    run_config = {key: config.get(key) for key in ("endpoint", "model_id", "model_label", "max_tokens", "timeout_seconds")}
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.quality_result", "version": RESULT_SCHEMA_VERSION},
        "run_id": run_id,
        "status": "running",
        "generated_utc": started_utc,
        "evaluator": {"name": "model_cleaver.quality_evaluator", **_evaluator_version()},
        "manifest": {"manifest_id": manifest["suite"], "schema_version": 1, "sha256": hashlib.sha256(manifest_bytes).hexdigest(), "source": "packaged Inkling smoke suite"},
        "scorer": {"name": "inkling-smoke-scorer", "version": "1", "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "model": {"label": config.get("model_label", config["model_id"]), "model_id": config["model_id"], "source": "user-configured; served identity not independently verified"},
        "runtime": {"name": config.get("runtime_name", "OpenAI-compatible local endpoint"), "endpoint": config["endpoint"], "version": None, "version_source": None},
        "config": {"schema_version": CONFIG_SCHEMA_VERSION, "path": str(config_path), "sha256": hashlib.sha256(config_bytes).hexdigest(), "effective": run_config, "run_label": config.get("run_label")},
        "counts": {"scheduled": len(manifest["tasks"]), "completed": 0, "scored": 0, "passed": 0, "failed": 0, "pending_manual_review": 0, "capped": 0, "not_run": 0},
        "items": [],
        "execution": {"result_path": str(output_path), "model_requests_made": 0, "service_lifecycle_actions": "none; endpoint requests only"},
        "limitations": ["Endpoint model identity is the configured ID; the endpoint may not verify a revision.", "Code generation remains pending manual review and generated code is never executed."],
    }
    def checkpoint() -> None:
        result["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        _write_atomic(output_path, result)

    checkpoint()
    exit_code = 0
    for index, task in enumerate(manifest["tasks"]):
        item_status = "failed"
        body = {"model": config["model_id"], "messages": [{"role": "user", "content": task["user"]}], "temperature": manifest.get("temperature", 0), "max_tokens": config.get("max_tokens", 1024), "stream": False}
        request = Request(config["endpoint"], data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        started = time.monotonic()
        try:
            with urlopen(request, timeout=config.get("timeout_seconds", 900)) as response:
                payload_raw = response.read(4 * 1024 * 1024 + 1)
            if len(payload_raw) > 4 * 1024 * 1024:
                raise ValueError("endpoint response exceeded 4 MiB")
            payload = json.loads(payload_raw.decode("utf-8"))
            choice = payload["choices"][0]
            message = choice["message"]
            answer = message.get("content")
            if not isinstance(answer, str):
                raise ValueError("endpoint response did not contain text content")
            finish_reason = choice.get("finish_reason")
            item = {"id": task["id"], "prompt": task["user"], "response_text": answer, "raw_message": message, "finish_reason": finish_reason, "outcome": "capped" if finish_reason == "length" else "completed", "usage": payload.get("usage"), "elapsed_seconds": time.monotonic() - started, "scoring": _smoke_score(task["id"], answer)}
            result["execution"]["model_requests_made"] += 1
            result["items"].append(item)
            status = item["scoring"]["status"]
            item_status = item["outcome"] if item["outcome"] == "capped" else status
            result["counts"]["completed"] += 1
            if item["outcome"] == "capped":
                result["counts"]["capped"] += 1
            if status == "scored":
                result["counts"]["scored"] += 1
                result["counts"]["passed" if item["scoring"].get("passed") else "failed"] += 1
            elif status == "pending_manual_review":
                result["counts"]["pending_manual_review"] += 1
        except KeyboardInterrupt:
            exit_code = 130
            item_status = "interrupted"
            result["items"].append({"id": task["id"], "prompt": task["user"], "status": "interrupted", "error": "KeyboardInterrupt"})
            result["execution"]["model_requests_made"] += 1
            for pending in manifest["tasks"][index + 1:]:
                result["items"].append({"id": pending["id"], "status": "not_run", "reason": "Interrupted before request."})
                result["counts"]["not_run"] += 1
            result["status"] = "interrupted"
        except (URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            exit_code = 3
            item_status = "failed"
            result["counts"]["failed"] += 1
            result["items"].append({"id": task["id"], "prompt": task["user"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            result["execution"]["model_requests_made"] += 1
            for pending in manifest["tasks"][index + 1:]:
                result["items"].append({"id": pending["id"], "status": "not_run", "reason": "Earlier request failed."})
                result["counts"]["not_run"] += 1
            result["status"] = "partial_failed"
        checkpoint()
        print(json.dumps({"run_id": run_id, "sequence": index + 1, "phase": "quality_smoke", "item_id": task["id"], "completed": result["counts"]["completed"], "total": len(manifest["tasks"]), "status": item_status}), file=sys.stderr, flush=True)
        if exit_code != 0:
            break
    if exit_code == 0:
        result["status"] = "completed_with_caps" if result["counts"]["capped"] else "completed"
    result["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    checkpoint()
    return result, exit_code


def main(argv: list[str] | None = None) -> int:
    # GUI cancellation uses SIGTERM. Convert it to checkpoint-aware Ctrl-C
    # handling in smoke mode and a clean exit in offline scoring.
    if hasattr(signal, "SIGTERM"):
        def cancel_on_sigterm(_signum, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, cancel_on_sigterm)
    parser = argparse.ArgumentParser(prog="mc-quality", description="Run the local five-task smoke suite or score saved pilot responses offline.", epilog="Exit codes: 0=completed report; 2=invalid config/input; 3=endpoint/evaluation failure with partial report; 4=result write failure; 5=written report with unresolved review when required; 130=interrupted with checkpoint.")
    parser.add_argument("--config", required=True, type=Path, help="Version 1 JSON setup file")
    parser.add_argument("--output", type=Path, help="Override result JSON path")
    parser.add_argument("--json", action="store_true", help="Also print result JSON to stdout")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary; still write JSON result")
    parser.add_argument("--require-reviewed", action="store_true", help="Return 5 if any responses are missing or manual review is pending")
    args = parser.parse_args(argv)
    if args.json and args.quiet:
        parser.error("--json and --quiet cannot be used together")
    try:
        config, config_bytes, config_path = _load_config(args.config)
        output_path = args.output.expanduser().resolve(strict=False) if args.output else (
            Path(config["output_path"]) if config.get("output_path") else
            Path.cwd() / f"mc-quality-result-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        )
        if config["mode"] == "smoke":
            try:
                validate_output_destinations(
                    [("result/checkpoint JSON", output_path)],
                    [
                        ("config", config_path),
                        ("packaged smoke manifest", Path(__file__).parent / "data" / "inkling_smoke_v1.json"),
                    ],
                )
            except ValueError as exc:
                print(f"mc-quality: unsafe output path: {exc}", file=sys.stderr)
                return 2
            try:
                result, exit_code = _run_smoke(config, config_bytes, config_path, output_path)
            except OSError as exc:
                print(f"mc-quality: result/checkpoint write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 4
            except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
                print(f"mc-quality: smoke setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
            elif not args.quiet and config.get("human_output", True):
                print(_smoke_summary(result))
            if exit_code != 0:
                print(f"mc-quality: {result['status']}; partial report saved at {output_path}", file=sys.stderr)
                return exit_code
            if args.require_reviewed and (result["counts"]["pending_manual_review"] or result["counts"]["not_run"]):
                return 5
            return 0
        manifest, manifest_bytes, manifest_path = _read_json(Path(config["manifest_path"]), MAX_INPUT_BYTES, "manifest")
        speed, speed_bytes, speed_path = _read_json(Path(config["speed_result_path"]), MAX_INPUT_BYTES, "speed result")
        _validate_manifest(manifest)
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        _validate_speed_identity(speed, manifest, manifest_hash)
        _response_records(speed, manifest["items"])
        selected_artifact = speed.get("selection", {})
        selected_artifact = selected_artifact if isinstance(selected_artifact, dict) else {}
        artifact_path = next((selected_artifact.get(key) for key in (
            "requested_artifact_path", "artifact_path", "path", "model_path",
        ) if isinstance(selected_artifact.get(key), str) and selected_artifact.get(key)), None)
        inputs: list[tuple[str, str | Path | None]] = [
            ("config", config_path),
            ("pilot manifest", manifest_path),
            ("source speed result JSON", speed_path),
        ]
        if artifact_path:
            inputs.append(("selected model artifact", artifact_path))
        validate_output_destinations([("result JSON", output_path)], inputs)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
        unsafe_output = isinstance(exc, ValueError) and (
            str(exc).startswith("unsafe output path") or str(exc).startswith("cannot safely resolve ")
        )
        if unsafe_output:
            print(f"mc-quality: unsafe output path: {exc}", file=sys.stderr)
        else:
            print(f"mc-quality: invalid input: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        result = evaluate_saved_responses(
            manifest, hashlib.sha256(manifest_bytes).hexdigest(), speed, hashlib.sha256(speed_bytes).hexdigest(),
            str(config_path), hashlib.sha256(config_bytes).hexdigest(), str(output_path), str(manifest_path),
        )
    except KeyboardInterrupt:
        print("mc-quality: interrupted before result write; source evidence was left unchanged", file=sys.stderr)
        return 130
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"mc-quality: saved-answer evidence rejected: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        _write_atomic(output_path, result)
    except OSError as exc:
        print(f"mc-quality: result write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    elif not args.quiet and config.get("human_output", True):
        print(_summary(result))
    if args.require_reviewed and (result["counts"]["pending_manual_review"] or result["counts"]["not_captured"] or result["counts"]["unscorable"]):
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
