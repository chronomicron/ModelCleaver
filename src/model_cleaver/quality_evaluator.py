"""Run the local quality smoke suite or score saved pilot responses offline.

Smoke mode sends bounded requests to an explicitly configured loopback endpoint
and checkpoints each outcome. ``score-saved`` reads captured responses, applies
manifest checks, and leaves subjective items pending review without model calls.
The module is independent of Qt; it does not start or stop model services, and
generated code in responses is never executed.

Entry point: python -m model_cleaver.quality_evaluator / mc-quality.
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
    scoring = item["scoring"]
    mode = scoring.get("mode")
    if mode == "manual_review":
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
        return {"status": "unsupported_scorer", "score": None, "checker": checker, "automated_score": None}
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


def _response_records(speed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    section = speed.get("response_capture")
    records = section.get("records", []) if isinstance(section, dict) else []
    result = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        item_id = record.get("item_id") or record.get("id")
        response = record.get("response")
        answer = record.get("response_text")
        if answer is None and isinstance(response, dict):
            answer = response.get("text")
        if isinstance(item_id, str):
            result[item_id] = {**record, "response_text": answer}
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
    config_path: str, config_hash: str, output_path: str,
) -> dict[str, Any]:
    response_map = _response_records(speed)
    scored_items = []
    for item in manifest["items"]:
        record = response_map.get(item["id"])
        response_text = record.get("response_text") if record else None
        if record is None:
            score = {"status": "not_captured", "score": None, "reason": "No saved response for this manifest item.", "automated_score": None}
        elif not isinstance(response_text, str) or record.get("status") in {"failed", "not_run", "unrun"}:
            score = {"status": "unscorable", "score": None, "reason": "The saved speed result has no completed response text.", "automated_score": None}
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
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_schema": {"name": "model_cleaver.quality_result", "version": RESULT_SCHEMA_VERSION},
        "run_id": str(uuid.uuid4()),
        "status": status,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "evaluator": {"name": "model_cleaver.quality_evaluator", **_evaluator_version()},
        "manifest": {"manifest_id": manifest.get("manifest_id"), "schema_version": manifest.get("schema_version"), "sha256": manifest_hash},
        "speed_result": {"run_id": speed.get("run_id"), "path_hash": speed_hash, "result_schema": speed.get("result_schema"), "selection": speed.get("selection"), "runtime": speed.get("runtime")},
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
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(manifest.get("items"), list):
            raise ValueError("manifest must use schema_version 1 and include items")
        if not isinstance(speed, dict) or speed.get("result_schema") != {"name": "model_cleaver.speed_result", "version": 1}:
            raise ValueError("speed input must be model_cleaver.speed_result schema 1")
        if speed.get("manifest", {}).get("sha256") != hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError("speed result manifest hash does not match the supplied manifest")
        if len(manifest["items"]) != 10 or len({item.get("id") for item in manifest["items"] if isinstance(item, dict)}) != 10:
            raise ValueError("pilot manifest must contain 10 unique items")
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
        print(f"mc-quality: invalid input: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    result = evaluate_saved_responses(
        manifest, hashlib.sha256(manifest_bytes).hexdigest(), speed, hashlib.sha256(speed_bytes).hexdigest(),
        str(config_path), hashlib.sha256(config_bytes).hexdigest(), str(output_path),
    )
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
