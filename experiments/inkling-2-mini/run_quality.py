#!/usr/bin/env python3
"""Run the fixed Inkling quality prompts against a local llama.cpp server."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent


def _request_stop(_signal_number, _frame) -> None:
    raise InterruptedError("Stopped by user.")


def score_task(task_id: str, output: str) -> dict:
    """Apply deterministic checks for the fixed smoke suite; never execute generated code."""
    if task_id == "arithmetic_exact":
        value_obj = _json_object(output)
        checks = [("valid JSON", value_obj is not None)]
        value = value_obj.get("answer") if value_obj is not None else None
        checks.append(("answer equals 517", type(value) is int and value == 517))
    elif task_id == "instruction_following":
        lines = output.splitlines()
        checks = [
            ("exactly three nonempty lines", len(lines) == 3 and all(line.strip() for line in lines)),
            ("lines exactly ALPHA, 42, DONE", lines == ["ALPHA", "42", "DONE"]),
        ]
    elif task_id == "reading_recall":
        value = _json_object(output)
        checks = [
            ("valid JSON", value is not None),
            ("day is Sunday", value is not None and value.get("day") == "Sunday"),
            ("time is 8:30 pm", value is not None and value.get("time") == "8:30 pm"),
            ("ticket_color is red", value is not None and value.get("ticket_color") == "red"),
            (
                "reason mentions roof repairs needing one more day",
                value is not None and "roof repair" in str(value.get("reason", "")).lower() and "one more day" in str(value.get("reason", "")).lower(),
            ),
        ]
    elif task_id == "multi_step_reasoning":
        value = _json_object(output)
        checks = [
            ("valid JSON", value is not None),
            ("per_kit equals 19", value is not None and type(value.get("per_kit")) is int and value["per_kit"] == 19),
            ("leftover equals 2", value is not None and type(value.get("leftover")) is int and value["leftover"] == 2),
        ]
    elif task_id == "code_generation":
        return {"status": "manual_review", "score": None, "checks": [], "note": "Review the saved code response; it is not executed."}
    else:
        return {"status": "unscored", "score": None, "checks": [], "note": "No deterministic scorer is registered for this task."}

    passed = sum(bool(ok) for _label, ok in checks)
    return {
        "status": "scored",
        "score": passed / len(checks) if checks else None,
        "passed_checks": passed,
        "total_checks": len(checks),
        "checks": [{"name": label, "passed": bool(ok)} for label, ok in checks],
    }


def _json_object(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _write_checkpoint(path: Path, results: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    signal.signal(signal.SIGTERM, _request_stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:19001/v1/chat/completions")
    parser.add_argument("--output", default=str(ROOT / "runs/baseline-quality.json"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--reasoning-mode", default="off", help="Mode configured on the llama.cpp server")
    parser.add_argument("--model-label", default="unspecified server model", help="Label for the model currently loaded on the server")
    parser.add_argument("--model-id", default="local-inkling-2-mini", help="API model ID accepted by the server")
    parser.add_argument("--run-label", default="quality-check")
    args = parser.parse_args()

    suite_path = ROOT / "quality_tasks.json"
    suite_bytes = suite_path.read_bytes()
    suite = json.loads(suite_bytes)
    scorer_version = "inkling-smoke-scorer-v1"
    manifest = {"suite": suite, "scorer_version": scorer_version}
    run_config = {
        "endpoint": args.url,
        "model_id": args.model_id,
        "max_tokens": args.max_tokens,
        "reasoning_mode": args.reasoning_mode,
    }
    results = {
        "suite": suite["suite"],
        "scorer_version": scorer_version,
        "run_label": args.run_label,
        "model_label": args.model_label,
        "model_id": args.model_id,
        "evaluation_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "run_config_sha256": hashlib.sha256(
            json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "suite_file_sha256": hashlib.sha256(suite_bytes).hexdigest(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": args.url,
        "temperature": suite["temperature"],
        "max_tokens": args.max_tokens,
        "reasoning_mode": args.reasoning_mode,
        "status": "running",
        "tasks": [],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_checkpoint(output, results)

    for index, task in enumerate(suite["tasks"]):
        body = {
            "model": args.model_id,
            "messages": [{"role": "user", "content": task["user"]}],
            "temperature": suite["temperature"],
            "max_tokens": args.max_tokens,
            "stream": False,
        }
        request = Request(
            args.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=900) as response:
                payload = json.load(response)
            choice = payload["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise TypeError("Response message was not an object.")
            output_text = message.get("content", "")
            if not isinstance(output_text, str):
                raise TypeError("Response content was not text.")
        except (URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError, OSError) as exc:
            stopped = isinstance(exc, InterruptedError)
            results["tasks"].append({
                "id": task["id"],
                "prompt": task["user"],
                "checks": task["checks"],
                "status": "interrupted" if stopped else "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            for remaining in suite["tasks"][index + 1:]:
                results["tasks"].append({"id": remaining["id"], "status": "not_run", "reason": "Earlier task failed."})
            results["status"] = "stopped" if stopped else "failed"
            results["finished_utc"] = datetime.now(timezone.utc).isoformat()
            _write_checkpoint(output, results)
            print(f"{task['id']}: {'stopped' if stopped else 'failed'} ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
            print(f"Saved partial results to {output}", file=sys.stderr, flush=True)
            return 130 if stopped else 1
        elapsed = time.perf_counter() - started
        result = {
            "id": task["id"],
            "prompt": task["user"],
            "checks": task["checks"],
            "output": output_text,
            "reasoning_content": message.get("reasoning_content"),
            "raw_message": message,
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage"),
            "elapsed_seconds": round(elapsed, 3),
            **score_task(task["id"], output_text),
        }
        results["tasks"].append(result)
        _write_checkpoint(output, results)
        score = result.get("score")
        outcome = f"{result.get('passed_checks')}/{result.get('total_checks')} checks" if score is not None else "manual review"
        print(f"{task['id']}: {elapsed:.1f}s · {outcome}", flush=True)

    results["finished_utc"] = datetime.now(timezone.utc).isoformat()
    results["status"] = "completed"
    _write_checkpoint(output, results)
    print(f"Saved raw responses to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
