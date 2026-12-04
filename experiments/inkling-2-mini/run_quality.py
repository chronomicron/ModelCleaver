#!/usr/bin/env python3
"""Run the fixed Inkling quality prompts against a local llama.cpp server."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:19001/v1/chat/completions")
    parser.add_argument("--output", default=str(ROOT / "runs/baseline-quality.json"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--reasoning-mode", default="off", help="Mode configured on the llama.cpp server")
    args = parser.parse_args()

    suite = json.loads((ROOT / "quality_tasks.json").read_text(encoding="utf-8"))
    results = {
        "suite": suite["suite"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": args.url,
        "temperature": suite["temperature"],
        "max_tokens": args.max_tokens,
        "reasoning_mode": args.reasoning_mode,
        "tasks": [],
    }

    for task in suite["tasks"]:
        body = {
            "model": "local-inkling-2-mini",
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
        except (URLError, TimeoutError) as exc:
            raise SystemExit(f"Task {task['id']} failed: {exc}") from exc
        elapsed = time.perf_counter() - started
        choice = payload["choices"][0]
        result = {
            "id": task["id"],
            "prompt": task["user"],
            "checks": task["checks"],
            "output": choice["message"].get("content", ""),
            "reasoning_content": choice["message"].get("reasoning_content"),
            "raw_message": choice["message"],
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage"),
            "elapsed_seconds": round(elapsed, 3),
        }
        results["tasks"].append(result)
        print(f"{task['id']}: {elapsed:.1f}s")

    results["finished_utc"] = datetime.now(timezone.utc).isoformat()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved raw responses to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
