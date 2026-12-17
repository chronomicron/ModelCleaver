"""Run the offline, plan-only ``mc-placement`` command.

This first milestone consumes saved JSON references and writes a requested
layer-placement plan. It performs no hardware/runtime discovery and cannot
apply settings or claim that the model fits.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from model_cleaver.tools.fit.placement_planner import (
    CAPABILITY_SCHEMA,
    CONFIG_SCHEMA,
    HARDWARE_SCHEMA,
    load_json_object,
    make_plan,
    resolve_reference,
)
from model_cleaver.tools.shared.output_safety import validate_output_destinations


def _config(path: Path) -> dict[str, Any]:
    config, _raw = load_json_object(path, "config")
    if config.get("config_schema") != CONFIG_SCHEMA:
        raise ValueError(f"config_schema must equal {CONFIG_SCHEMA!r}")
    return config


def _write_json_atomic(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except OSError:
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
        raise


def _artifact_paths(config: dict[str, Any], config_dir: Path) -> list[Path]:
    artifact = config.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("artifact must be a JSON object")
    components = artifact.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("artifact.components must be a non-empty array")
    paths = []
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise ValueError(f"artifact.components[{index}] must be an object")
        paths.append(resolve_reference(component.get("path"), f"artifact.components[{index}].path", config_dir))
    return paths


def _input_ref(config: dict[str, Any], field: str, config_dir: Path) -> Path:
    value = config.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object containing a path")
    return resolve_reference(value.get("path"), f"{field}.path", config_dir)


def _validate_fixture_schemas(hardware: dict, capabilities: dict) -> None:
    if hardware.get("snapshot_schema") != HARDWARE_SCHEMA:
        raise ValueError(f"hardware snapshot snapshot_schema must equal {HARDWARE_SCHEMA!r}")
    if capabilities.get("capability_schema") != CAPABILITY_SCHEMA:
        raise ValueError(f"capability fixture capability_schema must equal {CAPABILITY_SCHEMA!r}")


def _summary(result: dict[str, Any]) -> str:
    planned = result["planned"]
    resolved = result["resolved"]
    lines = [
        "Placement plan created (plan only; not applied).",
        f"Plan ID: {result['plan_id']}",
        f"Compatibility: {planned['compatibility']}",
    ]
    for device in resolved["devices"]:
        interval = device["layer_range"]
        lines.append(
            f"  {device['gpu_name'] or device['gpu_uuid']}: "
            f"layers [{interval['start_inclusive']}, {interval['end_exclusive']}) "
            f"({device['share_percent']:g}%; reserve {device['reserve_bytes']} bytes)"
        )
    lines.append("Fit, observed placement, speed, and quality: unavailable")
    if result["unknowns"]:
        lines.append(f"Unknowns: {len(result['unknowns'])}; see JSON report")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mc-placement",
        description="Create an offline, non-applicable llama.cpp layer-split plan from saved JSON inputs.",
    )
    parser.add_argument("--config", required=True, help="versioned placement config JSON")
    parser.add_argument(
        "--plan-only", action="store_true", required=True,
        help="required safety mode; no runtime application exists in this milestone",
    )
    parser.add_argument("--output", help="result JSON path; overrides the config output path")
    parser.add_argument("--json", action="store_true", help="print only the result JSON to stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config_path = Path(args.config).expanduser().resolve(strict=True)
        config = _config(config_path)
        config_dir = config_path.parent
        hardware_path = _input_ref(config, "hardware_snapshot", config_dir)
        capability_path = _input_ref(config, "capability_fixture", config_dir)
        hardware, hardware_bytes = load_json_object(hardware_path, "hardware snapshot")
        capabilities, capability_bytes = load_json_object(capability_path, "capability fixture")
        _validate_fixture_schemas(hardware, capabilities)

        output_value = args.output if args.output is not None else config.get("output")
        if not isinstance(output_value, str) or not output_value.strip():
            raise ValueError("provide --output or a non-empty output path in the config")
        output_path = Path(output_value).expanduser()
        if not output_path.is_absolute() and args.output is None:
            output_path = config_dir / output_path
        output_path = output_path.resolve(strict=False)

        input_paths = [
            ("config", config_path),
            ("hardware snapshot", hardware_path),
            ("capability fixture", capability_path),
        ]
        input_paths.extend((f"artifact component {index + 1}", path) for index, path in enumerate(_artifact_paths(config, config_dir)))
        validate_output_destinations([("placement result JSON", output_path)], input_paths)

        result = make_plan(
            config,
            hardware,
            capabilities,
            config_path=config_path,
            hardware_path=hardware_path,
            capability_path=capability_path,
            hardware_bytes=hardware_bytes,
            capability_bytes=capability_bytes,
        )
        _write_json_atomic(output_path, result)
    except ValueError as exc:
        print(f"mc-placement: invalid plan request: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"mc-placement: input or output error: {exc}", file=sys.stderr)
        return 4

    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        print(f"mc-placement: report written to {output_path}", file=sys.stderr)
    else:
        print(_summary(result))
        print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
