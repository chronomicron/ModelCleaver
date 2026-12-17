"""Synthetic checks for the offline mc-placement planner and CLI."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from model_cleaver.tools.fit.placement import main
from model_cleaver.tools.fit.placement_planner import (
    CAPABILITY_SCHEMA,
    CONFIG_SCHEMA,
    HARDWARE_SCHEMA,
    make_plan,
)


GPU_A = "GPU-1070ti-fixture"
GPU_B = "GPU-1070-fixture"


def _hardware(devices: list[dict] | None = None) -> dict:
    return {
        "snapshot_schema": HARDWARE_SCHEMA,
        "generated_utc": "2026-12-15T12:00:00Z",
        "provenance": {"source": "synthetic unittest fixture"},
        "devices": devices if devices is not None else [
            {"uuid": GPU_A, "name": "Fixture 1070 Ti", "total_memory_bytes": 8_000_000_000,
             "free_memory_bytes": 7_000_000_000},
            {"uuid": GPU_B, "name": "Fixture 1070", "total_memory_bytes": 8_000_000_000,
             "free_memory_bytes": 6_000_000_000},
        ],
    }


def _capabilities(supported: bool | None = True, evidence: str | None = "synthetic fixture") -> dict:
    return {
        "capability_schema": CAPABILITY_SCHEMA,
        "runtime": {"name": "llama.cpp", "build": "llama.cpp-fixture-build"},
        "features": {"layer_split": {"supported": supported, "evidence": evidence}},
    }


def _config(component_path: str, devices: list[dict] | None = None) -> dict:
    return {
        "config_schema": CONFIG_SCHEMA,
        "artifact": {
            "artifact_ref": "fixture-model-q4",
            "family": "Fixture model",
            "variant": "Q4 fixture",
            "components": [{"role": "weights", "path": component_path, "sha256": None}],
            "total_layers": 64,
            "total_layers_source": "synthetic fixture metadata",
        },
        "hardware_snapshot": {"path": "hardware.json"},
        "capability_fixture": {"path": "capabilities.json"},
        "runtime": {"name": "llama.cpp", "build": "llama.cpp-fixture-build"},
        "placement": {
            "method": "layer_split",
            "devices": devices if devices is not None else [
                {"gpu_uuid": GPU_A, "share_percent": 60, "reserve_bytes": 1_000_000_000},
                {"gpu_uuid": GPU_B, "share_percent": 40, "reserve_bytes": 1_000_000_000},
            ],
        },
        "requested_options": {"split_mode": "layer"},
        "output": "result.json",
    }


class PlacementPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config_path = self.root / "placement.json"
        self.hardware_path = self.root / "hardware.json"
        self.capability_path = self.root / "capabilities.json"
        self.artifact_path = self.root / "model.gguf"
        self.artifact_path.write_bytes(b"synthetic artifact reference; not a model")
        self.hardware = _hardware()
        self.capabilities = _capabilities()
        self.config = _config(str(self.artifact_path))
        self.config["hardware_snapshot"]["path"] = str(self.hardware_path)
        self.config["capability_fixture"]["path"] = str(self.capability_path)
        self._write(self.hardware_path, self.hardware)
        self._write(self.capability_path, self.capabilities)

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _write(path: Path, value: dict) -> None:
        path.write_text(json.dumps(value), encoding="utf-8")

    def _plan(self, config: dict | None = None, capabilities: dict | None = None) -> dict:
        return make_plan(
            config or self.config,
            self.hardware,
            capabilities or self.capabilities,
            config_path=self.config_path,
            hardware_path=self.hardware_path,
            capability_path=self.capability_path,
            hardware_bytes=self.hardware_path.read_bytes(),
            capability_bytes=self.capability_path.read_bytes(),
        )

    def _run_cli(self, config: dict, *, output: str | None = None) -> tuple[int, str, str]:
        self._write(self.config_path, config)
        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = ["--config", str(self.config_path), "--plan-only"]
        if output is not None:
            argv.extend(["--output", output])
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_synthetic_cli_emits_versioned_non_applicable_plan(self) -> None:
        code, _stdout, stderr = self._run_cli(self.config)
        result_path = self.root / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))

        self.assertEqual(code, 0, stderr)
        self.assertEqual(result["result_schema"], {"name": "model_cleaver.placement_result", "version": 1})
        self.assertEqual(result["status"], "planned")
        self.assertFalse(result["eligible_for_apply"])
        self.assertIsNone(result["planned"]["observed_placement"])
        self.assertIsNone(result["planned"]["peak_vram_bytes"])
        self.assertEqual(result["resolved"]["devices"][0]["layer_range"], {
            "start_inclusive": 0, "end_exclusive": 38,
        })
        self.assertIn("does not confirm", " ".join(result["unknowns"]))
        self.assertIn("Plan ID:", stdout := _stdout)
        self.assertIn("not applied", stdout)

    def test_plan_id_is_stable_but_attempt_id_is_fresh(self) -> None:
        first = self._plan()
        second = self._plan()

        self.assertEqual(first["plan_id"], second["plan_id"])
        self.assertNotEqual(first["run_id"], second["run_id"])

    def test_reversing_device_order_rebinds_ranges_and_changes_plan_id(self) -> None:
        first = self._plan()
        reversed_config = copy.deepcopy(self.config)
        reversed_config["placement"]["devices"].reverse()
        second = self._plan(reversed_config)

        self.assertNotEqual(first["plan_id"], second["plan_id"])
        self.assertEqual(first["resolved"]["devices"][0]["gpu_uuid"], GPU_A)
        self.assertEqual(second["resolved"]["devices"][0]["gpu_uuid"], GPU_B)
        self.assertEqual(first["resolved"]["devices"][0]["layer_count"], 38)
        self.assertEqual(second["resolved"]["devices"][0]["layer_count"], 26)

    def test_single_device_plan_needs_no_placeholder_gpu(self) -> None:
        config = copy.deepcopy(self.config)
        config["placement"]["devices"] = [
            {"gpu_uuid": GPU_A, "share_percent": 100, "reserve_bytes": 500}
        ]
        result = self._plan(config)

        self.assertEqual(len(result["resolved"]["devices"]), 1)
        self.assertEqual(result["resolved"]["devices"][0]["layer_count"], 64)

    def test_duplicate_or_missing_gpu_uuid_is_rejected(self) -> None:
        duplicate = copy.deepcopy(self.config)
        duplicate["placement"]["devices"][1]["gpu_uuid"] = GPU_A
        missing = copy.deepcopy(self.config)
        missing["placement"]["devices"][1]["gpu_uuid"] = "GPU-NOT-IN-SNAPSHOT"

        for config, expected in ((duplicate, "repeats GPU UUID"), (missing, "not present in")):
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    self._plan(config)

    def test_share_sum_and_layer_cardinality_are_validated(self) -> None:
        wrong_sum = copy.deepcopy(self.config)
        wrong_sum["placement"]["devices"][1]["share_percent"] = 35
        non_finite = copy.deepcopy(self.config)
        non_finite["placement"]["devices"][0]["share_percent"] = float("nan")
        oversized_integer = copy.deepcopy(self.config)
        oversized_integer["placement"]["devices"][0]["share_percent"] = 10**1000
        too_many_devices = copy.deepcopy(self.config)
        too_many_devices["artifact"]["total_layers"] = 1

        with self.assertRaisesRegex(ValueError, "must sum to 100"):
            self._plan(wrong_sum)
        with self.assertRaisesRegex(ValueError, "share_percent must be greater than 0"):
            self._plan(non_finite)
        with self.assertRaisesRegex(ValueError, "share_percent must be greater than 0"):
            self._plan(oversized_integer)
        with self.assertRaisesRegex(ValueError, "at least the number"):
            self._plan(too_many_devices)

    def test_unknown_capability_stays_unknown_and_non_applicable(self) -> None:
        capabilities = _capabilities(supported=None, evidence=None)
        result = self._plan(capabilities=capabilities)

        self.assertEqual(result["planned"]["compatibility"], "unknown")
        self.assertFalse(result["eligible_for_apply"])
        self.assertTrue(any("capability fixture" in item for item in result["unknowns"]))

    def test_unsupported_capability_is_rejected_by_cli(self) -> None:
        self._write(self.capability_path, _capabilities(supported=False, evidence="fixture says false"))
        code, _stdout, stderr = self._run_cli(self.config)

        self.assertEqual(code, 2)
        self.assertIn("not supporting layer split", stderr)
        self.assertFalse((self.root / "result.json").exists())

    def test_output_aliases_to_config_or_artifact_are_rejected_without_changes(self) -> None:
        self._write(self.config_path, self.config)
        original_config = self.config_path.read_bytes()
        code, _stdout, stderr = self._run_cli(self.config, output=str(self.config_path))

        self.assertEqual(code, 2)
        self.assertIn("aliases input config", stderr)
        self.assertEqual(self.config_path.read_bytes(), original_config)

        code, _stdout, stderr = self._run_cli(self.config, output=str(self.artifact_path))
        self.assertEqual(code, 2)
        self.assertIn("aliases input artifact component", stderr)
        self.assertEqual(self.artifact_path.read_bytes(), b"synthetic artifact reference; not a model")

    def test_output_aliases_to_saved_fixtures_are_rejected(self) -> None:
        for path, label, original in (
            (self.hardware_path, "hardware snapshot", self.hardware_path.read_bytes()),
            (self.capability_path, "capability fixture", self.capability_path.read_bytes()),
        ):
            with self.subTest(label=label):
                code, _stdout, stderr = self._run_cli(self.config, output=str(path))
                self.assertEqual(code, 2)
                self.assertIn(f"aliases input {label}", stderr)
                self.assertEqual(path.read_bytes(), original)

    def test_malformed_schema_and_unsupported_option_fail_actionably(self) -> None:
        bad_schema = copy.deepcopy(self.config)
        bad_schema["config_schema"]["version"] = 9
        code, _stdout, stderr = self._run_cli(bad_schema)
        self.assertEqual(code, 2)
        self.assertIn("config_schema must equal", stderr)

        bad_option = copy.deepcopy(self.config)
        bad_option["requested_options"]["experimental_option"] = True
        code, _stdout, stderr = self._run_cli(bad_option)
        self.assertEqual(code, 2)
        self.assertIn("unsupported requested_options", stderr)


if __name__ == "__main__":
    unittest.main()
