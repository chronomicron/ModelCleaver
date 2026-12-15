"""Synthetic and saved-fixture checks for llama-bench row identity normalization."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from model_cleaver.tools.benchmarks.speed_evaluator import _test_type, _validate_rows, normalize_speed_json


ROOT = Path(__file__).resolve().parents[1]


def _row(**values) -> dict:
    row = {
        "model_filename": "/models/example.gguf",
        "model_type": "example Q4_K_M",
        "model_size": 4_000_000,
        "model_n_params": 7_000_000_000,
        "build_commit": "fixture-build",
        "build_number": 1,
        "cpu_info": "Fixture CPU",
        "gpu_info": "Fixture GPU",
        "backends": "CUDA",
        "n_batch": 256,
        "n_threads": 8,
        "n_prompt": 128,
        "n_gen": 0,
        "samples_ns": [1_000_000_000],
        "samples_ts": [100.0],
        "avg_ts": 100.0,
    }
    row.update(values)
    return row


def _normalize(rows: list[dict], selection: dict | None = None) -> dict:
    return normalize_speed_json(
        rows, "source.json", "a" * 64, {"family": "Example", **(selection or {})},
        "config.json", "b" * 64, "result.json",
    )


class SpeedRowIdentityTests(unittest.TestCase):
    def test_checked_in_inkling_rows_remain_homogeneous_and_distinct(self) -> None:
        source_path = ROOT / "experiments/inkling-2-mini/runs/candidate-fit512-matched-speed.json"
        rows = _validate_rows(json.loads(source_path.read_text(encoding="utf-8")))
        result = _normalize(rows)

        self.assertEqual([row["test_type"] for row in result["tests"]], ["prompt_processing", "generation"])
        self.assertIsNone(result["selection"]["artifact_size_bytes"])
        self.assertEqual(result["selection"]["runtime_reported_model_size_bytes"], rows[0]["model_size"])
        self.assertEqual(result["selection"]["runtime_reported_model_size_source"], "llama-bench JSON model_size")
        self.assertEqual(result["tests"][0]["settings"]["n_threads"], rows[0]["n_threads"])
        self.assertEqual(result["tests"][0]["environment"]["hardware"]["gpu_info"], rows[0]["gpu_info"])

    def test_mixed_model_paths_types_sizes_and_partial_identity_are_rejected(self) -> None:
        cases = (
            [_row(), _row(model_filename="/models/other.gguf")],
            [_row(), _row(model_type="example Q5_K_M")],
            [_row(), _row(model_size=5_000_000)],
            [_row(), _row(model_n_params=8_000_000_000)],
            [_row(), _row(model_filename=None)],
            [_row(), _row(model_filename="")],
            [_row(), _row(model_filename="  ")],
            [_row(), _row(model_type="")],
        )
        for rows in cases:
            with self.subTest(rows=rows[1]):
                with self.assertRaisesRegex(ValueError, "mixed or incomplete model identity"):
                    _validate_rows(rows)

    def test_all_blank_filenames_fall_back_only_to_low_confidence_config_path(self) -> None:
        result = _normalize(
            [_row(model_filename=""), _row(n_prompt=0, n_gen=64, model_filename="   ")],
            {"path": "/configured/model.gguf"},
        )

        self.assertEqual(result["selection"]["artifact_path"], "/configured/model.gguf")
        self.assertEqual(result["selection"]["artifact_path_source"], "user-provided config path; not confirmed by source rows")
        self.assertEqual(result["selection"]["artifact_path_confidence"], "configured path; row identity unavailable")
        self.assertIsNone(result["tests"][0]["raw_identity"]["model_filename"])

    def test_combined_prompt_generation_has_its_own_type(self) -> None:
        row = _row(n_prompt=128, n_gen=64)
        self.assertEqual(_test_type(row), "prompt_and_generation")
        result = _normalize([row])
        self.assertEqual(result["tests"][0]["test_type"], "prompt_and_generation")

    def test_row_specific_hardware_build_and_settings_are_not_copied_from_row_zero(self) -> None:
        result = _normalize([
            _row(n_prompt=128, n_threads=8),
            _row(n_prompt=0, n_gen=64, n_threads=16, gpu_info="Other GPU", build_commit="other-build"),
        ])

        self.assertEqual(result["hardware"]["status"], "varies_by_test")
        self.assertIsNone(result["hardware"]["gpu_info"])
        self.assertEqual(result["runtime"]["build_status"], "varies_by_test")
        self.assertIsNone(result["runtime"]["build_commit"])
        self.assertEqual(result["settings_status"], "varies_by_test")
        self.assertNotIn("n_threads", result["settings"])
        self.assertEqual([item["settings"]["n_threads"] for item in result["tests"]], [8, 16])
        self.assertEqual([item["environment"]["hardware"]["gpu_info"] for item in result["tests"]], ["Fixture GPU", "Other GPU"])


if __name__ == "__main__":
    unittest.main()
