"""Synthetic contract checks for offline Quality evidence binding.

Run with ``PYTHONPATH=src python -m unittest discover -s tests``. These fixtures
exercise saved JSON only and never contact a model endpoint.
"""

from __future__ import annotations

import hashlib
import json
import io
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import patch

from model_cleaver.tools.benchmarks import quality_evaluator as quality

try:
    from model_cleaver.ui.benchmarks_page import BenchmarksPage
except ImportError:  # GUI extra is optional for terminal-only installations.
    BenchmarksPage = None


class SavedEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self._manifest()
        self.manifest_bytes = (json.dumps(self.manifest, sort_keys=True) + "\n").encode()
        self.manifest_hash = hashlib.sha256(self.manifest_bytes).hexdigest()
        self.manifest_path = self.root / "pilot.json"
        self.manifest_path.write_bytes(self.manifest_bytes)
        self.speed_config_path = self.root / "speed-config.json"
        speed_config_bytes = b'{"mode":"endpoint","run_label":"fixture"}\n'
        self.speed_config_path.write_bytes(speed_config_bytes)
        self.speed_config_hash = hashlib.sha256(speed_config_bytes).hexdigest()
        self.speed = self._speed()
        self.speed_hash = hashlib.sha256((json.dumps(self.speed, sort_keys=True) + "\n").encode()).hexdigest()
        self.output_path = str(self.root / "quality-result.json")

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _manifest() -> dict:
        items = []
        for index in range(10):
            scoring = (
                {"mode": "manual_review", "scale": {"min": 0, "max": 2}, "criteria": ["review exactness"], "critical_errors": []}
                if index >= 8 else
                {"mode": "deterministic", "checker": "exact_text", "expected": f"answer-{index}"}
            )
            items.append({"id": f"item-{index}", "user_prompt": f"prompt-{index}", "family": "fixture", "scoring": scoring})
        return {"schema_version": 1, "manifest_id": "fixture-pilot-v1", "items": items}

    def _speed(self) -> dict:
        records = []
        for item in self.manifest["items"]:
            answer = f"answer-{item['id'].split('-')[-1]}"
            records.append({
                "item_id": item["id"], "id": item["id"], "status": "completed", "outcome": "completed",
                "prompt": item["user_prompt"], "response_text": answer,
                "response_sha256": hashlib.sha256(answer.encode()).hexdigest(),
            })
        selection = {"runtime_model_id": "fixture/model"}
        runtime = {
            "name": "Fixture runtime", "protocol": "openai-chat", "endpoint": "http://127.0.0.1:1234/v1/chat/completions",
            "identity_start": {"status": "ready", "exact_id_match": True, "expected_model_id": "fixture/model"},
            "identity_end": {"status": "ready", "exact_id_match": True, "expected_model_id": "fixture/model"},
        }
        return {
            "schema_version": 1, "result_schema": {"name": "model_cleaver.speed_result", "version": 1},
            "run_id": str(uuid.uuid4()), "status": "completed",
            "manifest": {"manifest_id": self.manifest["manifest_id"], "schema_version": 1, "path": str(self.manifest_path), "sha256": self.manifest_hash},
            "config": {"path": str(self.speed_config_path), "sha256": self.speed_config_hash},
            "execution": {"mode": "endpoint"}, "selection": selection, "runtime": runtime,
            "response_capture": {"status": "completed", "warmup": {"status": "completed", "id": "excluded-warmup"}, "records": records},
        }

    def _evaluate(self) -> dict:
        return quality.evaluate_saved_responses(
            self.manifest, self.manifest_hash, self.speed, self.speed_hash,
            str(self.root / "quality-config.json"), "a" * 64, self.output_path, str(self.manifest_path),
        )

    def test_valid_complete_answers_keep_manual_review_pending(self) -> None:
        result = self._evaluate()
        self.assertEqual(result["status"], "needs_manual_review")
        self.assertEqual(result["counts"], {
            "scheduled": 10, "scored": 8, "passed": 8, "failed": 0,
            "pending_manual_review": 2, "not_captured": 0, "unscorable": 0,
        })
        self.assertEqual(result["speed_result"]["run_id"], self.speed["run_id"])
        self.assertEqual(result["speed_result"]["config"]["sha256"], self.speed_config_hash)

    def test_cli_writes_a_bound_schema_report_without_requests(self) -> None:
        speed_path = self.root / "speed-result.json"
        speed_path.write_text(json.dumps(self.speed), encoding="utf-8")
        config_path = self.root / "quality-config.json"
        config_path.write_text(json.dumps({
            "schema_version": 1, "mode": "score-saved", "manifest_path": str(self.manifest_path),
            "speed_result_path": str(speed_path), "output_path": self.output_path, "human_output": False,
        }), encoding="utf-8")
        self.assertEqual(quality.main(["--config", str(config_path), "--quiet"]), 0)
        saved = json.loads(Path(self.output_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["result_schema"], {"name": "model_cleaver.quality_result", "version": 1})
        self.assertEqual(saved["speed_result"]["run_id"], self.speed["run_id"])
        self.assertEqual(saved["execution"]["model_requests_made"], 0)

    @unittest.skipIf(BenchmarksPage is None, "PySide6 GUI extra is not installed")
    def test_gui_source_gate_uses_shared_cli_evidence_validation(self) -> None:
        def load_source(speed: dict) -> dict:
            path = self.root / "gui-speed-result.json"
            speed["execution"]["result_path"] = str(path)
            path.write_text(json.dumps(speed), encoding="utf-8")
            return BenchmarksPage._load_verified_speed_source(object(), path, self.speed["run_id"])

        self.assertEqual(len(load_source(self.speed)["response_records"]), 10)
        cases = (
            ("duplicate ID", lambda speed: speed["response_capture"]["records"].append(dict(speed["response_capture"]["records"][0])), "duplicate item ID"),
            ("missing answer", lambda speed: speed["response_capture"]["records"].pop(), "incomplete responses"),
            ("failed answer", lambda speed: speed["response_capture"]["records"][0].update(status="failed", outcome="failed"), "incomplete responses|status/outcome"),
            ("prompt mismatch", lambda speed: speed["response_capture"]["records"][0].update(prompt="other"), "does not match the manifest"),
            ("missing answer digest", lambda speed: speed["response_capture"]["records"][0].pop("response_sha256"), "hash is required"),
            ("manifest mismatch", lambda speed: speed["manifest"].update(manifest_id="other"), "pilot manifest ID"),
            ("run mismatch", lambda speed: speed.update(run_id=str(uuid.uuid4())), "run ID no longer matches"),
        )
        for label, mutate, message in cases:
            with self.subTest(label=label):
                candidate = self._speed()
                candidate["run_id"] = self.speed["run_id"]
                mutate(candidate)
                with self.assertRaisesRegex(ValueError, message):
                    load_source(candidate)

    def test_duplicate_response_id_is_rejected_before_mapping(self) -> None:
        self.speed["response_capture"]["records"].append(dict(self.speed["response_capture"]["records"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate item ID"):
            self._evaluate()

        speed_path = self.root / "duplicate-speed.json"
        speed_path.write_text(json.dumps(self.speed), encoding="utf-8")
        config_path = self.root / "duplicate-quality-config.json"
        config_path.write_text(json.dumps({
            "schema_version": 1, "mode": "score-saved", "manifest_path": str(self.manifest_path),
            "speed_result_path": str(speed_path), "output_path": self.output_path, "human_output": False,
        }), encoding="utf-8")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = quality.main(["--config", str(config_path), "--quiet"])
        self.assertEqual(code, 2)
        self.assertIn("duplicate item ID", stderr.getvalue())
        self.assertFalse(Path(self.output_path).exists())

    def test_missing_and_partial_answers_remain_incomplete(self) -> None:
        self.speed["response_capture"]["records"].pop()
        result = self._evaluate()
        self.assertEqual(result["status"], "partial_missing_responses")
        self.assertEqual(result["counts"]["scheduled"], 10)
        self.assertEqual(result["counts"]["not_captured"], 1)
        self.assertEqual(result["counts"]["scored"], 8)

        self.speed = self._speed()
        failed = self.speed["response_capture"]["records"][3]
        failed.update(status="failed", outcome="failed", response_text="partial text")
        failed["response_sha256"] = hashlib.sha256(b"partial text").hexdigest()
        self.speed["status"] = self.speed["response_capture"]["status"] = "partial_failed"
        result = self._evaluate()
        self.assertEqual(result["status"], "partial_missing_responses")
        self.assertEqual(result["counts"]["unscorable"], 1)

    def test_capped_answer_and_unsupported_scorer_are_unscorable(self) -> None:
        self.speed["response_capture"]["records"][0]["outcome"] = "capped"
        result = self._evaluate()
        self.assertEqual(result["counts"]["unscorable"], 1)
        self.assertEqual(result["status"], "partial_missing_responses")

        self.speed = self._speed()
        self.manifest["items"][0]["scoring"] = {"mode": "deterministic", "checker": "future_checker", "expected": "answer-0"}
        self.manifest_bytes = (json.dumps(self.manifest, sort_keys=True) + "\n").encode()
        self.manifest_hash = hashlib.sha256(self.manifest_bytes).hexdigest()
        self.manifest_path.write_bytes(self.manifest_bytes)
        self.speed["manifest"]["sha256"] = self.manifest_hash
        self.speed_hash = hashlib.sha256((json.dumps(self.speed, sort_keys=True) + "\n").encode()).hexdigest()
        result = self._evaluate()
        self.assertEqual(result["items"][0]["scoring"]["status"], "unscorable")
        self.assertEqual(result["counts"]["unscorable"], 1)
        self.assertEqual(result["status"], "partial_missing_responses")

    def test_wrong_manifest_run_or_changed_identity_is_rejected(self) -> None:
        self.speed["manifest"]["manifest_id"] = "different-pilot"
        with self.assertRaisesRegex(ValueError, "manifest ID/schema"):
            self._evaluate()
        self.speed = self._speed()
        self.speed["manifest"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            self._evaluate()
        self.speed = self._speed()
        self.speed["run_id"] = "not-a-uuid"
        with self.assertRaisesRegex(ValueError, "run ID"):
            self._evaluate()
        self.speed = self._speed()
        self.speed["status"] = self.speed["response_capture"]["status"] = "identity_changed"
        with self.assertRaisesRegex(ValueError, "not eligible"):
            self._evaluate()

    def test_prompt_and_answer_hash_mismatch_are_rejected(self) -> None:
        self.speed["response_capture"]["records"][0]["prompt"] = "different prompt"
        with self.assertRaisesRegex(ValueError, "does not match the manifest"):
            self._evaluate()
        self.speed = self._speed()
        self.speed["response_capture"]["records"][0]["response_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash does not match"):
            self._evaluate()
        self.speed = self._speed()
        del self.speed["response_capture"]["records"][0]["response_sha256"]
        with self.assertRaisesRegex(ValueError, "hash is required for completed answer"):
            self._evaluate()

    def test_malformed_and_mismatched_scorer_results_are_rejected(self) -> None:
        with patch.object(quality, "_score", return_value={"status": "scored", "score": 1.0, "passed": True}):
            with self.assertRaisesRegex(ValueError, "malformed or mismatched checks"):
                self._evaluate()
        self.speed = self._speed()
        result = self._evaluate()
        result["items"][0]["id"] = "wrong-id"
        response_map = quality._response_records(self.speed, self.manifest["items"])
        with self.assertRaisesRegex(ValueError, "item IDs/order"):
            quality._validate_quality_result(
                result, self.manifest["items"], self.manifest_hash, self.speed, self.speed_hash,
                response_map, str(self.root / "quality-config.json"), "a" * 64, self.output_path, "verified",
            )
        self.speed = self._speed()
        result = self._evaluate()
        result["counts"]["passed"] -= 1
        response_map = quality._response_records(self.speed, self.manifest["items"])
        with self.assertRaisesRegex(ValueError, "aggregate counts"):
            quality._validate_quality_result(
                result, self.manifest["items"], self.manifest_hash, self.speed, self.speed_hash,
                response_map, str(self.root / "quality-config.json"), "a" * 64, self.output_path, "verified",
            )


if __name__ == "__main__":
    unittest.main()
