"""Synthetic checks for benchmark history identity, headlines, and refresh work."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from threading import Event
from unittest.mock import patch

from model_cleaver import benchmark_history as history

try:
    from model_cleaver.ui import benchmarks_page
except ImportError:  # The standalone evaluator install does not require Qt.
    benchmarks_page = None


class HistoryPresentationTests(unittest.TestCase):
    def test_endpoint_headline_uses_pilot_latency_and_runtime_rates(self) -> None:
        headline = history._headline("Speed", {
            "execution": {"mode": "endpoint"},
            "tests": [
                {"test_type": "pilot_request", "summary": {
                    "client_end_to_end_seconds": 2.0,
                    "time_to_first_content_seconds": 0.4,
                    "prompt_tokens_per_second": 30.0,
                    "decode_tokens_per_second": 12.0,
                }},
                {"test_type": "pilot_request", "summary": {
                    "client_end_to_end_seconds": 4.0,
                    "time_to_first_content_seconds": 0.6,
                    "prompt_tokens_per_second": 50.0,
                    "decode_tokens_per_second": 18.0,
                }},
            ],
        })

        self.assertIn("Endpoint", headline)
        self.assertIn("runtime prefill 40.00 tok/s", headline)
        self.assertIn("runtime decode 15.00 tok/s", headline)
        self.assertIn("first content 0.50 s", headline)
        self.assertIn("client end-to-end 3.00 s", headline)
        self.assertNotIn("Prefill Unavailable", headline)

    def test_identity_fields_and_container_format_are_distinct(self) -> None:
        identity = history._identity({"run_id": "run-a"}, {
            "selection": {
                "family": "Qwen base", "model_name": "Qwen 3.8", "name": "My deployment",
                "format": "GGUF", "model_type": "Q4_K_M", "artifact_path": "/models/qwen.gguf",
            },
        }, "Speed")

        self.assertEqual(identity["family"], "Qwen base")
        self.assertEqual(identity["model_name"], "Qwen 3.8")
        self.assertEqual(identity["display_name"], "My deployment")
        self.assertNotEqual(identity["variant"], identity["display_name"])
        self.assertEqual(identity["container_format"], "GGUF")
        self.assertEqual(identity["quantization"], "Q4_K_M")
        self.assertTrue(identity["group_key"].startswith("family:"))

    def test_mutable_path_tag_and_name_do_not_pair_unfamilied_runs(self) -> None:
        report = {"selection": {
            "name": "Same display name", "runtime_model_id": "mutable:latest",
            "artifact_path": "/models/mutable.gguf",
        }}
        first = history._identity({"run_id": "run-a"}, report, "Speed")
        second = history._identity({"run_id": "run-b"}, report, "Speed")

        self.assertIsNone(first["family"])
        self.assertNotEqual(first["group_key"], second["group_key"])
        self.assertIn("unlinked run", first["family_source"])
        self.assertEqual(first["display_name"], "Same display name")
        self.assertNotEqual(first["variant"], first["display_name"])

    def test_only_explicitly_verified_artifact_digest_links_unfamilied_runs(self) -> None:
        digest = "a" * 64
        verified = {"model_identity": {"digest": {
            "value": digest, "source": "local SHA-256", "confidence": "verified",
        }}}
        unverified = {"model_identity": {"digest": {
            "value": digest, "source": "runtime metadata", "confidence": "reported",
        }}}
        a = history._identity({"run_id": "a"}, verified, "Load & Fit")
        b = history._identity({"run_id": "b"}, verified, "Load & Fit")
        c = history._identity({"run_id": "c"}, unverified, "Load & Fit")

        self.assertEqual(a["group_key"], b["group_key"])
        self.assertIn("not a family", a["family_label"])
        self.assertNotEqual(a["group_key"], c["group_key"])

    def test_conflicting_family_fields_are_unlinked_per_run(self) -> None:
        report = {
            "selection": {"family": "Qwen"},
            "model_identity": {"family": {"value": "Llama"}},
        }
        a = history._identity({"run_id": "a"}, report, "Speed")
        b = history._identity({"run_id": "b"}, report, "Speed")

        self.assertIsNone(a["family"])
        self.assertNotEqual(a["group_key"], b["group_key"])
        self.assertIn("Conflicting saved family labels", a["family_label"])

    def test_preloaded_records_avoid_a_second_root_enumeration(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "run-a"
            folder.mkdir()
            record_path = folder / "run.json"
            record_path.write_text("{}", encoding="utf-8")
            with patch.object(history, "managed_run_records", side_effect=AssertionError("enumerated twice")):
                snapshots = history.scan_history(root, records=[(folder, record_path, {"kind": "unknown"})])
        self.assertEqual(snapshots, [])

    def test_bounded_json_reader_rejects_oversized_speed_result(self) -> None:
        if benchmarks_page is None:
            self.skipTest("Qt GUI extra is unavailable")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "result.json"
            path.write_text('{"x": 1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                benchmarks_page._read_bounded_json(path, 4, "mc-speed result")

    @unittest.skipIf(benchmarks_page is None, "Qt GUI extra is unavailable")
    def test_worker_reuses_one_enumeration_and_tags_result_generation(self) -> None:
        records = [(Path("/managed/run"), Path("/managed/run/run.json"), {"kind": "none"})]
        snapshots = [{"kind": "Speed", "status": "failed"}]
        received = []
        worker = benchmarks_page._HistoryRefreshWorker(7, Path("/managed"), Event())
        worker.signals.completed.connect(lambda *args: received.append(args))
        with patch.object(benchmarks_page, "managed_run_records", return_value=records) as enumerate_root, \
             patch.object(benchmarks_page, "scan_history", return_value=snapshots) as scan:
            worker.run()

        self.assertEqual(enumerate_root.call_count, 1)
        self.assertEqual(scan.call_args.kwargs["records"], records)
        self.assertEqual(received, [(7, [], snapshots, None)])

    @unittest.skipIf(benchmarks_page is None, "Qt GUI extra is unavailable")
    def test_quality_candidate_filter_rejects_missing_digest_and_accepts_complete_capture(self) -> None:
        rows = []
        for index in range(10):
            answer = f"answer-{index}"
            rows.append({
                "item_id": f"item-{index}", "status": "completed", "outcome": "completed",
                "response_text": answer, "response_sha256": hashlib.sha256(answer.encode()).hexdigest(),
            })
        snapshot = {
            "kind": "Speed", "status": "completed", "wrapper_status": "completed",
            "evaluator_status": "completed", "mode": "endpoint", "run_id": "speed-id",
            "run_folder": "/managed/run-a", "run_record_path": "/managed/run-a/run.json",
            "result_path": "/managed/run-a/result.json", "model_id": "model:tag", "service": "Ollama",
            "report": {"response_capture": {"status": "completed", "records": rows}},
        }

        self.assertEqual(len(benchmarks_page._quality_candidates_from_history([snapshot])), 1)
        del rows[0]["response_sha256"]
        self.assertEqual(benchmarks_page._quality_candidates_from_history([snapshot]), [])


if __name__ == "__main__":
    unittest.main()
