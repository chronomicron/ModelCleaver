"""Security and budget checks for managed benchmark-history discovery."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model_cleaver import benchmark_history as history


class ManagedHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "benchmarks"
        self.root.mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self, name: str, record: dict, result: bytes | None = None) -> Path:
        folder = self.root / name
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
        if result is not None:
            (folder / "result.json").write_bytes(result)
        return folder

    def test_discovery_rejects_linked_run_directories_and_wrapper_files(self) -> None:
        outside = Path(self.temp.name) / "outside"
        outside.mkdir()
        (outside / "run.json").write_text('{"kind":"mc-speed"}', encoding="utf-8")
        try:
            (self.root / "linked-run").symlink_to(outside, target_is_directory=True)
            wrapper_link = self.root / "2026-12-14-wrapper-link"
            wrapper_link.mkdir()
            wrapper_link.joinpath("run.json").symlink_to(outside / "run.json")
        except OSError:
            self.skipTest("filesystem does not support symlinks")
        healthy = self._run("2026-12-14-healthy", {"kind": "mc-speed"})

        records = history.managed_run_records(self.root)

        self.assertEqual([folder for folder, _path, _record in records], [healthy.resolve()])

    def test_declared_result_must_be_regular_bounded_and_contained(self) -> None:
        folder = self._run("2026-12-14-outside-result", {"kind": "mc-speed", "result_path": ""})
        external = Path(self.temp.name) / "outside.json"
        external.write_text('{"status":"completed"}', encoding="utf-8")
        self.assertIsNone(history.managed_regular_file(folder, external, 100))

        linked = folder / "linked.json"
        try:
            linked.symlink_to(external)
        except OSError:
            self.skipTest("filesystem does not support symlinks")
        self.assertIsNone(history.managed_regular_file(folder, linked, 100))

        large = folder / "large.json"
        large.write_bytes(b"x" * 101)
        self.assertIsNone(history.managed_regular_file(folder, large, 100))

    def test_wrapper_size_and_bad_nested_paths_are_isolated_per_record(self) -> None:
        oversized = self.root / "2026-12-14-oversized-wrapper"
        oversized.mkdir()
        (oversized / "run.json").write_bytes(b" " * (history.MAX_RUN_RECORD_BYTES + 1))

        malformed = self._run("2026-12-14-bad-path", {
            "kind": "mc-speed", "status": "completed", "result_path": {"nested": ["not", "a", "path"]},
        })
        healthy = self._run("2026-12-13-healthy", {
            "kind": "fixed-tasks", "status": "completed", "output_path": "result.json",
        }, b'{"tasks":[]}')

        records = history.managed_run_records(self.root)
        snapshots = history.scan_history(self.root)

        self.assertEqual({folder for folder, _path, _record in records}, {malformed.resolve(), healthy.resolve()})
        self.assertEqual({snapshot["run_folder"] for snapshot in snapshots}, {str(malformed.resolve()), str(healthy.resolve())})
        self.assertEqual(next(item for item in snapshots if item["run_folder"] == str(malformed.resolve()))["result_path"], "Unavailable")

    def test_external_declared_result_does_not_supply_timeline_metrics(self) -> None:
        external = Path(self.temp.name) / "outside-result.json"
        external.write_text('{"status":"completed","tasks":[]}', encoding="utf-8")
        self._run("2026-12-14-external", {
            "kind": "fixed-tasks", "status": "completed", "output_path": str(external),
        })

        snapshots = history.scan_history(self.root)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["result_path"], "Unavailable")
        self.assertEqual(snapshots[0]["headline"], "Metrics unavailable · report not found or unreadable")

    def test_discarded_report_bytes_are_charged_before_next_record(self) -> None:
        first_payload = b'{"result_schema":{"name":"not-a-report"}}'
        second_payload = b'{"tasks":[]}'
        self._run("2026-12-14-newer", {
            "kind": "unknown-kind", "result_path": "result.json",
        }, first_payload)
        self._run("2026-12-13-older", {
            "kind": "fixed-tasks", "status": "completed", "output_path": "result.json",
        }, second_payload)

        with patch.object(history, "MAX_TOTAL_REPORT_BYTES", len(first_payload) + 2):
            snapshots = history.scan_history(self.root)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["result_path"], "Unavailable")
        self.assertIn("Metrics unavailable", snapshots[0]["headline"])

    def test_malformed_record_does_not_hide_healthy_neighbor(self) -> None:
        broken = self.root / "2026-12-14-broken"
        broken.mkdir()
        (broken / "run.json").write_text("{" * 20, encoding="utf-8")
        healthy = self._run("2026-12-13-healthy", {
            "kind": "fixed-tasks", "status": "completed", "output_path": "result.json",
        }, b'{"tasks":[]}')

        records = history.managed_run_records(self.root)
        snapshots = history.scan_history(self.root)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][0], healthy.resolve())
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["run_folder"], str(healthy.resolve()))


if __name__ == "__main__":
    unittest.main()
