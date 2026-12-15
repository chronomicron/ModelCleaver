"""Synthetic tests for mc-speed checkpoints and owned-process cancellation."""

from __future__ import annotations

import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from model_cleaver.tools.benchmarks import speed_evaluator
try:
    from model_cleaver.ui import benchmarks_page
except ImportError:  # GUI extra is optional for terminal-only installations.
    benchmarks_page = None


class SpeedInterruptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config_path = self.root / "config.json"
        self.config_bytes = b'{"mode":"endpoint","schema_version":1}\n'
        self.config_path.write_bytes(self.config_bytes)
        self.output_path = self.root / "result.json"
        self.run_id = "2f7550f0-512f-4f69-9101-968fc90c2ad0"
        self.config = {
            "mode": "endpoint", "run_label": "fixture",
            "selection": {"runtime_model_id": "fixture/model", "family": "Fixture", "variant": "Fixture 1"},
            "runtime": {"name": "Fixture endpoint"},
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_interruption_finalizes_matching_checkpoint_without_losing_rows_or_run_id(self) -> None:
        checkpoint = {
            "schema_version": 1,
            "result_schema": {"name": "model_cleaver.speed_result", "version": 1},
            "run_id": self.run_id,
            "status": "running",
            "config": {"sha256": hashlib.sha256(self.config_bytes).hexdigest()},
            "execution": {"result_path": str(self.output_path), "mode": "endpoint"},
            "response_capture": {"status": "running", "records": [{"id": "item-1", "status": "completed"}], "warmup": {"status": "completed"}},
            "tests": [{"test_id": "item-1", "summary": {"decode_tokens_per_second": 4.2}}],
            "limitations": [],
        }
        self.output_path.write_text(json.dumps(checkpoint), encoding="utf-8")

        result = speed_evaluator._interrupted_result(
            self.config, self.config_bytes, self.config_path, self.output_path, self.run_id,
        )

        self.assertEqual(result["run_id"], self.run_id)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["response_capture"]["records"], checkpoint["response_capture"]["records"])
        self.assertEqual(result["tests"], checkpoint["tests"])
        self.assertIn("cancellation", result["execution"])

    def test_mismatched_checkpoint_is_not_adopted_but_run_id_stays_stable(self) -> None:
        self.output_path.write_text(json.dumps({
            "run_id": "different-run", "config": {"sha256": "0" * 64},
            "execution": {"result_path": str(self.output_path)},
            "response_capture": {"records": [{"id": "wrong"}]},
        }), encoding="utf-8")

        result = speed_evaluator._interrupted_result(
            self.config, self.config_bytes, self.config_path, self.output_path, self.run_id,
        )

        self.assertEqual(result["run_id"], self.run_id)
        self.assertEqual(result["response_capture"]["records"], [])
        self.assertNotIn("started_utc", result)

    def test_normalized_benchmark_can_keep_the_cli_run_id(self) -> None:
        row = {
            "model_filename": "/models/fixture.gguf", "model_type": "fixture Q4_K_M",
            "model_size": 100, "model_n_params": 1000, "n_prompt": 16, "n_gen": 0,
            "samples_ns": [1000], "samples_ts": [1.0], "avg_ts": 1.0,
        }
        result = speed_evaluator.normalize_speed_json(
            [row], "source.json", "a" * 64, {"path": "/models/fixture.gguf"},
            "config.json", "b" * 64, "output.json", self.run_id,
        )
        self.assertEqual(result["run_id"], self.run_id)

    def _endpoint_fixture(self) -> tuple[dict, dict, bytes, Path]:
        manifest = {
            "schema_version": 1,
            "manifest_id": "fixture-pilot",
            "protocol": {
                "system_prompt": "system", "answer_budget_tokens": 8,
                "warmup": {"id": "warmup", "user_prompt": "warm up", "included_in_quality_score": False, "included_in_pilot_timing_summary": False},
            },
            "items": [{"id": f"item-{i}", "user_prompt": f"prompt {i}"} for i in range(10)],
        }
        manifest_bytes = json.dumps(manifest).encode()
        manifest_path = self.root / "pilot.json"
        manifest_path.write_bytes(manifest_bytes)
        config = {
            "manifest_path": str(manifest_path), "timeout_seconds": 10, "run_label": "fixture",
            "runtime": {"name": "Fixture endpoint", "protocol": "openai-chat-completions", "endpoint": "http://127.0.0.1:1234/v1/chat/completions"},
            "selection": {"runtime_model_id": "fixture/model", "family": "Fixture", "variant": "v1"},
            "auth": {},
        }
        config_bytes = json.dumps(config).encode()
        return config, manifest, manifest_bytes, manifest_path

    def test_endpoint_phases_keep_injected_run_id_and_interruption_skips_end_probe(self) -> None:
        config, manifest, manifest_bytes, manifest_path = self._endpoint_fixture()
        completed = {
            "status": "completed", "outcome": "completed", "response_text": "ok",
            "timing": {}, "runtime_timings": {}, "usage": None,
        }
        identity = {"status": "ready", "reported_model_ids": ["fixture/model"], "expected_model_id": "fixture/model", "exact_id_match": True}
        with patch.object(speed_evaluator, "_endpoint_manifest", return_value=(manifest, manifest_bytes, manifest_path)), \
             patch.object(speed_evaluator, "_load_endpoint_auth", return_value=({}, {"source": "none"})), \
             patch.object(speed_evaluator, "_probe_endpoint_identity", return_value=identity) as probe, \
             patch.object(speed_evaluator, "_endpoint_one_request", side_effect=[completed, {**completed, "status": "interrupted", "outcome": "interrupted"}]), \
             contextlib.redirect_stderr(io.StringIO()):
            result, code = speed_evaluator._run_endpoint(
                config, json.dumps(config).encode(), self.config_path, self.output_path, self.run_id,
            )
        self.assertEqual(code, 130)
        self.assertEqual(result["run_id"], self.run_id)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["response_capture"]["records"][0]["status"], "interrupted")
        self.assertEqual(probe.call_count, 1, "cancellation must not send a follow-up identity request to the endpoint")
        saved = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["run_id"], self.run_id)

    @unittest.skipIf(benchmarks_page is None, "PySide6 GUI extra is not installed")
    def test_stop_and_close_use_the_same_graceful_cancellation_path(self) -> None:
        class FakeProcess:
            def __init__(self):
                self.running = True
                self.signals: list[str] = []
                self.wait_results = [True]

            def processId(self):
                return 12345

            def state(self):
                return benchmarks_page.QProcess.ProcessState.Running if self.running else benchmarks_page.QProcess.ProcessState.NotRunning

            def waitForFinished(self, _timeout):
                finished = self.wait_results.pop(0)
                if finished:
                    self.running = False
                return finished

            def exitCode(self):
                return 130

            def exitStatus(self):
                return benchmarks_page.QProcess.ExitStatus.CrashExit

        class Label:
            def setText(self, _text):
                pass

        class Page:
            _cancel_process = benchmarks_page.BenchmarksPage._cancel_process

            def __init__(self):
                self._process = FakeProcess()
                self._process_session_isolated = True
                self._stop_requested = False
                self._cancel_disposition = None
                self.status_label = Label()
                self.finished = []

            def _process_finished(self, process, code, status):
                self.finished.append((process, code, status))

            def _stop_cpu_thermal_monitor(self):
                pass

        with patch.object(benchmarks_page.QTimer, "singleShot") as timer, patch.object(benchmarks_page, "_signal_evaluator_tree") as send_signal:
            stopped = Page()
            benchmarks_page.BenchmarksPage.stop_run(stopped)
            self.assertEqual(stopped._cancel_disposition, "stopped")
            self.assertTrue(send_signal.called)
            self.assertEqual(timer.call_args.args[0], 7500)

            send_signal.reset_mock()
            closed = Page()
            closed._process.wait_results = [False, True]
            benchmarks_page.BenchmarksPage.stop_on_close(closed)
            self.assertEqual(closed._cancel_disposition, "interrupted_by_app_close")
            self.assertEqual([call.kwargs.get("force", False) for call in send_signal.call_args_list], [False, True])
            self.assertEqual(timer.call_args.args[0], 7500)
            self.assertEqual(len(closed.finished), 1)
            self.assertIn("model_not_ready", benchmarks_page.VALID_SPEED_RESULT_STATUSES)

    @unittest.skipUnless(os.name == "posix" and benchmarks_page is not None, "isolated QProcess sessions require POSIX GUI support")
    def test_gui_process_is_created_in_an_isolated_session(self) -> None:
        process = benchmarks_page.QProcess()
        if not benchmarks_page._configure_evaluator_session(process):
            self.skipTest("Qt build does not expose CreateNewSession")
        process.start(sys.executable, ["-c", "import os; print(os.getpid(), os.getsid(0), os.getpgrp())"])
        self.assertTrue(process.waitForStarted(3000))
        self.assertTrue(process.waitForFinished(3000))
        pid, session, group = map(int, bytes(process.readAllStandardOutput()).split())
        self.assertEqual(session, pid)
        self.assertEqual(group, pid)

    @unittest.skipUnless(os.name == "posix" and benchmarks_page is not None, "process-group cleanup requires the Linux GUI extra")
    def test_group_cancel_cleans_owned_child_but_preserves_external_process(self) -> None:
        marker = self.root / "child-terminated"
        ready = self.root / "child-ready"
        child = (
            "import pathlib,signal,time,sys; "
            f"signal.signal(signal.SIGTERM, lambda *_: (pathlib.Path({str(marker)!r}).write_text('term'), sys.exit(0))); "
            f"pathlib.Path({str(ready)!r}).write_text('ready'); "
            "time.sleep(30)"
        )
        parent_code = (
            "import pathlib,subprocess,sys,time\n"
            f"child=subprocess.Popen([sys.executable,'-c',{child!r}])\n"
            "deadline=time.time()+3\n"
            f"while not pathlib.Path({str(ready)!r}).exists() and time.time()<deadline:\n"
            "    time.sleep(.01)\n"
            "print(child.pid, flush=True)\n"
            "time.sleep(30)\n"
        )
        service = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        parent = subprocess.Popen(
            [sys.executable, "-c", parent_code], start_new_session=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        try:
            child_pid = int(parent.stdout.readline().strip())
            benchmarks_page._signal_evaluator_tree(parent, isolated_session=True)
            parent.wait(timeout=5)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not marker.exists():
                time.sleep(0.02)
            self.assertTrue(marker.exists(), "owned child did not receive the evaluator-group cancellation")
            self.assertIsNone(service.poll(), "an external endpoint-service process was terminated")
            self.assertGreater(child_pid, 0)
        finally:
            if parent.stdout:
                parent.stdout.close()
            for proc in (parent, service):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)


if __name__ == "__main__":
    unittest.main()
