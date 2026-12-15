"""Synthetic coverage for mc-fit's per-runtime-instance allocation attribution."""

from __future__ import annotations

import unittest

from model_cleaver.tools.benchmarks.load_fit_evaluator import evaluate_load_fit, format_summary


MODEL_PATH = "/models/shared/model.gguf"


def _instance(pid: int | None, gpu_index: int, gpu_uuid: str, *, endpoint: str = "http://127.0.0.1:8080",
              model_path: str = MODEL_PATH) -> dict:
    return {
        "runtime": "llama.cpp",
        "pid": pid,
        "executable_path": "/usr/bin/llama-server",
        "runtime_version": "fixture-build",
        "runtime_state": "llama.cpp API responding; model is served",
        "runtime_state_source": "synthetic fixture",
        "model_path_candidate": model_path,
        "model_path_source": "process command line",
        "model_path_confidence": "high for configured argv value; file existence is not checked",
        "endpoint_candidates": [{"url": endpoint, "source": "fixture socket", "mapping_confidence": "high"}],
        "endpoint_mapping_confidence": "high",
        "loaded_models": [{
            "model_id": "model.gguf", "artifact_path": model_path,
            "artifact_path_source": "process command line", "artifact_path_confidence": "high",
            "model_state_source": "llama.cpp /v1/models", "model_state_confidence": "high",
        }],
        "placement": {
            "status": "reported",
            "model_buffers": [{"device": f"CUDA{gpu_index}", "buffer_kind": "model", "bytes": 1000 + gpu_index,
                               "share_of_reported_model_buffers": 1.0, "source": "fixture startup log",
                               "confidence": "high", "semantics": "Model buffer."}],
            "context_compute_buffers": [{"device": f"CUDA{gpu_index}", "buffer_kind": "kv", "bytes": 100,
                                          "source": "fixture startup log", "confidence": "high", "semantics": "KV buffer."}],
            "assessment": {"status": "reported"},
        },
        "gpu_process_memory": {
            "available": True,
            "devices": [{"gpu_index": gpu_index, "gpu_name": f"GPU {gpu_index}", "gpu_uuid": gpu_uuid,
                         "used_memory_mib": 700 + gpu_index, "total_memory_mib": 8192, "capacity_percent": 9.0,
                         "source": "nvidia-smi PID+UUID join", "confidence": "high",
                         "semantics": "Whole runtime-process GPU allocation."}],
        },
        "rss_bytes": 2000 + (pid or 0),
        "field_evidence": {"rss_bytes": {"source": "synthetic /proc", "confidence": "high"}},
    }


def _snapshot(*instances: dict) -> dict:
    gpus = {}
    for instance in instances:
        for device in (instance.get("gpu_process_memory") or {}).get("devices", []):
            gpus[str(device["gpu_index"])] = {
                "index": device["gpu_index"], "name": device["gpu_name"], "uuid": device["gpu_uuid"],
                "memory_total_mib": device["total_memory_mib"],
            }
    return {
        "schema_version": "1.3", "generated_at_epoch": 1,
        "instances": list(instances), "endpoints": [], "gpu_telemetry": {"gpus": list(gpus.values())},
    }


def _selection(**extra) -> dict:
    return {"kind": "gguf", "path": MODEL_PATH, "family": "Model", **extra}


class InstanceAttributionTests(unittest.TestCase):
    def test_same_gguf_on_two_pids_is_not_combined(self) -> None:
        report = evaluate_load_fit(_snapshot(
            _instance(101, 0, "GPU-AAA", endpoint="http://127.0.0.1:8080"),
            _instance(202, 1, "GPU-BBB", endpoint="http://127.0.0.1:8081"),
        ), _selection())

        placement = report["placement"]
        self.assertEqual(report["instance_attribution"]["status"], "ambiguous")
        self.assertEqual(placement["exact_model_buffers"]["status"], "ambiguous")
        self.assertEqual(placement["exact_model_buffers"]["records"], [])
        self.assertEqual(placement["process_gpu_memory"]["status"], "ambiguous")
        observations = report["instance_attribution"]["observations"]
        self.assertEqual([item["instance"]["pid"] for item in observations], [101, 202])
        self.assertEqual([item["placement"]["model_buffers"][0]["bytes"] for item in observations], [1000, 1001])
        self.assertEqual([item["placement"]["process_gpu_memory"][0]["gpu_uuid"] for item in observations], ["GPU-AAA", "GPU-BBB"])
        self.assertEqual(report["fit_assessment"]["status"], "loaded_instance_ambiguous")
        self.assertIn("Runtime instance attribution: ambiguous (PIDs 101, 202)", format_summary(report))

    def test_one_exact_pid_retains_multi_gpu_rows(self) -> None:
        instance = _instance(303, 0, "GPU-AAA")
        instance["placement"]["model_buffers"].append({
            "device": "CUDA1", "buffer_kind": "model", "bytes": 2000,
            "source": "fixture startup log", "confidence": "high", "semantics": "Model buffer.",
        })
        instance["gpu_process_memory"]["devices"].append({
            "gpu_index": 1, "gpu_name": "GPU 1", "gpu_uuid": "GPU-BBB", "used_memory_mib": 800,
            "total_memory_mib": 8192, "capacity_percent": 10.0, "source": "nvidia-smi PID+UUID join",
            "confidence": "high", "semantics": "Whole runtime-process GPU allocation.",
        })
        report = evaluate_load_fit(_snapshot(instance), _selection())

        self.assertEqual(report["instance_attribution"]["status"], "exact_instance")
        buffers = report["placement"]["exact_model_buffers"]["records"]
        self.assertEqual({item["pid"] for item in buffers}, {303})
        self.assertEqual({item["runtime"] for item in buffers}, {"llama.cpp"})
        self.assertEqual({item["gpu_uuid"] for item in buffers}, {"GPU-AAA", "GPU-BBB"})
        process_memory = report["placement"]["process_gpu_memory"]["records"]
        self.assertEqual({item["gpu_uuid"] for item in process_memory}, {"GPU-AAA", "GPU-BBB"})
        self.assertEqual({item["pid"] for item in process_memory}, {303})

    def test_mismatched_path_or_endpoint_does_not_match(self) -> None:
        path_mismatch = _instance(404, 0, "GPU-AAA", model_path="/models/other.gguf")
        report = evaluate_load_fit(_snapshot(path_mismatch), _selection())
        self.assertEqual(report["placement"]["exact_model_buffers"]["status"], "unavailable")
        self.assertEqual(report["placement"]["exact_model_buffers"]["records"], [])

        endpoint_mismatch = _instance(405, 0, "GPU-AAA", endpoint="http://127.0.0.1:8080")
        report = evaluate_load_fit(_snapshot(endpoint_mismatch), _selection(endpoint="http://127.0.0.1:9999"))
        self.assertEqual(report["instance_attribution"]["matched_instance_count"], 0)
        self.assertEqual(report["placement"]["process_gpu_memory"]["records"], [])

    def test_missing_pid_withholds_process_allocation(self) -> None:
        report = evaluate_load_fit(_snapshot(_instance(None, 0, "GPU-AAA")), _selection())

        self.assertEqual(report["instance_attribution"]["status"], "unavailable")
        self.assertEqual(report["placement"]["exact_model_buffers"]["records"], [])
        self.assertEqual(report["placement"]["process_gpu_memory"]["records"], [])
        observation = report["instance_attribution"]["observations"][0]
        self.assertEqual(observation["identity_status"], "unavailable: exact PID missing")
        self.assertEqual(observation["placement"]["status"], "unavailable")

    def test_pid_selector_resolves_same_artifact_ambiguity(self) -> None:
        report = evaluate_load_fit(_snapshot(
            _instance(501, 0, "GPU-AAA", endpoint="http://127.0.0.1:8080"),
            _instance(502, 1, "GPU-BBB", endpoint="http://127.0.0.1:8081"),
        ), _selection(pid=502, endpoint="http://127.0.0.1:8081"))

        self.assertEqual(report["instance_attribution"]["status"], "exact_instance")
        self.assertEqual({item["pid"] for item in report["placement"]["exact_model_buffers"]["records"]}, {502})
        self.assertEqual({item["gpu_uuid"] for item in report["placement"]["process_gpu_memory"]["records"]}, {"GPU-BBB"})

    def test_matching_model_record_is_selected_not_first_loaded_record(self) -> None:
        instance = _instance(601, 0, "GPU-AAA")
        instance["loaded_models"] = [
            {"model_id": "other.gguf", "artifact_path": "/models/other.gguf", "model_state_source": "llama.cpp /v1/models"},
            {"model_id": "selected.gguf", "artifact_path": MODEL_PATH, "model_state_source": "llama.cpp /v1/models"},
        ]
        report = evaluate_load_fit(_snapshot(instance), _selection())

        self.assertEqual(report["runtime_model"]["model_id"], "selected.gguf")
        self.assertEqual(report["runtime_model"]["model_path"], MODEL_PATH)
        self.assertEqual(report["model_identity"]["runtime_model_id"]["value"], "selected.gguf")
        self.assertEqual(report["instance_attribution"]["observations"][0]["instance"]["loaded_model_ids"], ["selected.gguf"])

    def test_multiple_loaded_model_records_for_selected_path_are_ambiguous(self) -> None:
        instance = _instance(602, 0, "GPU-AAA")
        instance["loaded_models"].append({
            "model_id": "second-alias", "artifact_path": MODEL_PATH,
            "model_state_source": "llama.cpp /v1/models",
        })
        report = evaluate_load_fit(_snapshot(instance), _selection())

        self.assertEqual(report["instance_attribution"]["status"], "ambiguous")
        self.assertEqual(report["runtime_model"]["identity_status"], "ambiguous model identity within one process")
        self.assertEqual(report["placement"]["exact_model_buffers"]["records"], [])
        self.assertEqual(report["instance_attribution"]["observations"][0]["placement"]["status"], "unavailable")

    def test_unassociated_ollama_runner_rss_is_unattributed(self) -> None:
        parent = {
            "runtime": "ollama", "pid": 701, "rss_bytes": 1000,
            "endpoint_candidates": [{"url": "http://127.0.0.1:11434"}],
            "field_evidence": {"rss_bytes": {"source": "synthetic /proc", "confidence": "high"}},
            "loaded_models": [{"model_id": "fixture:latest", "name": "fixture:latest"}],
            "instance_relationship": {"type": "service"},
        }
        runner = {
            "runtime": "llama.cpp", "pid": 702, "rss_bytes": 2000,
            "model_path_candidate": "/models/possibly-other.gguf", "model_path_source": "process command line",
            "endpoint_candidates": [], "instance_relationship": {"type": "ollama_managed_runner", "parent_pid": 701},
            "field_evidence": {"rss_bytes": {"source": "synthetic /proc", "confidence": "high"}},
            "placement": {"status": "reported", "model_buffers": [], "context_compute_buffers": []},
        }
        endpoint = {
            "runtime": "ollama", "url": "http://127.0.0.1:11434", "pids": [701],
            "mapping_confidence": "low",
            "loaded_models": [{"model_id": "fixture:latest", "name": "fixture:latest", "size_vram_bytes": 800}],
        }
        snapshot = {
            "schema_version": "1.3", "generated_at_epoch": 1, "instances": [parent, runner],
            "endpoints": [endpoint], "gpu_telemetry": {"gpus": []},
        }
        report = evaluate_load_fit(snapshot, {"kind": "ollama", "runtime_id": "fixture:latest"})

        rss = report["host_memory"]["process_rss"]
        self.assertEqual(rss["status"], "unavailable")
        self.assertEqual(rss["records"], [])
        unattributed = report["host_memory"]["unattributed_process_rss"]
        self.assertEqual(unattributed["status"], "unattributed")
        self.assertEqual({item["pid"] for item in unattributed["records"]}, {701, 702})
        self.assertEqual(report["placement"]["process_gpu_memory"]["records"], [])


if __name__ == "__main__":
    unittest.main()
