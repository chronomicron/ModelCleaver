"""Read-only Linux runtime and model-placement snapshot CLI.

The module inspects accessible `/proc` process metadata, local runtime APIs, selected
llama.cpp process/journal startup logs, and optional `nvidia-smi` telemetry. It does
not discover arbitrary user-created `tee` or redirected log files. It never starts or
stops services and never reads model weight files. The JSON schema is
designed for later consumption by the GUI; placement claims always carry source and
confidence.

Entry point: ``python -m model_cleaver.tools.inventory.model_inspector`` / ``mc-models``.
Version history: see Git history for this file."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import islice
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat as stat_module
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


SCHEMA_VERSION = "1.3"
API_TIMEOUT_SECONDS = 1.5
COMMAND_TIMEOUT_SECONDS = 3.0
MAX_PROC_ENTRIES = 65536
MAX_CMDLINE_BYTES = 256 * 1024
MAX_ENVIRON_BYTES = 1024 * 1024
MAX_LOG_BYTES = 1024 * 1024
MAX_FDS_PER_PROCESS = 4096
MAX_JOURNAL_ENTRIES = 2000
MAX_JOURNAL_PROBES = 32
JOURNAL_BUDGET_SECONDS = 6.0

# Extend this table with a process marker and probe kind when adding a runtime
# adapter. Unknown-but-recognized processes use the conservative ``other`` path.
RUNTIME_ADAPTERS = {
    "ollama": {"markers": ("ollama",), "probe": "ollama"},
    "llama.cpp": {"markers": ("llama-server",), "probe": "llama.cpp"},
    "other": {"markers": ("vllm", "text-generation-launcher", "tritonserver", "koboldcpp", "aphrodite", "lmstudio", "llamafile", "exllama"), "probe": None},
}


def _harness_name(runtime: str) -> str:
    return {"ollama": "Ollama", "llama.cpp": "llama.cpp llama-server", "other": "Other detected AI runtime"}.get(runtime, runtime)


def _name_parameter_hint(*values: str | None) -> dict[str, Any]:
    for value in values:
        if not value:
            continue
        match = re.search(r"(?<![A-Za-z0-9])(?P<count>\d+(?:\.\d+)?)\s*(?P<unit>[bBmM])\b", value)
        if match:
            return {"value": f"{match.group('count')}{match.group('unit').upper()}",
                    "source": "model ID/name/path inference", "confidence": "low",
                    "semantics": "Name-derived hint only; not verified metadata and not used to estimate weight bytes."}
    return {"value": None, "source": None, "confidence": "unknown",
            "semantics": "No obvious parameter-count token found in the model ID/name/path."}


def _name_quantization_hint(*values: str | None) -> dict[str, Any]:
    for value in values:
        if not value:
            continue
        match = re.search(r"(?<![A-Za-z0-9])(?:IQ\d(?:_[A-Z0-9]+)+|Q\d(?:_[A-Z0-9]+)*)(?![A-Za-z0-9])", value, re.I)
        if match:
            return {"value": match.group(0).upper(), "source": "model ID/name/path inference", "confidence": "low",
                    "semantics": "Filename-derived hint only; not verified from the artifact or runtime."}
    return {"value": None, "source": None, "confidence": "unknown", "semantics": "No obvious quantization token found in the model ID/name/path."}


def _name_format_hint(*values: str | None) -> dict[str, Any]:
    for value in values:
        if not value:
            continue
        suffix = Path(value).suffix.lower().lstrip(".")
        if suffix:
            return {"value": suffix.upper(), "source": "model path suffix inference", "confidence": "low",
                    "semantics": "Path suffix only; artifact contents were not read."}
    return {"value": None, "source": None, "confidence": "unknown", "semantics": "No format suffix found in the model path."}


def _read_bytes(path: Path, limit: int, *, tail: bool = False) -> bytes | None:
    try:
        with path.open("rb") as stream:
            stat = path.stat()
            if tail and stat.st_size > limit:
                stream.seek(max(0, stat.st_size - limit))
            return stream.read(limit)
    except OSError:
        return None


def _proc_stat(pid_dir: Path) -> dict[str, Any]:
    """Read process identity, RSS, and cumulative CPU time without failing the scan."""
    result: dict[str, Any] = {"rss_bytes": None, "cpu_time_seconds": None, "start_ticks": None, "parent_pid": None}
    try:
        raw = (pid_dir / "stat").read_text(errors="replace")
        # comm is parenthesized and may contain spaces or parentheses; split after
        # the final ')' so stat field positions remain reliable.
        fields = raw[raw.rfind(")") + 2:].split()
        clock_ticks = os.sysconf("SC_CLK_TCK")
        page_size = os.sysconf("SC_PAGE_SIZE")
        result["parent_pid"] = int(fields[1])
        result["cpu_time_seconds"] = (int(fields[11]) + int(fields[12])) / clock_ticks
        result["start_ticks"] = int(fields[19])
        statm = (pid_dir / "statm").read_text(errors="replace").split()
        result["rss_bytes"] = int(statm[1]) * page_size
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return result


def _read_process(pid_dir: Path) -> dict[str, Any] | None:
    pid = int(pid_dir.name)
    raw_cmdline = _read_bytes(pid_dir / "cmdline", MAX_CMDLINE_BYTES)
    if raw_cmdline is None:
        return None
    argv = [part.decode(errors="replace") for part in raw_cmdline.split(b"\0") if part]
    try:
        comm = (pid_dir / "comm").read_text(errors="replace").strip()
    except OSError:
        comm = ""
    try:
        executable = os.readlink(pid_dir / "exe")
    except OSError:
        executable = ""
    executable_identity = None
    if executable:
        try:
            executable_stat = (pid_dir / "exe").stat()
            executable_identity = {
                "size_bytes": executable_stat.st_size,
                "mtime_ns": executable_stat.st_mtime_ns,
                "source": f"/proc/{pid}/exe stat",
                "confidence": "medium",
                "semantics": "Executable file identity only; not a runtime version string.",
            }
        except OSError:
            pass
    env: dict[str, str] = {}
    raw_env = _read_bytes(pid_dir / "environ", MAX_ENVIRON_BYTES)
    if raw_env is not None:
        for item in raw_env.split(b"\0"):
            name, sep, value = item.partition(b"=")
            if sep and name in {b"OLLAMA_HOST", b"CUDA_VISIBLE_DEVICES"}:
                env[name.decode()] = value.decode(errors="replace")
    folded = " ".join([comm, executable, *argv]).casefold()
    runtime = None
    if Path(executable).name.casefold() == "ollama" or re.search(r"\bollama\s+serve\b", folded):
        runtime = "ollama"
    elif Path(executable).name == "llama-server" or any(Path(arg).name == "llama-server" for arg in argv):
        runtime = "llama.cpp"
    else:
        for marker in RUNTIME_ADAPTERS["other"]["markers"]:
            if marker in folded:
                runtime = "other"
                break
    if runtime is None:
        return None
    stat = _proc_stat(pid_dir)
    parent_process_name = None
    if isinstance(stat.get("parent_pid"), int) and stat["parent_pid"] > 0:
        try:
            parent_process_name = (pid_dir.parent / str(stat["parent_pid"]) / "comm").read_text(errors="replace").strip() or None
        except OSError:
            pass
    command_truncated = len(raw_cmdline) >= MAX_CMDLINE_BYTES
    model_path = _option_value(argv, ("--model", "-m"))
    return {
        "pid": pid,
        "runtime": runtime,
        "process_name": comm or "Unknown",
        "executable_path": executable or None,
        "executable_identity": executable_identity,
        "command_line": shlex.join(argv) if argv else None,
        "model_path_candidate": model_path,
        "model_id_candidate": _option_value(argv, ("--model-id", "--model_name", "--model-name", "-n")),
        "argv": argv,
        "environment": env,
        "command_line_truncated": command_truncated,
        "rss_bytes": stat["rss_bytes"],
        "cpu_time_seconds": stat["cpu_time_seconds"],
        "start_ticks": stat["start_ticks"],
        "parent_pid": stat["parent_pid"],
        "parent_process_name": parent_process_name,
        "_socket_inodes": _process_socket_inodes(pid_dir),
    }


def _process_socket_inodes(pid_dir: Path) -> set[str]:
    inodes: set[str] = set()
    try:
        with os.scandir(pid_dir / "fd") as entries:
            for entry in entries:
                if len(inodes) >= MAX_FDS_PER_PROCESS:
                    break
                try:
                    target = os.readlink(entry.path)
                except OSError:
                    continue
                match = re.fullmatch(r"socket:\[(\d+)\]", target)
                if match:
                    inodes.add(match.group(1))
    except OSError:
        pass
    return inodes


def _listening_sockets() -> list[dict[str, Any]]:
    """Read TCP listen sockets; permission-limited ownership remains unknown."""
    sockets = []
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = table.read_text(errors="replace").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 10 or fields[3] != "0A":
                continue
            try:
                port = int(fields[1].rsplit(":", 1)[1], 16)
                inode = fields[9]
            except (ValueError, IndexError):
                continue
            sockets.append({"port": port, "inode": inode, "family": "tcp6" if table.name.endswith("tcp6") else "tcp"})
    return sockets


def _option_value(argv: list[str], names: tuple[str, ...]) -> str | None:
    for index, token in enumerate(argv):
        for name in names:
            if token == name and index + 1 < len(argv):
                return argv[index + 1]
            if token.startswith(name + "="):
                return token.partition("=")[2]
    return None


def _local_endpoint(raw: str, runtime: str, source: str) -> tuple[str, int, str] | None:
    candidate = raw.strip()
    if not candidate:
        return None
    if "://" not in candidate:
        candidate = "http://" + candidate.lstrip("/")
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(candidate)
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError:
        return None
    if not port:
        port = 11434 if runtime == "ollama" else 8080
    if host in {"0.0.0.0", "::", "[::]", "localhost", "127.0.0.1", "::1"}:
        probe_host = "127.0.0.1"
    else:
        # Don't send requests to arbitrary interfaces or remote hosts.
        return host, port, "not probed: host is not loopback"
    return probe_host, port, source


def _process_endpoints(process: dict[str, Any], sockets: list[dict[str, Any]], inode_pids: dict[str, list[int]]) -> list[dict[str, Any]]:
    runtime = process["runtime"]
    argv = process["argv"]
    endpoints: dict[tuple[str, int], str] = {}
    if runtime == "ollama":
        raw_host = process["environment"].get("OLLAMA_HOST", "")
        if raw_host:
            parsed = _local_endpoint(raw_host, runtime, "OLLAMA_HOST environment")
            if parsed:
                endpoints[(parsed[0], parsed[1])] = parsed[2]
        if not raw_host:
            # Ollama convention; only probe it when associated with an Ollama process.
            endpoints[("127.0.0.1", 11434)] = "Ollama default endpoint; PID-to-port association may be uncertain"
    else:
        host = _option_value(argv, ("--host", "--hostname", "-H")) or "127.0.0.1"
        port_text = _option_value(argv, ("--port", "-p"))
        if port_text:
            try:
                port = int(port_text)
                endpoint_host = f"[{host}]:{port}" if ":" in host and not host.startswith("[") else f"{host}:{port}"
                parsed = _local_endpoint(endpoint_host, runtime, "process arguments")
                if parsed:
                    endpoints[(parsed[0], parsed[1])] = parsed[2]
            except ValueError:
                pass
    owned_inodes = process.get("_socket_inodes", set())
    for item in sockets:
        if item["inode"] in owned_inodes:
            endpoints[("127.0.0.1", item["port"])] = "listening socket owned by this PID"
        elif process["pid"] in inode_pids.get(item["inode"], []):
            endpoints[("127.0.0.1", item["port"])] = "listening socket owned by this PID"
    if runtime == "llama.cpp" and not endpoints:
        endpoints[("127.0.0.1", 8080)] = "llama-server default port; endpoint association is uncertain"
    return [{"host": host, "port": port, "url": f"http://{host}:{port}", "source": source}
            for (host, port), source in sorted(endpoints.items())]


def _http_json(url: str, timeout: float = API_TIMEOUT_SECONDS) -> dict[str, Any] | None:
    request = Request(url, headers={"User-Agent": "ModelCleaver-ModelInspector/1"})
    try:
        # A local endpoint must not redirect a diagnostic request to an arbitrary
        # remote URL. Refuse redirects instead of following urllib's default.
        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None
        with build_opener(NoRedirect, ProxyHandler({})).open(request, timeout=timeout) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            return None
        payload = json.loads(raw)
        return payload if isinstance(payload, dict) else None
    except (OSError, HTTPError, URLError, TimeoutError, json.JSONDecodeError, UnicodeError, ValueError):
        return None


def _human_bytes(value: int | float | None) -> str:
    if not isinstance(value, (int, float)):
        return "Unknown"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return "Unknown"


def _ollama_models(endpoint: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    host = endpoint["host"]
    if endpoint["source"].startswith("not probed"):
        return None, None
    base = f"http://{host}:{endpoint['port']}"
    tags = _http_json(base + "/api/tags")
    ps = _http_json(base + "/api/ps") if tags is not None else None
    models = ps.get("models", []) if isinstance(ps, dict) else []
    if not isinstance(models, list):
        models = []
    rows = []
    for item in models:
        if not isinstance(item, dict):
            continue
        size = item.get("size") if isinstance(item.get("size"), (int, float)) else None
        size_vram = item.get("size_vram") if isinstance(item.get("size_vram"), (int, float)) else None
        host_share = max(0, size - size_vram) if size is not None and size_vram is not None else None
        vram_fraction = size_vram / size if size and size_vram is not None else None
        processor = item.get("processor")
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        if processor is None:
            processor = details.get("processor")
        model_metadata = {}
        for field, api_key in (("parameter_size", "parameter_size"), ("quantization_level", "quantization_level"), ("format", "format")):
            value = details.get(api_key)
            model_metadata[field] = {"value": value if value not in (None, "") else None,
                                     "source": "Ollama /api/ps details" if value not in (None, "") else None,
                                     "confidence": "high" if value not in (None, "") else "unknown"}
        context_length = item.get("context_length")
        context_source = "Ollama /api/ps context_length"
        if context_length is None:
            context_length = details.get("context_length")
            context_source = "Ollama /api/ps details context_length"
        if not isinstance(context_length, int) or isinstance(context_length, bool) or context_length <= 0:
            context_length = None
        model_name = item.get("name") or item.get("model") or "Unknown"
        rows.append({
            "name": model_name,
            "model_id": model_name,
            "digest": item.get("digest"),
            "digest_source": "Ollama /api/ps" if item.get("digest") else None,
            "digest_confidence": "high" if item.get("digest") else "unknown",
            "model_metadata": model_metadata,
            "model_runtime_metadata": {
                "context_length": {"value": context_length,
                                   "source": context_source if context_length is not None else None,
                                   "confidence": "high" if context_length is not None else "unknown"},
            },
            "name_inferred_parameter_hint": _name_parameter_hint(str(model_name)),
            "name_inferred_quantization_hint": _name_quantization_hint(str(model_name)),
            "state": "loaded (reported by Ollama /api/ps)",
            "model_state_source": "Ollama /api/ps",
            "model_state_confidence": "high",
            "exact_model_id_source": "Ollama /api/ps",
            "exact_model_id_confidence": "high",
            "artifact_path": None,
            "artifact_path_status": "Ollama /api/ps does not expose the managed model file path.",
            "loaded_since": None,
            "loaded_since_source": None,
            "loaded_since_confidence": "unknown; Ollama /api/ps does not expose a reliable model load timestamp",
            "size_bytes": size,
            "size_vram_bytes": size_vram,
            "vram_share_of_reported_size": vram_fraction,
            "host_side_remainder_estimate_bytes": host_share,
            "host_side_remainder_semantics": "Estimate from API size minus size_vram; not proof of CPU-executed layers and may include accounting differences.",
            "processor_placement": processor,
            "processor_placement_source": "Ollama /api/ps field" if processor is not None else None,
            "placement_assessment": {
                "status": "reported" if size_vram is not None or processor is not None else "unavailable",
                "kind": "ollama_reported_aggregate",
                "source": "Ollama /api/ps",
                "confidence": "high" if size_vram is not None or processor is not None else "unknown",
                "size_vram_bytes": size_vram,
                "processor_placement": processor,
                "gpu_device_split_available": False,
                "semantics": "Runtime-reported aggregate model allocation; Ollama does not provide a per-GPU or weight/KV/compute/projector breakdown here.",
            },
            "source": "Ollama /api/ps",
            "confidence": "high for the API-reported aggregate values; placement details only as reported",
        })
    tags_models = tags.get("models", []) if isinstance(tags, dict) else []
    available_details = []
    if isinstance(tags_models, list):
        by_name = {}
        for item in tags_models:
            if isinstance(item, dict) and (item.get("name") or item.get("model")):
                name = str(item.get("name") or item.get("model"))
                by_name[name] = {"model_id": name, "digest": item.get("digest"), "size_bytes": item.get("size"),
                                 "source": "Ollama /api/tags", "confidence": "high"}
        available_details = [by_name[name] for name in sorted(by_name)]
    available_models = [item["model_id"] for item in available_details]
    version_response = _http_json(base + "/api/version") if tags is not None else None
    runtime_version = version_response.get("version") if isinstance(version_response, dict) else None
    rows.sort(key=lambda item: str(item["name"]))
    return rows if ps is not None else None, {"responding": tags is not None, "tags_responding": tags is not None,
                  "ps_responding": ps is not None, "available_models": available_models,
                  "available_model_details": available_details,
                  "version": runtime_version,
                  "version_source": "Ollama /api/version" if runtime_version else None,
                  "source": "Ollama /api/tags, /api/ps, and /api/version"}


_BUFFER_RE = re.compile(
    r"(?P<device>CUDA\d+|CPU_Mapped|CPU|CUDA_Host)\s+(?P<kind>model|KV|compute|output) buffer size\s*=\s*(?P<amount>[\d.]+)\s*(?P<unit>bytes|B|KiB|MiB|GiB|KB|MB|GB)?",
    re.IGNORECASE,
)
_UNIT_BYTES = {"b": 1, "bytes": 1, "kib": 1024, "kb": 1000, "mib": 1024**2, "mb": 1000**2, "gib": 1024**3, "gb": 1000**3}
_OFFLOAD_RE = re.compile(
    r"\b(?:offloaded\s+)?(?P<count>\d+)\s*/\s*(?P<total>\d+)\s+layers?\s+to\s+(?P<target>GPU|CPU)\b|"
    r"\boffloading\s+(?P<planned>\d+)\s+(?:repeating\s+)?layers?\s+to\s+(?P<planned_target>GPU|CPU)\b",
    re.IGNORECASE,
)


def _journal_start_epoch(process: dict[str, Any]) -> int | None:
    """Estimate process start from Linux boot time and /proc start ticks."""
    start_ticks = process.get("start_ticks")
    if not isinstance(start_ticks, int):
        return None
    try:
        boot_time = next(
            int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
            if line.startswith("btime ")
        )
        return boot_time + int(start_ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, StopIteration, ValueError, IndexError, TypeError):
        return None


def _journal_entries(pid: int, since_epoch: int | None, timeout_seconds: float) -> dict[str, Any]:
    """Read a bounded process-specific journal tail; never require sudo."""
    executable = shutil.which("journalctl")
    if not executable:
        return {"available": False, "entries": [], "reason": "journalctl is not installed or not on PATH"}
    if since_epoch is None:
        return {"available": False, "entries": [], "reason": "process start time unavailable; journal range cannot be matched safely"}
    command = [executable, "--no-pager", "--output=json", f"--since=@{since_epoch}", "-n", str(MAX_JOURNAL_ENTRIES), f"_PID={pid}"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "entries": [], "reason": f"journal query failed: {exc}"}
    if result.returncode:
        reason = result.stderr.strip() or f"journalctl exited with status {result.returncode}"
        return {"available": False, "entries": [], "reason": reason}
    entries = []
    for line in result.stdout.splitlines()[-MAX_JOURNAL_ENTRIES:]:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and isinstance(item.get("MESSAGE"), str):
            entries.append(item)
    return {"available": True, "entries": entries,
            "reason": "no process-specific journal entries in the bounded range" if not entries else None}


def _parse_placement_messages(entries: list[dict[str, Any]], source: str, confidence: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buffers = []
    offloads = []
    for entry in entries:
        message = entry.get("MESSAGE", "")
        buffer_match = _BUFFER_RE.search(message)
        if buffer_match:
            unit = (buffer_match.group("unit") or "B").casefold()
            amount = float(buffer_match.group("amount"))
            device = buffer_match.group("device").upper()
            kind = buffer_match.group("kind").casefold()
            role = ("gpu_model_buffer" if device.startswith("CUDA") and device != "CUDA_HOST" else "host_model_buffer") if kind == "model" else "runtime_context_or_compute_buffer"
            buffers.append({"device": device, "buffer_kind": kind, "role": role,
                            "bytes": int(amount * _UNIT_BYTES.get(unit, 1)), "source": source,
                            "confidence": confidence})
        offload_match = _OFFLOAD_RE.search(message)
        if offload_match:
            count = offload_match.group("count") or offload_match.group("planned")
            total = offload_match.group("total")
            target = offload_match.group("target") or offload_match.group("planned_target")
            offloads.append({"layers": int(count), "total_layers": int(total) if total else None,
                             "target": target.upper(), "phase": "planned" if offload_match.group("planned") else "reported",
                             "source": source, "confidence": confidence})
    return buffers, offloads


def _llama_journal_placement(process: dict[str, Any], processes_by_pid: dict[int, dict[str, Any]],
                              cache: dict[tuple[int, int | None], dict[str, Any]], probe_count: list[int],
                              deadline: float) -> dict[str, Any]:
    """Use journal placement only when PID or exact runner identity matches."""
    pid = process["pid"]
    start_epoch = _journal_start_epoch(process)

    def entries_for(query_pid: int, query_start: int | None) -> dict[str, Any]:
        cache_key = (query_pid, query_start)
        if cache_key not in cache:
            remaining = deadline - time.monotonic()
            if probe_count[0] >= MAX_JOURNAL_PROBES:
                cache[cache_key] = {"available": False, "entries": [], "reason": "journal probe limit reached for this snapshot"}
            elif remaining <= 0:
                cache[cache_key] = {"available": False, "entries": [], "reason": "journal time budget reached for this snapshot"}
            else:
                probe_count[0] += 1
                cache[cache_key] = _journal_entries(query_pid, query_start, min(COMMAND_TIMEOUT_SECONDS, remaining))
        return cache[cache_key]

    direct = entries_for(pid, start_epoch)
    buffers, offloads = _parse_placement_messages(direct["entries"], f"systemd journal _PID={pid}", "medium")
    if buffers or offloads:
        return {"available": True, "model_buffers": buffers, "offload_records": offloads,
                "source": "journal entries from the llama-server PID", "unresolved": []}

    parent_pid = process.get("parent_pid")
    parent = processes_by_pid.get(parent_pid)
    managed = (parent and parent.get("runtime") == "ollama") or "ollama" in str(process.get("parent_process_name", "")).casefold()
    if managed and isinstance(parent_pid, int):
        parent_entry_data = entries_for(parent_pid, start_epoch)
        entries = parent_entry_data["entries"]
        identifiers = [value for value in (process.get("model_path_candidate"), process.get("model_id_candidate")) if isinstance(value, str) and value]
        runner_pid = re.compile(rf"\b(?:pid|process|runner)\D{{0,24}}{pid}\b", re.IGNORECASE)
        anchors = []
        for entry in entries:
            message = entry.get("MESSAGE", "")
            if runner_pid.search(message) or any(identifier in message for identifier in identifiers):
                timestamp = entry.get("__REALTIME_TIMESTAMP")
                try:
                    anchors.append(int(timestamp))
                except (TypeError, ValueError):
                    continue
        if anchors:
            # Ollama writes runner startup/model identity and the resulting
            # llama.cpp placement records close together. Bound the join window
            # so another runner's unrelated buffers are not attached.
            joined = []
            for entry in entries:
                timestamp = entry.get("__REALTIME_TIMESTAMP")
                try:
                    moment = int(timestamp)
                except (TypeError, ValueError):
                    continue
                if min(abs(moment - anchor) for anchor in anchors) <= 30_000_000:
                    joined.append(entry)
            buffers, offloads = _parse_placement_messages(
                joined, f"systemd journal _PID={parent_pid}, matched to runner PID {pid} by exact identity/time", "medium"
            )
            if buffers or offloads:
                return {"available": True, "model_buffers": buffers, "offload_records": offloads,
                        "source": "Ollama parent journal; runner association matched by PID/model identity and time",
                        "unresolved": []}
        reason = parent_entry_data.get("reason") or "parent journal records could not be tied to this runner by exact PID/model identity"
    else:
        reason = "no matching placement records in this process journal"
    journal_reason = direct.get("reason")
    if journal_reason and "no process-specific" not in journal_reason:
        reason = f"{journal_reason}; {reason}"
    return {"available": False, "model_buffers": [], "offload_records": [],
            "source": "systemd journal", "unresolved": [reason]}


def _merge_llama_placement_logs(journal: dict[str, Any], process_logs: dict[str, Any]) -> dict[str, Any]:
    """Keep weight buffers separate from KV/compute/output buffers across sources."""
    journal_records = journal.get("model_buffers", [])
    process_records = process_logs.get("model_buffers", [])
    model_by_device = {
        (item["device"], item["buffer_kind"]): item
        for item in journal_records + process_records
        if item.get("buffer_kind") == "model"
    }
    context_by_device = {
        (item["device"], item["buffer_kind"]): item
        for item in journal_records + process_records
        if item.get("buffer_kind") != "model"
    }
    model_buffers = list(model_by_device.values())
    context_buffers = list(context_by_device.values())
    total_buffers = sum(item["bytes"] for item in model_buffers)
    for item in model_buffers:
        item["share_of_reported_model_buffers"] = item["bytes"] / total_buffers if total_buffers else None
        item["semantics"] = (
            "Host-mapped model buffer. This does not establish CPU-executed layers."
            if item["device"] == "CPU_MAPPED"
            else "Runtime startup model-buffer allocation; not an independent measurement or layer count."
        )
    for item in context_buffers:
        item["semantics"] = "Runtime-reported non-weight buffer; kept separate from model/weight buffers."
    sources = []
    if process_records:
        sources.append("process stdout/stderr retained log")
    if journal.get("available"):
        sources.append(journal.get("source", "systemd journal"))
    unresolved = []
    offloads = journal.get("offload_records", []) + process_logs.get("offload_records", [])
    if not model_buffers and not offloads:
        unresolved.append("No matching readable process or journal placement records were available; placement remains unknown.")
    unresolved.extend(journal.get("unresolved", []))
    return {
        "status": "reported" if model_buffers or offloads else "unknown",
        "available": bool(model_buffers or offloads),
        "model_buffers": model_buffers,
        "context_compute_buffers": context_buffers,
        "offload_records": offloads,
        "sources": sources,
        "journal_status": "reported" if journal.get("available") else "unavailable or unmatched",
        "journal_unresolved": journal.get("unresolved", []),
        "placement_summary": "Log-reported buffers and offload records only; no inference from RSS, device telemetry, or artifact size.",
        "logs_unavailable": process_logs.get("logs_unavailable", []),
        "unresolved": unresolved,
    }


def _gguf_split_estimate(process: dict[str, Any]) -> dict[str, Any]:
    """Estimate artifact-byte split only from an explicit llama.cpp tensor split.

    This is an approximation of model-weight distribution, not a measured
    buffer size: GGUF artifact bytes include metadata, and runtime split policy
    can differ from a simple proportional share. No host/CPU share is inferred.
    """
    model_path = process.get("model_path_candidate")
    if not isinstance(model_path, str) or not Path(model_path).is_absolute():
        return {"available": False, "reason": "No absolute local GGUF model path is available for a bounded file-size check."}
    path = Path(model_path)
    if path.suffix.casefold() != ".gguf":
        try:
            if path.resolve(strict=True).suffix.casefold() != ".gguf":
                return {"available": False, "reason": "Model path does not identify a GGUF artifact by path or symlink target."}
        except OSError:
            return {"available": False, "reason": "Model path is not a resolvable GGUF artifact."}
    try:
        artifact = path.stat()
    except OSError as exc:
        return {"available": False, "reason": f"GGUF artifact metadata is unavailable: {exc}"}
    if not stat_module.S_ISREG(artifact.st_mode) or artifact.st_size <= 0:
        return {"available": False, "reason": "GGUF path is not a non-empty regular file."}
    split_text = _option_value(process.get("argv", []), ("--tensor-split",))
    if not split_text:
        return {"available": False, "reason": "No explicit --tensor-split values were reported by this runtime process."}
    split_mode = _option_value(process.get("argv", []), ("--split-mode",))
    if split_mode != "layer":
        return {"available": False, "reason": "An explicit --split-mode layer setting is required for this conservative split estimate."}
    try:
        weights = [float(value.strip()) for value in split_text.split(",")]
    except ValueError:
        return {"available": False, "reason": "--tensor-split values could not be parsed as numeric weights."}
    if len(weights) < 2 or any(value < 0 for value in weights) or not any(weights):
        return {"available": False, "reason": "--tensor-split must provide at least two non-negative values with a positive total."}
    total_weight = sum(weights)
    shares = [value / total_weight for value in weights]
    estimates = [{"cuda_ordinal": index, "share": share, "estimated_artifact_bytes": int(artifact.st_size * share)}
                 for index, share in enumerate(shares) if share > 0]
    return {
        "available": True,
        "kind": "estimated_model_weight_artifact_proxy",
        "status": "estimated",
        "values": estimates,
        "artifact_path": model_path,
        "artifact_bytes": artifact.st_size,
        "runtime_split": split_text,
        "split_mode": split_mode,
        "source": "GGUF file stat plus explicit llama.cpp --tensor-split and --split-mode layer arguments",
        "confidence": "low",
        "semantics": "* Estimated weight distribution proxy from artifact bytes and explicit split proportions. GGUF metadata and runtime placement differences prevent exact weight-byte attribution; this does not estimate CPU/host bytes or KV/compute/projector buffers.",
    }


def _placement_assessment(placement: dict[str, Any], estimate: dict[str, Any]) -> dict[str, Any]:
    """Prefer runtime model buffers; use a supported estimate only as fallback."""
    if placement.get("model_buffers"):
        return {"status": "reported", "kind": "runtime_model_buffer", "source": "llama.cpp process/journal model-buffer records",
                "confidence": "medium", "semantics": "Runtime-reported model buffers; distinct from process-wide GPU memory."}
    if estimate.get("available"):
        return estimate
    return {"status": "unavailable", "kind": "unknown", "source": None, "confidence": "unknown",
            "reason": estimate.get("reason") or "No reliable model-placement inputs were available."}


def _llama_log_placement(pid: int) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    offloads: list[dict[str, Any]] = []
    unavailable = []
    for fd in (1, 2):
        path = Path(f"/proc/{pid}/fd/{fd}")
        try:
            target = os.readlink(path)
            stat = path.stat()
            if not Path(target).is_absolute() or not stat_module.S_ISREG(stat.st_mode):
                unavailable.append(f"fd {fd} is not a regular retained log file")
                continue
            content = _read_bytes(path, MAX_LOG_BYTES, tail=True)
            if content is None:
                unavailable.append(f"fd {fd} cannot be read")
                continue
            for line in content.decode(errors="replace").splitlines():
                match = _BUFFER_RE.search(line)
                if match:
                    unit = (match.group("unit") or "B").casefold()
                    amount = float(match.group("amount"))
                    byte_count = int(amount * _UNIT_BYTES.get(unit, 1))
                    device = match.group("device")
                    label = device.upper()
                    kind = match.group("kind").casefold()
                    role = ("gpu_model_buffer" if label.startswith("CUDA") and label != "CUDA_HOST" else "host_model_buffer") if kind == "model" else "runtime_context_or_compute_buffer"
                    records.append({"device": label, "buffer_kind": kind, "role": role, "bytes": byte_count,
                                    "source": f"/proc/{pid}/fd/{fd} startup log", "confidence": "medium"})
                offload_match = _OFFLOAD_RE.search(line)
                if offload_match:
                    count = offload_match.group("count") or offload_match.group("planned")
                    total_layers = offload_match.group("total")
                    target = offload_match.group("target") or offload_match.group("planned_target")
                    offloads.append({"layers": int(count), "total_layers": int(total_layers) if total_layers else None,
                                     "target": target.upper(), "phase": "planned" if offload_match.group("planned") else "reported",
                                     "source": f"/proc/{pid}/fd/{fd} startup log", "confidence": "medium"})
        except OSError:
            unavailable.append(f"fd {fd} is inaccessible or not retained")
    # Repeated log lines can occur after reloads. Keep the last observed amount by
    # device, because summing them would double count a server's buffer allocation.
    latest = {(record["device"], record["buffer_kind"]): record for record in records}
    buffers = [item for item in latest.values() if item["buffer_kind"] == "model"]
    other_buffers = [item for item in latest.values() if item["buffer_kind"] != "model"]
    total = sum(item["bytes"] for item in buffers)
    for item in buffers:
        item["share_of_reported_model_buffers"] = item["bytes"] / total if total else None
        if item["device"] == "CPU_MAPPED":
            item["semantics"] = "Host-mapped model buffer. This does not establish CPU-executed layers."
        else:
            item["semantics"] = "Runtime startup model-buffer allocation; not an independent measurement or layer count."
    for item in other_buffers:
        item["semantics"] = "Runtime-reported non-weight buffer; kept separate from model/weight-buffer placement."
    return {"available": bool(buffers or offloads), "model_buffers": buffers, "offload_records": offloads,
            "context_compute_buffers": other_buffers,
            "placement_summary": "Estimated shares among parsed model-buffer allocations only; not layer counts or whole-process memory.",
            "logs_unavailable": unavailable}


def _llama_api(endpoint: dict[str, Any]) -> dict[str, Any]:
    base = endpoint["url"]
    if endpoint["source"].startswith("not probed"):
        return {"responding": False, "source": endpoint["source"], "served_models": [], "placement": "unknown"}
    health = _http_json(base + "/health")
    models = _http_json(base + "/v1/models") if health is not None else None
    props = _http_json(base + "/props") if health is not None else None
    data = models.get("data", []) if isinstance(models, dict) else []
    served = [str(row.get("id")) for row in data if isinstance(row, dict) and row.get("id")]
    version = None
    version_source = None
    model_ftype = None
    n_ctx = None
    if isinstance(props, dict):
        for key in ("version", "build_info", "build"):
            if props.get(key) is not None:
                version = props[key]
                version_source = f"llama.cpp /props {key}"
                break
        model_ftype = props.get("model_ftype")
        n_ctx = props.get("n_ctx")
    model_runtime_metadata = {
        "model_ftype": {"value": model_ftype, "source": "llama.cpp /props model_ftype" if model_ftype is not None else None,
                        "confidence": "high" if model_ftype is not None else "unknown"},
        "context_length": {"value": n_ctx, "source": "llama.cpp /props n_ctx" if n_ctx is not None else None,
                            "confidence": "high" if n_ctx is not None else "unknown"},
    }
    return {"responding": health is not None, "health": health, "served_models": served,
            "properties": props, "source": "llama.cpp local /health, /v1/models, and optional /props",
            "version": version, "version_source": version_source,
            "version_confidence": "high" if version is not None else "unknown",
            "model_runtime_metadata": model_runtime_metadata,
            "placement": "unknown unless accessible startup logs report model-buffer allocations; these API responses do not provide a reliable per-device split"}


def _nvidia_telemetry() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "source": "nvidia-smi not found on PATH", "gpus": []}
    fields = "index,name,uuid,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    try:
        result = subprocess.run([executable, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "source": f"nvidia-smi query failed: {exc}", "gpus": []}
    if result.returncode:
        return {"available": False, "source": result.stderr.strip() or "nvidia-smi query failed", "gpus": []}
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 8)]
        if len(parts) < 8:
            continue
        def number(text: str) -> float | None:
            try:
                return float(text)
            except ValueError:
                return None
        gpus.append({"index": parts[0], "name": parts[1], "uuid": parts[2],
                     "memory_used_mib": number(parts[3]), "memory_total_mib": number(parts[4]),
                     "utilization_percent": number(parts[5]), "temperature_c": number(parts[6]),
                     "power_watts": number(parts[7]), "source": "nvidia-smi device-wide telemetry",
                     "confidence": "high for device-wide reported values; not attributed to a specific model"})
    app_command = [executable, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"]
    try:
        app_result = subprocess.run(app_command, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "source": "nvidia-smi", "gpus": gpus, "compute_apps_available": False,
                "compute_apps_reason": f"nvidia-smi compute-app query failed: {exc}", "compute_apps": []}
    compute_apps = []
    compute_apps_reason = None
    if app_result.returncode:
        compute_apps_reason = app_result.stderr.strip() or "nvidia-smi compute-app query failed"
    else:
        for line in app_result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",", 3)]
            if len(parts) < 4:
                continue
            try:
                pid = int(parts[1])
            except ValueError:
                continue
            try:
                used_mib = float(parts[3])
            except ValueError:
                used_mib = None
            compute_apps.append({"gpu_uuid": parts[0], "pid": pid, "process_name": parts[2],
                                 "used_memory_mib": used_mib, "source": "nvidia-smi --query-compute-apps",
                                 "confidence": "high for PID/GPU UUID and reported process memory"})
        if not compute_apps:
            compute_apps_reason = "nvidia-smi reported no parseable compute-app processes"
    return {"available": True, "source": "nvidia-smi", "gpus": gpus,
            "compute_apps_available": app_result.returncode == 0, "compute_apps_reason": compute_apps_reason,
            "compute_apps": compute_apps}


def _attach_process_gpu_memory(telemetry: dict[str, Any], instances: list[dict[str, Any]]) -> None:
    """Join nvidia-smi process rows to runtime PIDs and GPU UUIDs exactly."""
    by_uuid = {gpu.get("uuid"): gpu for gpu in telemetry.get("gpus", []) if gpu.get("uuid")}
    rows_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in telemetry.get("compute_apps", []):
        rows_by_pid[row["pid"]].append(row)
    for instance in instances:
        matched = []
        unresolved = []
        for row in rows_by_pid.get(instance.get("pid"), []):
            gpu = by_uuid.get(row.get("gpu_uuid"))
            if gpu is None:
                unresolved.append(f"GPU UUID {row.get('gpu_uuid') or 'unknown'} could not be matched to a device index/name")
                continue
            used_mib = row.get("used_memory_mib")
            total_mib = gpu.get("memory_total_mib")
            capacity_percent = used_mib / total_mib * 100 if isinstance(used_mib, (int, float)) and isinstance(total_mib, (int, float)) and total_mib > 0 else None
            matched.append({"gpu_index": gpu.get("index"), "gpu_name": gpu.get("name"), "gpu_uuid": row.get("gpu_uuid"),
                            "process_name": row.get("process_name"), "used_memory_mib": used_mib,
                            "total_memory_mib": total_mib, "capacity_percent": capacity_percent,
                            "source": row.get("source"), "confidence": row.get("confidence"),
                            "semantics": "Whole runtime-process GPU allocation; may include weights, KV, compute, and other allocations."})
        if not telemetry.get("compute_apps_available"):
            reason = telemetry.get("compute_apps_reason") or "nvidia-smi compute-app data unavailable"
        elif not rows_by_pid.get(instance.get("pid")):
            reason = "No nvidia-smi compute-app row matched this exact process PID"
        elif unresolved and not matched:
            reason = "; ".join(unresolved)
        else:
            reason = None
        instance["gpu_process_memory"] = {
            "available": bool(matched), "devices": matched,
            "source": "nvidia-smi compute-app PID joined to GPU UUID and device inventory",
            "confidence": "high for process/GPU attribution when both joins match exactly" if matched else "unknown",
            "semantics": "Whole process GPU memory, not model-specific weight placement.",
            "unresolved": unresolved, "reason": reason,
        }


def collect_snapshot(previous: dict[str, Any] | None = None, elapsed_seconds: float | None = None) -> dict[str, Any]:
    """Collect one bounded snapshot; unknown process metadata is left null."""
    processes = []
    try:
        with os.scandir("/proc") as entries:
            pid_dirs = [Path(entry.path) for entry in islice((entry for entry in entries if entry.name.isdigit()), MAX_PROC_ENTRIES)]
    except OSError:
        pid_dirs = []
    for pid_dir in pid_dirs:
        process = _read_process(pid_dir)
        if process:
            processes.append(process)
    processes_by_pid = {process["pid"]: process for process in processes}

    def process_order(process: dict[str, Any]) -> tuple[Any, ...]:
        parent = processes_by_pid.get(process.get("parent_pid"))
        if process["runtime"] == "ollama":
            return (0, process["pid"], 0)
        if process["runtime"] == "llama.cpp" and parent and parent.get("runtime") == "ollama":
            return (0, parent["pid"], 1, process["pid"])
        if process["runtime"] == "llama.cpp":
            return (1, process["pid"], 0)
        return (2, process["runtime"], process["pid"])
    sockets = _listening_sockets()
    inode_pids: dict[str, list[int]] = defaultdict(list)
    for process in processes:
        for inode in process.pop("_socket_inodes", set()):
            inode_pids[inode].append(process["pid"])
    pid_to_endpoints: dict[int, list[dict[str, Any]]] = {}
    endpoints_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for process in processes:
        candidates = _process_endpoints(process, sockets, inode_pids)
        pid_to_endpoints[process["pid"]] = candidates
        for endpoint in candidates:
            key = (process["runtime"], endpoint["host"], endpoint["port"])
            current = endpoints_by_key.setdefault(key, {**endpoint, "runtime": process["runtime"], "pids": [], "mapping_confidence": "medium"})
            if process["pid"] not in current["pids"]:
                current["pids"].append(process["pid"])
            if "listening socket owned by this PID" in endpoint["source"]:
                current["mapping_confidence"] = "high"
            elif "uncertain" in endpoint["source"]:
                current["mapping_confidence"] = "low"

    # Multiple processes can inherit or share one listening socket. In that case
    # the endpoint API is probed once, but its response must not be attributed to
    # each PID as if the mapping were unique.
    for endpoint in endpoints_by_key.values():
        if len(endpoint["pids"]) > 1:
            endpoint["mapping_confidence"] = "low"
            endpoint["mapping_note"] = "Multiple detected PIDs share this runtime endpoint candidate; API model state is not uniquely attributable."
        else:
            endpoint["mapping_note"] = "One detected process mapped to this endpoint candidate."

    runtime_instances = []
    journal_cache: dict[tuple[int, int | None], dict[str, Any]] = {}
    journal_probe_count = [0]
    journal_deadline = time.monotonic() + JOURNAL_BUDGET_SECONDS
    for process in sorted(processes, key=process_order):
        endpoints = pid_to_endpoints.get(process["pid"], [])
        endpoint_confidences = [endpoints_by_key[(process["runtime"], item["host"], item["port"])]["mapping_confidence"]
                                for item in endpoints if (process["runtime"], item["host"], item["port"]) in endpoints_by_key]
        instance_mapping_confidence = "low" if "low" in endpoint_confidences else "high" if endpoint_confidences and all(value == "high" for value in endpoint_confidences) else "medium" if endpoint_confidences else "unknown"
        parent = processes_by_pid.get(process.get("parent_pid"))
        ollama_parent = bool(process["runtime"] == "llama.cpp" and (
            (parent and parent.get("runtime") == "ollama")
            or "ollama" in str(process.get("parent_process_name", "")).casefold()
        ))
        if ollama_parent:
            relationship = {"type": "ollama_managed_runner", "parent_pid": process.get("parent_pid"),
                            "parent_process": process.get("parent_process_name") or "Ollama process",
                            "source": f"/proc/{process['pid']}/stat PPID and parent comm",
                            "confidence": "high"}
            harness_name = "Ollama-managed llama.cpp runner"
        elif process["runtime"] == "llama.cpp":
            relationship = {"type": "separate_llama_server_process", "parent_pid": process.get("parent_pid"),
                            "parent_process": process.get("parent_process_name"),
                            "source": f"/proc/{process['pid']}/stat PPID and parent comm",
                            "confidence": "high" if process.get("parent_process_name") else "unknown"}
            harness_name = "llama.cpp llama-server"
        else:
            relationship = None
            harness_name = _harness_name(process["runtime"])
        instance: dict[str, Any] = {
            "runtime": process["runtime"], "harness_name": harness_name,
            "pid": process["pid"], "process_name": process["process_name"],
            "parent_pid": process.get("parent_pid"),
            "parent_process_name": process.get("parent_process_name"),
            "instance_relationship": relationship,
            "executable_path": process["executable_path"], "command_line": process["command_line"],
            "runtime_version": None,
            "runtime_version_source": None,
            "runtime_version_confidence": "unknown",
            "executable_identity": process["executable_identity"],
            "process_state": "running process detected",
            "runtime_state": "unknown until the associated endpoint responds",
            "runtime_state_source": "Linux /proc process metadata; API readiness not yet checked",
            "runtime_state_confidence": "high for process presence; unknown for readiness",
            "model_path_candidate": process["model_path_candidate"],
            "model_id_candidate": process["model_id_candidate"],
            "model_id_candidate_source": "process command line" if process["model_id_candidate"] else None,
            "model_id_candidate_confidence": "medium; argv hint only, not proof of loaded state" if process["model_id_candidate"] else "unknown",
            "model_path_source": "process command line" if process["model_path_candidate"] else None,
            "model_path_confidence": "high for configured argv value; file existence is not checked" if process["model_path_candidate"] else "unknown",
            "loaded_since": None,
            "loaded_since_source": None,
            "loaded_since_confidence": "unknown; runtime does not expose a reliable load timestamp through inspected interfaces",
            "field_evidence": {
                "pid": {"source": "Linux /proc directory name", "confidence": "high"},
                "executable_path": {"source": f"/proc/{process['pid']}/exe", "confidence": "high" if process["executable_path"] else "unknown"},
                "command_line": {"source": f"/proc/{process['pid']}/cmdline", "confidence": "high" if process["command_line"] else "unknown"},
                "rss_bytes": {"source": f"/proc/{process['pid']}/statm", "confidence": "high" if process["rss_bytes"] is not None else "unknown", "semantics": "Whole process RSS."},
                "cpu_time_seconds": {"source": f"/proc/{process['pid']}/stat", "confidence": "high" if process["cpu_time_seconds"] is not None else "unknown", "semantics": "Cumulative process CPU time."},
                "process_state": {"source": "Linux /proc process presence", "confidence": "high"},
            },
            "endpoint_candidates": endpoints, "rss_bytes": process["rss_bytes"],
            "cpu_time_seconds": process["cpu_time_seconds"],
            "endpoint_mapping_confidence": instance_mapping_confidence,
            "cpu_utilization_percent_since_previous_snapshot": None,
            "process_telemetry_semantics": "RSS and cumulative CPU time describe the whole process, not a model-specific allocation.",
            "source": "Linux /proc process metadata", "confidence": "high when readable; protected fields are null",
            "loaded_models": [], "placement": {"status": "unknown", "model_buffers": [], "unresolved": []},
        }
        if previous and elapsed_seconds and elapsed_seconds > 0:
            prior = next((item for item in previous.get("instances", [])
                          if item.get("pid") == process["pid"] and item.get("_start_ticks") == process["start_ticks"]), None)
            if prior and isinstance(prior.get("cpu_time_seconds"), (int, float)) and isinstance(process["cpu_time_seconds"], (int, float)):
                instance["cpu_utilization_percent_since_previous_snapshot"] = max(0.0, (process["cpu_time_seconds"] - prior["cpu_time_seconds"]) / elapsed_seconds * 100)
        instance["_start_ticks"] = process["start_ticks"]
        if process["runtime"] == "llama.cpp":
            placement = _llama_log_placement(process["pid"])
            journal = _llama_journal_placement(process, processes_by_pid, journal_cache, journal_probe_count, journal_deadline)
            # Prefer the server's retained log where duplicate device/kind
            # records occur, while preserving KV/compute/output as context data.
            instance["placement"] = _merge_llama_placement_logs(journal, placement)
            fallback_estimate = ({"available": False, "reason": "Direct runtime model-buffer records are present; measured records take priority."}
                                 if instance["placement"].get("model_buffers") else _gguf_split_estimate(process))
            instance["placement"]["assessment"] = _placement_assessment(instance["placement"], fallback_estimate)
        elif process["runtime"] == "other":
            instance["runtime_state"] = "running process detected; runtime readiness unsupported"
            instance["runtime_state_source"] = "Linux /proc process metadata"
            instance["runtime_state_confidence"] = "high for process presence; unknown for endpoint readiness"
        runtime_instances.append(instance)

    endpoint_reports = []
    for _key, endpoint in sorted(endpoints_by_key.items()):
        if endpoint["runtime"] == "ollama":
            models, api_status = _ollama_models(endpoint)
            report = {**endpoint, "harness_name": _harness_name(endpoint["runtime"]),
                      "api": api_status or {"responding": False, "source": "No local response or endpoint was not probed"},
                      "loaded_models": models or []}
            for instance in runtime_instances:
                if instance["runtime"] == "ollama" and instance["pid"] in endpoint["pids"]:
                    if endpoint["mapping_confidence"] == "low":
                        instance["runtime_state"] = "Ollama endpoint responded, but loaded-model state is not attributed to this PID (ambiguous mapping)"
                        instance["runtime_state_source"] = "Ollama API endpoint plus ambiguous PID mapping"
                        instance["runtime_state_confidence"] = "low"
                        instance["placement"]["unresolved"].append(endpoint.get("mapping_note", "Endpoint-to-PID mapping is ambiguous."))
                        continue
                    instance["loaded_models"].extend(models or [])
                    api = api_status or {}
                    instance["available_model_ids"] = api.get("available_models", [])
                    instance["available_model_ids_source"] = "Ollama /api/tags" if api_status else None
                    instance["available_model_ids_confidence"] = "high" if api_status and api.get("tags_responding") else "unknown"
                    instance["runtime_version"] = api.get("version")
                    instance["runtime_version_source"] = api.get("version_source")
                    instance["runtime_version_confidence"] = "high" if api.get("version") else "unknown"
                    if api.get("responding"):
                        if api.get("ps_responding"):
                            count = len(models or [])
                            instance["runtime_state"] = f"Ollama API responding; {count} model(s) reported loaded" if count else "Ollama API responding; no loaded model reported"
                            instance["runtime_state_source"] = "Ollama /api/tags and /api/ps"
                            instance["runtime_state_confidence"] = "high"
                        else:
                            instance["runtime_state"] = "Ollama API responding; loaded-model state unknown because /api/ps did not respond"
                            instance["runtime_state_source"] = "Ollama /api/tags; /api/ps unavailable"
                            instance["runtime_state_confidence"] = "high for API response; unknown for loaded-model state"
                    else:
                        instance["runtime_state"] = "process running; Ollama API not responding"
                        instance["runtime_state_source"] = "Linux /proc process metadata; Ollama API probe did not respond"
                        instance["runtime_state_confidence"] = "high for process presence; unavailable for model readiness"
                    if models is not None:
                        instance["placement"] = {"status": "reported" if models else "no_models_reported", "models": models,
                                                  "source": "Ollama /api/ps", "unresolved": [] if models else ["No loaded model was returned by /api/ps."]}
                        if instance["endpoint_mapping_confidence"] == "low":
                            instance["placement"]["unresolved"].append("The endpoint responded, but its mapping to this PID is uncertain because no owning listening socket was readable.")
                    else:
                        reason = "Ollama /api/tags responded, but /api/ps did not; loaded-model placement is unknown." if api.get("responding") else "Ollama API did not respond; exact loaded-model placement is unavailable."
                        instance["placement"]["unresolved"].append(reason)
        elif endpoint["runtime"] == "llama.cpp":
            api = _llama_api(endpoint)
            endpoint_models = [{"name": model_id, "model_id": model_id,
                                "state": "served (reported by llama.cpp /v1/models)",
                                "exact_model_id_source": "llama.cpp /v1/models",
                                "exact_model_id_confidence": "high",
                                "artifact_path": None,
                                "model_runtime_metadata": api.get("model_runtime_metadata", {}),
                                "source": "llama.cpp endpoint API; process attribution depends on PID mapping"}
                               for model_id in api.get("served_models", [])]
            report = {**endpoint, "harness_name": _harness_name(endpoint["runtime"]), "api": api,
                      "loaded_models": endpoint_models}
            for instance in runtime_instances:
                if instance["runtime"] == "llama.cpp" and instance["pid"] in endpoint["pids"]:
                    if endpoint["mapping_confidence"] == "low":
                        instance["runtime_state"] = "llama.cpp endpoint responded, but served model state is not attributed to this PID (ambiguous mapping)"
                        instance["runtime_state_source"] = "llama.cpp API endpoint plus ambiguous PID mapping"
                        instance["runtime_state_confidence"] = "low"
                        instance["placement"].setdefault("unresolved", []).append(endpoint.get("mapping_note", "Endpoint-to-PID mapping is ambiguous."))
                        continue
                    instance["served_models"] = api.get("served_models", [])
                    instance["endpoint_api"] = api
                    instance["runtime_version"] = api.get("version")
                    instance["runtime_version_source"] = api.get("version_source")
                    instance["runtime_version_confidence"] = api.get("version_confidence", "unknown")
                    if api.get("responding"):
                        instance["runtime_state"] = "llama.cpp API responding; model is served" if api.get("served_models") else "llama.cpp API responding; exact model ID unavailable"
                        instance["runtime_state_source"] = "llama.cpp /health and /v1/models"
                        instance["runtime_state_confidence"] = "high for endpoint readiness; model identity depends on /v1/models"
                    else:
                        instance["runtime_state"] = "llama-server process running; API readiness unknown"
                        instance["runtime_state_source"] = "Linux /proc process metadata; llama.cpp API probe did not respond"
                        instance["runtime_state_confidence"] = "high for process presence; unavailable for model readiness"
                    api_model_metadata = api.get("properties", {}).get("model_metadata", {}) if isinstance(api.get("properties"), dict) else {}
                    if not isinstance(api_model_metadata, dict):
                        api_model_metadata = {}
                    loaded_models = []
                    for model_id in api.get("served_models", []):
                        reported = {}
                        for key in ("parameter_size", "quantization_level", "format"):
                            value = api_model_metadata.get(key)
                            reported[key] = {"value": value if value not in (None, "") else None,
                                             "source": "llama.cpp /props model_metadata" if value not in (None, "") else None,
                                             "confidence": "high" if value not in (None, "") else "unknown"}
                        loaded_models.append({
                            "name": model_id,
                            "model_id": model_id,
                            "state": "served (reported by llama.cpp /v1/models)",
                            "model_state_source": "llama.cpp /v1/models",
                            "model_state_confidence": "high",
                            "exact_model_id_source": "llama.cpp /v1/models",
                            "exact_model_id_confidence": "high",
                            "artifact_path": instance["model_path_candidate"],
                            "artifact_path_source": instance["model_path_source"],
                            "artifact_path_confidence": instance["model_path_confidence"],
                            "model_metadata": reported,
                            "name_inferred_parameter_hint": _name_parameter_hint(model_id, instance["model_path_candidate"]),
                            "name_inferred_quantization_hint": _name_quantization_hint(model_id, instance["model_path_candidate"]),
                            "name_inferred_format_hint": _name_format_hint(instance["model_path_candidate"]),
                            "model_runtime_metadata": api.get("model_runtime_metadata", {}),
                            "loaded_since": None,
                            "loaded_since_confidence": "unknown; no reliable load timestamp exposed",
                        })
                    instance["loaded_models"] = loaded_models
                    report["loaded_models"] = loaded_models
                    instance["placement"].setdefault("unresolved", []).append(api["placement"])
        else:
            report = {**endpoint, "harness_name": _harness_name(endpoint["runtime"]),
                      "api": {"responding": None, "status": "unsupported adapter; no endpoint probe performed"}, "loaded_models": []}
        endpoint_reports.append(report)

    for instance in runtime_instances:
        if instance["runtime"] == "other":
            instance["placement"] = {"status": "unsupported", "model_buffers": [],
                                     "unresolved": ["No placement adapter is implemented for this runtime; weight placement is unknown."]}
        if instance["runtime"] == "llama.cpp" and not instance.get("served_models"):
            instance["placement"].setdefault("unresolved", []).append("Exact served model identity was not confirmed by the local API.")
    telemetry = _nvidia_telemetry()
    _attach_process_gpu_memory(telemetry, runtime_instances)
    for instance in runtime_instances:
        instance.pop("_start_ticks", None)
    prior_instances = [{**instance, "_start_ticks": processes_by_pid[instance["pid"]]["start_ticks"]}
                       for instance in runtime_instances]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_epoch": time.time(),
        "platform": {"system": "Linux", "kernel": os.uname().release if hasattr(os, "uname") else None},
        "field_semantics": {
            "confidence": "high means direct readable OS/API value; medium means runtime log or derived allocation; low means inferred association.",
            "source": "Every measurement names the Linux interface, local API, process log, or command that supplied it.",
            "unknown": "Unavailable, protected, unsupported, or unreported values are null/unknown and are not zero-filled.",
            "placement": "Model buffers and Ollama size_vram are runtime-reported. Starred llama.cpp split estimates use explicit tensor-split proportions and GGUF artifact bytes and are low-confidence proxies, not exact tensor-weight placement. Host remainder is an estimate, not CPU-executed layer count. CPU_Mapped and RSS do not prove CPU layer execution. Whole-process GPU allocation is distinct from model buffers and device-wide telemetry.",
            "cpu_utilization": "Watch-mode interval utilization is based on cumulative process CPU time and may exceed 100% when the process uses multiple cores.",
        },
        "instances": runtime_instances,
        "endpoints": endpoint_reports,
        "host_telemetry": {"source": "/proc", "runtime_process_count": len(runtime_instances),
                           "processes": [{key: instance.get(key) for key in ("pid", "runtime", "rss_bytes", "cpu_time_seconds", "cpu_utilization_percent_since_previous_snapshot", "source", "confidence")} for instance in runtime_instances]},
        "gpu_telemetry": telemetry,
        "_previous": {"instances": prior_instances},
    }


def _format_full_report(snapshot: dict[str, Any]) -> str:
    lines = [f"Model Cleaver placement inspector · schema {snapshot['schema_version']}"]
    telemetry_gpus = snapshot.get("gpu_telemetry", {}).get("gpus", [])
    gpu_telemetry_by_index = {str(gpu.get("index")): gpu for gpu in telemetry_gpus}
    instances = snapshot.get("instances", [])
    if not instances:
        lines.append("No supported or recognized AI runtime processes were detected in readable /proc entries.")
    for instance in instances:
        lines.extend(["", f"{instance.get('harness_name', instance['runtime'])} ({instance['runtime']}) · PID {instance['pid']} · {instance.get('process_name')}",
                      f"  Process state: {instance.get('process_state', 'Unknown')} ({instance.get('source', 'Unknown')})",
                      f"  Runtime/model state: {instance.get('runtime_state', 'Unknown')} [source: {instance.get('runtime_state_source', 'Unknown')}; confidence: {instance.get('runtime_state_confidence', 'unknown')}].",
                      f"  Executable: {instance.get('executable_path') or 'Unknown / inaccessible'}",
                      f"  Runtime version: {instance.get('runtime_version') or 'Unknown / not exposed'} (source: {instance.get('runtime_version_source') or 'not reported'}; confidence: {instance.get('runtime_version_confidence', 'unknown')}).",
                      f"  Command: {instance.get('command_line') or 'Unknown / inaccessible'}",
                      f"  Model path candidate: {instance.get('model_path_candidate') or 'Unknown / not exposed'} (source: {instance.get('model_path_source') or 'not reported'}; confidence: {instance.get('model_path_confidence', 'unknown')}).",
                      f"  Model ID argument candidate: {instance.get('model_id_candidate') or 'Unknown / not exposed'} (not proof of loaded state).",
                      f"  Endpoint mapping confidence: {instance.get('endpoint_mapping_confidence', 'unknown')}",
                      f"  Process RSS: {_human_bytes(instance.get('rss_bytes'))} (whole process; source: /proc/{instance['pid']}/statm)",
                      f"  CPU time: {instance.get('cpu_time_seconds') if instance.get('cpu_time_seconds') is not None else 'Unknown'} s cumulative (source: /proc/{instance['pid']}/stat); interval utilization: {instance.get('cpu_utilization_percent_since_previous_snapshot') if instance.get('cpu_utilization_percent_since_previous_snapshot') is not None else 'needs --watch sample'}"])
        process_gpu_memory = instance.get("gpu_process_memory", {})
        lines.append("  Per-process GPU memory (whole runtime process; weights + KV + compute + other, not model-specific):")
        if process_gpu_memory.get("available"):
            for device in process_gpu_memory.get("devices", []):
                used = device.get("used_memory_mib")
                total = device.get("total_memory_mib")
                used_text = _human_bytes(used * 1024**2) if isinstance(used, (int, float)) else "Unknown"
                total_text = _human_bytes(total * 1024**2) if isinstance(total, (int, float)) else "Unknown"
                capacity = device.get("capacity_percent")
                capacity_text = f"{capacity:.1f}% of capacity" if isinstance(capacity, (int, float)) else "capacity percentage unavailable"
                lines.append(f"    GPU {device.get('gpu_index')} {device.get('gpu_name')}: {used_text} / {total_text} ({capacity_text}) (source: {device.get('source')}; confidence: {device.get('confidence')}).")
        else:
            lines.append(f"    Unavailable: {process_gpu_memory.get('reason') or 'no exact PID/GPU UUID mapping'}")
        identity = instance.get("executable_identity")
        if identity:
            lines.append(f"  Executable identity: {identity.get('size_bytes')} bytes, mtime_ns {identity.get('mtime_ns')} (not a version string).")
        relationship = instance.get("instance_relationship")
        if relationship:
            if relationship.get("type") == "ollama_managed_runner":
                lines.append(f"  Process relationship: nested Ollama llama.cpp runner; child of PID {relationship.get('parent_pid')} ({relationship.get('parent_process')}).")
            else:
                lines.append(f"  Process relationship: separate llama-server process; parent PID {relationship.get('parent_pid')} ({relationship.get('parent_process') or 'unknown'}); not identified as an Ollama runner.")
        for endpoint in instance.get("endpoint_candidates", []):
            lines.append(f"  Endpoint candidate: {endpoint['url']} ({endpoint['source']}; mapping confidence: {instance.get('endpoint_mapping_confidence', 'unknown')})")
        if instance["runtime"] == "ollama":
            if not instance.get("loaded_models"):
                state = instance.get("runtime_state", "")
                message = "loaded state not attributed to this PID because endpoint mapping is ambiguous" if "ambiguous" in state else "unavailable or no model reported loaded"
                lines.append(f"  Loaded models / placement: {message}")
            available = instance.get("available_model_ids", [])
            if available:
                displayed = ", ".join(available[:12])
                if len(available) > 12:
                    displayed += f", … (+{len(available) - 12} more)"
                lines.append(f"  Available local model IDs (not necessarily loaded): {displayed}")
            for model in instance.get("loaded_models", []):
                lines.append(f"  LOADED MODEL: {model['name']} (exact ID; {model.get('state', 'state unknown')}; source: {model.get('exact_model_id_source')}; confidence: {model.get('exact_model_id_confidence')}).")
                lines.append(f"    Exact Ollama digest: {model.get('digest') or 'Unknown / not exposed'} (source: {model.get('digest_source') or 'not reported'}; confidence: {model.get('digest_confidence', 'unknown')}).")
                lines.append(f"    Loaded since: {model.get('loaded_since') or 'Unknown / not exposed'} (confidence: {model.get('loaded_since_confidence', 'unknown')}).")
                metadata = model.get("model_metadata", {})
                for key, label in (("parameter_size", "Runtime parameter size"), ("quantization_level", "Runtime quantization"), ("format", "Runtime format")):
                    fact = metadata.get(key, {})
                    lines.append(f"    {label}: {fact.get('value') or 'Unknown'} (source: {fact.get('source') or 'not reported'}; confidence: {fact.get('confidence', 'unknown')})")
                hint = model.get("name_inferred_parameter_hint", {})
                if hint.get("value"):
                    lines.append(f"    Name-inferred parameter hint: {hint['value']}* (source: {hint.get('source')}; confidence: {hint.get('confidence')}; not used to estimate file size).")
                quant_hint = model.get("name_inferred_quantization_hint", {})
                if quant_hint.get("value"):
                    lines.append(f"    Name-inferred quantization hint: {quant_hint['value']}* (source: {quant_hint.get('source')}; confidence: {quant_hint.get('confidence')}).")
                lines.append(f"    Artifact path: {model.get('artifact_path') or 'Unknown; Ollama API does not expose managed file path'}")
                lines.append(f"    API size: {_human_bytes(model.get('size_bytes'))}; aggregate GPU allocation: {_human_bytes(model.get('size_vram_bytes'))}; VRAM share: {model.get('vram_share_of_reported_size') if model.get('vram_share_of_reported_size') is not None else 'Unknown'} (source: {model.get('source')}; confidence: {model.get('confidence')}).")
                lines.append(f"    Host-side remainder estimate*: {_human_bytes(model.get('host_side_remainder_estimate_bytes'))}; {model['host_side_remainder_semantics']}")
                lines.append(f"    API processor placement: {model.get('processor_placement') or 'not reported'} (source: {model.get('processor_placement_source') or 'not reported'}; confidence: {model.get('processor_placement_confidence', 'unknown')}).")
                lines.append(f"    Placement semantics: {model.get('placement_assessment', {}).get('semantics', 'aggregate components are not separately identified')}.")
        elif instance["runtime"] == "llama.cpp":
            if instance.get("loaded_models"):
                for model in instance["loaded_models"]:
                    lines.append(f"  SERVED MODEL: {model['name']} (exact ID; {model['state']}; source: {model.get('exact_model_id_source')}; confidence: {model.get('exact_model_id_confidence')}).")
                    lines.append("    Artifact digest: Unknown (not computed; exact model path and serving endpoint are the available identity evidence).")
                    lines.append(f"    Loaded since: {model.get('loaded_since') or 'Unknown / not exposed'} (confidence: {model.get('loaded_since_confidence', 'unknown')}).")
                    lines.append(f"    Artifact path: {model.get('artifact_path') or 'Unknown / not exposed'}")
                    metadata = model.get("model_metadata", {})
                    for key, label in (("parameter_size", "Runtime parameter size"), ("quantization_level", "Runtime quantization"), ("format", "Runtime format")):
                        fact = metadata.get(key, {})
                        lines.append(f"    {label}: {fact.get('value') or 'Unknown'} (source: {fact.get('source') or 'not reported'}; confidence: {fact.get('confidence', 'unknown')})")
                    for key, label in (("model_ftype", "llama.cpp model type"), ("context_length", "Runtime context length")):
                        fact = model.get("model_runtime_metadata", {}).get(key, {})
                        lines.append(f"    {label}: {fact.get('value') if fact.get('value') is not None else 'Unknown'} (source: {fact.get('source') or 'not reported'}; confidence: {fact.get('confidence', 'unknown')}).")
                    hint = model.get("name_inferred_parameter_hint", {})
                    if hint.get("value"):
                        lines.append(f"    Name-inferred parameter hint: {hint['value']}* (source: {hint.get('source')}; confidence: {hint.get('confidence')}; not used to estimate file size).")
                    quant_hint = model.get("name_inferred_quantization_hint", {})
                    if quant_hint.get("value"):
                        lines.append(f"    Name-inferred quantization hint: {quant_hint['value']}* (source: {quant_hint.get('source')}; confidence: {quant_hint.get('confidence')}).")
                    format_hint = model.get("name_inferred_format_hint", {})
                    if format_hint.get("value"):
                        lines.append(f"    Name-inferred format hint: {format_hint['value']}* (source: {format_hint.get('source')}; confidence: {format_hint.get('confidence')}).")
            else:
                state = instance.get("runtime_state", "")
                message = "not attributed to this PID because endpoint mapping is ambiguous" if "ambiguous" in state else "Unknown (API did not confirm one)"
                lines.append(f"  Served model ID: {message}")
            placement = instance.get("placement", {})
            if placement.get("model_buffers"):
                model_buffers = placement["model_buffers"]
                gpu_buffers = []
                host_buffers = []
                for buffer in placement["model_buffers"]:
                    device = str(buffer.get("device", "Unknown"))
                    match = re.fullmatch(r"CUDA(\d+)", device)
                    if match:
                        gpu_buffers.append(buffer)
                        gpu = gpu_telemetry_by_index.get(match.group(1), {})
                        total_mib = gpu.get("memory_total_mib")
                        if isinstance(total_mib, (int, float)) and total_mib > 0:
                            total_bytes = total_mib * 1024**2
                            capacity_share = buffer["bytes"] / total_bytes * 100
                            capacity_text = f"{_human_bytes(total_bytes)} total ({capacity_share:.1f}% of capacity)"
                        else:
                            capacity_text = "total capacity unavailable"
                        utilization = gpu.get("utilization_percent")
                        utilization_text = f"{utilization:g}% live device utilization" if isinstance(utilization, (int, float)) else "live device utilization unknown"
                        if isinstance(gpu.get("memory_used_mib"), (int, float)):
                            whole_used = _human_bytes(gpu["memory_used_mib"] * 1024**2)
                            whole_device_text = f"; whole-device memory currently {whole_used} used"
                        else:
                            whole_device_text = ""
                        lines.append(
                            f"  GPU {match.group(1)} logged model buffer: {_human_bytes(buffer['bytes'])} / {capacity_text}; "
                            f"{utilization_text}{whole_device_text} (buffer source: {buffer.get('source')}; confidence: {buffer.get('confidence', 'unknown')})."
                        )
                    else:
                        host_buffers.append(buffer)
                        lines.append(
                            f"  Host model buffer {device}: {_human_bytes(buffer['bytes'])} "
                            f"({buffer['share_of_reported_model_buffers']:.1%} of parsed model buffers) — {buffer['semantics']} "
                            f"(source: {buffer.get('source')}; confidence: {buffer.get('confidence', 'unknown')})."
                        )
                if not gpu_buffers:
                    lines.append("  Per-GPU model split unavailable: no GPU model-buffer allocation was exposed by the readable startup logs; this does not prove zero GPU use.")
                if not host_buffers:
                    lines.append("  Host/CPU model-buffer allocation: not reported by readable startup logs.")
            else:
                assessment = placement.get("assessment", {})
                if assessment.get("status") == "estimated" and assessment.get("values"):
                    estimate = assessment
                    lines.append(f"  Model-weight placement estimate* (not a runtime measurement): {estimate.get('semantics')}")
                    for value in estimate["values"]:
                        lines.append(f"    CUDA ordinal {value['cuda_ordinal']}: ~{_human_bytes(value['estimated_artifact_bytes'])} ({value['share']:.1%} of explicit tensor split).")
                    lines.append(f"    Basis: {estimate.get('source')}; confidence: {estimate.get('confidence', 'unknown')}; artifact: {_human_bytes(estimate.get('artifact_bytes'))}.")
                else:
                    reason = assessment.get("reason") or "No reliable model-placement inputs were available."
                    lines.append(f"  Model-weight placement unavailable: {reason}")
                    lines.append("  Host/CPU weight bytes are unavailable; process RSS and whole-process GPU memory are not used as substitutes.")
            for buffer in placement.get("context_compute_buffers", []):
                lines.append(f"  {buffer['buffer_kind'].upper()} buffer {buffer['device']}: {_human_bytes(buffer['bytes'])} — separate from model/weight buffers (source: {buffer.get('source')}; confidence: {buffer.get('confidence', 'unknown')}).")
            for offload in placement.get("offload_records", []):
                count = offload.get("layers")
                total = offload.get("total_layers")
                layer_text = f"{count}/{total}" if total is not None else str(count)
                phase = "planned" if offload.get("phase") == "planned" else "reported"
                lines.append(f"  Layer offload {phase}: {layer_text} to {offload.get('target', 'unknown')} (source: {offload.get('source')}; confidence: {offload.get('confidence', 'unknown')}).")
            for reason in placement.get("journal_unresolved", []):
                lines.append(f"  Journal placement limitation: {reason}")
        else:
            lines.append("  Model placement: unsupported for this runtime adapter; unknown")
        for unresolved in instance.get("placement", {}).get("unresolved", []):
            lines.append(f"  Unresolved: {unresolved}")
    lines.extend(["", "Endpoint-level runtime reports:"])
    for endpoint in snapshot.get("endpoints", []):
        lines.append(f"  {endpoint.get('harness_name', endpoint.get('runtime', 'Unknown'))} {endpoint.get('url')} · candidate PIDs {endpoint.get('pids', [])} · mapping confidence {endpoint.get('mapping_confidence', 'unknown')}.")
        for model in endpoint.get("loaded_models", []):
            lines.append(f"    Endpoint-reported loaded/served model (not necessarily assigned to each candidate PID): {model.get('model_id', model.get('name', 'Unknown'))} · digest {model.get('digest') or 'Unknown'}")
            if endpoint.get("runtime") == "ollama":
                lines.append(f"      Ollama size {_human_bytes(model.get('size_bytes'))}; aggregate size_vram {_human_bytes(model.get('size_vram_bytes'))}; VRAM share {model.get('vram_share_of_reported_size') if model.get('vram_share_of_reported_size') is not None else 'Unknown'}; host remainder estimate {_human_bytes(model.get('host_side_remainder_estimate_bytes'))}.")
                lines.append(f"      Processor placement: {model.get('processor_placement') or 'not reported'}; source {model.get('processor_placement_source') or 'size_vram aggregate only'}.")
                metadata = model.get("model_metadata", {})
                for key, label in (("parameter_size", "parameter size"), ("quantization_level", "quantization"), ("format", "format")):
                    fact = metadata.get(key, {})
                    if fact.get("value"):
                        lines.append(f"      {label}: {fact['value']} (source: {fact.get('source')}; confidence: {fact.get('confidence')}).")
            else:
                runtime_metadata = model.get("model_runtime_metadata", {})
                for key, label in (("model_ftype", "model type"), ("context_length", "context length")):
                    fact = runtime_metadata.get(key, {})
                    if fact.get("value") is not None:
                        lines.append(f"      {label}: {fact['value']} (source: {fact.get('source')}; confidence: {fact.get('confidence')}).")
        api = endpoint.get("api", {})
        for model_id in api.get("served_models", []) if isinstance(api, dict) else []:
            lines.append(f"    Served: {model_id}")
        if endpoint.get("mapping_note"):
            lines.append(f"    Mapping: {endpoint['mapping_note']}")
    lines.extend(["", "GPU telemetry (whole-device, not model-attributed; utilization is separate from model-buffer share of capacity):"])
    gpus = snapshot.get("gpu_telemetry", {}).get("gpus", [])
    if not gpus:
        lines.append(f"  Unavailable: {snapshot.get('gpu_telemetry', {}).get('source', 'unknown')}")
    for gpu in gpus:
        used = gpu.get("memory_used_mib")
        total = gpu.get("memory_total_mib")
        used_text = _human_bytes(used * 1024**2) if isinstance(used, (int, float)) else "Unknown"
        total_text = _human_bytes(total * 1024**2) if isinstance(total, (int, float)) else "Unknown"
        lines.append(f"  GPU {gpu['index']} {gpu['name']}: {used_text} / {total_text} used; utilization {gpu.get('utilization_percent') if gpu.get('utilization_percent') is not None else 'Unknown'}%; {gpu.get('temperature_c') if gpu.get('temperature_c') is not None else 'Unknown'} °C; {gpu.get('power_watts') if gpu.get('power_watts') is not None else 'Unknown'} W (source: {gpu.get('source')}; confidence: {gpu.get('confidence')}).")
    lines.extend(["", "Legend: * marks an estimate or name/path inference; unstarred runtime/API/log values are reported. Estimates include source and confidence; Unknown means unavailable."])
    return "\n".join(lines)


def _format_summary(snapshot: dict[str, Any]) -> str:
    lines = ["Model Cleaver placement summary"]
    endpoints = snapshot.get("endpoints", [])
    displayed_models = 0
    instances = snapshot.get("instances", [])
    managed_runner_pids = {
        instance.get("pid") for instance in instances
        if (instance.get("instance_relationship") or {}).get("type") == "ollama_managed_runner"
    }
    ollama_has_loaded_models = any(
        endpoint.get("runtime") == "ollama" and endpoint.get("loaded_models")
        for endpoint in endpoints
    )

    for endpoint in endpoints:
        runtime = endpoint.get("runtime", "unknown")
        endpoint_pids = endpoint.get("pids", [])
        # An Ollama-managed llama.cpp child can expose the same model through
        # its internal API. The Ollama endpoint is the stable user-facing
        # identity for that model; keep the runner details in --full only.
        if (runtime == "llama.cpp" and ollama_has_loaded_models and endpoint_pids
                and all(pid in managed_runner_pids for pid in endpoint_pids)):
            continue
        harness = endpoint.get("harness_name", runtime)
        models = endpoint.get("loaded_models", [])
        if runtime == "llama.cpp" and not models:
            models = [{"model_id": model_id} for model_id in endpoint.get("api", {}).get("served_models", [])]
        for model in models:
            model_id = model.get("model_id", model.get("name", "Unknown"))
            fields = [harness, str(model_id)]
            if runtime == "ollama":
                placement = model.get("processor_placement")
                share = model.get("vram_share_of_reported_size")
                if placement:
                    fields.append(str(placement))
                elif share is not None:
                    fields.append(f"{share:.0%} GPU")
                else:
                    fields.append("placement unknown")
                vram = model.get("size_vram_bytes")
                if vram is not None:
                    fields.append(f"{_human_bytes(vram)} VRAM")
                context = model.get("model_runtime_metadata", {}).get("context_length", {}).get("value")
                if context is not None:
                    fields.append(f"context {context}")
            else:
                runtime_metadata = model.get("model_runtime_metadata", {})
                ftype = runtime_metadata.get("model_ftype", {}).get("value")
                context = runtime_metadata.get("context_length", {}).get("value")
                if ftype is not None:
                    fields.append(str(ftype))
                if context is not None:
                    fields.append(f"context {context}")
            lines.append(" · ".join(fields))
            lines.append(_format_compact_placement(endpoint, model, snapshot))
            displayed_models += 1

    # Endpoint reports are the source of truth for loaded state when PID-to-
    # endpoint attribution is uncertain. Keep that useful aggregate result in
    # the short view without exposing runner processes or duplicating models.
    if displayed_models:
        if any(endpoint.get("runtime") == "ollama" and endpoint.get("loaded_models") for endpoint in endpoints):
            lines.append("Ollama placement is aggregate API allocation, not a per-GPU split.")
        if any(endpoint.get("mapping_confidence") == "low" and endpoint.get("loaded_models") for endpoint in endpoints):
            lines.append("Endpoint-reported state; PID attribution is uncertain. See --full for process details.")
        return "\n".join(lines)

    visible_instances = [instance for instance in instances if instance.get("pid") not in managed_runner_pids]
    if not visible_instances:
        lines.append("No recognized runtime process or loaded model found; state unknown.")
    else:
        for instance in visible_instances:
            harness = instance.get("harness_name", instance.get("runtime", "Unknown"))
            state = instance.get("runtime_state", "state unknown")
            lines.append(f"{harness} · {state}")
    return "\n".join(lines)


def _format_compact_placement(endpoint: dict[str, Any], model: dict[str, Any], snapshot: dict[str, Any]) -> str:
    """Summarize process allocation, model buffers, and KV without conflating them."""
    runtime = endpoint.get("runtime")
    pids = set(endpoint.get("pids", []))
    instances = snapshot.get("instances", [])
    ollama_pids = {instance.get("pid") for instance in instances if instance.get("runtime") == "ollama"}
    candidate_ollama_pids = pids & ollama_pids
    if runtime == "ollama" and not candidate_ollama_pids and len(ollama_pids) == 1:
        candidate_ollama_pids = ollama_pids
    related = []
    for instance in instances:
        if runtime == "ollama":
            relationship = instance.get("instance_relationship") or {}
            if (instance.get("pid") in candidate_ollama_pids and instance.get("runtime") == "ollama") or (
                relationship.get("type") == "ollama_managed_runner" and relationship.get("parent_pid") in candidate_ollama_pids
            ):
                related.append(instance)
        elif instance.get("runtime") == runtime and instance.get("pid") in pids:
            related.append(instance)

    process_values = []
    known_gpus = snapshot.get("gpu_telemetry", {}).get("gpus", [])
    for instance in related:
        memory = instance.get("gpu_process_memory", {})
        memory_by_index = {str(device.get("gpu_index")): device for device in memory.get("devices", [])}
        if known_gpus:
            for gpu in known_gpus:
                index = str(gpu.get("index"))
                device = memory_by_index.get(index)
                if device is None:
                    process_values.append(f"PID {instance.get('pid')} GPU{index} unavailable")
                    continue
                used = device.get("used_memory_mib")
                total = device.get("total_memory_mib")
                if isinstance(used, (int, float)) and isinstance(total, (int, float)):
                    share = device.get("capacity_percent")
                    share_text = f" ({share:.0f}% cap)" if isinstance(share, (int, float)) else ""
                    process_values.append(
                        f"PID {instance.get('pid')} GPU{index} "
                        f"{_human_bytes(used * 1024**2)}/{_human_bytes(total * 1024**2)}{share_text}"
                    )
                else:
                    process_values.append(f"PID {instance.get('pid')} GPU{index} unavailable")
            continue
        for device in memory.get("devices", []):
            used = device.get("used_memory_mib")
            total = device.get("total_memory_mib")
            if isinstance(used, (int, float)) and isinstance(total, (int, float)):
                share = device.get("capacity_percent")
                share_text = f" ({share:.0f}% cap)" if isinstance(share, (int, float)) else ""
                process_values.append(
                    f"PID {instance.get('pid')} GPU{device.get('gpu_index')} "
                    f"{_human_bytes(used * 1024**2)}/{_human_bytes(total * 1024**2)}{share_text}"
                )
    if process_values:
        process_text = ", ".join(process_values)
    else:
        process_text = "unavailable"

    weight_gpu: list[str] = []
    weight_host: list[str] = []
    kv_gpu: list[str] = []
    kv_host: list[str] = []
    estimate = None
    llama_instances = [instance for instance in related if instance.get("runtime") == "llama.cpp"]
    attributable = runtime == "llama.cpp" and endpoint.get("mapping_confidence") != "low" and len(pids) == 1
    if runtime == "ollama":
        # A journal's exact PID/model/time match can recover the model-to-runner
        # link even when socket ownership leaves API-to-PID mapping uncertain.
        # Require a single loaded model, Ollama parent, and runner to avoid
        # assigning one runner's buffers to another model.
        runner_sources = llama_instances[0].get("placement", {}).get("sources", []) if len(llama_instances) == 1 else []
        journal_matched = any("runner association matched by PID/model identity and time" in source for source in runner_sources)
        one_parent = len(candidate_ollama_pids) == 1
        parent_matches = len(llama_instances) == 1 and (llama_instances[0].get("instance_relationship") or {}).get("parent_pid") in candidate_ollama_pids
        endpoint_confident = endpoint.get("mapping_confidence") != "low"
        attributable = (len(endpoint.get("loaded_models", [])) == 1 and one_parent and parent_matches
                        and (endpoint_confident or journal_matched))
    if attributable and len(llama_instances) == 1:
        placement = llama_instances[0].get("placement", {})
        estimate = placement.get("assessment", {})
        for buffer in placement.get("model_buffers", []):
            text = f"{buffer.get('device')} {_human_bytes(buffer.get('bytes'))}"
            (weight_gpu if re.fullmatch(r"CUDA\d+", str(buffer.get("device", ""))) else weight_host).append(text)
        for buffer in placement.get("context_compute_buffers", []):
            if buffer.get("buffer_kind") != "kv":
                continue
            text = f"{buffer.get('device')} {_human_bytes(buffer.get('bytes'))}"
            (kv_gpu if re.fullmatch(r"CUDA\d+", str(buffer.get("device", ""))) else kv_host).append(text)

    if weight_gpu or weight_host:
        weight_text = f"GPU {', '.join(weight_gpu) if weight_gpu else 'unavailable'}; host {', '.join(weight_host) if weight_host else 'unavailable'} (reported)"
    elif estimate and estimate.get("status") == "estimated":
        weight_text = "GPU " + ", ".join(
            f"CUDA ordinal {item['cuda_ordinal']} ~{_human_bytes(item['estimated_artifact_bytes'])}*"
            for item in estimate.get("values", [])
        ) + "; host unavailable (estimate)"
    else:
        weight_text = "GPU unavailable; host unavailable"
    kv_text = f"GPU {', '.join(kv_gpu) if kv_gpu else 'unavailable'}; host {', '.join(kv_host) if kv_host else 'unavailable'}"
    projector_text = "unavailable"  # Current runtime log adapters do not isolate projector weights.
    return (f"  Process VRAM (whole PID allocation): {process_text}\n"
            f"  Model buffers: {weight_text} | KV cache: {kv_text} | projector split: {projector_text}")


def _format_report(snapshot: dict[str, Any], *, full: bool = False) -> str:
    return _format_full_report(snapshot) if full else _format_summary(snapshot)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mc-models", description="Read-only Linux runtime and model-placement inspector.")
    parser.add_argument("--json", action="store_true", help="emit stable JSON (one JSON object per snapshot)")
    parser.add_argument("--full", action="store_true", help="show full paths, endpoint evidence, sources, confidence, and unknown fields")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="repeat snapshots at this interval")
    args = parser.parse_args(argv)
    if args.json and args.full:
        parser.error("--full is for readable text output; omit it when using --json")
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch must be greater than zero")
    if not sys.platform.startswith("linux"):
        parser.error("the model inspector currently supports Linux only")
    previous = None
    last_time = None
    try:
        while True:
            now = time.monotonic()
            elapsed = now - last_time if last_time is not None else None
            snapshot = collect_snapshot(previous, elapsed)
            previous = snapshot.get("_previous")
            last_time = now
            snapshot.pop("_previous", None)
            if args.json:
                print(json.dumps(snapshot, sort_keys=True, separators=(",", ":")), flush=True)
            else:
                print(_format_report(snapshot, full=args.full), flush=True)
            if args.watch is None:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
