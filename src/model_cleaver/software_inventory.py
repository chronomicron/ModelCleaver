"""Bounded, read-only inventory of local tools, Python environments, and AI apps.

`scan_software()` is called by the Software page. It checks PATH, fixed conventional
locations, user-configured roots, service paths, and saved tool overrides; it never
walks the whole disk, imports ML frameworks, installs packages, or starts services.
Version strings identify installations but do not certify model/backend compatibility.
Linux-specific executable and venv discovery lives here so the shared Qt inventory
and readiness views do not need platform-specific branches. Windows/macOS discovery
would require separate platform locators. Version history: see Git history for this file.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import os
import shlex
import shutil
import subprocess
import sys


TOOL_SPECS = (
    ("project-quality", "Test benches", "Fixed-task evaluator", "Model Cleaver fixed-task evaluator", None, "project"),
    ("llama-bench", "Test benches", "Speed benchmarks", "llama-bench", "llama-bench", "executable"),
    ("lm-eval", "Test benches", "Broad evaluation", "lm-evaluation-harness", "lm-eval", "executable"),
    ("nvidia-smi", "Test benches", "Reliability and telemetry", "NVIDIA driver telemetry", "nvidia-smi", "executable"),
    ("nvtop", "Test benches", "Reliability and telemetry", "nvtop", "nvtop", "executable"),
    ("llama-converter", "Optimization", "Conversion", "llama.cpp HF-to-GGUF converter", "convert_hf_to_gguf.py", "script"),
    ("llama-quantize", "Optimization", "Quantization", "llama-quantize", "llama-quantize", "executable"),
    ("llama-imatrix", "Optimization", "Importance-matrix calibration", "llama-imatrix", "llama-imatrix", "executable"),
    ("llama-server", "Optimization", "Inference runtimes and placement", "llama-server", "llama-server", "executable"),
    ("llama-cli", "Optimization", "Inference runtimes and placement", "llama-cli", "llama-cli", "executable"),
    ("docker", "Home AI lab", "Applications and containers", "Docker CLI", "docker", "executable"),
    ("hermes-executable", "Home AI lab", "Agents and automation", "Hermes Agent executable", "hermes", "executable"),
    ("openclaw-executable", "Home AI lab", "Agents and automation", "OpenClaw executable", "openclaw", "executable"),
)

PACKAGE_SPECS = (
    ("lm-eval", "lm-eval", "Test benches", "Broad evaluation", "lm-eval"),
    ("torch", "torch", "Optimization", "Fine-tuning and distillation", "PyTorch"),
    ("tensorflow", "tensorflow", "Optimization", "Fine-tuning and distillation", "TensorFlow"),
    ("transformers", "transformers", "Optimization", "Fine-tuning and distillation", "Transformers"),
    ("trl", "trl", "Optimization", "Fine-tuning and distillation", "TRL"),
    ("peft", "peft", "Optimization", "Fine-tuning and distillation", "PEFT"),
    ("accelerate", "accelerate", "Optimization", "Fine-tuning and distillation", "Accelerate"),
    ("datasets", "datasets", "Optimization", "Fine-tuning and distillation", "Hugging Face Datasets"),
    ("gguf", "gguf", "Optimization", "Conversion", "gguf-py"),
    ("unsloth", "unsloth", "Home AI lab", "Python applications", "Unsloth"),
    ("diffusers", "diffusers", "Home AI lab", "Python applications", "Diffusers"),
    ("open-webui", "open-webui", "Home AI lab", "Applications and containers", "Open WebUI Python package"),
)

TOOL_MISSING_GUIDANCE = {
    "nvidia-smi": "NVIDIA telemetry comes with the NVIDIA driver; use Linux Mint Driver Manager or the operating system's supported driver installer.",
    "nvtop": "Install through the operating system's supported package manager if you need this optional monitor.",
    "docker": "Install Docker using its documented user-controlled system setup if container workflows require it.",
    "lm-eval": "If needed, install the harness in a dedicated user-owned virtual environment, not system Python.",
    "llama-converter": "Use the converter from a supported local llama.cpp checkout and configure that path or add its root.",
    "llama-quantize": "Build or obtain a compatible llama.cpp tool in a user-owned folder, then add that folder or set an override.",
    "llama-imatrix": "Build or obtain the matching llama.cpp utility in a user-owned folder; calibration data is configured separately.",
    "llama-bench": "Build or obtain a compatible llama.cpp tool in a user-owned folder, then add that folder or set an override.",
    "llama-server": "Add a compatible user-local runtime build or configure its path on the Services page.",
    "llama-cli": "Add a compatible user-local runtime build or configure its path on the Services page.",
}

APP_SPECS = (
    ("app-ollama", "Ollama", "Optimization", "Inference runtimes and placement", "ollama", "file", ("ollama",)),
    ("app-bonsai", "Bonsai / llama.cpp", "Home AI lab", "Inference runtimes", "bonsai", "directory", ("scripts/start_llama_server.sh", "llama-server")),
    ("app-comfyui", "ComfyUI", "Home AI lab", "Image generation", "comfyui", "directory", ("main.py",)),
    ("app-a1111", "Stable Diffusion WebUI (A1111)", "Home AI lab", "Image generation", "a1111", "directory", ("webui.sh",)),
    ("app-hermes", "Hermes Agent", "Home AI lab", "Agents and automation", "hermes", "file", ("hermes",)),
    ("app-openclaw", "OpenClaw Gateway", "Home AI lab", "Agents and automation", "openclaw", "file", ("openclaw",)),
    ("app-openwebui", "Open WebUI", "Home AI lab", "Applications and containers", "openwebui", "container", ("open-webui",)),
)

PYTHON_DISTRIBUTIONS = tuple(dict.fromkeys(spec[1] for spec in PACKAGE_SPECS))
_ROOT_ENV_NAMES = (".venv", "venv", "env", "python_env")
_APP_KNOWN_PATHS = {
    "comfyui": (Path.home() / "ComfyUI", Path.home() / "AIML" / "ComfyUI"),
    "a1111": (Path.home() / "stable-diffusion-webui", Path.home() / "AIML" / "stable-diffusion-webui"),
    "bonsai": (Path.home() / "AIML" / "Bonsai-demo", Path.home() / "Bonsai-demo"),
    "openwebui": (Path.home() / ".config" / "open-webui", Path.home() / "open-webui"),
    "ollama": (Path("/usr/bin/ollama"), Path("/usr/local/bin/ollama")),
    "hermes": (Path.home() / ".local" / "bin" / "hermes",),
    "openclaw": (Path.home() / ".local" / "bin" / "openclaw",),
}


def _norm(path: str | Path) -> str:
    try:
        return str(Path(path).expanduser().resolve())
    except OSError:
        return str(Path(path).expanduser())


def _walk_roots(search_roots: list[str], service_paths: dict[str, str]) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for raw in [*search_roots, *service_paths.values()]:
        path = Path(raw).expanduser()
        candidate = path if path.is_dir() else path.parent
        if candidate.is_dir() and _norm(candidate) not in seen:
            roots.append(candidate)
            seen.add(_norm(candidate))
            if len(roots) >= 64:
                break
    return roots


def _tool_candidates(command: str, roots: list[Path], override: str = "") -> list[Path]:
    candidates: list[Path] = []
    if override:
        path = Path(override).expanduser()
        if path.is_file():
            candidates.append(path)
        elif path.is_dir():
            candidates.extend((path / command, path / "bin" / command, path / "build" / "bin" / command))
    found = shutil.which(command)
    if found:
        candidates.append(Path(found))
    if command == "convert_hf_to_gguf.py":
        conventional = (Path.home() / "llama.cpp", Path.home() / "src" / "llama.cpp", Path.home() / "AIML" / "llama.cpp")
        for root in [*roots, *conventional]:
            candidates.extend((root / "convert_hf_to_gguf.py", root / "convert_hf_to_gguf" / "convert_hf_to_gguf.py"))
    else:
        for root in roots:
            candidates.extend((root / command, root / "bin" / command, root / "build" / "bin" / command, root / "llama.cpp" / "build" / "bin" / command))
    result: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        valid = path.is_file() and (path.suffix == ".py" or os.access(path, os.X_OK))
        if valid:
            normalized = _norm(path)
            if normalized not in seen:
                result.append(path)
                seen.add(normalized)
                if len(result) >= 8:
                    break
    return result


def _version(path: Path, is_script: bool = False) -> tuple[str, str]:
    if is_script:
        return "Not queried", "Script found; not executed during discovery to avoid importing conversion/training packages."
    command = [sys.executable, str(path), "--version"] if is_script else [str(path), "--version"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=1.5, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "Needs checking", str(exc)
    output = (result.stdout or result.stderr).strip().splitlines()
    if result.returncode == 0 and output:
        return output[0][:180], "Version queried with --version"
    return "Not reported", "Executable found; --version did not return a version. Compatibility remains unverified."


def _python_candidates(roots: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            paths.append(Path(found))
    paths.extend((Path(sys.executable), Path("/usr/bin/python3"), Path("/usr/local/bin/python3")))
    env_roots = [Path.home() / ".venvs", Path.home() / ".virtualenvs", Path.home() / ".local" / "share" / "uv" / "venvs"]
    for root in [*roots, *env_roots]:
        paths.extend(root / name / "bin" / "python" for name in _ROOT_ENV_NAMES)
        paths.extend(root / name / "bin" / "python3" for name in _ROOT_ENV_NAMES)
        paths.extend((root / "bin" / "python", root / "bin" / "python3"))
        try:
            # Explicit roots may contain sibling application folders; inspect only a bounded first level.
            children = []
            with os.scandir(root) as iterator:
                for index, item in enumerate(iterator):
                    if index >= 48:
                        break
                    if item.is_dir(follow_symlinks=False):
                        children.append(Path(item.path))
        except OSError:
            children = []
        for child in children:
            paths.extend(child / name / "bin" / "python" for name in _ROOT_ENV_NAMES)
            paths.extend(child / name / "bin" / "python3" for name in _ROOT_ENV_NAMES)
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        if path.is_file() and os.access(path, os.X_OK) and _norm(path) not in seen:
            result.append(path)
            seen.add(_norm(path))
        if len(result) >= 32:
            break
    return result


def _python_probe(interpreter: Path) -> dict | None:
    script = r'''import importlib.metadata as m, json, pathlib, sys
out = {"python": sys.executable, "python_version": sys.version.split()[0], "prefix": sys.prefix, "base_prefix": getattr(sys, "base_prefix", sys.prefix), "packages": {}}
for name in NAMES:
    try:
        dist = m.distribution(name)
        root = pathlib.Path(dist.locate_file(""))
        details = {"version": dist.version, "path": str(root)}
        if name == "torch":
            vf = pathlib.Path(dist.locate_file("torch/version.py"))
            if vf.is_file():
                text = vf.read_text(errors="replace")
                import re
                match = re.search(r"(?m)^cuda\s*=\s*(?:['\"]([^'\"]*)['\"]|(None))", text)
                if match: details["cuda_build"] = match.group(1) or "CPU-only"
        out["packages"][name] = details
    except m.PackageNotFoundError:
        pass
print(json.dumps(out))'''.replace("NAMES", repr(PYTHON_DISTRIBUTIONS))
    try:
        result = subprocess.run([str(interpreter), "-I", "-c", script], capture_output=True, text=True, timeout=1.5, check=False)
        if result.returncode != 0:
            return None
        return json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


def _python_inventory(roots: list[Path]) -> tuple[list[dict], list[dict]]:
    environments = []
    entries = []
    for interpreter in _python_candidates(roots):
        result = _python_probe(interpreter)
        if result is None:
            env_id = _norm(interpreter)
            entries.append({"id": f"python-env:{env_id}", "tool_id": "python-environment",
                            "group": "Home AI lab", "category": "Python environments",
                            "name": "Python environment", "status": "Needs checking",
                            "version": "Not queried", "path": _norm(interpreter),
                            "interpreter": _norm(interpreter),
                            "details": "Interpreter was found, but bounded package metadata inspection failed or timed out.",
                            "source": "PATH / configured roots", "kind": "python-environment",
                            "environment_id": f"python-env:{env_id}"})
            continue
        is_venv = result["prefix"] != result["base_prefix"]
        env_path = result["prefix"]
        env_id = _norm(interpreter)
        environment = {"id": f"python-env:{env_id}", "python": result["python"], "version": result["python_version"], "prefix": env_path, "base_prefix": result["base_prefix"], "is_venv": is_venv, "packages": result["packages"]}
        environments.append(environment)
        package_names = []
        for dist, module, group, category, display in PACKAGE_SPECS:
            installed = result["packages"].get(dist)
            if not installed:
                continue
            package_names.append(f"{display} {installed['version']}")
            extra = ""
            if dist == "torch":
                cuda_build = installed.get("cuda_build")
                extra = f"; CUDA build: {cuda_build}" if cuda_build is not None else "; CUDA build: unknown (not imported)"
            elif dist == "tensorflow":
                extra = "; CUDA build: unknown (package was not imported)"
            entries.append({
                "id": f"python-package:{_norm(interpreter)}:{module}", "tool_id": module,
                "group": group, "category": category, "name": display,
                "status": "Found", "version": installed["version"] + extra,
                "path": installed["path"], "interpreter": result["python"],
                "details": f"Installed in {env_path}; Python {result['python_version']}{extra}",
                "source": "importlib.metadata in isolated interpreter; user-site packages excluded, framework not imported",
                "kind": "python-package", "environment_id": environment["id"],
                "model_paths": ([str(_hf_hub_cache())]
                                if dist in {"transformers", "unsloth", "diffusers"} and _hf_hub_cache().is_dir() else []),
            })
        entries.append({
            "id": environment["id"], "tool_id": "python-environment", "group": "Home AI lab",
            "category": "Python environments", "name": "Python environment" + (" · venv" if is_venv else " · base"),
            "status": "Found", "version": f"Python {result['python_version']}",
            "path": env_path, "interpreter": result["python"],
            "details": "; ".join(package_names) if package_names else "No inventoried ML/evaluation packages found",
            "source": "bounded interpreter probe", "kind": "python-environment",
            "environment_id": environment["id"],
        })
    return environments, entries


def _app_candidates(service_id: str, path_kind: str, configured: str, search_roots: list[Path]) -> list[tuple[Path, str]]:
    candidates: list[tuple[Path, str]] = []
    if configured:
        candidates.append((Path(configured).expanduser(), "profile service path"))
    for known in _APP_KNOWN_PATHS.get(service_id, ()):
        candidates.append((known, "known application location"))
    if service_id in {"hermes", "openclaw"}:
        found = shutil.which("hermes" if service_id == "hermes" else "openclaw")
        if found:
            candidates.append((Path(found), "PATH"))
    markers = {
        "comfyui": "main.py", "a1111": "webui.sh", "bonsai": "scripts/start_llama_server.sh",
    }
    for root in search_roots:
        for name in ("ComfyUI", "stable-diffusion-webui", "Bonsai-demo", "open-webui"):
            path = root / name
            if path.is_dir():
                candidates.append((path, "configured search root"))
        marker = markers.get(service_id)
        if marker and (root / marker).exists():
            candidates.append((root, "configured search root"))
    result = []
    seen = set()
    for path, source in candidates:
        valid = path.is_file() if path_kind == "file" else path.is_dir() if path_kind == "directory" else path.exists()
        key = _norm(path)
        if valid and key not in seen:
            result.append((path, source))
            seen.add(key)
            if len(result) >= 8:
                break
    return result


def _config_model_paths(service_id: str, root: Path | None) -> list[str]:
    paths = []
    if root and root.is_dir():
        for relative in ("models", "models/checkpoints", "models/Stable-diffusion", "models/loras"):
            path = root / relative
            if path.is_dir():
                paths.append(_norm(path))
    shared = {
        "ollama": (Path.home() / ".ollama" / "models",),
        "openwebui": (Path.home() / ".config" / "open-webui",),
        "hermes": (Path.home() / ".hermes",),
        "openclaw": (Path.home() / ".openclaw",),
    }.get(service_id, ())
    paths.extend(_norm(path) for path in shared if path.exists())
    return list(dict.fromkeys(paths))


def _hf_hub_cache() -> Path:
    configured = os.environ.get("HF_HUB_CACHE")
    if configured:
        return Path(configured).expanduser()
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    return home / "hub"


def _desktop_entries(overrides: dict[str, str] | None = None) -> list[dict]:
    """Read only immediate Linux application-menu launchers; never execute Exec text."""
    directories = (Path.home() / ".local/share/applications", Path("/usr/local/share/applications"), Path("/usr/share/applications"))
    entries: list[dict] = []
    seen: set[str] = set()
    for directory in directories:
        try:
            files = sorted(directory.glob("*.desktop"))[:600]
        except OSError:
            continue
        for file in files:
            normalized = _norm(file)
            if normalized in seen or not file.is_file():
                continue
            seen.add(normalized)
            fields: dict[str, str] = {}
            section = ""
            try:
                for line in file.read_text(errors="replace").splitlines():
                    line = line.strip()
                    if line.startswith("[") and line.endswith("]"):
                        section = line
                    elif section == "[Desktop Entry]" and "=" in line and not line.startswith(("#", ";")):
                        key, value = line.split("=", 1)
                        fields[key] = value
            except OSError:
                continue
            if fields.get("Type") != "Application" or fields.get("Hidden", "false").lower() == "true" or fields.get("NoDisplay", "false").lower() == "true":
                continue
            name = fields.get("Name", file.stem).split("[", 1)[0].strip()
            exec_text = fields.get("Exec", "")
            try:
                # Parsing is for display/validation only. Actual launch goes through gio launch.
                tokens = shlex.split(exec_text, posix=True)
            except ValueError:
                tokens = []
            command = tokens[0] if tokens else ""
            executable = Path(command).expanduser() if command.startswith("/") else Path(shutil.which(command) or "") if command else Path()
            executable_path = _norm(executable) if executable.is_file() and os.access(executable, os.X_OK) else ""
            override = str((overrides or {}).get(f"desktop:{file.stem}", ""))
            override_path = Path(override).expanduser()
            valid_override = _norm(override_path) if override_path.is_file() and os.access(override_path, os.X_OK) else ""
            entries.append({
                "id": f"desktop:{file.stem}", "tool_id": f"desktop:{file.stem}", "group": "Home AI lab",
                "category": "Linux application menu", "name": name, "status": "Found" if executable_path or valid_override else "Needs checking",
                "version": "Not reported", "path": valid_override or executable_path or command or "", "interpreter": "",
                "details": f"Desktop launcher: {normalized}; Exec target: {command or 'unparseable'}; icon: {fields.get('Icon', 'not provided')}; {fields.get('Comment', 'No launcher description')}. Launch uses the desktop service, not a shell. Arguments and field codes are not executed by discovery.",
                "source": "Linux .desktop application menu", "kind": "desktop-application",
                "desktop_entry": normalized, "desktop_exec": exec_text, "desktop_executable": executable_path,
                "desktop_icon": fields.get("Icon", ""), "desktop_comment": fields.get("Comment", ""),
                "launchable": bool(valid_override or (executable_path and shutil.which("gio"))),
                "user_override": bool(valid_override),
            })
    return entries


def _package_manager_entries() -> list[dict]:
    """List optional Flatpak/Snap apps with bounded, read-only package-manager queries."""
    entries = []
    commands = (
        ("flatpak", ["flatpak", "list", "--app", "--columns=application,name,version"]),
        ("snap", ["snap", "list"]),
    )
    for manager, command in commands:
        if not shutil.which(manager):
            continue
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=2.0, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode != 0:
            continue
        lines = result.stdout.splitlines()[1:]
        for line in lines[:120]:
            fields = line.split("\t") if manager == "flatpak" else line.split()
            if not fields or not fields[0]:
                continue
            app_id = fields[0]
            display = fields[1] if manager == "flatpak" and len(fields) > 1 else app_id
            version = fields[2] if manager == "flatpak" and len(fields) > 2 else (fields[1] if len(fields) > 1 else "Not reported")
            entries.append({
                "id": f"{manager}:{app_id}", "tool_id": f"{manager}:{app_id}", "group": "Home AI lab",
                "category": "Flatpak / Snap packages", "name": display, "status": "Needs checking",
                "version": version, "path": app_id, "interpreter": "",
                "details": f"Listed by read-only {manager} query. Application entry/executable availability is not verified; use its desktop-menu entry when present.",
                "source": f"{manager} list", "kind": "application",
            })
    return entries


def scan_software(
    search_roots: list[str] | None = None,
    service_paths: dict[str, str] | None = None,
    overrides: dict[str, str] | None = None,
) -> dict:
    """Return normalized entries, Python environments, overlap notices, and scan notes."""
    search_roots = list(search_roots or [])
    service_paths = dict(service_paths or {})
    overrides = dict(overrides or {})
    roots = _walk_roots(search_roots, service_paths)
    entries: list[dict] = []
    notes: list[str] = []

    repo_root = Path(__file__).resolve().parents[2]
    project_evaluator = repo_root / "experiments" / "inkling-2-mini" / "run_quality.py"
    entries.append({
        "id": "project-quality", "tool_id": "project-quality", "group": "Test benches",
        "category": "Fixed-task evaluation", "name": "Model Cleaver fixed-task evaluator",
        "status": "Found" if project_evaluator.is_file() else "Missing", "version": "Project-local",
        "path": str(project_evaluator) if project_evaluator.is_file() else "",
        "interpreter": sys.executable, "details": "Fixed task suite runner shipped with this checkout; code answers are not executed.",
        "source": "project file", "kind": "project",
    })

    for tool_id, group, category, display, command, kind in TOOL_SPECS:
        if kind == "project":
            continue
        raw_override = overrides.get(tool_id, "")
        candidates = _tool_candidates(command, roots, raw_override)
        if not candidates:
            entries.append({"id": tool_id, "tool_id": tool_id, "group": group, "category": category,
                            "name": display, "status": "Missing", "version": "—", "path": raw_override or "",
                            "interpreter": "", "details": "No executable found on PATH, in known locations, or configured roots. " + TOOL_MISSING_GUIDANCE.get(tool_id, "If needed, configure a user-local path and rescan; this page does not install software."),
                            "source": "saved tool override" if raw_override else "bounded search", "kind": "executable"})
        for ordinal, path in enumerate(candidates, 1):
            version, detail = _version(path, command.endswith(".py"))
            entry_id = f"{tool_id}:{_norm(path)}"
            source = "tool override" if raw_override and _norm(path) == _norm(raw_override) else "PATH / known / configured location"
            entries.append({"id": entry_id, "tool_id": tool_id, "group": group, "category": category,
                            "name": display + (f" · install {ordinal}" if len(candidates) > 1 else ""),
                            "status": "Found", "version": version, "path": _norm(path),
                            "interpreter": sys.executable if command.endswith(".py") else "",
                            "details": detail + "; exact model/format/backend compatibility still requires a targeted check.",
                            "source": source, "kind": "executable"})

    environments, package_entries = _python_inventory(roots)
    entries.extend(package_entries)
    entries.extend(_desktop_entries(overrides))
    entries.extend(_package_manager_entries())

    for app_id, display, group, category, service_id, path_kind, markers in APP_SPECS:
        configured = service_paths.get(service_id, "")
        if service_id == "openwebui":
            docker = shutil.which("docker") or (configured if configured and Path(configured).exists() else "")
            config_path = Path.home() / ".config" / "open-webui"
            if docker or config_path.exists():
                entries.append({"id": app_id, "tool_id": service_id, "group": group, "category": category,
                                "name": display, "status": "Needs checking", "version": "Not queried",
                                "path": _norm(config_path) if config_path.exists() else f"Docker runtime: {docker}",
                                "interpreter": "", "details": "Container installation and running state are not inferred from Docker presence; inspect Services for readiness.",
                                "source": "profile service path" if configured else "Docker CLI/config location", "kind": "application",
                                "model_paths": [str(config_path)] if config_path.exists() else []})
            else:
                entries.append({"id": app_id, "tool_id": service_id, "group": group, "category": category,
                                "name": display, "status": "Missing", "version": "—", "path": "",
                                "interpreter": "", "details": "Docker runtime and known config location were not found.",
                                "source": "PATH / known locations", "kind": "application"})
            continue
        found = _app_candidates(service_id, path_kind, configured, roots)
        if not found:
            entries.append({"id": app_id, "tool_id": service_id, "group": group, "category": category,
                            "name": display, "status": "Missing", "version": "—", "path": configured or "",
                            "interpreter": "", "details": "Configured service path and bounded known locations were not found. Configure a path on the Services page or add a bounded search root; Software will not install or launch it.",
                            "source": "profile service path" if configured else "known locations / configured roots", "kind": "application"})
            continue
        for ordinal, (path, source) in enumerate(found, 1):
            root = path if path.is_dir() else path.parent
            app_env = next((env for env in environments if Path(env["python"]).is_relative_to(root)), None)
            config_paths = _config_model_paths(service_id, root)
            markers_found = [marker for marker in markers if (path / marker).exists()] if path.is_dir() else [path.name]
            status = "Found" if markers_found else "Needs checking"
            version = "Not reported"
            if path.is_file() and os.access(path, os.X_OK):
                version, _version_note = _version(path)
            entries.append({"id": f"{app_id}:{_norm(path)}", "tool_id": service_id,
                            "group": group, "category": category,
                            "name": display + (f" · install {ordinal}" if len(found) > 1 else ""),
                            "status": status, "version": version, "path": _norm(path),
                            "interpreter": app_env["python"] if app_env else "",
                            "details": (f"Markers: {', '.join(markers_found) or 'none'}; " if path.is_dir() else "") +
                                       (f"Model/config paths: {', '.join(config_paths)}" if config_paths else "Model/config path not discovered") +
                                       "; service running/readiness is managed on Services page.",
                            "source": source, "kind": "application", "environment_id": app_env["id"] if app_env else "",
                            "model_paths": config_paths})

    for env in environments:
        notes.append(f"Python environment [{env['id']}]: {env['python']} · Python {env['version']} · prefix {env['prefix']}")
    overlaps = _overlaps(entries, environments)
    return {"entries": entries, "environments": environments, "overlaps": overlaps,
            "notes": notes, "search_roots": [str(path) for path in roots]}


def _overlaps(entries: list[dict], environments: list[dict]) -> list[dict]:
    overlaps = []
    installations: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        if entry.get("kind") == "executable" and entry.get("status") == "Found" and entry.get("path"):
            installations[entry["tool_id"]].append(entry)
    for tool_id, rows in installations.items():
        paths = sorted({_norm(row["path"]) for row in rows})
        if len(paths) > 1:
            versions = sorted({row["version"] for row in rows})
            suffix = "same version" if len(versions) == 1 else "different versions"
            overlaps.append({"kind": "Harmless parallel installations", "summary": f"{tool_id} has {len(paths)} {suffix}; PATH choice may differ, but separate installs are not a dependency conflict by themselves.", "ids": [row["id"] for row in rows], "path": " · ".join(paths)})

    by_package: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        if entry.get("kind") == "python-package" and entry.get("tool_id") in {"torch", "tensorflow"}:
            by_package[entry["tool_id"]].append(entry)
    for name, rows in by_package.items():
        if len({row.get("environment_id") for row in rows}) > 1:
            overlaps.append({"kind": "Harmless isolated Python versions", "summary": f"{name} is installed in separate interpreters. Version differences across virtual environments are isolated unless an application uses the wrong interpreter.", "ids": [row["id"] for row in rows], "path": " · ".join(sorted({_norm(row["interpreter"]) for row in rows}))})

    by_env: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        if entry.get("kind") == "python-package" and entry.get("environment_id"):
            by_env[entry["environment_id"]].append(entry)
    for env_id, rows in by_env.items():
        torch = any(row["tool_id"] == "torch" for row in rows)
        tensorflow = any(row["tool_id"] == "tensorflow" for row in rows)
        if torch and tensorflow:
            overlaps.append({"kind": "Potential dependency conflict", "summary": "PyTorch and TensorFlow share one Python environment; CUDA/native dependency interactions need checking, not assumed broken.", "ids": [row["id"] for row in rows if row["tool_id"] in {"torch", "tensorflow"}], "path": next(env["prefix"] for env in environments if env["id"] == env_id)})
        if len(rows) > 1:
            apps = sorted({row["name"] for row in rows})
            overlaps.append({"kind": "Shared Python environment", "summary": f"Packages for {', '.join(apps)} are installed in one interpreter; shared environments can couple upgrades.", "ids": [row["id"] for row in rows], "path": next(env["python"] for env in environments if env["id"] == env_id)})

    apps_by_env: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        if entry.get("kind") == "application" and entry.get("environment_id"):
            apps_by_env[entry["environment_id"]].append(entry)
    for env_id, rows in apps_by_env.items():
        if len(rows) > 1:
            overlaps.append({"kind": "Apps share Python environment", "summary": f"{', '.join(row['name'] for row in rows)} resolve to one interpreter. This is informational unless their dependency requirements conflict.", "ids": [row["id"] for row in rows], "path": next(env["python"] for env in environments if env["id"] == env_id)})

    model_paths: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        for path in entry.get("model_paths", []):
            model_paths[_norm(path)].append(entry)
    for path, rows in model_paths.items():
        ids = [row["id"] for row in rows]
        if len(ids) > 1:
            overlaps.append({"kind": "Shared model/config path", "summary": "Multiple discovered entries reference this directory.", "ids": ids, "path": path})
    return overlaps
