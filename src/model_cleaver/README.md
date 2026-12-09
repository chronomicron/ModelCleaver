# Model Cleaver Source Map

This guide maps the Python package to its responsibilities. The maintained project overview and workflow are in the repository-root [`README.md`](../../README.md); agent onboarding rules are in [`AGENTS.md`](../../AGENTS.md).

Python module headers summarize each file's responsibilities, public entry points, and important caller/dependency paths. Use Git history for file version history; source files do not carry manually maintained per-file version numbers.

## Package layout

```text
src/model_cleaver/
├── __init__.py
├── __main__.py
├── cleaverbench.py
├── diagnostics.py
├── hardware.py
├── model_discovery.py
├── profile.py
├── runtime_controller.py
├── software_inventory.py
├── assets/
└── ui/
```

## Core modules

- [`__main__.py`](__main__.py) — command-line entry point. Parses app/doctor invocation and delegates environment reporting to diagnostics or launches the GUI.
- [`diagnostics.py`](diagnostics.py) — checks Python packages and external commands, including NVIDIA tooling; formats the diagnostic report. Keep the doctor path usable without importing the GUI toolkit.
- [`hardware.py`](hardware.py) — host, GPU, and visible block-storage inventory. `scan_hardware()` collects CPU/RAM and board identifiers from OS/DMI interfaces, optionally reads SMBIOS Type 17 slot records through `dmidecode` when available to the current user, builds storage relationships from `lsblk`, and gathers GPU/hwmon/powercap telemetry. Privileged access is never required; protected or absent sources are reported unavailable.
- [`model_discovery.py`](model_discovery.py) — common model search paths, artifact recognition, conservative family/format/quantization/parameter inference, Hugging Face cache provenance, and scanning of user-selected folders. It inspects filesystem metadata and names only; it does not read weight contents, download, or modify models.
- [`profile.py`](profile.py) — application profile schema, default profile location, and JSON load/save behavior. `MainWindow` owns `load_profile()`/`save_profile()` calls. Add persisted user preferences here rather than embedding profile-file logic in widgets.
- [`runtime_controller.py`](runtime_controller.py) — live, in-memory signal bridge for service probe snapshots, explicit model selection/load status, and Software inventory facts. `MainWindow` owns it; Services remains the source of process/API truth while profile settings remain distinct.
- [`software_inventory.py`](software_inventory.py) — bounded, read-only tool/Python/application discovery, Linux `.desktop` launcher metadata, optional Flatpak/Snap listings, and overlap analysis. Launcher Exec data is parsed for display only and never run by discovery; Linux-specific location rules stay outside the shared UI.
- [`cleaverbench.py`](cleaverbench.py) — standalone experimental benchmark/task-suite implementation. Treat as evaluation code; inspect its CLI and task definitions before reusing it in the GUI.
- [`__init__.py`](__init__.py) — package initialization and version metadata.

## UI modules

- [`ui/app.py`](ui/app.py) — creates the Qt application, applies the theme and icon, and starts the main window.
- [`ui/main_window.py`](ui/main_window.py) — application shell: navigation, menus, page wiring, shared runtime controller and console, optimization-plan panel, profile synchronization, and close handling.
- [`ui/theme.py`](ui/theme.py) — application-wide Qt stylesheet and visual palette.
- [`ui/metal.py`](ui/metal.py) — custom metallic/riveted frame painting used by the visual design.
- [`ui/console.py`](ui/console.py) — bottom output console, persistent session log, elapsed-time heartbeat, clear-view behavior, and log-folder access.
- [`ui/hardware_page.py`](ui/hardware_page.py) — category-based hardware inventory (GPU detail cards, motherboard/CPU/RAM, hierarchical drive/partition/mount storage, and grouped power/cooling sensors), selected GPU controls, refresh, and profile-saved user-provided PSU details. `MainWindow` uses `selected_gpu_uuids()` to supply benchmark selection.
- [`ui/tools_page.py`](ui/tools_page.py) — home AI-lab software inventory, workflow-specific preflight, bounded roots and profile overrides, overlap review, workflow tool selection, safe desktop-app opening, and routing to Services for runtime controls. Detection is delegated to `software_inventory.py`; inventory snapshots are published through `RuntimeController` for Models/Services refresh.
- [`ui/diagnostics_page.py`](ui/diagnostics_page.py) — in-app diagnostics report and refresh action.
- [`ui/models_page.py`](ui/models_page.py) — hierarchical family/variant browser for local artifacts and Ollama model IDs, editable profile-only labels/provenance, exact-path benchmark summaries, explicit Ollama or llama.cpp loading, and runtime-evidence placement/status display. Runtime process ownership remains with `ServicesPage`.
- [`ui/services_page.py`](ui/services_page.py) — local AI service controls, process lifecycle/status, saved executable/folder paths, runtime-reported model state, managed llama-server startup for an exact GGUF path, and ready endpoint discovery for benchmark use. `runtime_state()` / `runtime_states()` separate available, served, and loaded IDs; runtime ownership and process output are exposed to the Models page. Review its stop/process handling carefully before changing service behavior.
- [`ui/benchmarks_page.py`](ui/benchmarks_page.py) — benchmark setup and execution via Qt processes; runs speed tests and fixed-task checks against local model endpoints, records run metadata, streams output, and supports stopping.
- [`ui/workflow_pages.py`](ui/workflow_pages.py) — reusable placeholder/info pages for workflow areas that do not yet have dedicated implementations.
- [`ui/__init__.py`](ui/__init__.py) — UI package marker.

## Assets and packaging

- `assets/model-cleaver-icon.png` — application icon included as package data.
- Root `pyproject.toml` defines the `model-cleaver` console script, the `gui` optional dependency, package discovery under `src`, and bundled PNG assets.
- Root `Model Cleaver.desktop` is the Linux desktop launcher; its path and launch behavior are configured outside the Python package.

## Typical change locations

| Change | Likely file(s) |
| --- | --- |
| Add a hardware field or inventory probe | `hardware.py`, then `ui/hardware_page.py` |
| Add a diagnostic/tool check | `diagnostics.py`, then `ui/tools_page.py` or `ui/diagnostics_page.py` |
| Add a model folder/artifact rule | `model_discovery.py`, then `ui/models_page.py` |
| Persist a new preference | `profile.py`, then the owning page or `ui/main_window.py` |
| Add or change a service action | `ui/services_page.py` and relevant profile settings |
| Add a benchmark control/result field | `ui/benchmarks_page.py`; update benchmark docs/schema as needed |
| Change global layout/navigation | `ui/main_window.py` |
| Change panel styling or trim details | `ui/theme.py`, `ui/metal.py`, or the owning widget |
| Change CLI startup/doctor behavior | `__main__.py`, `diagnostics.py`, and `pyproject.toml` as applicable |

## Boundaries to preserve

- Keep discovery and hardware probing out of widget code where possible; pages should present results from core modules.
- Persisted profile structure belongs in `profile.py`; keep defaults and backward-compatible loading in sync when adding fields.
- External tools should be detected and explained, not installed automatically.
- Long-running tools should be launched asynchronously from the GUI and stream output to the console; avoid blocking the Qt event loop.
- Benchmark records should identify the exact model/runtime/settings and preserve raw output. Keep weight transformations separate from runtime-placement experiments.
- Treat status and compatibility as measured facts. A service process existing is not by itself proof its model endpoint is ready; use the service's readiness check.

## Running from a checkout

From the repository root, install into a virtual environment and launch:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[gui]'
.venv/bin/model-cleaver
```

For diagnostic output without starting the GUI:

```bash
.venv/bin/model-cleaver --doctor
```
