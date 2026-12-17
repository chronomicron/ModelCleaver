# Python Package Agent Guide

This file applies to `src/model_cleaver/`. For source-wide rules see [`../AGENTS.md`](../AGENTS.md); for the repository workflow and project scope see [`../../AGENTS.md`](../../AGENTS.md). [`README.md`](README.md) has the file-by-file package map. This guide adds the main callable functions and the ownership boundaries between modules.

## Main data and call paths

### Application startup and persisted settings

- `__main__.main()` in [`__main__.py`](__main__.py) handles the installed `model-cleaver` command and routes diagnostic or GUI startup.
- `ui.app.main()` creates the Qt application and launches `ui.main_window.MainWindow`.
- `profile.default_profile_path()`, `profile.load_profile()`, and `profile.save_profile()` own profile location and persistence. `AppProfile` is the saved settings/data shape.
- `MainWindow` connects pages, the shared runtime controller, profile synchronization, and the output console. Keep page-specific operations in their page or backend modules.

### Hardware, software, and model discovery

- `hardware.scan_hardware()` builds the current host/GPU/storage/sensor snapshot. Hardware probing and OS-specific reads belong in `hardware.py`; `ui.hardware_page.HardwarePage` displays it and exposes `selected_gpu_uuids()` for benchmark selection.
- `software_inventory.scan_software()` inventories known tools, Python environments, launchers, and applications. Its helper `_overlaps()` produces environment/application overlap findings. `ui.tools_page.ToolsPage` handles workflow selection and presentation; discovery does not launch commands or install tools.
- `model_discovery.common_model_paths()` supplies default roots; `model_discovery.scan_model_paths()` returns local `ModelArtifact` records. Discovery infers only conservative metadata and does not modify model files.
- `diagnostics.run_diagnostics()` gathers environment checks; `diagnostics.format_report()` renders the terminal report. Keep diagnostic CLI paths independent of GUI imports.

### Runtime observation and control

- `model_cleaver.tools.inventory.model_inspector.collect_snapshot()` in [`tools/inventory/model_inspector.py`](tools/inventory/model_inspector.py) is the structured, read-only snapshot API used by `mc-models` and Services. Its formatter and `main()` provide text/JSON CLI output. The inspector reads only process-associated logs and bounded system-journal records; it does not ingest arbitrary `tee` files.
- `RuntimeController` in `runtime_controller.py` relays live service snapshots, current model selection/load state, software inventory, and inspector snapshots between pages. It is an in-memory signal bridge, not persistent runtime truth.
- `ui.services_page.ServicesPage` owns service process controls and probes. Key interface methods include `runtime_state()` / `runtime_states()`, `start_service()`, `stop_service()`, `start_llama_server_for_model()`, and `benchmark_server_candidates()`. Use these interfaces rather than duplicating service lifecycle logic in other pages.
- `ui.models_page.ModelsPage` owns family/variant selection and user-facing model actions. `scan()` refreshes artifacts; `load_selected_model()` routes the selected exact variant through the saved/verified runtime plan; inspection workers build or refresh plans without changing artifacts.

### Standalone tools

Tool implementations are grouped by purpose under [`tools/`](tools/README.md), remain terminal-first and Qt-independent, and are registered as console commands in the root `pyproject.toml`. Preserve command names, JSON config/result contracts, bounded inputs, explicit unavailable values, and exact model/run identity checks.

- [`tools/shared/output_safety.py`](tools/shared/output_safety.py) provides `validate_output_destinations()`, which rejects report/raw-output paths that alias config or measurement inputs, resolving canonical paths and existing file identities before any write begins. All evaluator entry points call it before opening result, checkpoint, or raw-stream destinations; keep these checks ahead of every writer.
- [`tools/benchmarks/load_fit_evaluator.py`](tools/benchmarks/load_fit_evaluator.py): `evaluate_load_fit()` turns a structured `mc-models` snapshot into load/placement/capacity evidence. `collect_supplementary_fit_details()` adds host-memory context; `format_summary()` renders the human summary; `main()` implements `mc-fit`. It observes an already-running model and does not yet time startup attempts.
- [`tools/benchmarks/speed_evaluator.py`](tools/benchmarks/speed_evaluator.py): `normalize_speed_json()` imports llama-bench-style data. `_run_endpoint()` verifies and measures a ready loopback endpoint using the pilot manifest; `_run_llama_bench()` owns the configured llama-bench child. `main()` implements `mc-speed`. Endpoint answers are retained for offline Quality scoring; the evaluator does not start/stop inference services.
- [`tools/benchmarks/quality_evaluator.py`](tools/benchmarks/quality_evaluator.py): `evaluate_saved_responses()` scores captured pilot answers without sending requests. `_run_smoke()` runs the separate configured smoke mode; `_score()` applies deterministic checks while subjective items remain for review; `main()` implements `mc-quality`. Generated code is never executed.
- [`tools/fit/placement.py`](tools/fit/placement.py) and [`tools/fit/placement_planner.py`](tools/fit/placement_planner.py): `main()` implements offline plan-only `mc-placement`; `make_plan()` validates saved artifact/hardware/capability references and emits a versioned requested layer split. Keep the planner pure: it must not probe hardware, contact runtimes, read weights, apply settings, or imply fit. Plans remain ineligible for apply.
- `benchmark_history.scan_history()` reads a bounded number of direct application run folders and normalizes saved fit/speed/quality/fixed-task records. `format_snapshot_details()` renders a selected record. It is read-only, resolves result files within their run folder, and does not infer model ancestry.

### GUI ownership

- `ui.hardware_page.HardwarePage` displays the `HardwareSnapshot` and selected GPU set.
- `ui.tools_page.ToolsPage` presents software inventory, overlap findings, and workflow-specific preflight.
- `ui.services_page.ServicesPage` owns local runtime lifecycle and publishes live probe/inspector snapshots.
- `ui.models_page.ModelsPage` selects exact local/runtime model variants and calls the service interface for load/unload behavior.
- `ui.benchmarks_page.BenchmarksPage` asynchronously launches `mc-speed` and saved-answer `mc-quality`, validates the reports before display, and calls `benchmark_history.scan_history()` for the read-only timeline. It does not currently launch `mc-fit`; standalone CLI output outside app-managed run folders is not automatically imported.
- `ui.console` presents tagged status/warning/failure output while keeping saved session logs plain text. Color is presentation only; do not inject terminal escape sequences into persistent logs.

## Editing reminders

- Add or revise module docstrings when ownership, entry points, or key callers change. Use Git history rather than manual per-file version numbers.
- If a function changes report fields, update its schema documentation and consumer together. Do not let the GUI silently reinterpret a changed CLI result.
- Keep background process work asynchronous in the UI and surface progress/errors through established signals or callbacks.
- Preserve exact model IDs and artifact paths through selection, launch, measurement, and saved run records so related variants do not collapse into a family-name guess.
