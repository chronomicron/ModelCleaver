# Model Cleaver Source Map

This guide maps the Python package to its responsibilities. The maintained project overview and workflow are in the repository-root [`README.md`](../../README.md); repository rules are in [`AGENTS.md`](../../AGENTS.md), source-wide rules in [`src/AGENTS.md`](../AGENTS.md), and package-specific agent guidance in [`AGENTS.md`](AGENTS.md).

Python module headers summarize each file's responsibilities, public entry points, and important caller/dependency paths. Use Git history for file version history; source files do not carry manually maintained per-file version numbers.

## Package layout

```text
src/model_cleaver/
├── __init__.py
├── __main__.py
├── benchmark_history.py
├── diagnostics.py
├── hardware.py
├── model_discovery.py
├── profile.py
├── runtime_controller.py
├── software_inventory.py
├── assets/
├── tools/
│   ├── inventory/model_inspector.py
│   ├── benchmarks/{load_fit_evaluator,speed_evaluator,quality_evaluator,cleaverbench}.py
│   ├── fit/                 # future model-fit commands
│   └── shared/output_safety.py
└── ui/
```

The root `model_inspector.py`, evaluator, `cleaverbench.py`, and `output_safety.py` modules remain thin compatibility entry points. New imports, GUI launches, and console-script registrations use the organized `tools/` paths. See the [standalone tool guide](tools/README.md) for command conventions and boundaries.

## Core modules

- [`benchmark_history.py`](benchmark_history.py) — bounded, read-only reader for the newest direct folders in application benchmark history. It recognizes saved Load & Fit, Speed, standalone Quality, and legacy fixed-task result schemas and normalizes recorded identity and available headline metrics. Grouping uses the exact saved family label; if that is absent it may use the exact saved model-name label, with the basis displayed, or fall back to exact artifact/runtime identity. A displayed label does not establish ancestry; missing or conflicting provenance remains explicit, and reports outside a run folder are not inspected.
- Managed history discovery (recommendation #8) — the family timeline and saved-Quality source selector share bounded discovery of real immediate run folders under the canonical root. Wrapper/result files are regular and size-capped; result paths remain within the run. The 32 MiB actual-read budget covers reports and linked config/manifest/source evidence, including reports rejected after reading. Malformed records and path errors are isolated. External pilot manifests remain accepted when their saved identity and SHA-256 match.
- [`__main__.py`](__main__.py) — command-line entry point. Parses app/doctor invocation and delegates environment reporting to diagnostics or launches the GUI.
- [`diagnostics.py`](diagnostics.py) — checks Python packages and external commands, including NVIDIA tooling; formats the diagnostic report. Keep the doctor path usable without importing the GUI toolkit.
- [`hardware.py`](hardware.py) — host, GPU, and visible block-storage inventory. `scan_hardware()` collects CPU/RAM and board identifiers from OS/DMI interfaces, optionally reads SMBIOS Type 17 slot records through `dmidecode` when available to the current user, builds storage relationships from `lsblk`, and gathers GPU/hwmon/powercap telemetry. Privileged access is never required; protected or absent sources are reported unavailable.
- [`tools/shared/output_safety.py`](tools/shared/output_safety.py) — shared pre-write guard for standalone evaluators. It rejects primary and auxiliary output destinations that resolve to an input path or existing input-file inode, including symlink and hard-link aliases, while allowing a result to update its own prior checkpoint.
- [`tools/benchmarks/load_fit_evaluator.py`](tools/benchmarks/load_fit_evaluator.py) — standalone, standard-library, config-to-result CLI and reusable report adapter. It accepts config schema 1 or direct flags, validates the actual inspector schema string `1.3` from `model_inspector.collect_snapshot()` or bounded `mc-models --json`, and writes result schema 3 atomically with invocation/config identity and distinct exit codes; it has no GUI imports. Before the atomic write it rejects result destinations that alias its config, replay snapshot, or selected model artifact. Replay omits current-host RAM/swap/pressure instead of contaminating the saved observation. `evaluate_load_fit()` produces identity, load, placement, and capacity evidence; `format_summary()` is the optional human terminal view. The CLI observes an already-running model and does not time startup attempts; request-to-ready timing and long-load outcomes are planned. The root README documents config, output, and provenance behavior.
- [`tools/benchmarks/speed_evaluator.py`](tools/benchmarks/speed_evaluator.py) — standalone `mc-speed` with saved llama-bench JSON import, an owned-child llama-bench adapter, and a local endpoint pilot adapter. The child adapter requests JSON on stdout with `-o json`, keeps stderr as a separate diagnostic log, and hashes the complete stderr file using bounded-memory streaming. Before execution it protects config/source/manifest/model/runtime/credential inputs from result and derived raw-stream destinations. Endpoint mode verifies an exact model ID on Ollama `/api/ps` or an OpenAI-compatible `/models` endpoint, sends the excluded warm-up then all ten manifest requests sequentially, captures streamed response text and client/runtime timings, and atomically checkpoints for offline `mc-quality`. It supports OpenAI-compatible chat streams and Ollama native NDJSON, loopback endpoints only, bounded response/deadline limits, and secret-safe environment-variable or protected key-file credentials. It never starts/stops services or imports the GUI. Microbenchmark and endpoint results share `model_cleaver.speed_result` schema 1 while keeping their timing scopes separate.
- llama-bench JSON import accepts one model artifact per report and rejects conflicting or partially missing identity across rows. Each test keeps its own settings, hardware, and runtime-build metadata; top-level summaries include only common values. The backend-reported `model_size` is labeled separately from filesystem artifact size. When every row omits a usable filename, a configured path may be recorded as an unconfirmed, low-confidence selection path.
- [`tools/benchmarks/quality_evaluator.py`](tools/benchmarks/quality_evaluator.py) — standalone `mc-quality` with a phase-one packaged five-task smoke mode for an explicitly configured loopback OpenAI-compatible endpoint and a separate offline scorer for saved pilot responses. Before checkpoints or result writes it rejects destinations aliasing the config, packaged/supplied manifest, source Speed report, or selected artifact recorded in that report. Smoke mode checkpoints after each task, preserves failures/capped/not-run rows, applies deterministic legacy checks, and leaves code review manual without executing generated code. `score-saved` binds the source Speed run, model/runtime, manifest ID/schema/hash and recorded config digest; validates response IDs, order, prompt, status and answer hashes before scoring; and validates per-item outputs and aggregates before writing. Missing, failed, capped, and unsupported responses remain explicit unresolved items. It makes no model requests. Both modes emit `model_cleaver.quality_result` schema 1; configs and mode boundaries are documented in the root README.
- [`model_discovery.py`](model_discovery.py) — common model search paths, artifact recognition, conservative family/format/quantization/parameter inference, Hugging Face cache provenance, and scanning of user-selected folders. It follows file symlinks for sizes and recognizes a model suffix from a symlink target when its alias has no extension; it does not read weight contents, download, or modify models.
- [`tools/inventory/model_inspector.py`](tools/inventory/model_inspector.py) — standard-library, Linux-first CLI invoked with `python -m model_cleaver.tools.inventory.model_inspector` or the installed `mc-models` console command. It enumerates readable Ollama, llama-server, and other AI runtime processes, groups local endpoint candidates, queries Ollama `/api/ps` and llama.cpp health/model APIs with bounded loopback-only requests, parses retained process logs and bounded PID-filtered system journal entries for llama.cpp placement, and samples process/GPU telemetry. It does not discover arbitrary user-created `tee` or redirected log files. Default human output gives each endpoint-reported model a compact placement summary with whole-process GPU allocation, model buffers, KV-cache buffers, and explicit unavailable values; `--full` shows paths, PIDs, endpoint mapping, evidence and unknowns; `--json` emits the separate machine-readable schema. Reports identify harness, PID, executable/version evidence, exact Ollama tag/digest or llama.cpp served ID/path candidate, and running/loaded state. Endpoint-level model details remain visible when PID mapping is ambiguous, and child llama.cpp runners are linked to Ollama by parent PID. Runtime parameter/quantization/format/context metadata and llama.cpp `/props` model type/context are separate from low-confidence name-inferred hints. Ollama aggregate VRAM is explicitly not a per-GPU split. In `--full`, llama.cpp host buffers, per-GPU model buffers, and reported layer-offload counts are separate from KV/compute buffers; each GPU model buffer is compared with `nvidia-smi` total capacity when available, while live utilization and whole-device memory remain separate telemetry. When direct llama.cpp model buffers are unavailable, an explicitly marked low-confidence artifact-byte split proxy is used only with an absolute local GGUF path/size and explicit layer split mode and tensor proportions; no host/CPU bytes are inferred. Per-process GPU memory from `nvidia-smi --query-compute-apps` is shown only after exact PID and GPU UUID joins, and is labeled as whole runtime-process allocation, not model-specific weights. Ollama-parent journal records are associated to a runner only when exact PID/model identity and a narrow timestamp window match. JSON includes source/confidence/unknown semantics, and host remainders and model-buffer shares are labeled estimates. Root README documents the `MODEL_CLEAVER_HOME` Bash function and direct invocation option for running it from any working directory. No runtime lifecycle actions, weight-file reads, or privileged access are used.
- [`profile.py`](profile.py) — application profile schema, default profile location, and JSON load/save behavior. `MainWindow` owns `load_profile()`/`save_profile()` calls. Add persisted user preferences here rather than embedding profile-file logic in widgets.
- [`runtime_controller.py`](runtime_controller.py) — live, in-memory signal bridge for service probe snapshots, explicit model selection/load status, Software inventory facts, and the structured placement-inspector snapshot; it also delegates local Ollama manifest discovery to Services. `MainWindow` owns it; Services remains the source of process/API truth while profile settings remain distinct.
- [`software_inventory.py`](software_inventory.py) — bounded, read-only tool/Python/application discovery, Linux `.desktop` launcher metadata, optional Flatpak/Snap listings, and overlap analysis. Launcher Exec data is parsed for display only and never run by discovery; Linux-specific location rules stay outside the shared UI.
- [`tools/benchmarks/cleaverbench.py`](tools/benchmarks/cleaverbench.py) — standalone experimental benchmark/task-suite implementation. Treat as evaluation code; inspect its CLI and task definitions before reusing it in the GUI.
- [`__init__.py`](__init__.py) — package initialization and version metadata.

## UI modules

- [`ui/app.py`](ui/app.py) — creates the Qt application, applies the theme and icon, and starts the main window.
- [`ui/main_window.py`](ui/main_window.py) — application shell: navigation, menus, page wiring, shared runtime controller and console, optimization-plan panel, profile synchronization, and close handling.
- [`ui/theme.py`](ui/theme.py) — application-wide Qt stylesheet and visual palette.
- [`ui/metal.py`](ui/metal.py) — custom metallic/riveted frame painting used by the visual design.
- [`ui/console.py`](ui/console.py) — bottom output console, persistent session log, elapsed-time heartbeat, tagged green status/yellow warning/red failure lines, clear-view behavior, and log-folder access. Color is view-only; session logs remain timestamped plain text.
- [`ui/hardware_page.py`](ui/hardware_page.py) — category-based hardware inventory (GPU detail cards, motherboard/CPU/RAM, hierarchical drive/partition/mount storage, and grouped power/cooling sensors), selected GPU controls, refresh, and profile-saved user-provided PSU details. `MainWindow` uses `selected_gpu_uuids()` to supply benchmark selection.
- [`ui/tools_page.py`](ui/tools_page.py) — home AI-lab software inventory, workflow-specific preflight, bounded roots and profile overrides, overlap review, workflow tool selection, safe desktop-app opening, and routing to Services for runtime controls. Detection is delegated to `software_inventory.py`; inventory snapshots are published through `RuntimeController` for Models/Services refresh.
- [`ui/diagnostics_page.py`](ui/diagnostics_page.py) — in-app diagnostics report and refresh action.
- [`ui/models_page.py`](ui/models_page.py) — family/variant browser with a resizable details pane, profile-only provenance labels, and bounded model-folder scan controls. The Inspect models / rebuild launch plans action performs asynchronous, read-only exact-variant inspection; plans and path/size/mtime fingerprints are saved in the profile, and new or changed variants trigger grouped status notifications and reinspection. Ollama config metadata is read only from a small digest-verified config blob, while large layer blobs are only stat-checked. One START/STOP button reuses the saved plan and automatically routes verified Ollama manifest/API IDs to Ollama and GGUF files to a detected `llama-server`; Ollama loading verifies the exact ID and uses a 10-minute bounded request timeout, while STOP unloads only that Ollama model. GGUF support depends on the selected model and detected server build; stopping or replacing an active llama.cpp endpoint requires explicit confirmation. Other formats remain discoverable with an explicit unsupported-runtime status. Model actions do not rewrite artifact files.
- [`ui/services_page.py`](ui/services_page.py) — local AI service controls, process lifecycle/status, saved executable/folder paths, runtime-reported model state, managed llama-server startup for an exact GGUF path, and background collection of `model_inspector.collect_snapshot()` for the Services inventory. Inspector snapshots are published through `RuntimeController`; periodic results update UI without polling log spam, while meaningful state transitions are logged. It locates llama-server from configured paths, the two known `~/.unsloth/llama.cpp` locations, Software inventory, PATH, or the executable of a running Linux server process; a Bonsai launcher folder is not treated as the executable. For Ollama it detects a responding local API even if systemd does not own that process, and discovers model IDs from bounded local manifest directories (including user and readable systemd-service stores) when the API is unavailable. If `systemctl show` cannot reach systemd, it parses the known service unit and direct drop-in files to find a configured `OLLAMA_MODELS` root. Manifest results are installation evidence, not proof of runtime readiness. The probe is read-only, bounded, and never requests credentials. Ready endpoints remain available for benchmark use; `benchmark_server_candidates()` supplies the exact chat URL, model-list URL, and protocol alongside each service ID/model ID. `runtime_state()` / `runtime_states()` separate available, served, and loaded IDs; runtime ownership and process output are exposed to Models. Review its stop/process handling carefully before changing service behavior.
- [`ui/benchmarks_page.py`](ui/benchmarks_page.py) — prepares and asynchronously launches the standalone `mc-speed` CLI for an exact selected GGUF or a verified ready local endpoint/model. Each GUI-launched speed run writes its CLI config, JSON result, raw streams, and GUI run record into a unique folder; the GUI validates schema, config digest, run label, exact selection, and terminal status, then reads that run's exact recorded result path with an 8 MiB cap and displays llama-bench prefill/decode separately or endpoint runtime prefill/decode rates plus first-content and client end-to-end latency distinctly. `mc-speed` remains independently runnable from a terminal. Its Quality pilot panel finds completed endpoint captures in managed run history and launches standalone `mc-quality score-saved`; before launching the scorer, it revalidates the previewed report path, run ID, model/runtime identity, and SHA-256. Before displaying per-item checks/manual-review states, it also validates saved config identity, source report and manifest hashes/order, result schema, and zero-request provenance. Scoring makes no model requests. Each GUI run saves config, JSON result, logs, source links, and a wrapper record in a unique folder. The family timeline shows chronological Load & Fit, Speed, and Quality snapshots with distinct model name, display label, container format, quantization, family and artifact identity fields. Explicit saved family labels group snapshots; without one, only a verified artifact SHA-256 links runs. Mutable names, paths and runtime tags do not establish a family or exact cross-run identity; ancestry is never inferred. Shared discovery accepts at most the newest 100 real immediate folders under the canonical managed root, with bounded regular wrapper/result files and declared result paths confined to their run. Reports and linked config/manifest/source evidence share a 32 MiB actual-read budget, including reports rejected after reading; malformed records and path errors are isolated. The timeline and Quality selector share one cancellable, generation-tagged background scan; directory enumeration occurs off the UI thread and cancellation is checked between entries, though one slow filesystem iteration can still delay cancellation. External pilot manifests remain accepted when hash-bound; standalone CLI reports outside managed run folders are not automatically imported. The endpoint target list comes from read-only Services probes; capture requires the pre-refresh service, URL, protocol, and exact model identity to remain unchanged. Stop and window close share bounded cancellation; the GUI isolates the evaluator in a POSIX process group when supported, and neither path terminates the endpoint service. Existing fixed-task UI behavior remains separate. Thermal warnings use only exposed Linux CPU throttle counters, not CPU utilization alone.
- [`ui/workflow_pages.py`](ui/workflow_pages.py) — reusable placeholder/info pages for workflow areas that do not yet have dedicated implementations.
- [`ui/__init__.py`](ui/__init__.py) — UI package marker.

## Assets and packaging

- `assets/model-cleaver-icon.png` — application icon included as package data.
- Root `pyproject.toml` defines the `model-cleaver` GUI command and the `mc-models`, `mc-fit`, `mc-speed`, and `mc-quality` standalone commands, plus the `gui` optional dependency, package discovery under `src`, and bundled PNG assets.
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

### Evaluator interruption behavior

`mc-speed` keeps one run ID across its phases and writes a running checkpoint before endpoint capture or an owned `llama-bench` child starts. On interruption it finalizes a matching checkpoint without discarding completed response records; if no checkpoint exists, it writes an interrupted report without claiming a run start timestamp. The Benchmarks page uses the same bounded cancellation path for Stop and window close, isolating the evaluator in a POSIX process group when supported and leaving endpoint services untouched. If process-group isolation is unavailable, it signals the evaluator and lets its owned-child cleanup handle `llama-bench`. `mc-quality` also handles termination through its checkpoint-aware path. These behaviors are covered by synthetic tests; no live model or service is stopped by the evaluator.
