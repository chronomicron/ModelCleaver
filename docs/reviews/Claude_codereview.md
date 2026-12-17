# Claude_codereview.md — code review of Model Cleaver

**Reviewer:** Claude. **Date:** Dec 17, 2026. **Code reviewed:** public repo at commit `b5fc928` (~16.7k lines of Python under `src/`, `tests/`, `experiments/`).
**Scope:** review only. I changed no code and no tests. Each entry names the file, what I think is wrong or weak, and what I would change.

**How I reviewed.** I read the code and ran read-only static analysis on a scratch copy: `ruff` with the pyflakes (F), bugbear (B), complexity (C901) and security (S) rule sets, and `grep` for patterns. I **did not run the test suite or the GUI**, so anything marked "(runtime)" is a reading of the code that should be confirmed by running it. Line numbers refer to this commit.

**Severity labels:** **BUG** = wrong behavior or crash I can point at. **RISK** = likely to bite under realistic conditions. **DESIGN** = structure that will make the roadmap harder. **CLEAN** = cleanup, style, consistency.

**Entries are appended in the order I read the code.** A summary table with priorities goes at the end once the review is complete.

---

## Part 1 — Repository, packaging and tooling

### 1.1 `ui/main_window.py` lines 454 and 485 — **BUG**: `QFileDialog` is never imported
The file uses `QFileDialog` for profile Save/Load, but the `PySide6.QtWidgets` import list (lines 12–28) does not include it. `ruff` reports it as `F821 undefined name`. Both profile actions will raise `NameError` as soon as they are used.
**Change:** add `QFileDialog` to the import list. Then add one test that imports `model_cleaver.ui.main_window` and exercises both actions with a stubbed dialog, so a missing import cannot ship again. This is the single clearest defect I found.

### 1.2 `Model Cleaver.desktop` — **RISK/CLEAN**: absolute personal paths checked into a public repo
`Exec`, `TryExec`, `Path` and `Icon` all point to `/home/omoikane/workspace/ModelCleaver/...`. It works only on your machine and exposes a username and directory layout.
**Change:** keep a template (for example `packaging/model-cleaver.desktop.in` with `@PREFIX@` placeholders) and a tiny script that writes the real file locally; add the generated file to `.gitignore`. Alternatively document the launcher in the README and do not commit it.

### 1.3 `pyproject.toml` — **CLEAN/DESIGN**: no development tooling declared
There is no `dev` extra, no test-runner configuration, no lint or format configuration, no type-checker configuration. The repo has tests and long, dense modules, but nothing tells a contributor (or an agent) how to run them.
**Change:** add `[project.optional-dependencies] dev = ["pytest", "ruff"]` (and a type checker if you want one), a `[tool.pytest.ini_options]` section with `testpaths`, and a `[tool.ruff]` section. Start with a modest rule set (`E,F,B,UP`) and a complexity cap that you ratchet down over time (see 1.5). Document the commands in the README.

### 1.4 `pyproject.toml` / package layout — **DESIGN**: the new tools are installed but not designed as plug-ins
Entry points map each `mc-*` command to a `main` in a different subpackage (`tools/inventory`, `tools/benchmarks`, `tools/fit`). That is fine today. It will not scale to the adapter architecture in `Claude_Roadmap.md` section 16. See Part 9 for what I would prepare now.

### 1.5 Complexity hot spots (from `ruff` C901) — **DESIGN**
Twelve functions exceed a complexity of 25. Worst first:
- `benchmark_history.py:248 validate_run_report_binding` — 53
- `tools/benchmarks/speed_evaluator.py:59 _load_config` — 58
- `tools/inventory/model_inspector.py:1195 _format_full_report` — 49
- `tools/inventory/model_inspector.py:904 collect_snapshot` — 45
- `tools/benchmarks/speed_evaluator.py:1123 main` — 41
- `tools/benchmarks/speed_evaluator.py:558 _decode_endpoint_stream` — 33
- `ui/services_page.py:867 _ollama_model_roots` — 32
- `tools/benchmarks/load_fit_evaluator.py:1098 main` — 31
- `ui/models_page.py:1192 load_selected_model` — 30
- `tools/benchmarks/quality_evaluator.py:478 _validate_quality_result` — 29
- `tools/fit/placement_planner.py:116 _normalized_plan` — 28
- `ui/benchmarks_page.py:1377 _validated_quality_result` — 27
These are where defects hide and where tests are hardest to write. Each is reviewed in its own part below; the general advice is to split validation into small per-field validators and `main()` into parse → validate → run → write.

### 1.6 Unused names found by `ruff` (F401/F841) — **CLEAN**
Dead assignments or imports, each probably a leftover from a refactor, and each worth a glance because an unused variable sometimes means a missing use:
- `benchmark_history.py:814` `identity` assigned, never used
- `tools/benchmarks/cleaverbench.py:30` `scale` assigned, never used
- `tools/benchmarks/load_fit_evaluator.py:987` `selection` assigned, never used
- `tools/inventory/model_inspector.py:1297` `model_buffers` assigned, never used (this one deserves a look: placement data computed and then dropped)
- `tools/shared/output_safety.py:11` `os` imported, never used
- `ui/benchmarks_page.py:54` `managed_regular_file` imported, never used
- `ui/hardware_page.py:248` loop variable `row` unused
- `ui/models_page.py:1074` `state` assigned, never used
- `ui/services_page.py:1256` `spec` assigned, never used
- `tests/test_speed_interruption.py` lines 11 and 114: unused `signal` import and `config_bytes`

### 1.7 `zip()` without `strict=` (bugbear B905) — **CLEAN**
`cleaverbench.py:183, 268` and `quality_evaluator.py:514`. If the two sequences can ever differ in length, the extra items vanish silently. Add `strict=True` where equal length is a requirement (it is Python 3.10+, which you already require).

### 1.8 Root-level compatibility shims — **CLEAN**
`model_cleaver/speed_evaluator.py`, `quality_evaluator.py`, `load_fit_evaluator.py`, `model_inspector.py`, `cleaverbench.py` and `output_safety.py` are 3–7 line files that re-export from `tools/...` with `from ... import *`. Two issues: `import *` does not re-export names that start with an underscore, so any code or test that reaches for a private helper through the old path will fail confusingly; and nothing says when the shims go away.
**Change:** state a removal version in each shim's docstring, emit nothing at import time but add a test that asserts each shim exposes `main`, and delete them once no caller uses the old paths (`grep` shows the tests already use the new paths).

### 1.9 `.gitignore` vs checked-in evidence — **RISK**
The top-level `.gitignore` excludes `*.log`, yet the experiment records include `.log` files. `experiments/inkling-2-mini/.gitignore` re-includes `runs/*.log`, which works, but it means a log written anywhere else (a new experiment folder, a campaign output folder) is silently ignored and never committed.
**Change:** either give each experiment folder its own explicit allow-list (as this one does), or move run evidence to a clearly named folder with one shared rule. Write the convention in `AGENTS.md`.

---

## Part 2 — `hardware.py` (hardware discovery)

### 2.1 `hardware.py:378` — **BUG (runtime)**: one `[N/A]` field crashes the whole scan
`int(total)` and `int(free)` convert `nvidia-smi` text to numbers with no guard. `nvidia-smi` prints `[N/A]` or `[Not Supported]` for fields it cannot read (for example on a GPU in an error state, or some virtualized setups). That raises `ValueError`, which the surrounding `try` does **not** catch (it only catches `OSError` and `TimeoutExpired`). The result is an uncaught exception in `scan_hardware()` and, because of 2.2, a crash in the GUI.
**Change:** parse each numeric field through a helper that returns `None` on failure (you already have `_optional_float`), make `total_mib` and `free_mib` optional in the `GPU` dataclass or skip the device with a recorded reason, and catch `ValueError` around the whole parse block.

### 2.2 `ui/hardware_page.py:122 and 239` — **BUG (runtime)**: the scan blocks the GUI thread
`HardwarePage.refresh()` calls `scan_hardware()` directly and is invoked from `__init__` (line 122) and from the "Refresh scan" button. The scan can run `nvidia-smi` up to three times at 8 s each (the field-fallback loop, 24 s worst case), plus `lsblk` (5 s), `dmidecode` (3 s) and a deliberate sleep in the CPU power reading. A slow or failing driver freezes the window, including on startup.
**Change:** run the scan in a worker (the project already uses `QRunnable`/`QThreadPool` in the Benchmarks and Services pages; follow the same pattern), show a "scanning…" state, and apply the result on the GUI thread. Cap the field-fallback loop so a broken driver cannot cost 24 s.

### 2.3 `hardware.py:23–43` `_architecture` — **BUG/DESIGN**: hard-coded NVIDIA table, already incomplete
The map from compute capability to architecture name only knows major versions 5 to 10. Consumer Blackwell cards report compute capability 12.x, which falls through to `"Unknown"` *(verify on a real card)*. Any future generation will do the same.
**Change:** short term, treat this as data (a small JSON table under `data/`, which the package already ships), return the raw capability whenever the name is unknown, and never use the architecture label for decisions. Long term this belongs in the NVIDIA probe adapter (`Claude_Roadmap.md` 16.2), not in the core.

### 2.4 `hardware.py:368–370` — **BUG**: tensor-core claim is wrong for some real cards
Any card with compute capability 7.0 or above is labeled "Present · count not reported". GTX 16-series cards (Turing, 7.5) have **no** tensor cores, so the label is false for them. The code infers a hardware feature from an architecture number.
**Change:** do not infer; report `"unknown"` unless a source states it, or key the answer on the specific device name from a maintained table. The same "do not claim what you cannot measure" rule your `AGENTS.md` sets for benchmarks applies to inventory.

### 2.5 `hardware.py:394–396` — **BUG**: operating-system and CPU fields are mislabeled
- `operating_system` is `platform.system() + platform.release()`, which gives something like `Linux 6.8.0-…`, i.e. the kernel release, not the distribution (Linux Mint). `kernel` is `platform.version()`, which is the kernel **build string** ("#1 SMP PREEMPT_DYNAMIC …"), not a version.
- `processor` uses `platform.processor()`, which on Linux is usually empty or the architecture (`x86_64`), so the CPU "name" shown in the GUI is generally not a model name. The Hardware page even labels the source "Operating system identification". The real name (`model name`) is already inside `/proc/cpuinfo`, which `_cpu_details()` parses and then ignores.
**Change:** read `/etc/os-release` (`PRETTY_NAME`) for the distribution, use `platform.release()` for the kernel, and take `model name` from `/proc/cpuinfo` for the processor, falling back to `platform.processor()` only when absent.

### 2.6 `hardware.py:164–185` and the dataclasses — **DESIGN**: the snapshot is not a stable contract
1. No schema name or version, and no capture timestamp. `Claude_Roadmap.md` 5.1 requires both.
2. `to_dict()` is a hand-written copy of the dataclass fields; adding a field requires editing two places and they will drift. Use `dataclasses.asdict` for the structure and override only what must differ.
3. Memory is stored as MiB integers and `index` as a string; the roadmap needs bytes, per-pool capacity, and a stable device ID. Keep MiB for display only.
4. Sensor values are pre-formatted strings (`"45.0 °C"`, `"1200 RPM"` in `_hwmon_sensors`). Store a number and a unit; format in the UI.
5. No "display attached" or per-process GPU-memory data, which the deployment-profile idea (roadmap 15.5) needs.
6. `computer_name` (hostname) is included; mark it as scrub-before-share if snapshots will ever be exported as fit cards.
7. GPU `index` is the `nvidia-smi` index, which is not guaranteed to match the runtime's device ordering (CUDA's default ordering differs from PCI-bus ordering on some systems). Placement logic must bind by UUID or PCI bus ID; the snapshot should say which ordering `index` refers to.

### 2.7 `hardware.py:221–245` `_storage_inventory` and `:276–301` `_hwmon_sensors` — **CLEAN**
Heavy use of one-line `try: … except …: …` compound statements and a nine-argument positional `StorageDevice(...)` constructor. Both are easy to get wrong later (argument order) and fail common formatters. Use keyword arguments and normal multi-line blocks, and run a formatter over the file.

### 2.8 `hardware.py:188` `_memory_total_mib` — **CLEAN**
Appears to be unused now that `_memory_values()` returns both numbers (the only match in the file is its own definition). Remove it or confirm it is not used elsewhere.

### 2.9 `hardware.py:322–414` `scan_hardware` — **DESIGN**: failures are folded into a free-text `note`
"No NVIDIA driver", "driver broken", "timed out" and "no parseable GPUs" all become one string. Callers cannot branch on the reason, and a CLI or campaign cannot record it as structured evidence.
**Change:** return a small status object (`ok | absent | error | partial`) with a machine-readable reason and keep the human text separate. Also skip lines whose field count is wrong **with a recorded warning** (currently they are dropped without a trace at line 360).

---

## Part 3 — `profile.py`, `runtime_controller.py`, `model_discovery.py`

### 3.1 `profile.py` `save_profile` (lines ~86–95) — **RISK**: the "atomic" save is weaker than it looks
The code writes `profile.json.tmp` and renames it over `profile.json`, which is the right idea, but:
1. The temp file name is fixed, so two Model Cleaver windows (or a GUI and a script) can overwrite each other's half-written file.
2. There is no `flush` plus `os.fsync` before the rename, so a crash or power loss shortly after can leave an empty or truncated profile.
3. A failed write leaves a stale `.tmp` behind.
**Change:** write to a uniquely named temp file in the same folder (`tempfile.NamedTemporaryFile(dir=..., delete=False)`), `flush()` and `os.fsync()`, then `os.replace`, and remove the temp file in a `finally` if replacement did not happen. Use this once as a shared helper (see Part 9): the same write-then-replace logic is needed by every CLI.

### 3.2 `profile.py` `from_dict` — **RISK**: older code silently destroys newer profiles
- `from_dict` keeps only the fields it knows and `to_dict` always writes `schema_version: 4`. If a profile written by a future version (say schema 5) is opened by this code and saved, the newer fields are dropped and the version is rewritten as 4.
- `int(data.get("schema_version", 1))` raises a bare `ValueError` on bad data, which reaches the caller without the file path (only OSError and JSON errors get the "Could not read profile at …" wrapper in `load_profile`).
**Change:** if `schema_version` is greater than the version the code understands, refuse to overwrite (load read-only, tell the user, offer a backup). Preserve unknown top-level keys in a pass-through dictionary and write them back. Wrap every conversion error with the file path. This is the same "ignore and preserve unknown fields" rule `Claude_Roadmap.md` 16.3 asks of adapters.

### 3.3 `profile.py` `AppProfile` — **DESIGN**: one file mixes settings with cached scan results
`discovered_models` (the whole last model scan, which can be long) and `model_scan_completed_utc` live in the same JSON as window geometry and settings. Every settings save rewrites the entire scan cache, and a stale cache sits next to real preferences.
**Change:** move scan results into a separate cache file (for example `model-index.json`) that can be deleted safely. Also give `model_search_paths: list[str] | None` a documented meaning: `None` appears to mean "use defaults" and `[]` "search nothing"; say so in the docstring and test it.

### 3.4 `runtime_controller.py` — **DESIGN**: a stringly-typed relay that already hard-codes two runtimes
1. `_backend_call(method: str, ...)` looks methods up by name with `getattr` and silently returns `None` if the name is wrong or missing. A typo or a rename in Services becomes a quiet "no-op" (and the default `(False, "Services is not available…")` message in `start_llama_server_for_model` would then be misleading). Define a `Protocol` (or abstract base class) for the backend and call it directly so the type checker and tests catch drift.
2. Methods such as `llama_server_executables()`, `ollama_local_models()` and `start_llama_server_for_model()` bake two specific runtimes into the generic controller. When a third runtime arrives you will add three more methods. Prefer a small, runtime-agnostic interface keyed by `service_id` (`start`, `stop`, `list_models`, `load_model(path, options)`), with the llama.cpp- and Ollama-specific code behind it. This is the seam where runtime adapters will later plug in (`Claude_Roadmap.md` 16.2).
3. Return types are inconsistent: `start_service`/`stop_service` return whatever the backend returns (untyped), `start_llama_server_for_model` returns `(bool, str)`. Use one small result type (`ok`, `message`, `details`).
4. Every getter copies with `dict(snapshot)`, which is a **shallow** copy; nested dictionaries are still shared and mutable, so one page can change another page's state. Use `copy.deepcopy` for nested data, or better, frozen dataclasses / read-only mappings for snapshots.
5. State is published through Qt signals but no thread rule is stated. If any `publish_*` method can be called from a worker thread, document that signals cross threads via queued connections and that the dictionaries must not be mutated afterwards.

### 3.5 `model_discovery.py` — **RISK**: classification guesses from filenames only
1. `_QUANT_SUFFIX` recognizes the quantization names known today (`Q4_K_XL`, `IQ3_S`, `F16`, `BF16`…). New formats (for example 4-bit floating-point variants) produce an empty label, and a wrong label is possible for unusual names. The file's real type is inside the GGUF header; treat the filename result as a **hint** (rename the field `quantization_hint`) and let the artifact reader (`mc-artifact`) supply the authoritative value.
2. `ModelArtifact.format` is just the file extension (`"bin"`, `"pt"`). An extension is not a format identity. Name it `extension`, and add a separate `format` once a reader has confirmed it.
3. `MODEL_SUFFIXES` and the name-prefix lists (`WEIGHT_FILE_PREFIXES`, `RESOURCE_FILE_PREFIXES`) are code constants. As formats change, these become data the format adapters own. For now, move them to a small JSON file under `data/` so adding a format is not a code change.
4. `parameter_count` takes the first `<number>B` token. For mixture-of-experts names such as `…-30B-A3B…` it reports the total only; that is acceptable but should be labeled as such, because for fit planning total versus active parameters matters.

### 3.6 `model_discovery.py` `scan_model_paths` and `model_name_for_path` — **RISK (performance)**
1. `model_name_for_path(path)` is called **twice per file** (once for the artifact field and again as the argument to `_artifact_metadata`), and each call walks every parent directory up to the filesystem root doing `is_file()` checks for `config.json` and `model_index.json`. On a large model folder that is thousands of redundant `stat` calls. Compute it once per file and cache per directory.
2. That upward walk is not bounded by the scan root, so a stray `config.json` high in the tree (for example in a home directory) can rename every model below it. Stop at the root being scanned.
3. `os.walk` plus `Path(...).is_symlink()`, `.resolve()` and `.stat()` per file is slower than `os.scandir`, which provides `is_symlink()` and `stat()` from one directory read.
4. No depth limit, no cap on result count and no cancellation. The scan does run on a worker thread (`ui/models_page.py:66–74 _ScanWorker`), which is good, but a scan of a large network share cannot be stopped. Add a cancel flag checked inside the walk, and report progress.
5. De-duplication by `path.resolve()` means two Hugging Face snapshot revisions that link to the same blob show as one artifact, hiding the second revision. Decide whether that is intended and record it.
6. Silent `except OSError: continue` hides unreadable files. Count them and show "N entries could not be read".

### 3.7 `ui/models_page.py:195–219, 388` — **DESIGN**: domain logic lives in the UI
The regular expression for multi-part files (`…-00001-of-00005`) and the companion-file logic (`mmproj`, "shard in same numbered set") are written inline in the Models page, three times in a row. The same fact ("these five files are one model, total X bytes") is needed by the fit planner, the CLIs and the campaign, and none of them can import it from a UI module.
**Change:** move shard and companion grouping into `model_discovery.py` (or a new `artifact_groups.py`) with one tested function, and make `ModelArtifact` (or a new `ModelGroup`) carry the component list and the **total** size. A fit calculation must use the total of all shards; a per-shard size is misleading.
