# Model Cleaver

Model Cleaver is a reproducible project for finding useful local language models that fit on limited-VRAM GPUs. It will compare model compression, GPU placement, context and KV-cache choices, and optional CPU offload, then report memory use, speed, and task quality.

The first test case is a Linux Mint computer with two older NVIDIA GPUs. The method and experiment records are intended to be repeatable with future model releases and other GPU combinations.

## Goal

Start with models slightly larger than the practical memory budget, reduce them only as much as needed, and place them across one or more selected GPUs while retaining useful quality and speed.

Two 8 GiB cards provide 16 GiB of nominal combined capacity, not one shared memory pool. Each card must have room for its assigned weights, runtime buffers, and share of the KV cache. Model file size is recorded separately from actual per-GPU memory use.

For each model and hardware pairing, we want to answer:

- Does it fit fully on one GPU or across a selected group of GPUs?
- Which supported quantization and split settings fit at each tested context length?
- What are peak memory use, prompt-processing speed, and generation speed?
- How much task quality remains after each compression or runtime change?
- Does CPU or KV-cache offload help, and what speed or memory tradeoff does it introduce?

## First GUI workflow

The first application will be a Python GUI with a repeatable flow:

1. **Hardware snapshot:** detect every available GPU and report per-device memory, driver, CUDA-reported version, system RAM, CPU, storage, and visible interconnect/topology.
2. **Software snapshot:** locate relevant model runtimes and tools; show versions, paths, and readiness for the selected task.
3. **Model discovery:** present currently popular candidates with source links, exact revisions, licenses, published artifact sizes, and the source/date for popularity information.
4. **Fit plan:** for a selected candidate and any chosen set of GPUs, propose supported quantization formats, per-device placement, context lengths, and KV-cache settings. Larger published models can be candidates for measured reduction experiments.
5. **Benchmark:** first measure the model in its ordinary usable configuration, including any CPU spill. Then measure reduced and re-placed candidates on the same workload, recording whether weights stay entirely on the GPUs. Compare speed and quality alongside memory, and clearly distinguish estimates from measured results.
6. **Optional model-guided iteration:** after a candidate's tests finish, unload it and give an advisor model the hardware profile and recorded results. For self-guidance experiments, the candidate itself can act as the advisor; a separate advisor model can also be compared. It proposes the next supported quantization, placement, or context/KV configuration. The campaign validates the structured proposal, creates any weight variant from the pinned original, and benchmarks it separately. The advisor never runs during inference measurements or changes the scorer or quality goals.

The GUI's core purpose is this repeatable optimization loop: capture the current hybrid baseline, test quantization and placement changes, rerun the same benchmark tasks, compare the results, and iterate across both hybrid and full-GPU configurations. Vary weight changes and runtime settings as separate experiments so their effects can be compared. Plot quality against speed and expose size, CPU spill, and per-GPU memory as separate dimensions; do not reduce model capability to one generic percentage. The runner should support resumable unattended campaigns with preflight, progress/heartbeat, pause/stop, saved logs, and recommendations based on the user's quality and speed preferences. Its versioned state machine remains deterministic for validation, candidate creation, measurement, and scoring, with an optional AI advisor proposing the next experiment between benchmarks. Record advisor identity, proposals, invalid suggestions, iterations to target, and advisor time separately from candidate inference quality and speed; compare it against a deterministic-search control. Distillation and other model transformations are later experiments with their own quality and compatibility results. The workflow should be reusable when the model or GPU setup changes.

For repeatable comparisons, use a pinned short task suite for candidate screening and a standardized suite for finalists. `lm-evaluation-harness` is the initial quality-evaluation candidate; `llama-bench` is the initial local prompt-processing/generation speed tool. An API-level tool such as AIPerf can later add time-to-first-token and inter-token latency. See [RELATED_WORK.md](docs/research/RELATED_WORK.md) for references and limits.

The Results view should show an iterative trade-off curve, not only a before/after pair. Plot every measured pass, with the untouched baseline clearly marked. The primary view compares task quality with generation speed; let users switch axes to prompt-processing speed, artifact size, GPU-resident weight bytes, or measured per-device memory. Use marker color/shape for full-GPU, near-GPU, hybrid, and failed runs, and show the selected pass's per-GPU weights/KV/compute plus host-mapped and CPU-executed amounts in linked detail panels. Keep task-level scores visible so an aggregate cannot hide a regression. Highlight the measured Pareto frontier and knee, then answer a stated goal such as “fastest candidate above this quality floor” or “smallest artifact above these quality and speed floors.” All points must link to their exact run record and provenance; estimates must look different from measurements.

## Initial test hardware

A user-supplied `nvidia-smi` snapshot on Dec 3, 2026 confirms the two recorded GPUs. The sample was taken while the Unsloth `llama-server` process was running:

| GPU | Reported VRAM | Used in snapshot |
| --- | ---: | ---: |
| NVIDIA GeForce GTX 1070 Ti | 8,192 MiB | 6,956 MiB |
| NVIDIA GeForce GTX 1070 | 8,192 MiB | 7,005 MiB |

The Dec 3 snapshot reported driver 580.178.04; a later user-provided `nvidia-smi` snapshot on Dec 13, 2026 reported driver 580.196.07. Both reported CUDA 13.0. The saved hardware record lists both cards as Pascal, compute capability 6.1, and reports that a basic Triton kernel ran on each. The first inventory run should capture the active toolkit, runtime build, device topology, and per-device memory again before formal benchmarking.

## Experiment method

Each experiment pairs a pinned **model profile** with a measured **hardware profile** and a fixed **workload profile**.

1. **Inspect hardware.** Record every GPU independently, usable memory, driver and runtime details, and the detected links/topology between devices.
2. **Pin a model candidate.** Record its source, exact revision, architecture, tokenizer or chat template, and original artifact hashes. Prefer candidates near or slightly above measured capacity over models that already fit easily or require extreme reduction.
3. **Create reduced variants from the original.** Prefer the highest-precision available source. If only a quantized artifact is available, a separate requantized copy can be tested as a clearly labeled fallback because quality may degrade more.
4. **Try placements.** Measure each GPU alone, selected multi-GPU combinations, and the full selected group, plus optional CPU layer offload. Try tensor splitting only when the chosen runtime and model support it.
5. **Vary context and KV-cache settings.** Record GPU-resident KV, quantized KV, and KV offload separately. CPU-executed layers and GPU access to host-resident weights are also distinct strategies.
6. **Measure and compare.** Use the same fixed prompts and task checks. Collect per-GPU and system-memory peaks, prompt-processing speed, and generation speed.

Compression methods have different costs and compatibility limits:

- **Quantization** reduces weight precision and is the first method to evaluate.
- **Mixed precision** keeps selected tensors or layers at higher precision when supported by the conversion and inference tools.
- **Structured pruning** changes model structure and must be exportable and supported by the target runtime.
- **Distillation** trains a smaller student to retain selected capabilities; it does not shrink the teacher in place.
- **LoRA and other fine-tuning** change task behavior but do not by themselves reduce the base model's inference footprint. Measure a merged and quantized result separately.

No compression or placement result is assumed to work until it has been run on the target hardware and checked for quality.

## What each benchmark records

- Model name, architecture, revision, source, tokenizer/chat template, and input/output hashes
- Original and transformed model file sizes, weight format, reduction settings, and conversion tool/version
- Inference runtime, version, build options, command line, and relevant environment settings
- Every selected GPU model, VRAM, compute capability when available, driver, CUDA/runtime version, stable device identity/order, and interconnect/topology
- Device placement and split settings, including CPU or host-memory offload
- Context length, prompt and generation lengths, batch settings, and KV-cache format/location
- Model startup time from an observed start request to confirmed readiness, with outcome and any deadline/progress information; separate cold starts from warm-cache reloads when known
- Peak memory per GPU, system RAM use, whether all weights stayed on the GPUs, and OOM or fallback behavior
- Prompt-processing speed, generation speed, and repeat count
- Fixed task-quality checks, scores, and enough output detail to reproduce the evaluation

Changes to model weights are recorded separately from runtime-only changes. Fully GPU-resident and hybrid CPU/GPU results are reported separately.

## Planned milestones

See the [documentation index](docs/README.md) for the organized guides. Key documents include the [development roadmap](docs/project/ROADMAP.md), [Load & Fit](docs/benchmarks/roadmaps/Benchmark_methods_1.md), [Speed](docs/benchmarks/roadmaps/Benchmark_methods_2.md), and [Quality](docs/benchmarks/roadmaps/Benchmark_methods_3.md) implementation roadmaps; the [Model Fit roadmap overview](docs/optimization/roadmaps/MODEL_FIT_ROADMAP.md) and proposed [runtime placement](docs/optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md), [KV cache and working memory](docs/optimization/roadmaps/KV_CACHE_ROADMAP.md), [weight representation](docs/optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md), and [structural or capability changes](docs/optimization/roadmaps/STRUCTURAL_CHANGES_ROADMAP.md) plans; the [optimization playbook](docs/optimization/catalog/OPTIMIZATION_PLAYBOOK.md); and [related work](docs/research/RELATED_WORK.md). The Model Fit workstream roadmaps are planning documents; their proposed standalone tools are not implemented.

1. **Hardware and runtime inventory:** scan the Linux Mint host and select a model/runtime combination with tested support for the detected devices.
2. **Capacity baseline:** measure representative candidates on each GPU alone and on selected multi-GPU combinations at several context lengths. Include fully GPU-resident and optional hybrid runs.
3. **Compression and placement sweep:** compare reduced variants and supported splits around the fit boundary; report memory, speed, and quality together.
4. **Reusable profiles:** repeat the method for other model revisions and hardware combinations, including mismatched cards.
5. **Advanced reductions:** investigate structured pruning, distillation, fine-tuning, and specialized runtimes as separate experiments with their own compatibility and quality records.

The useful limit is not merely the largest model that starts. It is the largest configuration that meets stated memory, speed, context, and quality requirements.

## Reproducibility principles

- Pin model revisions, tools, runtimes, and relevant build settings.
- Preserve the original model artifact and create each reduced variant from that source.
- Keep raw logs and machine-readable measurements alongside summary tables.
- Compare configurations using the same hardware, context, prompts, and quality checks wherever possible.
- Report failures and unsupported combinations; do not infer support from advertised VRAM or a successful run on a different GPU generation.
- Treat every model and hardware pairing as a separate experiment that can be repeated later.

## GUI scaffold

The Python GUI uses a modular three-panel workspace: scrollable category cards at left, a central work area, and an optimization-plan panel at right. A compact title/menu row sits above the workspace. The dark graphite styling uses beveled metallic surfaces, subtle fasteners, teal highlights, and restrained orange/red status accents. The central area can be resized above a terminal-style output panel.

The output panel has vertical and horizontal scrollbars, preserves the user's scroll position as new output arrives, shows activity elapsed time while a job is active, and writes a separate session log under the platform's application-data directory. Model Cleaver status transitions are tagged green, sustained thermal warnings yellow, and confirmed activity failures red; raw runtime/model output stays uncolored. Colors are view-only and saved logs remain timestamped plain text. “Clear view” clears only the visible text; the saved session log remains available through “Open log folder.” The Services page owns configured runtime/application paths, start/stop controls, and status. It exposes structured runtime state to other pages, separating Ollama's locally available models from runtime-reported loaded models and llama.cpp's served model IDs; it does not claim placement from those IDs. A shared in-memory runtime controller relays live Services probes, Models selection/load state, and Software inventory updates across pages; live process state comes from Services probes, while selection and load-operation state are separate and not persisted as process truth. The Benchmarks page launches the standalone `mc-speed` evaluator asynchronously for a selected GGUF or an exact model ID on a verified ready local endpoint, and retains fixed task checks against a running local service. Each GUI-launched speed run saves its exact CLI config, versioned JSON result, raw streams, and GUI run record in a unique folder. The GUI validates report schema, run/config identity, selected artifact or endpoint model ID, and completion status, reads the exact recorded result path with an 8 MiB cap, and adds the snapshot to family history. `mc-speed` remains independently runnable from a terminal; CLI-only reports saved outside managed run folders are not automatically imported. The page shows prefill and decode separately and labels endpoint client latency separately. A ready endpoint/model selector is populated from read-only local service probes; the capture never starts or stops a service. During a benchmark it monitors exposed Linux CPU core/package thermal-throttle counters and warns only after sustained counter increases. It does not warn from CPU utilization alone: comparable inference throughput/latency and synchronized CPU saturation samples are not currently collected, and absent thermal counters leave the condition unknown. Benchmark processes run asynchronously, stream output to the console, support cancellation, and preserve partial run data. Stop and window close use bounded cancellation of the evaluator process tree; endpoint services remain running. The Quality pilot panel can run standalone `mc-quality score-saved` on a completed ten-response endpoint capture, with no duplicate model requests. Each GUI scoring run saves its config, versioned JSON result, logs, source links, and GUI record in a unique folder; after validating, the GUI reads that run's exact result path and adds the snapshot to family history. `mc-quality` remains independently runnable from a terminal. The GUI validates the source speed report, exact runtime/model identity, manifest hash and ordered items, saved config digest, and result schema before showing deterministic per-item checks and items pending manual review; generated code is never executed. The family-history panel shows chronological local Load & Fit, Speed, and Quality snapshots with separate metrics and recorded model name, display label, family, variant, artifact size, parameters, container format and quantization where available. Endpoint Speed headlines show runtime prefill/decode rates and available first-content/client end-to-end latency; llama-bench summaries remain separate. The shared scanner examines at most the newest 100 real immediate run folders under the canonical managed root, requires bounded regular `run.json` and result files, and keeps declared result paths inside their run folder. Reads of reports and linked config/manifest/source evidence share the 32 MiB actual-read budget, including reports rejected later; malformed records and path errors are isolated. External CLI pilot manifests remain valid when their recorded identity and SHA-256 verify. Family, model name, display label, container format, quantization and immutable artifact identity remain distinct. Explicit saved family labels group snapshots; without one, only a verified artifact SHA-256 links runs. Mutable paths, runtime tags and display names do not establish family or exact cross-run identity, so other snapshots remain unlinked. Standalone CLI reports saved elsewhere, including `mc-fit` outputs outside those run folders, are not automatically discovered or imported. The timeline and saved-Quality source selector share one generation-tagged, cancellable background scan; only its latest result updates the UI. Directory enumeration is off the UI thread and cancellation is checked between entries, though a single slow filesystem iteration can still delay cancellation. Paired comparisons, smoke-mode launch from the GUI, and manual score entry remain future work. A cross-run comparison dashboard and unattended optimization worker are still planned; Start, Pause, and Stop in the optimization panel remain disabled.

Hardware discovery, software inventory, local model loading, settings persistence, and UI pages remain separate modules so workflow sections can be added or replaced independently. The Hardware page has compact category selectors for GPUs, motherboard/CPU/RAM, storage, and power/cooling. The GPU view shows per-card identity, architecture, compute capability, VRAM, observed PCIe link and bus, utilization, driver, and power/temperature/fan telemetry when exposed. The host view shows DMI board identity when available, CPU and memory details, and SMBIOS Type 17 slot counts only when readable through the current user’s `dmidecode`; otherwise slot data is explicitly unavailable. Board PCIe capability is marked unavailable when it cannot be distinguished from CPU limits. Storage is shown hierarchically from visible `lsblk` drive and partition relationships, with mounted free space, filesystem, and mount points where available. PSU model and rated capacity are user-provided profile fields; Linux generally cannot read a standard PSU rating. Power telemetry and cooling sensors are grouped separately; GPU and CPU sensor values are component telemetry, not whole-system wall power. Discovery is best-effort and does not require root; firmware, drivers, and permissions may hide fields. The Software page inventories local tools, per-interpreter Python packages, home AI applications, and bounded search roots. Its workflow preflight distinguishes required from optional tools, while overlap findings link back to inventory entries. Linux `.desktop` menu entries are scanned from standard user/system locations, with optional read-only Flatpak/Snap listings; launcher commands are never passed through a shell by discovery. GUI launches delegate the desktop entry to `gio`, located executable overrides run directly without shell interpretation, CLI tools are selected for a workflow rather than launched without inputs, and runtime controls route to Services. Search roots, tool overrides, selected workflow tools, and calibration paths are saved in the profile. Detection is read-only; it does not install software or start runtime services, and version presence does not prove runtime compatibility. Linux executable, application-menu, package-manager, and virtual-environment discovery is isolated from shared page structures for a future platform-specific locator. The Models page groups local artifacts and verified Ollama manifest/API IDs into editable model families and variants, with a resizable details pane and bounded configurable folder scans. One START/STOP button automatically routes an exact local Ollama model ID to Ollama or a GGUF artifact to a detected llama-server; no runtime picker is shown. Ollama START begins/reuses the service, waits for API readiness, verifies the selected ID, and uses a bounded generation request with a 10-minute timeout without pulling. STOP unloads only the selected Ollama model. A GGUF start requires a detected executable and runtime/model compatibility is confirmed only by startup; stopping or replacing an occupied llama.cpp endpoint asks first. Other formats remain visible but report that no direct loader is available. The Models page includes a secondary Inspect models / rebuild launch plans action. It saves exact-variant plans and path/size/mtime fingerprints to the profile, inspects on a background worker, and reports grouped notifications for new or changed variants; inspection reads only small verified Ollama config blobs and does not hash large weights. Runtime status is shared with Services and Benchmarks; model artifacts are not rewritten. Model-family/variant metadata, selected GPUs, PSU settings, active page, and window geometry use the profile; model-page annotations do not modify artifact files.

The diagnostic path uses only Python's standard library and remains available even when the Qt GUI dependency is missing. It reports package/tool versions and paths when found, and gives setup guidance for missing items. It never installs packages automatically. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[gui]'
.venv/bin/model-cleaver
```

This installs the Qt Core, GUI, and Widgets modules the app uses inside the checkout's `.venv`; it does not pull in Qt WebEngine. This avoids installing packages into Linux Mint's externally managed system Python. If creating the environment reports that `venv` or `ensurepip` is unavailable, install Mint's `python3-venv` package and repeat the commands. To launch the app later, from the repository root run `.venv/bin/model-cleaver`.

Run the environment report from a terminal with:

```bash
.venv/bin/model-cleaver --doctor
```

Run the Linux-first, read-only runtime and placement inspector separately from the GUI:

```bash
.venv/bin/python -m model_cleaver.tools.inventory.model_inspector
.venv/bin/python -m model_cleaver.tools.inventory.model_inspector --json
.venv/bin/python -m model_cleaver.tools.inventory.model_inspector --json --watch 2
```

The package also provides the short `mc-models` command after installation. Its default text output gives each endpoint-reported loaded model and a compact placement summary for whole-process GPU allocation, model buffers, KV cache, and projector split; unavailable categories are shown explicitly. `--full` adds process IDs, paths, endpoint mapping, and detailed evidence. It supports `--help`, `--json`, and `--watch SECONDS`:

```bash
.venv/bin/mc-models
.venv/bin/mc-models --full
.venv/bin/mc-models --help
.venv/bin/mc-models --json --watch 2
```

The first load-and-fit evaluator is a standalone, read-only terminal app. Its primary interface is a versioned JSON setup file and a versioned JSON result file; scripts can run it without importing or launching the GUI. It uses the structured `mc-models` snapshot/API, never parses human output, and does not start or alter a model:

```bash
.venv/bin/mc-fit --config examples/mc_fit_config.json
.venv/bin/mc-models --json > /tmp/models-snapshot.json
.venv/bin/mc-fit --config examples/mc_fit_config.json --snapshot /tmp/models-snapshot.json --output /tmp/qwen-fit.json --quiet
.venv/bin/mc-fit --model-path '/models/example.gguf' --family 'Example family' --variant 'Q4_K_M derived' --revision 'source-commit-or-tag' --output /tmp/example-fit.json --require-loaded
```

[`examples/mc_fit_config.json`](examples/mc_fit_config.json) shows config schema 1. It contains the exact selection, optional context/placement settings, an optional snapshot path, an output path, and whether to print the human summary. Paths in the config are resolved relative to the config file; `--snapshot` and `--output` override configured paths. If no output path is provided, a timestamped JSON result is created in the current directory. The `mc-fit` entry point is registered when the project is installed or reinstalled into the environment (`.venv/bin/python -m pip install -e .`). The equivalent module invocation is `.venv/bin/python -m model_cleaver.tools.benchmarks.load_fit_evaluator --config examples/mc_fit_config.json`.

By default, `mc-fit` collects a fresh snapshot through the structured `collect_snapshot()` API. `--snapshot FILE` (or `--snapshot -` for stdin) consumes a bounded `mc-models --json` snapshot. The evaluator also reads bounded Linux `/proc/meminfo` and memory-pressure counters for system RAM, swap, and pressure where available. The stable result schema 3 keeps process VRAM, model buffers, KV/compute, host-mapped memory, system memory, and device-wide capacity separate; missing evidence is unavailable. An observed load is only a partial fit result because this pass does not test speed, quality, sustained stability, or context limits. Load duration is currently unavailable unless supplied by a caller; measuring app-owned startup attempts through confirmed readiness, including long-running and timed-out attempts, is specified as future Load & Fit work in [`Benchmark_methods_1.md`](docs/benchmarks/roadmaps/Benchmark_methods_1.md).

Every successful evaluation writes JSON even when the terminal summary is suppressed with `--quiet`; `--json` additionally writes the JSON result to stdout for pipelines. Exit codes are 0 for a written result, 2 for invalid config/snapshot input, 3 for runtime collection/evaluation failure, 4 for result-file write failure, and 5 when `--require-loaded` is set and the selected variant was not confirmed loaded. The report records config schema/source, snapshot source, output path, exact model/runtime identity and provenance, and evaluator version. Runtime-reported versions/digests remain distinct from user labels and are not represented as independent artifact verification.

Every report identifies family and variant labels, exact runtime model ID or canonical artifact path, model revision/digest, runtime version, and evaluator version. Use `--family`, `--variant`, and `--revision` to attach catalog labels or a recorded source revision; those CLI values are marked user-provided, and a variant label is not treated as a verified revision. Runtime-reported digests are identified as such and are not independently verified by the evaluator. Missing revision, digest, or version values are explicitly unavailable.

The evaluator accepts the current `mc-models` snapshot schema version `"1.3"`; this is independent of the integer config schema 1 and result schema 3. When replaying a saved snapshot, host RAM, swap, and pressure are unavailable unless the snapshot itself captured them. The evaluator does not fill historical gaps with readings from the machine running the replay.

The first Model Fit planner, `mc-placement`, is an offline `--plan-only` CLI. It consumes a versioned config with an artifact reference, saved hardware snapshot, pinned llama.cpp capability fixture, and ordered GPU UUID/share/reserve requests. It creates a reviewable contiguous layer plan and a deterministic plan ID without probing hardware, loading weights, contacting a runtime, or applying settings. Even when compatibility is fixture-reported, the result stays ineligible for apply and does not claim the model fits. Missing capability evidence is marked unknown; observed placement, VRAM peak, speed, and quality remain unavailable. The checked-in example uses synthetic device UUIDs and is for illustrating the input shape only:

```bash
.venv/bin/mc-placement --config examples/mc_placement_config.json --plan-only --output /tmp/placement-plan.json
```

The `model_cleaver.placement_config` v1, `model_cleaver.hardware_snapshot` v1, `model_cleaver.runtime_capability_fixture` v1, and `model_cleaver.placement_result` v1 contracts and boundaries are documented in the [Runtime Placement roadmap](docs/optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md) and [`src/model_cleaver/tools/fit/README.md`](src/model_cleaver/tools/fit/README.md). This CLI does not replace `mc-fit`; it records requested placement separately from measured runtime placement.

The shared [10-question Qwen deployment pilot](benchmarks/pilots/qwen_deployment_pilot_v1.json) defines one excluded warm-up, fixed prompts, deterministic checks, and two manual-review items. It frames Qwen 3.8 vs Qwen 4 as a deployment tradeoff between different models. `mc-speed` imports saved llama-bench JSON, runs an owned `llama-bench` child, or captures this pilot from an already-ready loopback endpoint. Endpoint mode verifies the exact served/loaded ID before and after the run, sends one excluded warm-up followed by the ten manifest prompts in order, and saves answers/timings for offline `mc-quality` without a second request. The Benchmarks page configures and launches these CLI modes asynchronously, then validates and displays the resulting JSON. `mc-speed` never starts or stops model services. `mc-fit` remains focused on load and placement evidence. A recent local pipeline check used Qwen 3.5 via Ollama and Qwen 4 via llama.cpp with this workload; because both the model and runtime differ, those observations validate the capture/scoring flow, not a controlled quality or performance comparison.

The speed importer can be checked against the recorded Inkling fixture without running a benchmark:

```bash
.venv/bin/mc-speed --config examples/mc_speed_import_config.json --output /tmp/inkling-speed-result.json
```

`mc-speed` endpoint mode accepts either OpenAI-compatible chat completions (llama.cpp/Unsloth-style) or Ollama's native `/api/chat`. It requests streaming output to measure client first-content and end-to-end time; only Ollama timing fields or fields explicitly present in streamed JSON are used for runtime prompt/decode rates. First content is a chunk boundary, not necessarily a single token. Ollama `/api/ps` or an OpenAI-compatible `/models` endpoint must report the exact configured model ID before requests begin; identity is checked again at the end. Requests are loopback-only with a 1 MiB stream cap, 128 KiB answer cap, and configured 1–1800 second timeout; identity responses are capped at 1 MiB. Warm-up is stored separately and excluded from timed/quality summaries. Every item is checkpointed as it completes; failures retain partial output and mark later items not run.

Credential configuration may name an environment variable or a protected local key file. The secret value is used only for request headers and is never written to the result or logs; key files must be owned by the current user and exclude group/other access (for example `chmod 600`). Do not put API tokens in JSON configs. The [Qwen 3.8 template](examples/mc_speed_endpoint_qwen38.template.json) and [Qwen 4 template](examples/mc_speed_endpoint_qwen4.template.json) share the same manifest but require the user to fill exact local model IDs and runtime details; they do not assume tags are installed. Run each after confirming its endpoint is already serving that ID:

```bash
.venv/bin/mc-speed --config examples/mc_speed_endpoint_qwen38.template.json
.venv/bin/mc-speed --config examples/mc_speed_endpoint_qwen4.template.json
.venv/bin/mc-quality --config examples/mc_quality_config.json --output /tmp/qwen-quality-result.json
```

`mc-quality` phase 1 runs the packaged five-task Inkling smoke suite against an explicitly configured loopback OpenAI-compatible endpoint. It writes an atomic JSON checkpoint after each attempted item and preserves failed/capped/not-run outcomes. The code-generation response stays pending human review and is never executed. This mode can be exercised with mocked transport without contacting a model. Example config: [`examples/mc_quality_smoke_config.json`](examples/mc_quality_smoke_config.json).

The offline pilot scorer is a separate mode. After a response-capturing speed result exists, configure `examples/mc_quality_config.json` with its path and score it without another model request:

```bash
.venv/bin/mc-quality --config examples/mc_quality_config.json --output /tmp/qwen-quality-result.json
```

`mc-speed` emits `model_cleaver.speed_result` schema 1 in every mode. The llama-bench importer includes build identity, settings, raw source hash, and reported repetitions; TTFT and task answers are unavailable there. Endpoint mode includes exact configured model/runtime identity, manifest hash, warm-up separately, and per-item response text, finish state, client timings, usage, runtime stats, response hash, and explicit unknowns. Both `mc-quality` modes emit `model_cleaver.quality_result` schema 1. Smoke mode records each endpoint reply and deterministic checks; `score-saved` rejects a manifest-hash mismatch, scores deterministic pilot checks, and carries subjective items as pending review. Saved speed answers are its only response input.

To invoke `mc-models` from any working directory, set `MODEL_CLEAVER_HOME` to the checkout path. The inspector uses only Python's standard library, so either the project virtualenv or system `python3` can run it. For example, add this function to `~/.bashrc` (replace the path; quoting supports spaces):

```bash
export MODEL_CLEAVER_HOME="$HOME/workspace/ModelCleaver"
mc-models() {
  if [[ -z "${MODEL_CLEAVER_HOME:-}" ]]; then
    printf 'Set MODEL_CLEAVER_HOME to the Model Cleaver checkout.\n' >&2
    return 2
  fi
  local interpreter="$MODEL_CLEAVER_HOME/.venv/bin/python"
  if [[ ! -x "$interpreter" ]]; then
    interpreter="$(command -v python3)" || {
      printf 'Install Python 3 or create the project .venv.\n' >&2
      return 2
    }
  fi
  PYTHONPATH="$MODEL_CLEAVER_HOME/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$interpreter" -m model_cleaver.tools.inventory.model_inspector "$@"
}
```

Edit `~/.bashrc` yourself, then load the definition into the current terminal with `source ~/.bashrc`; new terminals will load it automatically. The function passes arguments through, so `mc-models --help`, concise output, `mc-models --full`, `mc-models --json`, and `mc-models --watch 2` work from any directory. `--full` applies only to text output; `--json` is the separate machine-readable mode. For a one-off call without defining a function, use:

```bash
export MODEL_CLEAVER_HOME="$HOME/workspace/ModelCleaver"
PYTHONPATH="$MODEL_CLEAVER_HOME/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$MODEL_CLEAVER_HOME/.venv/bin/python" -m model_cleaver.tools.inventory.model_inspector --json
```

If the checkout has no `.venv`, replace the last command's interpreter with `python3`; `mc-models` has no third-party Python dependencies. A `~/.local/bin/mc-models` wrapper can use the same module invocation, provided `~/.local/bin` is on `PATH`.

The inspector uses only the standard library. JSON output is schema-versioned; watch mode emits one JSON object per line. It reads accessible `/proc` metadata, probes only loopback runtime endpoints with short timeouts, and optionally queries `nvidia-smi`. The concise output keeps endpoint-reported models visible even when a response cannot be uniquely attributed to a PID; Ollama placement is labeled as aggregate API allocation rather than a per-GPU split. `--full` identifies each harness and PID, executable, API version when exposed, endpoint, model ID/path evidence, and loaded/served state. Ollama child llama.cpp runners are linked through `/proc` parent-process data. Parameter-size, quantization, and format fields are sourced from runtime metadata when available; llama.cpp `/props` model type/context are shown when exposed. Obvious parameter-count and quantization hints from names/paths are marked with `*` and are not used to estimate bytes. Ollama aggregate `size_vram` and llama.cpp model-buffer log lines are reported with their source; for llama.cpp, logged CPU/host buffers and each logged GPU model buffer are shown separately, with the latter compared to that GPU's `nvidia-smi` total capacity when available. If direct llama.cpp model-buffer records are unavailable, a starred low-confidence artifact-byte split proxy is shown only when an absolute local GGUF path, file size, and explicit `--split-mode layer` plus `--tensor-split` values are all available. That proxy does not infer host/CPU bytes or separate KV, compute, or projector memory. The inspector also reads bounded, process-filtered system journal entries when `journalctl` is available, parsing reported layer-offload counts and keeping KV/compute buffers separate from model buffers. Ollama-parent journal entries are attached to a runner only when exact PID/model identity and a narrow time window match; otherwise placement remains unknown. It does not discover arbitrary files created by shell redirection or `tee`, so a manually captured verbose llama.cpp log is not automatically read or matched to its process. Supporting user-selected or managed log files is future work; unmatched placement remains unavailable. `--full` separately shows per-process GPU memory from `nvidia-smi --query-compute-apps` when PID and GPU UUID both match, labeled as the whole runtime process allocation rather than model weights. This capacity percentage is distinct from live GPU utilization and whole-device memory usage. Host-side remainders and buffer shares are estimates. Whole-process RSS/CPU and whole-device GPU telemetry are not attributed to a specific model. Missing or protected information remains unknown. The tool never starts/stops services, reads model weights, or requires `sudo`.

During the Dec 13, 2026 Qwen 4 verbose-launch check, llama.cpp printed per-device model/context/compute buffer figures into a manually captured `/tmp` log. The current `mc-models` command did not ingest that `tee` file, so its report still marked model buffers unavailable while reporting process VRAM. Treat the manually captured placement numbers as log evidence, not as data already surfaced by the inspector.

The application is still an early scaffold. Its inventory has not yet been validated on other operating systems, GPU vendors, or unusual driver/toolkit combinations.

## Project status

A first controlled Inkling-2-Mini run is recorded in [the experiment folder](experiments/inkling-2-mini/README.md). Requantizing a separate IQ3_S-target candidate reduced file size by 28.5%; a matched two-GPU layer split measured 191.39 prompt / 25.68 generation tokens/sec versus 121.41 / 20.52 for the original at the same fit margin. The five fixed checks scored 5/5 for the candidate versus 4/5 for the original, while a small amount (189.79 MiB) remained CPU-mapped. This is a first local measurement, not a general quality-retention estimate. The Benchmarks page launches standalone `mc-speed` and reads validated speed-result JSON; it also runs `mc-quality score-saved` on completed endpoint pilots and displays validated per-item results. Its history panel lists saved Load & Fit, Speed and Quality snapshots from local app run folders without implying unrecorded lineage. `mc-fit` and the Quality smoke mode remain terminal-only. Campaign automation, strict paired comparison, automated cross-run analysis, and results visualizations remain future work.
