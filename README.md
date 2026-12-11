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

For repeatable comparisons, use a pinned short task suite for candidate screening and a standardized suite for finalists. `lm-evaluation-harness` is the initial quality-evaluation candidate; `llama-bench` is the initial local prompt-processing/generation speed tool. An API-level tool such as AIPerf can later add time-to-first-token and inter-token latency. See [RELATED_WORK.md](RELATED_WORK.md) for references and limits.

The Results view should show an iterative trade-off curve, not only a before/after pair. Plot every measured pass, with the untouched baseline clearly marked. The primary view compares task quality with generation speed; let users switch axes to prompt-processing speed, artifact size, GPU-resident weight bytes, or measured per-device memory. Use marker color/shape for full-GPU, near-GPU, hybrid, and failed runs, and show the selected pass's per-GPU weights/KV/compute plus host-mapped and CPU-executed amounts in linked detail panels. Keep task-level scores visible so an aggregate cannot hide a regression. Highlight the measured Pareto frontier and knee, then answer a stated goal such as “fastest candidate above this quality floor” or “smallest artifact above these quality and speed floors.” All points must link to their exact run record and provenance; estimates must look different from measurements.

## Initial test hardware

A user-supplied `nvidia-smi` snapshot on Dec 3, 2026 confirms the two recorded GPUs. The sample was taken while the Unsloth `llama-server` process was running:

| GPU | Reported VRAM | Used in snapshot |
| --- | ---: | ---: |
| NVIDIA GeForce GTX 1070 Ti | 8,192 MiB | 6,956 MiB |
| NVIDIA GeForce GTX 1070 | 8,192 MiB | 7,005 MiB |

The driver reported version 580.178.04, and `nvidia-smi` reported CUDA 13.0. The saved hardware record lists both cards as Pascal, compute capability 6.1, and reports that a basic Triton kernel ran on each. The first inventory run should capture the active toolkit, runtime build, device topology, and per-device memory again before formal benchmarking.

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
- Peak memory per GPU, system RAM use, whether all weights stayed on the GPUs, and OOM or fallback behavior
- Prompt-processing speed, generation speed, and repeat count
- Fixed task-quality checks, scores, and enough output detail to reproduce the evaluation

Changes to model weights are recorded separately from runtime-only changes. Fully GPU-resident and hybrid CPU/GPU results are reported separately.

## Planned milestones

See [ROADMAP.md](ROADMAP.md) for development phases, [OPTIMIZATION_PLAYBOOK.md](OPTIMIZATION_PLAYBOOK.md) for methods and experiment priorities, and [RELATED_WORK.md](RELATED_WORK.md) for existing tools, compatibility notes, and research leads.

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

The output panel has vertical and horizontal scrollbars, preserves the user's scroll position as new output arrives, shows activity elapsed time while a job is active, and writes a separate session log under the platform's application-data directory. “Clear view” clears only the visible text; the saved session log remains available through “Open log folder.” The Services page owns configured runtime/application paths, start/stop controls, and status. It exposes structured runtime state to other pages, separating Ollama's locally available models from runtime-reported loaded models and llama.cpp's served model IDs; it does not claim placement from those IDs. A shared in-memory runtime controller relays live Services probes, Models selection/load state, and Software inventory updates across pages; live process state comes from Services probes, while selection and load-operation state are separate and not persisted as process truth. The Benchmarks page launches a `llama-bench` speed run for a selected GGUF, or fixed task checks against a running local model service. When exactly one supported service is ready, its chat endpoint and advertised model ID are filled in automatically; users can enter another endpoint or model ID when needed. The service status checks readiness and changes from starting to responding when its health endpoint becomes available. Both benchmark types run asynchronously, stream progress to the output panel, support stopping, and save a run record and raw logs under the platform's application-data directory. The quality runner checkpoints each completed task, applies deterministic checks to math, format, and recall, and marks code output for manual review without executing it. A cross-run comparison dashboard and unattended optimization worker are still planned; Start, Pause, and Stop in the optimization panel remain disabled.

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

The application is still an early scaffold. Its inventory has not yet been validated on other operating systems, GPU vendors, or unusual driver/toolkit combinations.

## Project status

A first controlled Inkling-2-Mini run is recorded in [the experiment folder](experiments/inkling-2-mini/README.md). Requantizing a separate IQ3_S-target candidate reduced file size by 28.5%; a matched two-GPU layer split measured 191.39 prompt / 25.68 generation tokens/sec versus 121.41 / 20.52 for the original at the same fit margin. The five fixed checks scored 5/5 for the candidate versus 4/5 for the original, while a small amount (189.79 MiB) remained CPU-mapped. This is a first local measurement, not a general quality-retention estimate. The app's first benchmark runners are now wired to the Benchmarks page; campaign automation, automated cross-run analysis, and the results visualizations remain future work.
