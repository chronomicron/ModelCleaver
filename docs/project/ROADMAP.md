# Development Roadmap

This roadmap builds Model Cleaver from a trustworthy measurement baseline into a repeatable search tool. It starts with the current Linux Mint machine and its recorded two-GPU setup, then makes model and hardware profiles replaceable so the same process can be rerun on future models and systems with any supported number of GPUs.

See [RELATED_WORK.md](../research/RELATED_WORK.md) for existing runtime features, Pascal compatibility notes, and close community experiments that inform these phases.

The first objective is not to claim a maximum based on advertised VRAM. It is to measure the practical fit boundary, then find the least damaging way to fit a slightly larger candidate.

## Guiding rules

- Treat every selected GPU as an independent memory budget; placement and results must retain each device identity.
- Measure model file size separately from per-device runtime memory.
- Keep fully GPU-resident weights, CPU-executed layers, host-resident weights, and offloaded KV cache as distinct result types.
- Change one experimental dimension at a time where possible: model artifact, placement, context/KV settings, or runtime.
- Produce every reduced artifact from a pinned original model. Keep the original and record hashes so variants can be compared fairly.
- Prefer measured compatibility and results over theoretical fit estimates or claims from other hardware.

## Target product, planned backward

The end product is a guided, resumable optimizer. A user selects a model, hardware profile, workload, and goals such as a minimum context, task-quality floor, response deadline, or memory reserve. Model Cleaver runs supported experiments, preserves the original model, records successes and failures, and recommends a tested configuration with the measured tradeoffs in artifact size, per-device memory, CPU/RAM use, speed, task quality, and reliability. It must label candidates as **pass**, **fail**, or **unmeasured** for each requested workload; recommendations must link to their run evidence.

That result depends on building backward through these capabilities:

1. A useful recommendation requires comparable, task-level results and explicit user constraints.
2. Comparable results require a resumable campaign runner, stable run records, and fixed workloads/scorers.
3. A campaign runner requires a constrained search over supported quantization, placement, context, and cache settings, with deterministic validation and stop conditions.
4. The search requires runtime/model adapters and a measured hardware/software profile.
5. Therefore, the immediate foundation is trustworthy baseline and candidate measurement; advanced pruning, distillation, and an AI advisor come later.

The existing phases below provide the implementation order for this dependency chain. Build and validate the measurement foundation before spending more time on a larger optimization sweep.

## Current benchmark-tool status

- **Load & Fit:** the standalone `mc-fit` CLI collects or replays `mc-models` snapshots and writes versioned JSON. A local pilot set covers an unloaded baseline, Qwen 3.5, and Qwen 4; those reports were saved under `/tmp` and are not repository fixtures. The Benchmarks page does not yet launch `mc-fit`, and the CLI does not time model starts. Request-to-ready duration, progress when exposed, and ready/failed/stopped/timed-out/still-loading outcomes are specified in [Benchmark_methods_1.md](../benchmarks/roadmaps/Benchmark_methods_1.md) for a future startup-attempt collector.
- **Speed:** `mc-speed` imports llama-bench JSON, can run an owned llama-bench process, and can capture a warm-up plus a fixed pilot from an already-ready endpoint. The Benchmarks page launches it asynchronously for a selected GGUF or exact model ID on a ready local endpoint and validates the saved result before display.
- **Quality:** `mc-quality` runs the packaged smoke suite or scores saved pilot answers offline. The Benchmarks page can select a completed ten-response Speed endpoint pilot, launch offline `score-saved`, and display validated deterministic item checks plus items pending manual review. It does not send another model request for scoring. Strict paired comparison, smoke-mode GUI launch, and manual score entry remain planned.
- **Saved benchmark history:** each GUI-launched `mc-speed` or `mc-quality score-saved` run writes its config, JSON result, logs, and GUI run record into a unique folder with `run.json`; the GUI validates and reads that run's exact report path, then adds the snapshot to family history. Both evaluators remain independently runnable from the terminal. The history reader examines at most the 100 newest direct app-managed folders and skips those without readable run records, and resolves reports within each folder. It lists Load & Fit, Speed, and Quality by exact saved family label; where family metadata is absent, only an identical runtime ID, artifact path, or digest is grouped. Exact identity and available size, parameter count, quantization, status, and category-specific metrics are shown; absent values and ancestry remain unavailable/unrecorded. CLI-only output elsewhere is not automatically imported, including `mc-fit` output outside these folders; no new lineage sidecar or parent relation is synthesized.

The recent ten-question pipeline check used Qwen 3.5 through Ollama and Qwen 4 through llama.cpp. Since it changed both the model and harness, it confirms that capture and offline scoring can run end to end, but it is not a controlled comparison of model quality, speed, or a same-family modification. The reports and verbose server log were kept under `/tmp`, not checked-in fixtures.

The three CLIs produce versioned JSON and can be run independently of the GUI. Service startup/stopping remains owned by Services; the evaluators do not control external runtimes.

## Phase 0 — Lock down the experiment questions

**Purpose:** Decide what counts as a useful result before building automation.

**Work:**

- Choose an initial model candidate close to, but above, the measured capacity of the selected GPU group. Avoid a model that trivially fits one card and one that requires extreme compression.
- Agree on the first workload: intended tasks, prompt lengths, generation lengths, and a small fixed quality-check set.
- Choose practical context profiles for the first sweep. Start modestly and add longer contexts only when the candidate and runtime support them.
- Set reporting categories: fully GPU-resident weights; GPU weights with CPU layer offload; and any KV or host-weight offload as separate variants.
- Decide what “useful” means for speed and task quality. Keep thresholds explicit and revisable.

**Deliverable:** A short experiment brief naming the model revision, runtime candidate, task checks, context profiles, and fit/quality/speed criteria.

**Exit condition:** Someone else can tell which runs are comparable and why a configuration counts as useful.

## Phase 1 — Hardware and software inventory

**Purpose:** Keep the hardware and software profile current and repeatable as devices or runtimes change.

**Work:** Build a read-only hardware/software inventory module for the Python GUI that records:

- OS and kernel, CPU, system RAM, and relevant storage details
- Every detected supported GPU: name, UUID, PCI bus ID, total/free VRAM, driver, and compute capability when available
- Stable device order and interconnect/topology, including PCIe expansion links and peer-to-peer support if visible and queryable
- Installed CUDA-related libraries/toolkits and inference runtimes, plus their versions
- Idle memory use and any display or other process using each card

The report should preserve raw command output where practical, attach a timestamp, and write a machine-readable hardware profile. Detect all supported devices exposed by the host, including cards connected through PCIe expansion hardware when visible to the operating system; record the resulting topology rather than assuming a particular link. The supplied `nvidia-smi` snapshot confirms the GTX 1070 Ti and GTX 1070 names and VRAM. The inventory still needs to verify architecture, compute capability, active toolkit/runtime versions, and topology.

**Deliverable:** The GUI can display a readable inventory and save the same data as JSON, with no model downloads or system changes.

**Exit condition:** The report reliably distinguishes each card and records enough software/topology detail to interpret later runs.

## Phase 2 — Select and validate one inference path

**Purpose:** Establish one reproducible backend before trying many tools.

**Work:**

- Compare candidate runtimes for model-format support, multi-GPU layer placement, optional CPU offload, and compatibility with the detected Pascal cards.
- Pin one runtime version and build configuration for the first benchmark series.
- Confirm the chosen runtime can see each GPU independently and the selected multi-GPU groups.
- Record unsupported combinations as unsupported; do not infer support from another GPU generation.

Do not optimize for peak speed yet. The first requirement is a stable path that can load a known compatible model and report what went to each device.

**Deliverable:** A runtime profile with exact version/build details and a documented smoke-run procedure.

**Exit condition:** A small, known-compatible model runs on each selected GPU individually and on supported selected multi-GPU configurations, and logs show the placement used.

## Phase 3 — Measure per-device and multi-GPU capacity

**Purpose:** Find the real starting budget for model candidates.

**Work:**

- Measure each selected GPU alone, then supported multi-GPU combinations and the full selected group. Record idle free memory and peak memory during inference.
- Run representative context lengths because runtime buffers and KV-cache size change the remaining weight budget.
- Include a small set of model artifacts that bracket the expected fit boundary. Record file size and loaded memory separately.
- Test the full-weight-on-GPU path first. Add CPU layer offload as a separately labeled fallback.
- Record failures, out-of-memory errors, CPU fallback, and partial offload rather than treating “the process started” as a fit.

For each device, the usable budget is determined by observed inference runs at a stated context and runtime configuration, not by subtracting one universal overhead number from its advertised VRAM.

**Deliverable:** A baseline capacity table for individual GPUs and tested GPU groups of any supported size, annotated with device identities, context, and placement.

**Exit condition:** We can name the largest tested fully GPU-resident candidate for each configuration and explain the remaining headroom or failure mode.

## Phase 4 — Build the benchmark record and quality checks

**Purpose:** Make memory and speed claims comparable, and keep quality visible beside them.

**Work:** Create a run record that captures:

- Model revision, artifact hashes, original/transformed file sizes, and weight format
- Conversion/quantization tool and version, settings, and command
- Runtime/version/build, launch arguments, and environment settings
- Hardware profile ID, device mapping, split settings, and CPU/KV offload status
- Context, prompt/generation lengths, batch settings, and KV-cache type/location
- Peak VRAM per GPU, system RAM peak, and method/sampling interval used to collect memory
- Model start-request-to-ready duration and terminal outcome for each attempted load; distinguish a completed load from failed, stopped, timed-out, or still-loading observations, and keep a timeout as a lower bound. Separate cold start from warm file-cache reload when the condition is known.
- Prompt-processing tokens/sec, generation tokens/sec, and time-to-first-token when available
- Warmups, repeat count, fixed task prompts, quality scores, and relevant raw outputs/logs
- Evaluation-item manifest hash, scorer/validator version, process/run IDs, and whether memory/speed observations are process-specific, runtime-reported, or whole-device samples. For telemetry, retain device UUID, measurement phase, sample interval, and timestamps.
- Each scheduled item's outcome, including truncation, timeout, load failure, and scorer failure; persist results as they complete so an interrupted campaign retains its finished work.

The quality set should be small enough for repeated sweeps, fixed across variants, and targeted to the intended use. A “90% retained quality” claim must name the score and task set; it must not imply 90% of general model capability.

Use a two-tier quality suite: a small, pinned screening subset for every candidate, then a broader standardized suite for finalists. The initial candidate is EleutherAI's `lm-evaluation-harness`, with pinned task definitions, dataset revisions, harness commit, few-shot settings, tokenizer/chat template, and generation parameters. Include different task types and report each score separately alongside any explicitly defined aggregate. Keep the project's fixed local task checks for user-specific regressions. Scores describe tested tasks, not a universal percentage of model capability.

For speed, use the target runtime's own fixed prompt-processing and generation benchmark first. For llama.cpp, `llama-bench` measures prompt-processing and generation throughput across repeated runs. For server-style workloads, optionally add AIPerf to capture time-to-first-token, inter-token latency, request latency, and throughput. Keep speed, quality, file size, peak memory, and CPU spill as separate measurements; show trade-offs in a graph/table rather than collapsing them into one efficiency score. Hybrid CPU/GPU candidates remain eligible recommendations when they better meet the user's chosen quality/speed preference.

For each model-fit campaign, capture a reference run using the original weights in the ordinary usable configuration, including any CPU-layer or host-memory spill. After quantization and placement optimization, rerun the same prompts, context, and batch settings where supported. Report the speed change and task-quality change against that reference, and label runs separately if the runtime or workload had to change. The optimized run should explicitly state whether all model weights remained on the GPUs.

For paired comparisons, require the same versioned item manifest, not just matching item IDs; include exact rendered prompts, seeds, expected answers/rubrics, hidden-test revisions, and scorer version. Persist each result immediately and distinguish model-quality failures from infrastructure failures. Publish two views where possible: **controlled attribution** (hold runtime and resolved placement fixed while changing one variable) and **best feasible deployment** (allow each candidate its best measured settings under the same workload, memory reserve, and quality floor). Alternate baseline/candidate run order across independent launches to reduce clock, thermal, and background-load bias.

**Deliverable:** Versioned JSON/JSONL run records plus a human-readable summary table. Preserve raw logs with each run.

**Exit condition:** A result can be traced to its exact model, hardware, runtime, settings, measurements, and quality checks.

## Phase 5 — Sweep compression near the fit boundary

**Purpose:** Find the smallest quality sacrifice that makes a slightly-too-large model fit.

**Work:**

- Starting from the pinned original, create a ladder of runtime-supported quantization variants, beginning with milder reductions and moving lower only as needed.
- Where the toolchain supports it, compare importance-aware or mixed-precision variants that spend more bits on sensitive tensors.
- Never use one reduced artifact as the source for the next reduction; branch all candidates from the original checkpoint.
- Measure artifact size, load/peak memory, speed, and fixed quality checks for every variant.
- Reject variants that are incompatible with the chosen runtime/GPU path or fall below the agreed quality floor.

Structured pruning and distillation are later branches. Pruning may change architecture and export requirements; distillation trains a separate student and needs its own data, compute, and evaluation record.

**Deliverable:** A compression comparison that shows which variants fit each tested context and their quality/speed costs.

**Exit condition:** We identify at least one candidate near the capacity boundary and the least aggressive tested reduction that fits, or document why none did.

## Phase 6 — Search model placement

**Purpose:** Allocate weights and runtime memory effectively across cards, including mismatched GPUs.

**Work:**

- Start with layer-based splits, using measured layer/tensor sizes and measured device budgets rather than assuming equal layer counts consume equal memory.
- Sweep valid split points across one GPU and all supported selected GPU groups. Represent placement in stable device order and include context-specific KV-cache allocation in per-device fit checks.
- Measure throughput for the valid splits; the most memory-balanced split may not be fastest if card speeds or links differ.
- Test tensor splitting only when the architecture/runtime supports it, and measure its communication and memory behavior separately.
- If CPU offload is enabled, record which layers execute on the CPU, host RAM use, and the resulting speed. Keep it distinct from fully GPU-resident results.
- Test device order as an explicit variable. Record stable GPU UUID/PCI bus identity as well as runtime index. Compare the same selected devices in both orders; for explicit tensor splits, reverse the per-device ratios with the device order so each physical card receives the same intended share. Keep model, context, cache, batch, workload, and background load fixed, then compare actual placement, per-card peaks, and speed.

The eventual search should use estimates to prune impossible placements, then benchmark the plausible candidates. Record every tested split and why the selected one wins under the chosen objective.

**Deliverable:** A placement report showing per-card weights/peak memory, context, speed, quality, and offload type for every valid strategy.

**Exit condition:** The best measured placement meets the per-card memory limits and the stated quality/speed requirements, or the report identifies the limiting resource.

## Phase 7 — Build the Python GUI and repeatable workflow

**Purpose:** Make the process easy to inspect and rerun when either the model or hardware changes.

**Work:** Build a Python GUI with a clear staged workflow:

- Keep hardware discovery, environment/tool checks, model catalog, fit planning, and benchmark records in separate service modules; keep each visible workflow section in its own UI page so sections can be added or replaced independently.
- Include an in-app diagnostics page and a standard-library command-line doctor mode. Check the active Python version, GUI package, app modules, and relevant tool paths/versions. Show actionable setup guidance for missing components, but do not install anything automatically. The doctor command must remain usable when the GUI package is absent.
- Show host identity, CPU core/thread counts, reported frequency when available, system RAM, and per-GPU inventory in a collapsible read-only side panel. Separate software/tool status, version, and location fields.
- Find local model artifacts in common cache/model folders and let the user add or remove search roots. Persist search roots and user preferences in a portable JSON profile, with automatic restoration at startup and explicit profile import/export.
- **Future UI localization:** offer English, French, and Japanese for text displayed by the GUI. Keep evaluator reports, JSON schemas, CLI output, and the underlying Python behavior unchanged; localization changes presentation only.

The campaign runner should support resumable unattended runs: create each candidate as a separate branch from the original, run preflight and baseline, screen candidates with the short fixed suite, then run the broader suite on finalists. Save settings and results after every run so an interrupted or overnight campaign can resume. Provide pause/stop controls, heartbeat/progress, and a scrollable log. Before a campaign, recommend a quiet system (ideally after reboot with unnecessary applications closed), inspect current GPU/CPU/RAM load and temperatures, and label noisy runs; do not force a reboot or terminate other processes. Show quality against speed with point details for artifact size, CPU spill, per-GPU peak memory, and whether all model weights stayed on the GPUs. Let the user set a quality floor or preference before generating a recommendation.

The campaign should be a versioned, explainable state machine: inventory/preflight → baseline → candidate generation → compatibility and memory screening → short benchmark → optional advisor proposal → finalist evaluation → recommendation. An optional model advisor may select the next experiment from the accumulated results, but it must return a structured proposal within the supported search space. Deterministic validation, candidate construction, scoring, and measurement remain outside the advisor; save each transition and result for resume/debugging. Unload the candidate before advisor inference and do not run it during speed or quality measurements. Record advisor model/revision, proposal, invalid suggestions, trials to target, and advisor time as optimization-efficiency metrics, separate from the candidate's quality and speed. Compare advisor-guided search with a deterministic-search control under the same candidate budget. Stop when the quality floor is crossed, no compatible candidate remains, or successive candidates show diminishing returns under the user's selected objective. The recommendation should cite the tested configuration and measurements. Define exactly whether CPU-resident weights are executed on CPU or fetched by the GPU; those are different outcomes and must never be reported as the same “CPU share.”

The Results page should make every pass visible on a multi-metric trade-off graph. Use a primary task-quality-versus-generation-speed scatter with the original hybrid baseline, all measured candidates, and a Pareto frontier; let the user select alternate axes for prompt speed, artifact size, GPU-resident weight bytes, or peak per-device memory. Encode placement status visually and link each point to task-level scores, per-GPU memory composition (weights/KV/compute/other), host-mapped weights, CPU-executed layers, context/KV settings, and raw logs. Mark each candidate **pass**, **fail**, or **unmeasured** against the selected workload's per-device headroom, quality floor, context/concurrency requirements, and answer deadline. Show failed runs and uncertainty rather than hiding them; a short speed sample must not qualify a candidate for an unmeasured long-context profile. A linked table and per-GPU stacked bars should expose these details without forcing every metric into one unreadable 3D plot. Mark estimates separately from measured points.

The optimizer must define “best” through user constraints, not a hidden aggregate: examples include maximum generation speed above a quality floor and context target, or minimum artifact size while meeting quality and speed floors. Show the knee/diminishing-return region as an aid, then explain which measured candidate satisfies the selected objective and what was sacrificed to get there. Quality means the scores on pinned tasks; it is not a universal accuracy percentage.

- **Hardware snapshot:** show every detected GPU, per-device memory, driver/runtime details, system RAM, CPU, storage, and visible interconnect/topology; let the user choose which detected GPUs to include in a plan.
- **Software snapshot:** find relevant tools and environments; show versions, paths, and readiness for the selected operation.
- **Model discovery:** present currently popular model candidates with source, revision, license, published artifact size, and a visible popularity source/check date. Keep the catalog refreshable rather than baking transient rankings into the application.
- **Future standalone ModelManager (`mc-modelmanager`):** provide a dedicated terminal-capable cataloging and organization tool for inspecting models in downloads, Ollama/Hugging Face caches, Unsloth folders, and other user-selected locations. Identify artifacts from available metadata and runtime manifests, find related local models, and classify them by family and variant; mark uncertain identity fields as unavailable rather than guessing. Copy selected model files into a user-managed library with a clear family/variant folder structure and a small JSON sidecar for identity, component sizes, source location, and copy provenance. Verify copied files and record the result. After verification, offer a separate explicit yes/no choice to delete the source; default to keeping it, and never offer deletion for runtime-managed or shared cache blobs unless ownership and reference safety can be established. The organized library should remain an ordinary path that later tools such as Unsloth or OpenCode can use. Emit a versioned JSON inventory for the Models page to display and refresh. This app only catalogs and organizes files; it does not modify weights, optimize models, or launch a harness. This is future work and does not change the current model fitness methods focus.
- **Fit plan:** for a chosen candidate and selected GPU set of any supported size, propose supported quantization formats, context/KV settings, and per-device placements. Allow candidates whose published artifacts are larger than the target deployment budget, then identify reduction and placement experiments worth testing.
- **Baseline benchmark:** capture the model in its ordinary usable configuration, including CPU spill, with fixed prompts, context, and task-quality checks.
- **Optimization loop:** generate or select a reduced model variant, test a placement and context/KV configuration, rerun the same benchmark, and compare speed, quality, per-GPU memory, and CPU weight share against the baseline. Keep weight changes and runtime-only changes distinguishable so the user can see what helped. Repeat with the best candidate until it fits fully on the GPUs or the results show the best tested tradeoff.
- **Results view:** save per-GPU memory, system RAM, prompt-processing and generation speed, full-GPU versus CPU-spill status, and fixed task-quality checks. Mark estimates, verified compatibility, and measured results as distinct states.

Keep inventory, catalog, planning, and runtime integration as separate Python modules. Model-conversion and inference-specific behavior belongs behind adapters so another runtime or model family can be added without changing the experiment record. Large model weights and generated artifacts stay outside Git.

**Deliverable:** A local Python GUI that inventories the environment, discovers model candidates, prepares auditable reduction and placement experiments, and records repeatable baseline-versus-optimized benchmarks using stable model and hardware profile formats.

**Exit condition:** A user can repeat the workflow with a new model revision, a different GPU count, or a changed device mix; see what is known versus estimated; and compare measured results without rewriting the reporting format.

## Phase 8 — Advanced reduction and offload experiments

Only after the baseline is repeatable, investigate structured pruning, distillation, fine-tuning/merging, KV-cache quantization/offload, host-resident weights, or specialized inference engines. Each method gets a separate experiment branch and is compared against the same task checks and relevant baseline. Report when a method changes the model, runs part of it on the CPU, or moves inference state outside GPU memory.

## Immediate next waypoint: harden the measurement foundation

Before expanding the Inkling optimization sweep, make paired runs and partial campaign results trustworthy:

1. Require the same versioned evaluation manifest and scorer for a paired baseline/candidate comparison; reject mismatched item contents even when IDs match.
2. Save each request result as it completes and preserve timeout, truncation, load, and scoring failures as distinct outcomes.
3. Associate every memory and timing value with its run/process, device UUID, measurement phase, source, and sampling scope.
4. Report time to a validated usable answer alongside TTFT, prefill, decode, and total completion time; add a long-prefill workload for the intended context profile.
5. Verify the report distinguishes controlled attribution from best-feasible deployment and links displayed results to raw records.

**Exit condition:** An interrupted run can resume without losing completed results, and a comparison cannot silently pair different questions or mix measurements from different workloads.

## First concrete run sequence

1. Verify the current machine and software; save a hardware profile.
2. Start with the current Inkling-2-Mini GGUF load; pin the exact repository revision, artifact, quantization, and runtime/build.
3. Capture the ordinary Unsloth hybrid configuration as the reference, including its GPU/CPU weight placement, context, KV type, speed, and fixed task-quality checks.
4. Create each quantized alternative from the same original model.
5. Change placement, context, or KV-cache settings in separate runs; rerun the identical benchmark workload and record memory, prompt speed, generation speed, and quality.
6. Compare every candidate with the hybrid reference and rank the useful full-GPU configurations by quality and speed. Keep partial CPU/GPU results clearly labeled and repeat the process for the next model or hardware profile.

No benchmark has been run as part of writing this roadmap. All support and performance claims remain open until measured on the target host.
