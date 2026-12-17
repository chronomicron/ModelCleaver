# Model Fit Roadmap

**Status:** proposed documentation plan. This roadmap does not describe implemented group-specific transformation tools. Existing standalone `mc-fit`, `mc-speed`, and `mc-quality` are observers/evaluators; none of them creates model variants.

## Goal and boundaries

Model Fit should help a user find a verified model/runtime configuration that meets explicit memory, speed, and task-quality limits on the selected machine. It must account for each physical device separately and keep artifact bytes, GPU weight placement, process VRAM, KV/compute buffers, host-mapped memory, CPU execution, and system RAM distinct.

The operation path consists of small, terminal-capable tools with versioned JSON config and result files. Each tool owns its focused operation and evidence; a future GUI may prepare configs, launch tools asynchronously, and display their reports. No GUI widget should become the source of measurement or transformation truth. `mc-placement` is implemented as an offline plan-only first slice; other names below such as `mc-context` and `mc-weights` are proposed interfaces, not installed commands.

## Shared workflow

1. **Prepare offline references.** Bind a model/artifact reference, a saved hardware snapshot, and a capability fixture for one pinned runtime build. Preserve original files; this step must not read model weights or probe a live machine.
2. **Create a plan.** The first `mc-placement --plan-only` operation proposes an ordered contiguous layer split and per-device reserve. It reports requested settings separately from observations, makes no fit prediction, and is never eligible for apply. A matched baseline is not required to generate the plan.
3. **Establish a comparable baseline before recommendation or apply.** Use current `mc-fit`, `mc-speed`, and `mc-quality` reports at pinned settings. Link exact run IDs, schemas, hashes, workload/scorer versions, runtime/build, hardware, and unavailable fields. A baseline is required before claiming an improvement or enabling later apply behavior.
4. **Apply one explicitly authorized runtime-only change.** Add apply only in a later milestone, through a defined runtime owner, with lifecycle/cancellation protections. It retains artifact identity and must be measured independently.
5. **Create artifact candidates and compare.** Weight or structural changes produce a distinct candidate with parent/source links, exact tool/build/settings and output component hashes. Never overwrite the source. Collect fit, speed and quality independently; compare only reports whose identity, runtime scope, workload and settings are sufficiently bound, and show unlinked evidence as such.

## Proposed standalone-tool contract

Every future operation CLI should accept `--config FILE`, support `--output FILE` override, emit a concise terminal summary, and write a stable JSON result. Example common envelope:

```json
{
  "config_schema": {"name": "model_cleaver.<operation>_config", "version": 1},
  "result_schema": {"name": "model_cleaver.<operation>_result", "version": 1},
  "run_id": "generated UUID",
  "status": "planned | completed | partial | failed | cancelled",
  "selection": {"family": null, "variant": null, "artifact_path": null, "sha256": null},
  "provenance": {"tool": null, "tool_version": null, "runtime": null, "hardware": null},
  "evidence": [],
  "unknowns": []
}
```

The exact schema is to be designed per tool before implementation. Keep config/requested values separate from observed/resolved values. Use bounded input, atomic output, useful exit codes, explicit cancellation, and machine-readable progress when a long operation needs it. Do not put credentials in configs/results. A shared lineage sidecar and campaign database remain future design work; the tools should expose stable IDs and report links so those can be added without parsing human text.

## Four workstreams and delivery order

The first implementation slice is the offline placement planner below. The listed order does not require a live service, a GPU, or benchmark runs to emit a plan.

| Workstream | Purpose | Proposed first CLI/app | Dependencies | Relative priority |
| --- | --- | --- | --- | --- |
| [Runtime placement and settings](RUNTIME_PLACEMENT_ROADMAP.md) | Plan an ordered, UUID-bound runtime placement without altering weights. | `mc-placement` (implemented plan-only slice) | Artifact reference, saved hardware snapshot, pinned capability fixture | First: deterministic planning can be reviewed offline; apply remains later work. |
| [KV cache and working memory](KV_CACHE_ROADMAP.md) | Fit active context and temporary memory while keeping artifact bytes fixed. | `mc-context` (proposed) | runtime adapter plus fit/speed/quality reports | Second: depends on stable runtime observation and exact context evidence. |
| [Weight representation](WEIGHT_REPRESENTATION_ROADMAP.md) | Produce independently identified quantized/encoded weight candidates. | `mc-weights` (proposed) | source registration, pinned converters, calibration inputs, lineage | Third: transformations need strong source/output protections. |
| [Structural or capability changes](STRUCTURAL_CHANGES_ROADMAP.md) | Prune, reshape, train, or otherwise change model structure/capabilities. | `mc-structure` (proposed) | artifact/weight pipeline, architecture-aware exporters, task suites | Last: highest compatibility and quality risk. |

Each workstream should progress through the same gates: (1) read-only inventory/plan, (2) versioned config/result contract and synthetic fixtures, (3) one supported adapter, (4) explicit user-triggered operation with interruption recovery, (5) evidence-producing evaluation, and (6) wider adapters only after a reproducible local result. Do not implement all groups in one monolithic CLI.

## Shared acceptance gates

- Every report names exact source/candidate identity, runtime/tool version, settings, hardware, workload and provenance where available; absent values remain unavailable.
- Runtime-only experiments preserve artifact hashes. Artifact changes create separate candidates and never replace originals.
- Every device has an independent allocation record. Whole-process/device memory is not a model-weight split, and host mapping is not proof of CPU execution.
- The same exact prompt/task artifacts and scorer can be reused across candidate runs; subjective judgments remain explicit.
- Failures, cancellation, partial outputs and rejected compatibility checks remain durable and cannot become completed/approved through a history refresh.

## Validation links

Use the current [Load & Fit](../../benchmarks/roadmaps/Benchmark_methods_1.md), [Speed](../../benchmarks/roadmaps/Benchmark_methods_2.md), and [Quality](../../benchmarks/roadmaps/Benchmark_methods_3.md) protocols. The maintained [Model Fit methods catalog](../catalog/MODEL_FIT_METHODS.md) retains evidence and constraints. The [optimization playbook](../catalog/OPTIMIZATION_PLAYBOOK.md) supplies experiment sequencing and decision rules. These roadmaps specify future work; they do not claim any proposed conversion or runtime option is available on the current Pascal system.
