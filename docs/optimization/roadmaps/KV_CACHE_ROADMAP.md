# KV Cache and Working Memory Roadmap

**Status:** proposed. `mc-context` is a working name for a future standalone context/memory planner and evaluator; it is not implemented.

## Goal

Fit the active request workload by controlling context, KV state, parallel sequences, prompt/history, and temporary inference allocations while keeping the stored model artifact fixed. Report runtime-reported KV/compute allocation separately from weights, process-wide VRAM and host-mapped buffers. Do not call host-mapped memory CPU-executed weights.

## Initial CLI and JSON contract

Proposed invocation: `mc-context --config context.json [--output context-result.json] [--plan-only]`. Use `model_cleaver.context_config` v1 and `model_cleaver.context_result` v1. Config binds exact model identity, runtime/build and ready endpoint or explicitly configured runtime, requested context, sequence count, batch/micro-batch, K/V types, prompt/generation limits, and policy (observe, plan, or explicit apply). Output separates requested/resolved settings, runtime-reported context and KV fields, memory sources/confidence, request outcome, `mc-fit`/`mc-speed`/`mc-quality` report links, and unknowns. A fit conclusion is `partial` or `unavailable` when placement or active allocations are not reported.

## Proposed module boundaries

1. **Workload/config reader** — validates exact model/runtime identity and bounded prompt/task-manifest references; captures context and concurrency settings without changing service state.
2. **Memory estimator (optional, clearly estimated)** — computes a transparent architecture/precision-based KV estimate only when dimensions, layers, cache types, and runtime semantics are known. It never substitutes this for observation.
3. **Runtime context adapters** — query supported API/config/log fields for context, K/V type, sequence slots, KV bytes, host cache and offload. Initial adapters should focus on verified llama.cpp and Ollama surfaces; unknown fields stay unavailable.
4. **Policy planner** — proposes lower context, sequence concurrency or supported cache setting one variable at a time, with a predicted memory effect and compatibility constraints.
5. **Experiment runner** — later explicit stage; captures the same fixed prompts and request caps, checkpoints per request, and observes actual memory and speed.
6. **Report normalizer** — links fit/speed/quality JSON by path, run ID, schema and hash; preserves measured, runtime-reported, estimated and unavailable evidence distinctly.

## Catalog coverage and primary assignment

**Primary Group 2 methods:** KV-cache quantization; advanced KV quantization; Hadamard-rotated KV/TurboQuant-style cache types; vLLM TurboQuant presets; host prompt-cache caps/checkpoint spacing; KV offload to system RAM; KV selection, eviction and streaming; Semantic Gravity Fields (SGF); sliding-window attention cache sizing; shorter fixed context; context/history management; reduced simultaneous sequences; Flash/fused attention; batch, parallel slots and micro-batches; prompt length and generation cap; and PagedAttention/RadixAttention.

**Cross-group methods:** Flash/fused attention can improve speed and is primarily a runtime adapter/control in Group 1 when the change is kernel selection. KTransformers, PowerInfer, FlexGen, AirLLM, Qwen4 SSD-backed Engram, and MoE expert streaming are Group 1 placement/runtime methods whose host-memory/page-cache/transfer impacts must be measured here. Pascal build, toolkit-versus-driver, and FlashAttention compatibility notes are Group 1 compatibility gates. Do not equate external FlashAttention with llama.cpp's similarly named option. TurboQuant forks and the SGF paper are Group 2 reports, not evidence of availability in the installed runtime.

**Evidence mapping:** the author-reported SGF result, TurboQuant/TQ3 fork results, and host-cache observations remain explicitly sourced evidence in the [catalog](../catalog/MODEL_FIT_METHODS.md). SGF is a research lead with implementation/license and CPU-cost uncertainties; the TurboQuant values are fork/model/hardware-specific. No technique becomes a default until a supported adapter and matched quality/speed measurements exist.

## Dependencies and adapters

Use exact runtime API/log schemas and `mc-models` snapshots. `mc-fit` supplies per-instance load/placement context; `mc-speed` supplies prompt/decode behavior; saved `mc-quality` answers prevent duplicate prompts. Start with runtime settings that can be requested and observed on the pinned backend. A runtime advertising a cache type does not prove it accepts the selected model or produces the expected memory/speed change.

## Safety and provenance

- Keep weights and artifact hashes unchanged for all Group 2 trials.
- Never silently start, stop, unload, or replace an endpoint. Use the existing Services boundary and explicit confirmation for lifecycle changes.
- Save prompt/task manifests by immutable path and digest; avoid writing cache files or checkpoints into the model source directory.
- Record warm-up separately, exclude it from timed summaries, and checkpoint partial request outputs under one run ID.
- Separate measured KV allocation, estimated KV requirement, host cache/page cache, model weights, compute buffers and process-wide VRAM.
- Do not infer CPU execution from memory residency or RSS. Label unsupported runtime fields unavailable.

## Staged milestones

| Stage | Segment/module | Deliverable and acceptance gate |
| --- | --- | --- |
| 0 | Config/result and fixtures | Schema v1; synthetic coverage for missing architecture fields, differing cache types, unknown runtime fields, and artifact identity binding. |
| 1 | Read-only context inspector | Report configured/reported context, concurrency and cache settings from one supported runtime without issuing model prompts. |
| 2 | Transparent estimator | Add optional estimated KV bytes only from complete inputs; unit examples demonstrate assumptions and show unavailable when inputs are incomplete. |
| 3 | Plan-only policy | Produce one-variable alternatives for context, batch, concurrency, and verified cache settings; no apply action. |
| 4 | Explicit pilot runner | Run a bounded fixed workload with excluded warm-up and durable partial records; link fit and speed evidence. Never claim a quality result from memory alone. |
| 5 | Research adapters | Add offload/eviction/quantized-cache research paths only after license, runtime, model support and local benchmark plan are recorded. |

## Validation links

Use [Load & Fit](../../benchmarks/roadmaps/Benchmark_methods_1.md) to distinguish model/host allocations, [Speed](../../benchmarks/roadmaps/Benchmark_methods_2.md) for context-depth and prefill/decode behavior, and [Quality](../../benchmarks/roadmaps/Benchmark_methods_3.md) to check answer changes. Related work: [Runtime placement](RUNTIME_PLACEMENT_ROADMAP.md), [Weight representation](WEIGHT_REPRESENTATION_ROADMAP.md).
