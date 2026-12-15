# Runtime Placement and Settings Roadmap

**Status:** proposed. `mc-placement` is a working name for a future standalone observer/planner; it is not an implemented command.

## Goal

Find a supported runtime configuration for an exact model artifact and measured device set while leaving the artifact unchanged. Report requested placement separately from runtime-observed placement, per-device memory, host memory, speed, and uncertainty. This workstream owns runtime/device configuration and inference-time controls. Active KV/context methods are primarily in the [KV cache roadmap](KV_CACHE_ROADMAP.md); weight encodings belong to [Weight Representation](WEIGHT_REPRESENTATION_ROADMAP.md).

## Initial CLI and JSON contract

Proposed invocation: `mc-placement --config placement.json [--output placement-result.json] [--plan-only]`. Config schema: `model_cleaver.placement_config` v1; result schema: `model_cleaver.placement_result` v1. The initial config names one artifact by path and available digest, a runtime/backend and exact build constraint, selected GPU UUIDs/order, a placement method, requested options, and output location. Start with `plan-only`; an execution mode must be explicit and identify which already-supported service/control interface it uses. Results include requested settings, resolved argv/config, runtime identity, detected devices, observed placement evidence, linked `mc-fit`/`mc-speed` run IDs, status, and unknowns. Do not emit a fabricated fit score.

## Proposed module boundaries

1. **Config and identity reader** — validates versioned input, bounded paths, exact artifact selection and device UUIDs; separates user labels from verified paths/digests.
2. **Capability registry** — records runtime/build-specific option availability and constraints without claiming model compatibility from a version string alone.
3. **Planner** — generates a reviewable runtime-only candidate, ordered devices, requested split/context-adjacent options, reserve and risk notes. It does not change model files.
4. **Backend adapters** — initial Linux adapter for pinned llama.cpp server/CLI; later adapters only where the runtime exposes comparable controls/evidence. Probe actual `--help`/build/API details and startup logs through structured adapters, not GUI string heuristics.
5. **Executor** — later milestone, explicit user-selected execution only; uses Services/runtime interfaces and never silently terminates an externally launched process.
6. **Observer and report writer** — consume structured `mc-models` snapshots and evaluator JSON, preserve per-PID/per-device source/confidence, write atomically and checkpoint long operations.

## Catalog coverage and primary assignment

**Primary Group 1 methods:** layer placement across selected GPUs; uneven splits for mismatched cards; llama.cpp tensor parallel; pipeline/layer split ratios; single-card placement and card ordering; partial CPU/RAM offload; memory mapping and streamed loading; llama.cpp MoE expert offload/cache controls; SSD-streamed MoE placement (including Flash-MoE); automatic memory fit; interconnect/topology; peer-to-peer verification; distributed llama.cpp RPC; CPU/RAM tuning; PyTorch build pinning for Pascal; Pascal-specific build/kernel tuning and explicit CUDA target/MMQ comparisons; driver-versus-toolkit compatibility checks; speculative decoding; lookahead decoding/LayerSkip; repeat-count controls in looped architectures; KTransformers; PowerInfer; FlexGen; AirLLM; and other-vendor Vulkan/OpenVINO/NNCF/IPEX-LLM/SYCL runtime/backend paths.

**Cross-group methods:** Qwen4 SSD-backed Engram and MoE hot/warm/cold placement are Group 1 placement methods with Group 2 working-set/streaming measurements. Multimodal encoder/projector *placement* is Group 1; omitting a component changes capabilities and is primarily Group 4. Batch/parallel-slot/micro-batch limits and Flash/fused attention are primarily Group 2, with their runtime controls validated here. External FlashAttention versus llama.cpp Flash Attention is a backend compatibility check, not evidence of interchangeable behavior. Separate bitsandbytes NF4/FP4 support from LLM.int8 support (the latter is a Group 3 weight-format/backend compatibility question). Tensor-parallel support and Pascal kernel patches remain unverified on the selected hardware until measured.

**Evidence mapped here:** the custom Hexagon/Engram report, Magnitude tiering/performance claims, Flash-MoE claims, NVIDIA tensor-parallel claim, Pascal-targeted llama.cpp patches, and SM 6.1 optimization report remain reports/research leads, not tested presets. The generic AirLLM/FlexGen reports cross-reference Group 2 for host-memory behavior; HQQ in the collected report bundle is Group 3. Their original claims and citations stay in the [catalog](../catalog/MODEL_FIT_METHODS.md).

## Dependencies and adapter policy

Start with the existing structured hardware/runtime snapshot APIs and `mc-fit`. Do not create another hardware probe when a bounded structured snapshot is available. First adapter should target a pinned llama.cpp build and distinguish layer split, tensor split, no split, `--tensor-split`, device order, CPU offload, auto-fit, and supported MoE options. Ollama or other services should be added only for settings they actually expose. Linux path/process behavior belongs behind the adapter boundary so future platforms can supply another locator/control backend.

## Safety and provenance

- Runtime-only plans retain the exact artifact component identity and hash; they never write into the model directory.
- Record user-requested versus resolved arguments and runtime-observed placement separately.
- Keep process VRAM, weight buffers, KV/compute, host-mapped bytes, and CPU-executed work distinct; source/confidence is required for each number.
- Preserve GPU UUID/device order, endpoint/PID/build and topology. Do not sum allocations across different runtime instances.
- P2P/topology checks are read-only first. RPC remains isolated to an explicitly trusted network and is not enabled by default.
- Service start/stop/replacement is outside the initial CLI and must go through explicit user authorization and existing Services ownership/confirmation rules.

## Staged milestones

| Stage | Segment/module | Deliverable and acceptance gate |
| --- | --- | --- |
| 0 | Contract and fixtures | Freeze config/result v1 fields; synthetic fixtures cover missing devices, mixed GPU order, unknown options, and requested-versus-observed settings. |
| 1 | Read-only capability inventory | Report installed runtime/build and exposed options with evidence source; no runtime launch and no model reads beyond metadata already allowed. |
| 2 | Plan-only llama.cpp adapter | Produce a human-reviewable layer-split/device-order plan. Invalid device UUIDs or unsupported options reject before execution. |
| 3 | Runtime observation | Link `mc-fit` structured snapshots and exact `mc-speed` run IDs; show actual placement and separate every memory category. |
| 4 | Explicit runtime-only apply | Add only after confirmation semantics, owned/external service handling, cancellation and durable partial records are tested. Artifact digest must remain unchanged. |
| 5 | Tuning campaign interface | Expose bounded one-variable sweeps as a sequence of standalone configs/results; no unattended campaign before acceptance floors and stop/recovery behavior exist. |

## Validation links

Use [Load & Fit](../../benchmarks/roadmaps/Benchmark_methods_1.md) for per-instance placement and per-device capacity, [Speed](../../benchmarks/roadmaps/Benchmark_methods_2.md) for prefill/decode and endpoint timing, and [Quality](../../benchmarks/roadmaps/Benchmark_methods_3.md) for output regressions. Related work: [KV cache and working memory](KV_CACHE_ROADMAP.md), [Model Fit overview](MODEL_FIT_ROADMAP.md).
