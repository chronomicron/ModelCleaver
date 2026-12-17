# Runtime Placement and Settings Roadmap

**Status:** the offline plan-only `mc-placement` first slice is implemented. Runtime probing, observation, and apply are future work.

## Goal

Find a supported runtime configuration for an exact model artifact and measured device set while leaving the artifact unchanged. Report requested placement separately from runtime-observed placement, per-device memory, host memory, speed, and uncertainty. This workstream owns runtime/device configuration and inference-time controls. Active KV/context methods are primarily in the [KV cache roadmap](KV_CACHE_ROADMAP.md); weight encodings belong to [Weight Representation](WEIGHT_REPRESENTATION_ROADMAP.md).

## Initial CLI and JSON contract

The first-slice invocation is `mc-placement --config placement.json --plan-only --output placement-result.json`; `--plan-only` is required. Config schema: `model_cleaver.placement_config` v1; result schema: `model_cleaver.placement_result` v1. The config references one artifact bundle (component paths, optional digests, and a caller-supplied layer count/source), a saved `model_cleaver.hardware_snapshot` v1, and a `model_cleaver.runtime_capability_fixture` v1 for an exact pinned llama.cpp build. It requests `layer_split` across an ordered list of physical GPU UUIDs, a positive share percentage per device summing to 100, and a reserve in bytes for each device. Relative config references resolve from the config directory; `--output` resolves from the caller's current directory.

The result records the fresh attempt `run_id` separately from a deterministic `plan_id` over normalized plan inputs. It binds shares and calculated contiguous layer ranges to UUIDs, preserves snapshot provenance and age, records capability evidence/unknowns, and sets `status: planned` and `eligible_for_apply: false`. Observed placement, peak VRAM, throughput, and quality are `null`/unavailable. The plan does not estimate that the model fits. Unknown capability stays unknown; an explicit unsupported feature rejects the request. Invalid schema, duplicate/missing UUIDs, a share count/sum mismatch, and output aliases fail before output writing. Results are bounded-input, atomic JSON reports.

The CLI only reads the config, saved snapshot, and capability fixture. Artifact paths are protected input references and are not opened, hashed, converted, or modified. This first slice does not probe hardware, invoke llama.cpp, contact services, load a model, benchmark, or integrate with the GUI. Runtime apply must be a separate, explicitly scoped later milestone.

### First-slice acceptance boundary

- A config with one selected device is valid; no placeholder second GPU is required. Every selected UUID appears once in the snapshot and once in the ordered request, with a share and reserve. Missing/duplicate UUIDs, missing per-device values, non-positive shares, or shares not summing to 100 reject before a report is written.
- Shares bind to the explicit UUID order. Reversing the synthetic GTX 1070 Ti/GTX 1070 entries must reverse which physical device receives each share/range and change `plan_id`. Repeating the normalized request produces the same `plan_id` but a fresh `run_id`.
- A fixture that explicitly marks layer split unsupported rejects the request. Missing/uncited capability evidence yields an unknown compatibility state and remains ineligible for apply. A capability fixture is evidence input, not proof that a particular artifact will load.
- Reports keep requested shares/reserves separate from resolved layer ranges. Observed placement, memory peak, throughput, and quality remain unavailable; no fit conclusion is made from snapshot free memory.
- Config, snapshot, capability fixture, and artifact references are protected against output-path aliasing. Report writes are atomic. No input artifact or fixture is modified.

## Proposed module boundaries

1. **Config and reference reader (`placement.py`)** — parses bounded versioned JSON, resolves config-relative references, and rejects output aliases against the config, fixtures, and artifact components.
2. **Pure planner (`placement_planner.py`)** — validates ordered UUID selections and shares, maps them to contiguous layer ranges, creates a deterministic `plan_id`, and keeps capability uncertainty explicit. It reads no model weights and does not assess fit.
3. **Atomic report writer/CLI** — produces the versioned plan report with a fresh attempt ID and a concise terminal summary. The report always remains ineligible for apply.
4. **Capability registry** — a later read-only operation may collect runtime/build-specific option evidence. The current planner only consumes an explicitly supplied fixture and performs no probe.
5. **Backend adapters and executor** — later milestones only. Any execution must be explicitly user-triggered, use a defined runtime owner, and never silently terminate an externally launched process.
6. **Observer** — later consumes structured `mc-models` and evaluator JSON, preserving per-PID/per-device source and confidence.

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
| 0 | Contract and synthetic input examples | Define bounded versioned config, saved hardware snapshot, and exact-build capability fixture formats; no probe or service needed. |
| 1 | Offline plan-only CLI (implemented) | Accept one artifact reference and ordered UUID/share/reserve list; emit a reviewable deterministic plan. One-device plans work; unsupported declared features reject; missing capability evidence remains unknown. No runtime or model interaction. |
| 2 | Capability inventory | Future: report installed runtime/build and exposed options with evidence source. Keep inventory separate from planning and do not infer model compatibility from a version string. |
| 3 | Runtime observation | Link `mc-fit` structured snapshots and exact `mc-speed` run IDs; show actual placement and separate every memory category. |
| 4 | Explicit runtime-only apply | Add only after confirmation semantics, owned/external service handling, cancellation and durable partial records are tested. Artifact digest must remain unchanged. |
| 5 | Tuning campaign interface | Expose bounded one-variable sweeps as a sequence of standalone configs/results; no unattended campaign before acceptance floors and stop/recovery behavior exist. |

## Validation links

Use [Load & Fit](../../benchmarks/roadmaps/Benchmark_methods_1.md) for per-instance placement and per-device capacity, [Speed](../../benchmarks/roadmaps/Benchmark_methods_2.md) for prefill/decode and endpoint timing, and [Quality](../../benchmarks/roadmaps/Benchmark_methods_3.md) for output regressions. Related work: [KV cache and working memory](KV_CACHE_ROADMAP.md), [Model Fit overview](MODEL_FIT_ROADMAP.md).
