# Weight Representation Roadmap

**Status:** proposed. `mc-weights` is a working name for a future read-only planner and explicit artifact-conversion CLI; it is not implemented.

## Goal

Create separately identified weight artifacts that reduce storage and/or loaded weight bytes while retaining useful measured task quality. Keep format, quantization, source tensor types, exact byte size and runtime compatibility distinct. A smaller file does not prove a model fits, runs faster, or retains quality.

## Initial CLI and JSON contract

Proposed invocation: `mc-weights --config weight-job.json [--output weight-result.json] [--plan-only]`. Use `model_cleaver.weight_job_config` v1 and `model_cleaver.weight_job_result` v1. A config binds exact source artifact/components and hashes, output directory/name, operation ID, format/quant target, tool/build, settings, calibration/importance inputs and their hashes, and validation requirements. Initial mode is read-only `plan-only`. Execution must require an explicit command/mode and never overwrite source or existing output. Results record input/output identities, tensor types/metadata when available, actual output bytes, exact tool identity/argv, status/logs, and unresolved compatibility/quality requirements.

## Proposed module boundaries

1. **Artifact registry/reader** — enumerate shards and sidecars with bounded metadata reads; record component roles, size, digest, revision source and verification confidence.
2. **Format capability adapters** — report input/output format support and tensor/block constraints for one pinned converter. Capability inventory is not proof that the resulting artifact loads.
3. **Recipe planner** — create a dry-run plan for quant type, target size/BPW, per-tensor overrides or mixed precision; keep requested type separate from realized/fallback types.
4. **Calibration input manager** — bind imatrix/calibration datasets by path/digest and validate licensing/size limits. No hidden data download.
5. **Transactional converter** — execute to a unique staging directory, stream output metadata/digests, preserve logs and partial failure state, then publish only after validation. Never mutate originals.
6. **Artifact validator and lineage writer** — verify output shards, hashes, tensor metadata, tokenizer/projector pairing and loader compatibility; write a versioned lineage sidecar/reference without duplicating large benchmark reports.
7. **Evaluator bridge** — launch or accept separate `mc-fit`, `mc-speed`, and `mc-quality` JSON and bind report links by run ID/schema/path/hash.

## Catalog coverage and primary assignment

**Primary Group 3 methods:** HQQ calibration-free quantization; bitsandbytes NF4/FP4 weight quantization; ik_llama.cpp quantization formats; MLC-LLM compiled quantization; torchao weight-only quantization/QAT; SmoothQuant; native ternary/BitNet-style formats; Trellis-operator quantization (TOQ); standard post-training weight quantization; GGUF/llama.cpp quantization families; tensor-shape-aware quantization; importance-aware calibration; sensitivity-guided bit allocation; mixed precision by tensor/layer; EXL2 and EXL3; rotation/transform PTQ (QuaRot/SpinQuant); AQLM/QuIP# vector/lattice formats; GPTQ; AWQ; dense-plus-sparse outlier handling; vector/additive codebooks; quantized embeddings/output tensors; quantized-source and per-tensor source-type audit; direct-source quantization at a matched artifact budget; and low-bit/ternary/binary representations.

**Cross-group methods:** quantization-aware fine-tuning/recovery and TOQ recovery are Group 3 artifact operations with Group 4 training/recovery dependencies. Native ternary methods may require a Group 4 trained checkpoint; Group 3 owns format/conversion and Group 4 owns model training/capability. MLC, ik_llama, ExLlama and bitsandbytes entries also require Group 1 runtime/backend adapters. Distinguish bitsandbytes NF4/FP4 support from LLM.int8 support; success with one mode does not prove the other works on a given build or Pascal device. Tensor-shape constraints and realized fallback types are part of provenance, not implementation details to discard.

**Evidence mapping:** Unsloth Dynamic GGUF reports and the Qwen3.8 TOQ-v1 artifact/evaluation are Group 3 evidence, not local reproduction. BitNet's native ternary path maps to Groups 3 and 4. HQQ/quantization claims in aggregated reviewer reports are research leads. Their original citations, claims and compatibility caveats remain in the [catalog](../catalog/MODEL_FIT_METHODS.md); preserve them when the catalog is extended.

## Dependencies and adapter strategy

Start with a pinned llama.cpp quantizer/converter because the project already stores GGUF experiment evidence. The first adapter should validate supported input/output types and report tensor-level fallback. Add imatrix only after its data/config provenance path is stable. HQQ, bitsandbytes, torchao, MLC, ExLlama/EXL3, ik_llama, and custom TOQ engines require separate adapters and compatibility probes; do not install dependencies automatically or assume Pascal support. This tool must remain Qt-independent and work from a terminal.

## Safety and provenance

- Protect source artifacts through canonical-path and inode collision checks against every config, input, output, log and sidecar path.
- Hash source components before conversion and verify input did not mutate; hash outputs after conversion. Avoid full hashes as an automatic repeated scan when a verified identity is already recorded, but require explicit provenance policy for creation.
- Write only to a unique staging/output path. Validate all components before publishing; retain failed attempts and diagnostics without presenting partial files as completed candidates.
- Keep secrets out of configs, environment captures, logs, and sidecars; sanitize command/environment records.
- Record exact converter version/build, argv/settings, seed, calibration-data identity, source/output format, requested and realized tensor types, sizes, and parent-candidate links.
- Reuse the exact pilot manifest and offline saved answers when comparing quality. Never infer retained quality from file-size ratio.

## Staged milestones

| Stage | Segment/module | Deliverable and acceptance gate |
| --- | --- | --- |
| 0 | Identity and collision contract | Read-only source registration/plan schema; tests cover shards, missing digests, aliases, existing output collision and mutable input detection. |
| 1 | Capability-only converter adapter | Detect pinned converter options and tensor constraints; plan output format/types without reading or writing model weights. |
| 2 | Dry-run recipes | Plan a standard GGUF quant and optional imatrix recipe; show required inputs, disk space uncertainty, unsupported tensors and unknowns. |
| 3 | One explicit transactional conversion | Convert a small fixture first, then a user-selected artifact only after explicit authorization; prove original hash unchanged and output verifies. |
| 4 | Evaluation and lineage links | Attach fit/speed/quality report IDs and hashes to the candidate lineage; reject wrong model/manifest/report identity. |
| 5 | Additional formats/adapters | Add one format/tool at a time only with fixture-based conversion, loader compatibility and quality/speed evidence. |

## Validation links

Use [Load & Fit](../../benchmarks/roadmaps/Benchmark_methods_1.md) for actual per-device placement, [Speed](../../benchmarks/roadmaps/Benchmark_methods_2.md) for matched prefill/decode, and [Quality](../../benchmarks/roadmaps/Benchmark_methods_3.md) for saved-answer checks. Cross-reference [runtime placement](RUNTIME_PLACEMENT_ROADMAP.md), [structural changes](STRUCTURAL_CHANGES_ROADMAP.md), and the [Model Fit overview](MODEL_FIT_ROADMAP.md).
