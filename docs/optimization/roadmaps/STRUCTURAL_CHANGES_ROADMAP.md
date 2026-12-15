# Structural or Capability Changes Roadmap

**Status:** proposed. `mc-structure` is a working name for future architecture-aware transformations and student-training operations; it is not implemented.

## Goal

Create a derived model whose structure, parameter count, capabilities, or training state changes to better meet target hardware/task constraints. These operations can alter behavior in ways that are not represented by file size or quantization labels. Keep the source immutable, record explicit ancestry, and validate model loading and task quality before treating a candidate as usable.

## Initial CLI and JSON contract

Proposed invocation: `mc-structure --config structure-job.json [--output structure-result.json] [--plan-only]`. Use `model_cleaver.structure_job_config` v1 and `model_cleaver.structure_job_result` v1. Config identifies exact source revision/components, operation ID, target architecture/config, transformation tool/build, calibration/training/teacher datasets, seed, output path, and required validation suites. The first release should be plan-only; execution requires an explicit operation and resource budget. Results distinguish planned, running, partial, failed, and completed states and record input/output component identities, parameter/tensor changes, tokenizer/capability changes, tool/settings, logs and unknowns.

## Proposed module boundaries

1. **Architecture/model inspector** — reads bounded headers/config/tokenizer metadata; identifies model family, tensor layout and capability components without scanning huge files.
2. **Operation registry** — describes supported pruning, slicing, factorization, vocabulary, conversion, distillation, or adapter recipes and their architecture preconditions.
3. **Plan validator** — computes required inputs, expected tensor shapes, teacher/student compatibility, data/license requirements, compute/storage budget and unsupported conditions. No weight writes.
4. **Transformation/training adapters** — isolated adapter per actual tool; records exact tool build, sanitized argv/config, seeds and training recipe. No generic fallback that guesses tensor names.
5. **Transactional artifact publisher** — writes to staging, verifies each output component, checks tokenizer/embedding/head/projector compatibility, then registers a new candidate with parent links.
6. **Evaluation orchestrator** — links standalone fit/speed/quality reports; uses fixed same-task manifests and held-out items for task-facing capability changes.
7. **Lineage/history bridge** — appends transformation and evidence references to a candidate lineage sidecar; a project-wide campaign database is a later integration, not a prerequisite for a single safe plan.

## Catalog coverage and primary assignment

**Primary Group 4 methods:** structured pruning; layer pruning/depth reduction; width reduction/slicing; MoE expert reduction; router-weighted expert pruning (REAP); low-rank factorization/matrix decomposition; weight sharing/tying; vocabulary/tokenizer/embedding reduction; architecture conversion; unstructured sparsity; Wanda pruning; Minitron-style structured pruning plus distillation; knowledge distillation; task-focused synthetic data; on-policy/response distillation; continued pretraining on a focused corpus; LoRA/QLoRA; adapter merge followed by quantization; adapter composition/selective loading; and multimodal encoder/projector omission when the capability is intentionally removed.

**Cross-group methods:** changing embedded tensor precision or quantizing a derived structure is Group 3 as a final encoding step. Multimodal encoder/projector placement without omission belongs to Group 1. QAT/quantization recovery is a Group 3 artifact recipe with Group 4 training dependency. Speculative decoding is primarily a Group 1 runtime setting; creating/training a drafter model is Group 4. Ternary-trained checkpoints are Group 4 model-training outputs consumed by Group 3 formats.

**Evidence mapping:** REAP, pruning, distillation, and other structural research remain method families until an architecture/tool adapter and local quality protocol exist. Qwen3.8 TOQ recovery crosses Group 3 and Group 4 but its report is author-produced and does not establish an independently reproduced recipe. The catalog's source claims and limitations remain in the [Model Fit methods catalog](../catalog/MODEL_FIT_METHODS.md).

## Dependencies and adapter strategy

This is the highest-risk workstream and should follow stable source identity, transactional artifact output, and evaluation contracts from Group 3. Begin with a plan/validator for one well-supported architecture and a tiny synthetic checkpoint fixture. Add a transformer only after it can verify tensor names/shapes, tokenizer and modality sidecars, and deterministic output identity. Training frameworks, teacher models and accelerator requirements vary widely; no package installation, dataset download, or training run is implicit. Every operation declares required backend and resource budget before execution.

## Safety and provenance

- Treat every structural operation as creating a new candidate; preserve parent source files and hashes.
- Require an architecture-specific adapter, not filename/substr matching or guessed tensor layouts.
- Record seed, exact data/teacher identity and license, tool/build, sanitized settings, input/output hashes, changed tensor groups and capability deltas.
- Do not label a student or pruned model equivalent to its parent. Evaluate both deterministic task checks and held-out/subjective review as appropriate.
- Keep adapters and generated outputs out of source model directories unless the user chooses a separate explicit destination.
- Cancellation must leave a durable partial/failed record and must not register incomplete artifacts as completed candidates.

## Staged milestones

| Stage | Segment/module | Deliverable and acceptance gate |
| --- | --- | --- |
| 0 | Architecture and operation registry | Schema and plan-only CLI for one architecture; fixtures reject unknown tensors, missing tokenizer files, incompatible modalities and missing inputs. |
| 1 | Dry-run shape/capability validator | Show exact intended tensor/capability delta and resource/data requirements without writing weights or launching training. |
| 2 | One bounded transformation adapter | Use a small fixture; verify output hashes, tensor inventory and source immutability. Keep only one structural method in scope. |
| 3 | Provenance and interruption | Durable checkpoint, parent-child identity, sanitized logs/config and safe staging cleanup/recovery. |
| 4 | Fit/speed/quality evidence | Evaluate exact candidate on same runtime/workload as parent; require held-out quality checks before suggesting adoption. |
| 5 | Training and additional structures | Add distillation, QAT, LoRA/QLoRA, MoE or capability changes separately, each with its own adapter and acceptance suite. |

## Validation links

Use [Load & Fit](../../benchmarks/roadmaps/Benchmark_methods_1.md), [Speed](../../benchmarks/roadmaps/Benchmark_methods_2.md), and [Quality](../../benchmarks/roadmaps/Benchmark_methods_3.md). For artifact encoding and final quantized output, see [Weight Representation](WEIGHT_REPRESENTATION_ROADMAP.md); for runtime-only configurations, see [Runtime Placement](RUNTIME_PLACEMENT_ROADMAP.md). The [Model Fit overview](MODEL_FIT_ROADMAP.md) defines shared candidate identity and stage ordering.
