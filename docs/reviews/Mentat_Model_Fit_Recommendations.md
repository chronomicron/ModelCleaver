# Model Fit recommendations before implementation

**Decision, 2026-12-15.** Keep the four workstreams and their proposed terminal interfaces. They answer four useful questions: where the model executes, how much state a request needs, how the weights are encoded, and which model or capabilities are being deployed. The main implementation risk is duplicated control over the same runtime or artifact. One command per workstream is practical if commands share adapters and evidence contracts. Four separate probing, launch, and reporting systems would make comparisons harder.

Keep the proposed order of first live operations: placement, context, weight conversion, then structural changes. Move the small identity contract forward and move interruption safety ahead of the first artifact writer. Begin with one offline placement plan. A campaign database, four executables, and a new hardware probe are unnecessary for that milestone. The current tools already observe fit, measure speed, and score answers; the four operation commands remain proposals. [Documentation index — Model optimization](../README.md#model-optimization) · [Model Fit — Four workstreams and delivery order](../optimization/roadmaps/MODEL_FIT_ROADMAP.md#four-workstreams-and-delivery-order)

## Priority 1 — Deliver one placement plan that can be independently checked

**Finding and consequence.** The placement roadmap has the right first operation, but the overview puts source registration and three baseline evaluations before planning. A developer should be able to implement and test device selection on a laptop with no model service. Conversely, an option listed in a saved capability inventory is insufficient evidence for a green “fits” result.

**Proposed change.** Make the first vertical slice a proposed `mc-placement --config placement.json --plan-only --output plan.json`. Read an artifact reference, a saved hardware snapshot and a capability fixture for one pinned llama.cpp build. Request a contiguous layer split over an ordered list of physical devices, record the ratio-to-UUID mapping and per-device reserve, and emit a reviewable plan. Use snapshots with explicit provenance and age. Collecting a fresh live inventory can follow. Require a matched baseline before recommending a configuration, rather than before generating a plan.

**Dependencies and risks.** Reuse the inspector's identity and device fields. Runtime-visible device ordinals can change with visibility and order. If the fixture cannot map an ordinal to a physical UUID, leave the binding unresolved. Free bytes in a snapshot cannot establish capacity during prefill.

**Milestone acceptance criteria, using fixtures only**

- A terminal invocation succeeds without Qt, a GPU, a model load, a benchmark, or a write to any source component. Its named/versioned JSON contains a unique run ID, stable plan identity, artifact and snapshot references, pinned adapter/build, ordered UUIDs, requested split and reserve with units.
- A synthetic 1070 Ti/1070 fixture yields a plan for both device orders. Reordering devices changes the plan identity and shows exactly which physical card receives each share. A single-device fixture works without a dummy second device. Duplicate or missing UUIDs and mismatched ratio counts give an actionable rejection.
- A known unsupported option is rejected. Missing compatibility evidence is reported as unknown. Both cases remain ineligible for apply. A valid plan records status `planned`; observed placement, peak VRAM, throughput and quality remain unavailable.
- Replaying identical inputs gives the same normalized plan despite a fresh attempt ID. Malformed schema and output/input aliases fail without changing input bytes. Terminal exit status distinguishes a valid plan from an invalid request.

[Placement — Initial CLI and JSON contract](../optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md#initial-cli-and-json-contract) · [Placement — Staged milestones](../optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md#staged-milestones) · [Model Fit — Shared workflow](../optimization/roadmaps/MODEL_FIT_ROADMAP.md#shared-workflow)

## Priority 2 — Assign one owner to each operation that crosses groups

**Finding and consequence.** The catalog already distinguishes resource effects and puts search tactics outside the four groups. The remaining ambiguities arise when one method name covers several operations. For instance, Flash Attention appears in both runtime and active-memory assignments. Duplicating the flag logic risks one CLI emitting a combination the other rejects.

**Proposed change.** Classify the concrete action by what it changes. Give its implementation one owner; other groups can declare constraints and cite its effects.

| Boundary case | Primary owner and handoff |
| --- | --- |
| Fused attention, KV dtype, automatic fit | Group 1's backend adapter resolves the kernel flag and device mapping. Group 2 owns the cache/batch request and can require that kernel. Auto-fit that lowers context or moves weights records **both** resolved changes; exclude it from single-variable attribution. |
| Expert streaming, cache offload, expert pruning | Group 1 places existing expert weights across GPU/RAM/storage. Group 2 places or compresses per-request state. Group 4 removes experts and changes router/tensor structure. All three can reduce GPU pressure under different conditions. |
| Trimming history, reducing output cap or omitting a projector | Group 2 records a changed workload, including the lost history or answer budget. Group 1 can select or place an existing optional projector for a deployment profile. Group 4 owns a separately published reduced component set; Group 3 owns re-encoding the same projector. Record the resulting modality coverage. |
| Quantization at load, recovery training, adapter merge | Group 3 owns precision/format policy. A load-time quantizer without a saved output produces a deployment configuration. Group 4 owns a training or merge step producing changed model parameters; a subsequent Group 3 export has that checkpoint as its parent. Keep dynamic adapter selection and its ordered component digests in the deployment profile. |
| Pascal build flags, P2P checks, speculative decoding | Build/topology checks are shared prerequisites or observations. Keep speculative decoding as an optional Group 1 speed experiment; declare any draft artifact and its memory cost. A speed improvement alone earns no fit credit. |

**Dependencies and risks.** Share one Qt-independent llama.cpp adapter for Groups 1 and 2. Services retains ownership of a GUI-managed endpoint. A terminal planner may target an already-ready endpoint or, in a later explicit apply mode, an owned process with a defined lifecycle. Do not make the terminal tool depend on a live Services widget. Groups 3 and 4 can share a component reader and publisher. Defer a separate training executable until a real backend requires one.

**Acceptance.** A placement-plus-cache request resolves to one effective launch specification and one owner for every emitted option. Conflicting requests fail with the field names. Selecting text-only mode leaves the original bundle identity intact; publishing a bundle without its projector produces a different bundle identity. A shorter answer cap flags the workload mismatch in a comparison.

[Catalog — Four workstreams and roadmaps](../optimization/catalog/MODEL_FIT_METHODS.md#four-workstreams-and-roadmaps) · [Placement — Catalog coverage and primary assignment](../optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md#catalog-coverage-and-primary-assignment) · [KV cache — Catalog coverage and primary assignment](../optimization/roadmaps/KV_CACHE_ROADMAP.md#catalog-coverage-and-primary-assignment) · [Weight representation — Catalog coverage and primary assignment](../optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md#catalog-coverage-and-primary-assignment)

## Priority 3 — Freeze identity and report semantics before the second CLI

**Finding and consequence.** The shared envelope is sufficient for a prototype. A path, one SHA-256 and an attempt UUID leave several questions open for a sharded model, a replaced runtime tag, or multiple placements of identical weights. Deferring the entire lineage design until conversion would leave early placement reports hard to join.

**Proposed change.** Specify three identities now. An **artifact ID** binds a canonical manifest of component roles, logical names, sizes and content digests, independent of absolute storage location. A **plan ID** binds artifact references, normalized requested settings, target runtime/build, ordered devices and relevant workload references. A **run ID** identifies one attempt. Store resolved settings, environment and observations on that attempt. For a conversion add parent artifact IDs, recipe/tool/config/calibration digests, realized tensor types and output components to a versioned sidecar. A training teacher is a distinct provenance role from a parent supplying weights. No database is needed.

**Dependencies and risks.** Accept existing verified component manifests. Metadata-only inspection can produce a provisional plan when verification is unavailable; a mutable tag or path must never silently acquire verified status. Use a versioned config reader, relative-path rules, atomic result writes, explicit plan/apply intent and separate terminal states for planned, failed, cancelled and completed. Within a completed conversion, track loader compatibility and workload verification independently. Preserve evaluator report kind, schema, run ID and content hash alongside its locator.

**Acceptance.** Moving identical verified components retains the artifact ID. Changing a shard changes it. Two runtime splits of the same artifact have distinct plan IDs and no new weight descendants. Changing an apply plan after review requires replanning. A substituted evaluator report, unsupported schema or mismatched artifact stays unlinked with a reason. The CLI and GUI consume the same JSON fixtures.

[Model Fit — Proposed standalone-tool contract](../optimization/roadmaps/MODEL_FIT_ROADMAP.md#proposed-standalone-tool-contract) · [Weights — Proposed module boundaries](../optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md#proposed-module-boundaries) · [Structure — Safety and provenance](../optimization/roadmaps/STRUCTURAL_CHANGES_ROADMAP.md#safety-and-provenance)

## Priority 4 — Gate the first writer on safe publication

**Finding and consequence.** The weight roadmap already specifies collision checks, staging and digest verification. The structural roadmap places its first bounded transformation in stage 2 and provenance/interruption in stage 3. A partial checkpoint with a plausible filename can be rediscovered as a candidate even after an unsuccessful conversion.

**Proposed change.** Reuse one publication path from Group 3 for the first Group 4 writer. Validate destinations, including logs, sidecars, shards and staging, before opening outputs. Stage within the target filesystem, outside discovery or explicitly marked incomplete. Publish the validated components and manifest as a single completed bundle using a no-replace operation; preserve failed-attempt diagnostics separately. For the first converter choose one pinned GGUF recipe, record source tensor precision and actual fallback types, then verify output identity. Leave imatrix generation, training and backend-specific exports to later adapters.

**Dependencies and risks.** Apply requires verified inputs, space for staging, and an explicit output choice. Historical low-bit sources deserve a requantization label. A valid container still needs a compatible loader, and a successful load still needs task evidence.

**Acceptance.** With tiny fixtures, an input alias, existing destination, interrupted conversion, changed input or missing final shard leaves the source digest unchanged and no completed registry entry. Two writers targeting one destination cannot replace each other's published output. A successful conversion records the realized bytes even if the size differs from the estimate.

[Weights — Safety and provenance](../optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md#safety-and-provenance) · [Weights — Staged milestones](../optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md#staged-milestones) · [Structure — Staged milestones](../optimization/roadmaps/STRUCTURAL_CHANGES_ROADMAP.md#staged-milestones)

## Priority 5 — Make a useful workload the gate for promotion

**Finding and consequence.** The roadmaps call for links to all three evaluators. Links alone cannot show that the same model instance, context or question set was measured. The Inkling record illustrates the issue: the smaller candidate also changed host placement. Its speed improvement is evidence for a deployment choice; isolating the encoding's effect requires a placement control. [Project README — Project status](../../README.md#project-status)

**Proposed change.** Before a trial, record target context per slot, actual prompt and output budget, concurrency, reserve on each physical device, task floors and speed or latency requirement. Group 2 should reuse the existing Speed capture and saved-answer Quality scorer wherever they support the workload. Add a shared workload fixture when long-context or multi-slot evidence is needed. Keep cache estimates optional so a useful observed-context planner can ship before a general estimator. Include recurrent state and native sliding-window layers only when the backend semantics are known.

**Dependencies and risks.** Separate an exact-settings comparison for attribution from best-feasible placement under the same user constraints. A ready-server Fit snapshot and an independent llama-bench process have different measurement scopes. Host-mapped bytes cannot identify CPU execution. A checkpoint reporting 8K configured context has not necessarily served a near-8K request. Keep unmeasured requirements open.

**Acceptance.** A comparison fixture with unchanged weights and reduced KV precision shows separate weight, KV, working-buffer and per-device observations, actual input depth, prefill and decode rates, and paired task outcomes. Use the same retrieval content at several evidence positions. If the candidate only completes after trimming the prompt or reducing concurrency, record the new profile and withhold a pass on the original one. Failed requests stay in the denominator. Strict automated pairing remains future work.

[Model Fit — Shared acceptance gates](../optimization/roadmaps/MODEL_FIT_ROADMAP.md#shared-acceptance-gates) · [KV cache — Dependencies and adapters](../optimization/roadmaps/KV_CACHE_ROADMAP.md#dependencies-and-adapters) · [KV cache — Staged milestones](../optimization/roadmaps/KV_CACHE_ROADMAP.md#staged-milestones)

## Priority 6 — Defer specialist methods until their adapter has evidence

**Finding and consequence.** The catalog is broader than an implementation backlog should be. The first hardware profile already has a recorded llama.cpp layer-split and GGUF baseline. A custom kernel or a research cache introduces enough variables to obscure whether the new method helped.

**Proposed change.** Start from the established tool paths for layer placement and ordinary GGUF quantization. Treat alternative KV types, calibrated mixed precision and uneven splits as candidates for the **exact** pinned combination. Defer tensor parallelism on the Pascal pair, fork-specific cache formats, SGF, SSD expert/Engram streaming, custom trellis engines, and structural pruning or distillation. Their prerequisites differ: some need a different architecture or runtime, others need training, recovery, or a new exporter. The current roadmaps appropriately retain them as leads.

**Dependencies and acceptance.** Promote one deferred method at a time after documenting the supported model and build, required preparation resources, license, export/load path, and a comparable control. Require the resource the method claims to reduce to be measured: bytes by tier and transfer-sensitive latency for streaming, long-context quality and active cache for eviction, or actual exported bytes and held-out task quality for pruning. An advertised flag can enter a capability inventory; only a successful named workload on the target profile can support a local recommendation.

[Catalog — Methods that reported improvements](../optimization/catalog/MODEL_FIT_METHODS.md#methods-that-reported-improvements) · [Placement — Dependencies and adapter policy](../optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md#dependencies-and-adapter-policy) · [Weights — Dependencies and adapter strategy](../optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md#dependencies-and-adapter-strategy) · [Structure — Staged milestones](../optimization/roadmaps/STRUCTURAL_CHANGES_ROADMAP.md#staged-milestones)
