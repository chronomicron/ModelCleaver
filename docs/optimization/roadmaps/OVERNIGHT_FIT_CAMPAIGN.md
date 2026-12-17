# Overnight Model Fit Campaign

**Status:** proposed workflow; unattended placement execution and the campaign database are not implemented. The existing `mc-placement` command creates an offline plan only.

## Purpose

Run a reproducible, resumable local campaign to find a stable placement for one exact model artifact and quantization on a specified machine. Compare fit, per-device memory, speed, and answer quality without changing more than one experiment dimension at a time.

The campaign runs locally and does not require internet access. All model inference and measurements remain on the target computer. A campaign processes one model at a time and never modifies or overwrites its source artifact.

## Names and record scope

- **Model family:** lineage label, such as Qwen 4.
- **Model artifact:** exact immutable model variant, including quantization, component files, and SHA-256 identities.
- **Campaign:** a search for a suitable configuration for one artifact/quantization against a pinned hardware profile and runtime build. It owns one SQLite database. A different quantized artifact gets a new campaign database, linked to its parent artifact and family.
- **Trial:** one immutable runtime configuration and its outcome. Each retry receives a distinct trial ID and records the reason for retry.
- **Placement configuration:** per-GPU layer ranges, split mode and device order, KV-cache placement/type, context, parallel slots, batch settings, and memory reserves.
- **Evidence report:** the versioned JSON output from `mc-fit`, `mc-speed`, or `mc-quality`, plus bounded references to its logs and test inputs. JSON remains the standalone tools' interchange output; SQLite indexes trial state and links the evidence together.

A result is comparable only when its artifact, hardware, runtime, workload, and relevant settings match. The database may show related runs, but it must not silently treat them as equivalent.

## Inputs and fixed conditions

Before starting, the user prepares a campaign manifest that pins:

- artifact identity, quantization, all shard paths and hashes;
- hardware snapshot, physical GPU UUIDs, VRAM capacities, and host RAM limits;
- runtime executable, exact build/version, supported flags, and process ownership policy;
- fixed context size, parallel slots, batch/micro-batch, prompt/generation limits, and cache K/V types;
- immutable speed prompts and quality tasks, scorer/version, decoding settings, and quality acceptance floor;
- per-device VRAM reserve, host-RAM safety limit, load timeout, maximum trials, and stop conditions.

The campaign must reject missing or mismatched required identity fields before it launches a model. It must not download packages or models. Unknown measurements remain unavailable; estimates retain their method and confidence label.

## Phases

### 0. Preflight and baseline

1. Validate the manifest, model hashes, runtime build, supported options, task files, and available report tools.
2. Capture idle hardware and service state. Do not stop services or processes the campaign does not own.
3. Create the campaign database and save the immutable manifest and provenance.
4. Run one baseline at the chosen reference settings. Capture load outcome, memory, startup log, warm-up, speed, and quality evidence. Mark unavailable measures explicitly.

No optimization claim is made without a valid baseline.

### 1. CPU-resident KV and GPU-layer fit sweep

1. For a verified llama.cpp build, request CPU-resident KV with `--no-kv-offload`. Keep context, cache types, batch, parallel slots, and workload fixed.
2. Generate a bounded set of candidate per-GPU layer placements. Begin with a coarse sweep, then refine around the last stable candidate. Bind every layer range to a physical GPU UUID and leave the configured VRAM reserve.
3. For each candidate, start only the campaign-owned server, wait for a verified ready state, and capture startup and live memory evidence with `mc-fit`.
4. Warm up consistently, exclude warm-up from timed results, and run the same prefill/decode speed workload. Save partial logs and the result even when load or inference fails.
5. Stop increasing placement when a candidate fails, exceeds the memory/RAM limits, or violates the safety margin. Do not infer fit from artifact size or a plan alone.

This phase finds how much weight placement fits when KV is kept in host RAM. It does not assume the highest layer count is fastest.

### 2. GPU KV placement sweep

1. Start from the best stable Phase 1 layer configurations.
2. Test only KV-placement controls the pinned runtime actually supports. In llama.cpp layer-split mode, KV follows the layer's GPU; `--no-kv-offload` is a CPU-KV mode, not a continuous GPU percentage control.
3. Adjust layer placement as needed to leave room for the configured KV cache and compute buffers. Keep the context and concurrency fixed so cache demand is comparable.
4. Record actual KV, weight, compute, and whole-process memory separately for each GPU and host RAM. Run the same speed workload and retain failures.

The campaign may add cache-type or context sweeps later, but they are separate experiment dimensions: do not change them in the same trial as layer placement.

### 3. Candidate screening and quality check

Screen every feasible placement with the fixed speed task. Run the full fixed quality suite on the feasible candidates selected for comparison, using the same prompts, decoding parameters, scorer, and answer limits. A campaign may screen quality on a smaller fixed subset first, but it must label that subset and cannot report it as the full quality result.

A candidate is eligible for recommendation only if it loads reliably, stays within configured GPU and host-memory limits, and meets the quality acceptance floor. Report the Pareto set when speed, quality, and memory trade off; do not collapse them into one score unless the user explicitly sets weights and thresholds.

### 4. Quantization change and retest

A requantized or otherwise transformed model is a new immutable artifact and starts a new campaign database. Record its parent artifact, transform tool/build/settings, and output hashes. Repeat the fit, placement, speed, and quality phases for the new quantization. Link the two campaigns under the same family so before/after results can be compared without mixing their trial evidence.

### 5. Summary and reproducibility

At completion, produce a summary JSON and human-readable report containing the campaign/artifact IDs, best measured configurations, per-GPU layer ranges and memory, KV location/size, host memory, load outcomes, prefill/decode speed, quality results, failed candidates, and unavailable evidence. Include the exact runtime arguments and report references needed to reproduce each selected trial.

## SQLite record model

The initial database should contain at least:

- `campaign`: campaign ID, artifact identity/quantization, hardware profile, runtime build, manifest digest, acceptance limits, start/end state;
- `trial`: trial ID, parent/baseline trial, requested configuration, resolved runtime arguments, state, timestamps, exit/timeout/cancel outcome;
- `device_observation`: one row per trial and device UUID, capacity, process VRAM, runtime-reported weight/KV/compute buffers, reserve and source/confidence;
- `host_observation`: RAM and host buffers, with residency kept distinct from CPU-executed work;
- `evaluation`: linked fit/speed/quality report IDs, schemas and hashes, benchmark/scorer versions, metrics and validity state;
- `event`: append-only progress, failure, retry, pause, resume, and stop events.

Store report paths and digests rather than replacing standalone JSON evidence. Writes must be transactional and checkpointed after each trial. A crash or user stop leaves the last completed trial and any partial evidence readable; resuming must not turn a failed or incomplete trial into a success.

## Run control and safety

- Only one campaign model is resident at a time. Before the next trial, unload only a process owned by that campaign and verify it exited.
- Do not silently terminate or replace externally launched Ollama or llama.cpp services. If a required port or device is occupied by an unowned process, pause and record the conflict.
- Enforce per-GPU VRAM reserve, host-RAM limit, timeout, maximum trial count, and explicit cancellation. A failed allocation is a recorded result, not a reason to retry forever.
- Preserve source artifacts and benchmark inputs. Candidate artifact creation belongs to a separate transformation step with its own provenance.
- Resume only from validated campaign state, and retain logs and reports for completed, failed, stopped, and timed-out trials.

## Implementation order

1. Finalize versioned campaign manifest, SQLite schema, and JSON evidence-link contract.
2. Implement read-only preflight and deterministic candidate generation; test with synthetic inputs.
3. Add one pinned llama.cpp adapter that can start and stop only campaign-owned processes, observe readiness, and capture fit/speed evidence.
4. Add the CPU-KV layer sweep, then the supported GPU-KV configurations.
5. Add resumable campaign control and quality screening.
6. Validate first on a small, safe model and then run the target model campaign on the user's hardware.

Until these stages are implemented and host-validated, the workflow above is a design, not a capability of the current `mc-placement` command.
