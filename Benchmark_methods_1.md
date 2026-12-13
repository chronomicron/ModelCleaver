# Load & Fit implementation roadmap

**First decision:** can a script take the exact variant selected in Models, inspect a running Linux service, and show where the evidence places its memory? Start with a read-only observation. A successful observation can select a target for [Speed](Benchmark_methods_2.md) and [Quality](Benchmark_methods_3.md). A snapshot alone cannot establish maximum working context, sustained reliability, generation speed or capability.

## Starting point in this checkout

[mc-models](src/model_cleaver/model_inspector.py) already combines local endpoint data, process relationships, retained logs and GPU telemetry. [Models](src/model_cleaver/ui/models_page.py) stores variant launch plans. [Services](src/model_cleaver/ui/services_page.py) owns service actions and publishes inspector snapshots through [RuntimeController](src/model_cleaver/runtime_controller.py). A discovered file, an available service model, and an exact model observed loaded are three different states.

The working tree includes a standard-library [mc-fit evaluator](src/model_cleaver/load_fit_evaluator.py), [entry point](pyproject.toml) and [example config](examples/mc_fit_config.json). It adapts snapshots, matches a selection, and writes a structured report. The [Benchmarks page](src/model_cleaver/ui/benchmarks_page.py) has a QProcess launcher and run directories, but does not launch this evaluator. Two details matter before wiring it up:

- The inspector produces the string snapshot version `"1.3"`. The file/stdin reader requires an integer; the direct Python collection path bypasses that check. Test the actual producer/consumer boundary before claiming a working pipe.
- A replay currently supplements the saved snapshot with this machine's **current** Linux RAM/swap/pressure readings. A portable historical report needs captured supplementary data or explicit collection times and separate scope. Missing historical values should remain unavailable.

## CLI and report contract

Existing live invocation from the checkout, with a user-selected destination:

```bash
mc-fit --config examples/mc_fit_config.json --output runs/fit-001/result.json --require-loaded
```

Target replay invocation after the schema fix:

```bash
mc-models --json | mc-fit --model-id qwen3.5:9b --snapshot - --output runs/fit-002/result.json --json
```

**Keep input schema 1.** Require integer `schema_version: 1` and a `selection` object with an exact Ollama tag or local GGUF path and matching kind. Optional fields include user labels and revision source, requested context in tokens, placement records, snapshot and output paths, and human output preference. Config paths resolve against the config directory. Without a snapshot, collect a fresh one. Ignore no unknown config keys silently. An exact served ID can identify a running selection while its immutable revision is still unknown.

**Preserve result schema 3.** Required sections include `result_schema` (name `model_cleaver.load_fit_result`, version 3), `schema_version`, evaluator/kind, UTC generation time, snapshot age/source, execution, selection, model and runtime identity, load measurement, context, requested placement, placement records, host memory, fit assessment and limitations. A section can be present with unavailable values, empty records and a reason. Keep confidence and provenance attached to each reported or estimated value. Send a new major version through an explicit adapter if field meanings change. Keep the inspector, evaluator config, evaluator result and GUI run-record versions independent.

**Process contract.** Existing exit codes are 0 for a written observation, 2 for invalid inputs, 3 for collection/evaluation failure, 4 for output failure and 5 for a written observation failing `--require-loaded`. An absent model can produce a valid report. Proposed extensions across all three tools are graceful interruption (130), atomic result replacement, and opt-in newline-delimited JSON progress on stderr with `run_id`, increasing sequence number, phase, completed count and nullable total. Keep stdout available for the final JSON. Preserve diagnostics, timestamps and a terminal disposition in the run directory. If writing fails, report that on stderr and through the exit code. Interactive inspection, offline replay and a shell predicate should all work without Qt.

## Measurement dictionary and protocol

| Field and units | Collection and interpretation |
| --- | --- |
| Exact identity and artifact bytes | Record canonical path, stat size for each component/shard and summed logical bytes. List optional components separately. Record source revision, parent artifact and digest algorithm/source. A supplied digest, runtime manifest digest and independently verified file hash have different scopes. Hashing large files costs disk I/O; reuse verified manifests with a stated validation policy. Keep family/variant names as display labels. |
| Runtime and load | Record executable/build/version, backend, endpoint/served ID, PID plus start identity, driver, hardware profile and observation UTC. Keep unverified versions nullable. Report ready/loaded only for an exact endpoint match. Report monotonic seconds from an observed load request to confirmed readiness, or the runtime's duration with its own boundaries. A preloaded server gives no new load duration. Separate process launch, warm file-cache reload and documented cold-cache conditions. |
| Context and cache | Record requested context, resolved context per slot, slot count, K/V types, batch, microbatch, split mode, requested device order and resolved assignments. Keep model maximum separate from allocated context and from request length actually exercised. Capture repeated KV records and recurrent state separately when the runtime exposes them. |
| Per-device measurements, bytes | Join compute PID to physical UUID. Record process allocation, device capacity and whole-device used/free at the same instant. Device headroom is free bytes at that observation; minimum during a workload requires interval samples. Record source, sample interval, timestamps, phase and competing load. Never sum per-phase maxima as simultaneous usage. Missing PID access or ambiguous shared endpoints leave process attribution unknown. |
| Runtime buffers and weight placement, bytes | Preserve each named device's model, KV, compute and host-mapped buffer records. These can overlap the process total. Label a weight-only byte split verified only with complete, uniquely attributed weight allocations across host and devices, known scope, and explicit treatment of shared/tied/replicated tensors and padding. Report the denominator when publishing shares. Split ratios times artifact size are low-confidence estimates. Ollama aggregate VRAM supplies no device breakdown. |
| Host and execution | Record process RSS and, when readable, PSS and file-backed/anonymous pages, plus system available RAM, swap bytes and pressure observation. Attribute CPU-executed layers/operators only from runtime scheduling evidence or execution traces tied to this request. Where expert offload is partial, report tensor/operator scope; a whole-layer percentage may be undefined. RSS, CPU activity and mapped files alone cannot resolve it. |

**Repeatable observation.** Pin the model/runtime identities and configuration, scan the active hardware, preserve physical GPU order, then take one timestamped idle-ready snapshot for the minimal report. There is no warm-up or timed inference in this mode. Later, sample before an explicitly initiated load, through ready, and during a linked user-selected workload. Repeat the same launch/cache conditions at least three times for a screening comparison; keep all attempts, OOM phase, minimum headroom and individual load durations. Compare at fixed settings for attribution or at a common user budget for deployment, with the changed placement visible. Keep the sample interval and source with an observed peak. Cross-run memory totals cannot be assigned to requests in another process.

In the [Inkling experiment](experiments/inkling-2-mini/README.md), 25/25 reported offloaded units coexisted with 189.79 MiB of candidate CPU-mapped model buffers. Use that case as an interpretation fixture. Treat source documentation as evidence of available options, historical measurements as observations on their recorded build, and capacity extrapolation as an estimate. Follow the [fit catalog](MODEL_FIT_METHODS.md) and [benchmark definitions](MODEL_BENCHMARK_METHODS.md).

## Delivery sequence

| Phase | Work and dependency | Acceptance evidence |
| --- | --- | --- |
| 1. Structured replay | Support the actual inspector version explicitly. Bound input, validate types and reject unsupported versions. Make historical replay independent of the reader's current host. Use offline saved/synthetic examples for exact, ambiguous and absent models. | File and stdin agree on evidence and fit status; mismatched versions exit 2; absent required selection exits 5 with a readable result. Observation time and evaluation time remain distinct. |
| 2. Durable run output | Preserve v3 consumers; add an invocation ID/config digest through a backward-compatible field or a versioned run envelope. Write temporary then rename. Add progress, cancellation and failure fixtures. Independent of new probes. | A killed writer leaves a previous complete result intact; cancellation cannot mark fit confirmed. Logs identify the failed phase. A shell script can select the exact output and inspect its assessment. |
| 3. Benchmarks integration | After replay works, offer Load & Fit using the Models selection and fresh Services/controller evidence. Bind them to the same endpoint and variant. Create a unique existing-style benchmark directory, save config and snapshot, launch QProcess asynchronously and forward progress to the console. Keep service start/stop in Services. | GUI and terminal render the same result. Validate expected file, schema, selection, invocation and snapshot age on completion. Stale evidence is viewable as history; missing, malformed or incompatible results display the reason and raw log. No reuse of an earlier successful result. |
| 4. Phased observation and comparison | Add optional PID/UUID sampling and load-event correlation after identity joins work. Compare complete runs by settings, workload and hardware profile. Operator tracing can be developed separately and enabled only when supported. | A device reorder preserves UUID attribution. Permission denial yields unavailable fields. A failed prefill reserve remains distinct from a load failure. Each chart links to its raw records. |

The concise view should show exact selection, observed state/time, configured context, each device's headroom and placement evidence, host involvement and unresolved questions. Expand for PID joins, buffer records, estimates and limitations. Display process allocation and whole-device usage beside each other. Stack components only for a common scope and timestamp with disjoint allocations. Link matching speed and quality reports by ID; never promote a linked result into a measurement of this snapshot.

## First implementation milestone

Make one captured `mc-models` snapshot a dependable offline input to the existing `mc-fit`. Acceptance is a terminal replay producing a v3 report for an exact variant, a usable negative result for an absent variant, and explicit unknowns for evidence the snapshot never collected. No service launch or GUI is needed.
