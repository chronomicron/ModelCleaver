# Load & Fit implementation roadmap

**First decision:** can a script take the exact variant selected in Models, inspect a running Linux service, and show where the evidence places its memory? Start with a read-only observation. A successful observation can select a target for [Speed](Benchmark_methods_2.md) and [Quality](Benchmark_methods_3.md). A snapshot alone cannot establish maximum working context, sustained reliability, generation speed or capability.

## Starting point in this checkout

[mc-models](src/model_cleaver/model_inspector.py) already combines local endpoint data, process relationships, retained logs and GPU telemetry. [Models](src/model_cleaver/ui/models_page.py) stores variant launch plans. [Services](src/model_cleaver/ui/services_page.py) owns service actions and publishes inspector snapshots through [RuntimeController](src/model_cleaver/runtime_controller.py). A discovered file, an available service model, and an exact model observed loaded are three different states.

The current checkout includes the standard-library [mc-fit evaluator](src/model_cleaver/load_fit_evaluator.py), its [entry point](pyproject.toml), and [example config](examples/mc_fit_config.json). It accepts the current `mc-models` snapshot version `"1.3"`, matches an exact selection, and writes result schema 3. It can collect a live snapshot or replay a bounded saved snapshot. When replaying, host RAM/swap/pressure values absent from the captured snapshot stay unavailable; the evaluator does not fill historical gaps with readings from the current machine. The [Benchmarks page](src/model_cleaver/ui/benchmarks_page.py) has asynchronous run directories but does not yet launch `mc-fit`.

The CLI observes a selected model; it does not launch or stop services. Startup duration is reported only if a caller supplies a measured value. Capturing app-owned start requests through confirmed readiness, including long or incomplete attempts, remains planned work.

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

**Process contract.** Existing `mc-fit` exit codes are 0 for a written observation, 2 for invalid inputs, 3 for collection/evaluation failure, 4 for output failure and 5 for a written observation failing `--require-loaded`. An absent model can produce a valid report. The evaluator already writes its result atomically. Graceful-interruption handling (130), progress events on stderr, and run-directory event logs remain proposed additions for this CLI; keep stdout available for final JSON. Preserve diagnostics, timestamps and terminal disposition in any future run record. Interactive inspection, offline replay and a shell predicate should all work without Qt.

## Measurement dictionary and protocol

| Field and units | Collection and interpretation |
| --- | --- |
| Exact identity and artifact bytes | Record canonical path, stat size for each component/shard and summed logical bytes. List optional components separately. Record source revision, parent artifact and digest algorithm/source. A supplied digest, runtime manifest digest and independently verified file hash have different scopes. Hashing large files costs disk I/O; reuse verified manifests with a stated validation policy. Keep family/variant names as display labels. |
| Runtime and load | Record executable/build/version, backend, endpoint/served ID, PID plus start identity, driver, hardware profile and observation UTC. Keep unverified versions nullable. Report ready/loaded only for an exact endpoint match. For each observed attempt, record monotonic elapsed time from the load request to confirmed readiness, or the runtime's duration with its own boundaries. Also record the terminal state: ready, failed, stopped/cancelled, timed out at the configured deadline, or still loading at the end of observation. A timeout is a censored duration (the load took at least that long), not the model's actual completion time. Preserve phase changes and runtime progress when available, without treating a progress percentage as proof of readiness. A preloaded server gives no new load duration. Separate process launch, warm file-cache reload and documented cold-cache conditions. |
| Context and cache | Record requested context, resolved context per slot, slot count, K/V types, batch, microbatch, split mode, requested device order and resolved assignments. Keep model maximum separate from allocated context and from request length actually exercised. Capture repeated KV records and recurrent state separately when the runtime exposes them. |
| Per-device measurements, bytes | Join compute PID to physical UUID. Record process allocation, device capacity and whole-device used/free at the same instant. Device headroom is free bytes at that observation; minimum during a workload requires interval samples. Record source, sample interval, timestamps, phase and competing load. Never sum per-phase maxima as simultaneous usage. Missing PID access or ambiguous shared endpoints leave process attribution unknown. |
| Runtime buffers and weight placement, bytes | Preserve each named device's model, KV, compute and host-mapped buffer records. These can overlap the process total. Label a weight-only byte split verified only with complete, uniquely attributed weight allocations across host and devices, known scope, and explicit treatment of shared/tied/replicated tensors and padding. Report the denominator when publishing shares. Split ratios times artifact size are low-confidence estimates. Ollama aggregate VRAM supplies no device breakdown. |
| Host and execution | Record process RSS and, when readable, PSS and file-backed/anonymous pages, plus system available RAM, swap bytes and pressure observation. Attribute CPU-executed layers/operators only from runtime scheduling evidence or execution traces tied to this request. Where expert offload is partial, report tensor/operator scope; a whole-layer percentage may be undefined. RSS, CPU activity and mapped files alone cannot resolve it. |

**Repeatable observation.** Pin the model/runtime identities and configuration, scan the active hardware, preserve physical GPU order, then take one timestamped idle-ready snapshot for the minimal report. There is no warm-up or timed inference in this mode. Later, sample before an explicitly initiated load, through ready, and during a linked user-selected workload. Record each startup attempt, including long or still-running loads, with its elapsed observation time, outcome, configured deadline, available progress events, cache condition, and any OOM/failure phase. A run that reaches its deadline remains a timed-out lower bound; do not discard it or report the deadline as a completed load duration. Repeat the same launch/cache conditions at least three times for a screening comparison; keep all attempts and minimum headroom. Compare at fixed settings for attribution or at a common user budget for deployment, with the changed placement visible. Keep the sample interval and source with an observed peak. Cross-run memory totals cannot be assigned to requests in another process.

In the [Inkling experiment](experiments/inkling-2-mini/README.md), 25/25 reported offloaded units coexisted with 189.79 MiB of candidate CPU-mapped model buffers. Use that case as an interpretation fixture. Treat source documentation as evidence of available options, historical measurements as observations on their recorded build, and capacity extrapolation as an estimate. Follow the [fit catalog](MODEL_FIT_METHODS.md) and [benchmark definitions](MODEL_BENCHMARK_METHODS.md).

## Delivery sequence

| Phase | Work and dependency | Acceptance evidence |
| --- | --- | --- |
| 1. Structured replay — **implemented in CLI** | Accept the current inspector snapshot schema, bound input, validate the selection and keep snapshot observation time distinct from evaluation time. | Live collection and saved file/stdin replay are supported. Unsupported schemas and malformed inputs return an actionable input error; absent selections remain representable in the result. |
| 2. Durable run output | Preserve v3 consumers; add an invocation ID/config digest through a backward-compatible field or a versioned run envelope. Write temporary then rename. Add progress, cancellation and failure fixtures. Independent of new probes. | A killed writer leaves a previous complete result intact; cancellation cannot mark fit confirmed. Logs identify the failed phase. A shell script can select the exact output and inspect its assessment. |
| 3. Benchmarks integration | After replay works, offer Load & Fit using the Models selection and fresh Services/controller evidence. Bind them to the same endpoint and variant. Create a unique existing-style benchmark directory, save config and snapshot, launch QProcess asynchronously and forward progress to the console. Keep service start/stop in Services. | GUI and terminal render the same result. Validate expected file, schema, selection, invocation and snapshot age on completion. Stale evidence is viewable as history; missing, malformed or incompatible results display the reason and raw log. No reuse of an earlier successful result. |
| 4. Phased observation and comparison | Add optional PID/UUID sampling and load-event correlation after identity joins work. Compare complete runs by settings, workload and hardware profile. Operator tracing can be developed separately and enabled only when supported. | A device reorder preserves UUID attribution. Permission denial yields unavailable fields. A failed prefill reserve remains distinct from a load failure. Each chart links to its raw records. |

The concise view should show exact selection, observed state/time, configured context, each device's headroom and placement evidence, host involvement and unresolved questions. Expand for PID joins, buffer records, estimates and limitations. Display process allocation and whole-device usage beside each other. Stack components only for a common scope and timestamp with disjoint allocations. Link matching speed and quality reports by ID; never promote a linked result into a measurement of this snapshot.

## Implemented baseline and remaining work

The standalone snapshot evaluator and schema-versioned report are implemented. Three local observations have been collected for an unloaded system, Qwen 3.5, and Qwen 4. These are machine-specific snapshots, not a cross-system benchmark or a proof of exact CPU weight execution. Continue to show unavailable placement where runtime evidence is missing.

Next, integrate the evaluator with the Benchmarks page using the exact Models selection and fresh Services snapshot. Add a distinct startup-attempt collector that measures request-to-ready time, records progress and outcomes (ready, failed, stopped, timed out, or still loading), and treats a deadline as a lower bound. Keep service lifecycle ownership in Services, and link startup, fit, speed, and quality reports by immutable run IDs.
