# Speed implementation roadmap

**Deliver a repeatable short prefill/decode comparison first.** A user should be able to reproduce the GUI's GGUF speed run from a saved config, inspect individual timings and see exactly what changed between two runs. Add service latency as a second mode with its own clocks and workload. Speed applies to a particular artifact, backend, placement and request profile. Use [Load & Fit](Benchmark_methods_1.md) for residency and [Quality](Benchmark_methods_3.md) for whether the answer was useful.

## Current implementation and proposed boundary

The standalone, Qt-independent [`mc-speed` evaluator](../../../src/model_cleaver/tools/benchmarks/speed_evaluator.py) is installed through [the project entry points](../../../pyproject.toml). It has three modes: import saved llama-bench JSON, run an owned llama-bench child for an exact GGUF, and capture a fixed ten-item pilot from an already-ready loopback endpoint. Endpoint mode verifies the exact served model ID, sends an excluded warm-up before the timed pilot, records streamed answer and timing data, and checkpoints responses for offline `mc-quality` scoring. It supports OpenAI-compatible chat streams and Ollama native NDJSON; it never starts or stops services. The [Benchmarks GUI page](../../../src/model_cleaver/ui/benchmarks_page.py) asynchronously launches `mc-speed` for a selected GGUF or exact model ID on a ready endpoint, validates the run/config/model identity and result schema, and stores that run's report in its own folder. The GUI can also launch `mc-quality score-saved` against the captured answers, avoiding duplicate model requests, and show these records in its bounded family history. A fit snapshot of a server does not describe a separate llama-bench process, so keep the measurement modes and scopes distinct.

The CLI and first GUI integration are implemented, including strict saved-result identity checks. Next work is broader repeat/depth/concurrency comparisons, paired comparisons, and more runtime-specific timing evidence. A recent local pilot exercised Qwen 3.5 through Ollama and Qwen 4 through llama.cpp, but used different models and harnesses; it validates the end-to-end capture/scoring pipeline and must not be presented as a controlled model or quantization comparison. Startup duration remains a [Load & Fit](Benchmark_methods_1.md) measurement rather than part of tokens-per-second results.

## Proposed CLI and JSON v1

```bash
mc-speed --config speed.json --output runs/speed-001/result.json --json
```

Example config for phase 1 (paths are examples and resolve relative to the config):

```json
{
  "schema_version": 1,
  "mode": "llama-bench",
  "selection": {"kind": "file", "path": "models/candidate.gguf"},
  "runtime": {"executable": "bin/llama-bench"},
  "workload": {"prompt_tokens": 512, "generation_tokens": 128, "depth_tokens": 0, "repeats": 3, "concurrency": 1, "warmup": "backend-default"},
  "settings": {"batch": 512, "ubatch": 128, "threads": 22, "cache_k": "f16", "cache_v": "f16", "split_mode": "layer"}
}
```

Require version, mode, exact selection, mode-specific runtime and workload. For HTTP require endpoint, exact served ID, prompt manifest and hash, warm-up policy, request deadline, repetition count, concurrency and generation budget. For microbenchmarks require the separate test lengths and depth; distinguish a synthetic length from a hashed text input. Allow optional ordered UUIDs, model digest, fit-report reference, explicit split and sampler options, and a baseline report. Bound input sizes and reject incompatible options. Record effective defaults and any unverified setting; report unsupported explicit settings rather than silently running a different test.

| Proposed result field | Required contents |
| --- | --- |
| Header | Named `model_cleaver.speed_result`, version 1; run ID, UTC start/end, evaluator version, config hash, status, exact selection and runtime identity, hardware profile, requested/resolved settings, workload, warm-up observations, limitations and raw file references. Version the GUI run record separately. |
| `samples[]` | One row per attempted test/repetition or request, with ID, process/endpoint identity, phase, input and generated counts, cached tokens if exposed, queue/cache conditions, elapsed time, timing source, finish reason and outcome. Store warm-ups outside timed summaries. Link per-request stream events if collected. |
| `summary[]` | Group by mode, test, depth, concurrency and cache policy. Include unit, count attempted/completed, raw-sample references, statistic and variability. Nullable metrics carry an unavailable reason. Optional fields include thermals, power and separately attributed memory. Keep client measurements, backend reports and estimates distinguishable. |

Use the [fit tool's](../../../src/model_cleaver/tools/benchmarks/load_fit_evaluator.py) exit conventions: 0 completed report, 2 invalid config, 3 runtime/collection failure, 4 write failure, 5 written report missing an explicitly required criterion, and proposed 130 cancelled. A slow but valid measurement succeeds unless the caller specified a threshold. Make terminal summary the default; `--json` yields only final JSON on stdout. Offer JSON Lines progress on stderr with run ID, sequence, phase, completed and total. Save normalized config, event log, raw backend output and atomically replaced result under one unique run directory. On cancellation stop the owned child or close the request, checkpoint finished samples, bound shutdown, and leave externally managed services running. Failure to confirm server-side request cancellation remains visible.

## Metrics and fair workload

| Measurement | Definition and limits |
| --- | --- |
| Prefill, tokens/s | Actual newly evaluated input tokens divided by backend prompt-evaluation seconds. Record logical input, cached prefix and processed count when known. For synthetic pp use the backend's sample definition. A cached prompt with unknown evaluated count has no comparable uncached pp rate. |
| Decode, tokens/s | Backend-reported generation count divided by its generation duration; retain its accounting convention for the first sampled token. Separate tg128 at depth zero from decode following 7K tokens. Report per-repeat rates and source durations; across requests, distinguish mean request rates from total tokens divided by total active time. |
| Client latency, ms | Monotonic request submission to first generated content (TTFT), first visible answer content, and final complete response (end-to-end). Exclude headers, role-only events and keepalives from content timestamps. Record reasoning channel separately. Non-streamed responses yield end-to-end only. Validated usable-answer latency additionally needs a task validator; a first answer fragment alone cannot establish validity. |
| Inter-token or chunk delay, ms | Use adjacent token arrival timestamps only with reliable token boundaries. Report event gaps as inter-chunk delay when a stream may group tokens. With one output event there is no interval sample. Retain early-stop, no-content and timeout outcomes. |
| Concurrent performance | Aggregate completed output tokens divided by wall time from first dispatch through final completion, plus per-request TTFT, latency, success, offered load and queue policy. Disclose treatment of failed-request tokens. Keep concurrent throughput separate from single-request decode. |

Prefer per-request timing fields from the exact backend build. An Ollama adapter can retain `prompt_eval_count`/`prompt_eval_duration` and `eval_count`/`eval_duration`, converting nanoseconds to seconds. For llama.cpp, retain documented response timings when actually present. Missing/zero duration yields unavailable. If only cumulative counters exist, difference count and matching duration over an isolated interval, checking process identity, reset and exclusivity. With intervening clients, changing workers or mismatched scopes, report interval-wide throughput only if interpretable; leave request attribution unavailable. Wall time remains directly measurable. These are documented adapter candidates requiring validation against the installed version. [Ollama generation API](https://docs.ollama.com/api/generate) · [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)

1. Capture model and binary digests/build, driver, CPU threads, ordered physical GPUs, visibility-to-UUID mapping, actual offload, cache types, batch/ubatch, context per slot, free memory and concurrent load. Distinguish read settings from user requests. Pin test data and chat template. Report temperature/clocks/throttle evidence only when observable.
2. Screen with separate pp512 and tg128, one slot, recorded backend warm-up and three timed repetitions as in the local study. Store all samples, median, range and count; retain original mean/SD for historical comparison. Make initialization/load time its own phase. A cold service request and a warm microbenchmark answer different questions.
3. For server trials, send an excluded warm-up, then use unique prefixes for a fresh-cache profile and a fixed shared prefix for a separate reuse profile. Verify cache hits when exposed. Test actual post-template inputs near 512, 2K and 7K at 8K slot capacity with output space reserved. Record requested and actual output counts, EOS, cap and truncation. Retain naturally stopped user tasks separately from fixed-length throughput trials.
4. Compare paired launches in alternating order, matched settings first, followed by each model's best feasible placement under the same requirements. Repeat across launches for finalists. At higher concurrency fix request mix and arrival schedule. Publish quantiles with request count and estimator only when enough independent observations support the stated tail; three repeats justify showing the samples. Across tokenizers, use identical user text and report elapsed time, text bytes and each tokenizer's counts. Across runtimes, compare the same artifact first where possible.

## Build order, GUI and acceptance

| Phase | Dependency and work | Acceptance evidence |
| --- | --- | --- |
| 1. Offline importer and CLI — **implemented** | Import the pinned Inkling JSON and run an owned llama-bench subprocess using its supported JSON mode. Preserve raw streams and effective settings. | The checked-in fixture imports as separate prefill/decode samples; the adapter has been exercised with a fake executable. No real workload is implied by that fixture check. |
| 2. Benchmarks integration — **next** | Reuse unique AppLocalDataLocation benchmark directories, QProcess and existing console/stop handling. Write config before launch. Select the exact Models artifact and hardware UUID order. Replace widget-defined speed semantics with the same CLI readers used from a shell. | Terminal and GUI agree on the same saved result. Parse progress incrementally across line fragments. Validate exit, result kind/version, run ID, config hash and selected artifact before displaying success. Missing/malformed results retain the attempt and log. |
| 3. Endpoint adapter — **CLI implemented; hardening remains** | Use the configured already-ready loopback endpoint, verify model identity at start/end and capture request-local timings and stream events. Add more cancellation, disconnect, cached-prefix and restart coverage. | Mock streams with role-only events and grouped tokens produce correct TTFT, chunk gaps and end-to-end duration. A shared server counter never becomes a per-request decode rate. |
| 4. Depth, variability and comparisons | Add paired launches, realistic depth and concurrency profiles after each adapter can identify actual counts. Long-context and thermal-soak results need local validation. | Show pp/tg sample dots and median by depth; show latency distributions only for matching profiles. Keep timeout counts, degraded runs and unavailable metrics visible. A depth-zero result cannot satisfy a long-context requirement. |

The concise GUI report should show artifact, backend, test/depth, actual tokens, pp, tg, available latency and completion count. Expand into repetitions, warm-up, cache hits, UUIDs, effective settings, host offload, timing scopes and raw data. Save comparisons as references to immutable run IDs. Show older reports with schema/provenance labels; flag mismatched workload or hardware explicitly and forbid a paired claim if required identities are missing. Display unsupported report versions as inspectable files with a diagnostic.

## First implementation milestone — implemented

The terminal `mc-speed` importer and owned llama-bench adapter emit `model_cleaver.speed_result` schema 1. The checked-in Inkling fixture contains three prefill and three decode samples, with reported means of about 121.41 and 20.52 tok/s respectively; TTFT remains unavailable for this microbenchmark. The CLI also has a separate endpoint pilot mode, described above. These results do not imply that the standalone evaluator has been integrated into the GUI.
