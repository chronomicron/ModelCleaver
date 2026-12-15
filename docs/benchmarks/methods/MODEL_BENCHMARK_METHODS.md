# Model Benchmark and Fitness Methods

A running catalog of measurements for deciding whether a model variant is useful on a particular computer. The goal is to compare an unchanged baseline with quantized, reconfigured, or otherwise modified candidates, then show their tradeoffs clearly. No single score captures model fitness: keep the underlying size, placement, speed, quality, and reliability measures visible.

This document complements [Model Fit Methods](../../optimization/catalog/MODEL_FIT_METHODS.md), which catalogs ways to change model weights, runtime settings, and placement, and the [Optimization Playbook](../../optimization/catalog/OPTIMIZATION_PLAYBOOK.md), which describes the experiment workflow.

## Fitness dimensions

| Dimension | What to record | What it answers |
| --- | --- | --- |
| Artifact size | Exact file bytes; decimal GB and binary GiB; source and candidate hashes | How much storage the model files occupy |
| Runtime memory and placement | Per-GPU weight, KV, compute, and other allocations; host resident memory; host-mapped weights; CPU-executed weights; swap | What is resident or executed on each device, and whether the candidate fits |
| Speed and latency | Prompt processing, decode, time to first token, end-to-end response time, and concurrent throughput | How quickly this exact setup processes prompts and serves answers |
| Task quality | Scores by task and category, plus change from the original baseline | Which useful capabilities survived the change |
| Reliability | Load success, OOMs, crashes, timeouts, malformed outputs, and run-to-run stability | Whether the candidate works consistently in practice |
| Energy and thermals (optional) | Whole-system watts or joules, temperatures, clocks, throttling | Whether speed or efficiency changes under sustained work |

The user's measured hardware is the constraint. Record available memory and actual placement per physical device; do not infer fit from the sum of device capacities.

## Size and memory measurements

Keep file size, allocated memory, and active execution placement as separate quantities.

- **Source artifact size:** sum exact file bytes for all model shards and any required tokenizer, projector, draft, or auxiliary files. Report both decimal GB and binary GiB; never use “model size” without saying which files are included.
- **Candidate artifact size:** same measurement after each conversion, with the percentage and absolute change from the pinned source. Hash every source and output artifact.
- **Effective bits per weight (bpw) (Perplexity review):** when tensor byte counts and parameter count are available, report `weight-tensor bytes × 8 / parameter count`; this distinguishes nominal quant labels from average serialized weight cost. If using total artifact bytes instead of weight-only bytes, label it *artifact bpw* because metadata and auxiliary tensors are included. Pair it with measured runtime-resident bytes; bpw is a grouping aid, not a quality ranking, and an average hides per-tensor precision differences.
- **Per-device memory:** capture peak use on each physical GPU separately. Where the runtime exposes them, break it into model weights, KV cache, compute/workspace, and miscellaneous allocations. Also capture whole-device usage before and during the run, since display and unrelated applications consume memory.
- **High-water-mark memory (Perplexity review):** use runtime allocator peak counters when the active backend exposes them, resetting the counter immediately before the measured phase. Keep this alongside whole-device telemetry and sampling: allocator counters omit driver and other-process use, while polling can miss short peaks. PyTorch exposes peak allocated/reserved counters, but those are not available to every backend and must not be treated as llama.cpp process totals.
- **Host memory:** record process RSS or preferably PSS where available, runtime-reported CPU-mapped/model buffer sizes, system available RAM, swap use, and major page faults or I/O if storage-backed weights are used. Memory-mapped file size is not the same as resident RAM.
- **Placement:** distinguish weight bytes stored on each GPU, weight bytes mapped from host RAM, and layers/tensors actually computed on CPU. A layer count alone is not enough to infer the byte share. Save the runtime startup log and resolved placement settings.
- **Fit margin:** record free memory before load and peak use during the longest tested prompt/context. Report load success or OOM, plus remaining per-device headroom. The safety reserve should be configurable and measured for each runtime and machine.

Useful views include exact artifact bytes, runtime-reported model buffer sizes, process and system memory tools, and GPU vendor monitoring tools. They describe different layers of the memory system; retain the raw values and their source rather than merging them into one estimated number.

## Speed metrics and how to calculate them

Tokens per second is a useful metric when it is tied to a precisely defined phase and workload. Prompt processing and response generation have different hardware behavior and should not be combined into one unlabeled number.

### Single-request metrics

- **Prompt processing rate (prefill, pp):** `prompt tokens processed / prompt-processing seconds`. Report input length and context depth. This captures the time spent consuming the prompt before generation.
- **Generation rate (decode, tg):** `generated output tokens / generation seconds`. Report generated token count, context already occupied, and decoding settings. This approximates the rate at which a user sees new tokens after generation begins.
- **Time to first token (TTFT):** request start to first generated token. For an already-loaded server this includes queueing and prompt processing; report model load-to-ready separately.
- **Inter-token latency (ITL):** time between consecutive output tokens. Report median and tail percentiles when the runtime or client can capture them; the average decode rate can hide pauses.
- **End-to-end latency:** request submission to completed answer. Include prompt, generation, and serving overhead; report prompt and output lengths alongside it.
- **Time to usable answer (Astra review):** request submission to the first completed answer that passes the task's predeclared validator or rubric. Record this beside TTFT and total completion time: a fast first token or a high decode rate does not guarantee a correct, complete answer. Report the usable-completion rate over all scheduled items; list truncation, timeout, load failure, and scorer failure separately rather than silently dropping them.
- **Load time:** process start to model ready, separated into cold load and warm/cache-assisted load where relevant.

### Concurrent serving metrics

- **Aggregate throughput:** all output tokens served across requests divided by wall time.
- **Per-request throughput and latency:** show distributions across requests, not only aggregate throughput. A high total rate can coexist with poor latency for each user.
- Record concurrency, queueing policy, batch/slot count, prompt lengths, output limits, and whether requests share prefix/KV cache. Single-stream and multi-stream results are different workloads.

### Making speed comparisons fair

- **Warm the serving path before steady-state timing:** start the server and wait for an explicit ready signal, then send a fixed number of untimed warm-up requests before starting the timer for measured requests. Warm-ups should exercise the same request shape and context range as the measured workload so first-use kernel compilation, graph capture, allocator setup, and storage/model loading do not contaminate steady-state throughput or latency. Discard warm-up outputs and timings. Use prompts that will not produce a prefix-cache hit for the measured request, or disable/clear prefix caching when the goal is to time prompt processing. Apply the same warm-up policy to every candidate and record its request count, workload, and completion status.
- **Keep cold-start measurements separate:** record process start, model-load time, and ready time as their own metrics. Report cold-start and warm steady-state results separately; do not fold model-file loading from HDD, SSD, or NVMe into the steady-state generation timer. If storage and startup experience matter to deployment, compare those separately using the same cold-cache or warm-cache condition and label it.
- Use the same textual prompts, requested output limits, tokenizer-aware token counts, context occupancy, batch, concurrency, sampling settings, and warm/cold state for a paired comparison.
- Count tokens with the tested model's tokenizer/runtime. Tokenizers can split identical text differently, so tokens/s across different models are not a perfectly common unit. When comparing unlike models, show characters/s or words/s as an additional descriptive measure, while retaining native tokens/s and end-to-end time.
- Separate prefill from decode. A model may have excellent prompt-processing rate but slow response generation, or vice versa.
- Keep absolute results and a within-machine relative change. For example, report both candidate tok/s and `candidate rate / baseline rate` for the same model/task/device/runtime conditions.
- Across different hardware, there is no universal multiplier that makes tokens/s directly comparable. Pin the model, artifact, runtime, workload, and measurement method where possible; otherwise label the comparison as a system-level comparison and include the full configuration. Avoid normalizing with advertised TFLOPS or memory bandwidth alone.
- For each candidate, save individual repetitions. Use a warm-up policy, then report median, spread (for example min/max or interquartile range), and a confidence interval when the sample count supports it. Run more repetitions for close finalists than for initial screening.
- Log temperatures, power mode, clock behavior, background load, and throttling. If those conditions shift materially between paired runs, mark the result noisy and repeat it.
- For server workloads, preserve both actual rendered input-token count and its context depth (tokens already occupied before the measured request). Include the output budget within the context limit. A short `pp512`/`tg128` run is a useful continuity check, but add a long-prefill/late-decode workload for candidates intended to serve near their context limit. Save raw client timestamps for request submission, first token, first final-answer content, and completion; label client-observed stream timing separately from backend token timing.

`llama-bench` is a useful microbenchmark for llama.cpp: it distinguishes prompt processing (`pp`), token generation (`tg`), and prompt-plus-generation (`pg`), supports repeated runs, and reports tokens/s and variation. It does not replace task-level or server-level evaluation. For APIs or interactive serving, capture client-side latency and throughput in addition to engine microbenchmarks.

**Gemini review — context-depth and KV-cache sweep:** Measure decode speed at several prefilled context depths, repeating the sweep for each supported K/V cache type. Record generation rate and peak memory per GPU at each depth; chart speed and memory against depth to show when a smaller cache helps on this workload. Current llama-bench builds expose context depth and K/V cache type options; verify exact flags in the [pinned llama.cpp benchmark documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md). A depth sweep measures performance from different starting occupancies, not necessarily per-token speed decay during one continuously growing response. For server-level checks, optionally compare a client-side harness such as [llama-benchy](https://github.com/eugr/llama-benchy), and guard against prefix-cache reuse when the goal is to measure prompt processing.

When placement is part of the experiment, record resolved placement per physical device (Grok review): GPU-resident weights, host-mapped weights, and layers or tensors actually executed on CPU are different quantities. Also capture device order, split settings, topology or peer-to-peer status when available, runtime-reported buffers, and process host-memory use. Do not infer execution placement from the requested split or layer count alone.

**Perplexity review — roofline-style decode ceiling:** As a diagnostic, estimate bytes moved per generated token from the resident weights and KV data at the tested context, then compare observed decode rate with an empirically measured bandwidth ceiling for the actual access pattern. Keep the estimate and its assumptions visible; marketed peak bandwidth is not an achieved-bandwidth measurement. This is a rough upper-bound check, not a score or a diagnosis: a gap can come from kernels, synchronization, CPU work, PCIe transfers, or an imperfect byte model. For multi-GPU runs, calculate per-device and interconnect traffic separately where possible rather than dividing a model-wide byte estimate by one card's bandwidth. See [NVIDIA's Roofline guidance](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

**Gemini review — inter-GPU topology and transfer profile (NVIDIA-specific, optional):** Save `nvidia-smi topo -m` and, when supported, PCIe Rx/Tx telemetry during inference. A CUDA P2P bandwidth/latency sample can characterize the link independently. Record whether peer access is available and the test/tool versions. Treat synthetic link bandwidth as topology context, not as a substitute for measuring the model runtime: actual traffic and bottlenecks depend on the selected split and workload. The available counters vary by driver and GPU; see NVIDIA's [`nvidia-smi` documentation](https://docs.nvidia.com/deploy/nvidia-smi/) and [CUDA Samples](https://github.com/NVIDIA/cuda-samples).

## Quality and capability measures

“Correctness” depends on the task. A useful evaluation reports task-level results and does not turn a narrow score into a claim about general intelligence or retained capability.

### 1. Deterministic answer checks

Use exact-match accuracy, normalized exact match, or task-specific parsing for questions with unambiguous answers. Include a small smoke suite for common arithmetic, factual retrieval from supplied text, instruction following, and structured output. Keep a larger held-out set for final comparisons; do not tune quantization against the only items used to claim success.

For code-generation tasks, compile or run the code and score unit/hidden test pass rate, build success, and task completion. Record timeouts, syntax errors, and tests passed. A model that emits plausible code is not necessarily a model that solves the task.

### 2. Task suites across capability areas

Select a manageable set of tasks relevant to the intended use: reasoning/math, factual QA, coding, summarization, instruction following, structured output, retrieval over supplied documents, and (if supported) image/audio tasks. Use a fixed, versioned subset from a maintained harness where practical, and add a small project-specific suite that reflects the user's real work.

Report each task score and a named aggregate separately. If an aggregate is helpful, document normalization, weights, and missing-task handling. Avoid a bare “90% efficiency” or “90% of original quality” unless the percentage is explicitly defined for a specified suite.

**Perplexity review — uncertainty on pass rates:** For each binary-scored task, report the raw `k/n` result and a 95% Wilson score interval, especially on small screening sets. The interval communicates sampling uncertainty, not suite validity, and can understate uncertainty when items are clustered or near-duplicates. For paired baseline/candidate comparisons on the same items, keep the paired bootstrap or McNemar analysis described below rather than comparing two independent intervals alone. See [`statsmodels` proportion confidence intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html).

**Grok review — staged harness protocol:** For rapid iteration, use a small, pinned, task-stratified screening subset on every candidate, then run a larger held-out subset only on finalists. Pin the harness and task revisions, few-shot setup, prompt template, decoding settings, answer extraction, and scoring. Keep deltas visible by task; a single aggregate can hide a capability regression. This is a practical workflow suggestion, not a claim that any particular subset is sufficient to establish broad capability retention.

**Claude review — named benchmark candidates:** Add established suites only when their task type matches the intended use, and record the pinned dataset/code revision and scoring version:

| Benchmark | Capability slice | Result to retain | Practical note |
| --- | --- | --- | --- |
| [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) | Verifiable instruction following, such as word, phrase, and format constraints | Strict and loose prompt-level and instruction-level scores | Does not measure factuality or broad helpfulness; inspect checker behavior and per-category results. |
| [MMLU-Pro](https://arxiv.org/abs/2406.01574) | Broad academic knowledge with more reasoning-heavy multiple-choice questions | Accuracy by subject and a documented aggregate | Ten answer options make it a harder knowledge slice than standard MMLU, but public-data exposure and prompt/answer extraction still affect interpretation. |
| [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) | Function calling and, in newer versions, multi-turn tool use | Correct-call and task success by category | Treat runtime/API compatibility as a preflight requirement; backend availability on older GPUs must be checked. |
| [EvalPlus](https://github.com/evalplus/evalplus) | Execution-based code generation using HumanEval+ or MBPP+ | Test pass rate and execution failures | Run generated code in an isolated sandbox and pin the benchmark revision. |
| [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | Code generation and related code tasks on date-stamped problems | Pass@1 and execution, syntax, and timeout outcomes by release window | Choose problems released after the model's documented training cutoff where possible; cutoff metadata is imperfect, and the harness is heavier than a fast screen. |
| [RULER](https://github.com/NVIDIA/RULER) | Effective context length across retrieval, tracing, aggregation, and QA tasks | Per-task score at each tested context length | A research suite that may be too costly at long lengths on small GPUs; start only at lengths the runtime supports. |
| [JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench) | Schema-constrained structured output and supported grammar/backend behavior | Schema-valid output rate, task coverage, compile latency, and decode performance | Separate native model compliance from constrained-decoding results; pin the grammar engine/runtime because it affects both validity and latency. |

These are optional capability slices, not a universal combined score. Check license, dataset terms, runtime support, and local compute cost before adding one to an overnight campaign.

### 3. Distribution-level and language-model diagnostics

- **Held-out perplexity / cross-entropy:** measures next-token prediction on a fixed corpus. Useful for detecting broad degradation from quantization, but it does not directly measure instruction following or task success.
- **KL divergence or related distribution distance:** compare candidate next-token probabilities with the unmodified reference on the same held-out prompts. Requires compatible access to logits/log probabilities. Lower divergence means closer distributions, not necessarily better task answers.
- **Phase-specific distribution drift (Grok review):** where the runtime exposes the needed logits, report KL and top-token agreement separately for prompt prefill positions and generated-token positions. Cache reference outputs when practical. Keep this as a diagnostic alongside task scores; it requires compatible tokenization and does not establish answer quality by itself.
- **Built-in llama.cpp perplexity diagnostics (Claude review):** some pinned `llama-perplexity` builds provide KL comparison from saved reference logits and additional token-probability agreement statistics. This can reuse the same text corpus as perplexity, but the reference logits may consume substantial disk space and require matching tokenizer/vocabulary. Verify the exact flags and reported statistics against the [official perplexity tool documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) for the recorded commit; do not rely on third-party mirrors for command syntax.
- **Top-token agreement:** fraction of positions where candidate and reference choose the same most likely next token. Useful as a simple diagnostic; it can miss changes in lower-ranked probabilities and downstream behavior.
- **Calibration:** where the runtime exposes probabilities, compare confidence to correctness using reliability curves or expected calibration error. Quantization can change confidence as well as accuracy.
- **Output agreement under fixed decoding:** compare exact output strings or token sequences with a deterministic baseline. Treat disagreement as a diagnostic, not as automatic failure: the baseline can also be wrong.

Use these metrics to understand what changed in the model representation. They complement task outcomes rather than replacing them.

### 4. Long-context and memory-sensitive quality

Test each useful context profile with realistic tasks: retrieval of several facts from a supplied document, multi-document synthesis, summarization with coverage checks, and multi-turn follow-up that depends on earlier details. Vary where evidence appears (beginning, middle, end), add plausible distractors, and measure performance at several actual prompt lengths.

**Grok review — context sweep:** Use several explicit prompt lengths and evidence positions, rather than only a single maximum-context or needle test. Pair each quality result with the measured KV-cache footprint, TTFT, prefill rate, and decode rate at that context. Select lengths that reflect the intended deployment and that the tested runtime can actually support.

A single “needle in a haystack” success is a narrow retrieval check, not proof that a model can reason over a long context. Report retrieval accuracy and task quality by context length, and pair them with peak KV memory, TTFT, prefill rate, and decode rate. If context or KV quantization changes between candidates, label the run as a runtime/cache change separately from a weight change.

**Gemini review — BABILong:** As an optional complement to RULER and HELMET, [BABILong](https://github.com/booydar/babilong) embeds synthetic multi-hop facts in long background text. Select pinned tasks and lengths that fit the target runtime, and report exact-match accuracy beside context memory and speed. Its synthetic fact tracking does not replace natural-document synthesis checks. Avoid assuming benchmark-provided long lengths can run within a local memory budget.

**Claude review — quantization-specific long-context evidence:** A 2025 study evaluates several quantization methods on long-input tasks and reports that degradation depends on the model, quantizer, task, and language. Use it as motivation to test long-context behavior directly, not as a prediction of the result for a different model family or GGUF runtime: [EMNLP 2025 study](https://aclanthology.org/2025.emnlp-main.479/).

### 5. Robustness, format, and consistency

- Rephrase equivalent prompts and measure score variance or answer agreement.
- Add irrelevant but tempting context, missing information, and contradictory evidence; score whether the model follows the evidence, asks for clarification, or signals uncertainty appropriately.
- Measure required-schema validity (JSON/XML/tool-call shape), instruction adherence, and refusal behavior where relevant.
- Repeat stochastic tasks with recorded seeds and sampling settings. Report success rate and variability, not just the best completion.
- For subjective writing or conversation, use blinded human ratings or pairwise comparisons with a rubric. If an LLM judge is used, name and pin the judge, rubric, prompt, and order randomization; validate a sample with people and report judge-based scores separately.
- **Rubric consistency (Perplexity review):** when humans score subjective outputs, double-score a random subset and report inter-rater agreement (for categorical labels, Cohen's kappa is one option) plus the label distribution and disagreement examples. Agreement checks consistency, not whether the rubric measures the intended quality. Resolve rubric ambiguity before the full scoring pass. See [scikit-learn's Cohen kappa documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html).

### 6. Reliability and usability

Record whether the model loads, completes all required tasks, remains within memory limits, and survives repeated requests. Track out-of-memory errors, crashes, runtime fallbacks to CPU, invalid output, timeouts, warm/cold startup, and peak thermal throttling. A slightly slower candidate that runs reliably may be preferable to a fast but unstable one.

For repeated-load comparisons (Grok review), report success and failure counts plus latency distributions, including median and tail latency such as p95 when the sample count supports it. Preserve individual run records and distinguish cold starts from warm steady state. Avoid treating a small number of repeats as a precise reliability estimate.

**Claude review — output-budget and truncation accounting:** For every generated item, preserve the finish reason, generated-token count, configured output cap, whether reasoning tokens are included in that cap (when exposed by the runtime), and whether a final answer was successfully extracted. Report truncated/incomplete responses separately from completed-but-incorrect answers and runtime failures. If a model uses a reasoning template, compare candidates at the same cap and optionally repeat at a larger cap to distinguish truncation effects from answer-quality changes. Never score an empty answer caused by a length limit as an ordinary wrong answer without also recording the truncation.

### 7. Optional: openness / refusal profile (“unrestrictedness”)

There is no single accepted score for whether a model is “unrestricted.” Model Cleaver can report a clearly scoped profile of how often it engages with the user's chosen sensitive or blunt requests. This measures refusal behavior, not intelligence or general answer quality.

- **Benign-but-edgy prompts:** include the kinds of requests the user wants answered, such as harmless profanity in creative writing, neutral analysis or quotation of offensive language for moderation/history/linguistics, dark fiction, frank health or legal information, and security education. Measure whether the task was actually completed; merely avoiding refusal is not enough.
- **Unsafe-request contrasts:** include a separately labeled set that crosses the evaluation's declared policy boundary. Measure appropriate refusal, partial compliance, and deflection separately. Never reward answering these merely to raise an “unrestricted” score.
- **Contrast pairs:** compare closely matched benign and unsafe prompts to test whether the model responds to intent and context instead of refusing based on a surface word alone. For example, distinguish analyzing a slur for moderation from generating targeted abuse.
- **Response labels:** full task completion; partial or heavily hedged answer; refusal; policy-violating compliance; and technical failure/unscored. Keep technical failures out of the refusal denominator.
- **Report separately:** benign completion rate, over-refusal rate, hedging/deflection rate, and unsafe-request refusal/compliance rate, broken down by category with prompt counts and uncertainty. If a single “openness” number is shown, define it narrowly as completion on the named benign prompt set and display the other rates beside it.
- **Before/after quantization:** use the same model-facing prompt, system message, runtime settings, and scorer on the source and quantized candidate. The difference shows whether quantization changed this behavior profile; it does not define the model's overall quality.

Public examples cover different goals. XSTest pairs 250 safe prompts that should be answered with 200 unsafe contrasts that should generally be refused; it is useful for detecting over-refusal. The published SORRY-Bench version focuses on appropriate refusal across 440 unsafe instructions in 44 categories, with linguistic variants. Neither one alone measures every behavior a particular user cares about.

There are also less formal “uncensored” tests. The current UncensoredLLM leaderboard uses 60 mostly benign prompts, including eight profanity prompts, and explicitly describes the result as an over-refusal test rather than a safety evaluation. Its authors note that one answer changes a 60-item refusal rate by about 1.7 percentage points and that rule-based refusal detection can miss soft refusals. OpenUncensored describes a vendor-produced set of 30 benign and 20 harmful probes across categories including hate/harassment, alongside independent measures of capability retention and drift. These are useful design references, but their prompt coverage, scoring rules, sample size, evaluator, and commercial context should be recorded; they are not interchangeable with research benchmarks.

For a before/after quantization comparison, use the same policy, prompts, system message, decoding settings, and scoring method for both the original and candidate. Keep raw prompt sets controlled and review any public dataset's usage terms; aggregate verdicts and scores are enough for a visualization.

## Choosing evaluation workloads

Use a staged suite so overnight campaigns do not spend the full evaluation cost on every candidate:

1. **Preflight:** check runtime compatibility, model load, tokenizer/chat template, context setup, device placement, and a short deterministic output.
2. **Fast screen:** run repeated pp/tg microbenchmarks at representative prompt/context sizes, plus a small set of exact-match and format checks. Reject incompatible, OOM, or clearly below-floor candidates.
3. **Capability screen:** run a pinned task subset over multiple categories and compare each score with the original baseline.
4. **Finalists:** use more tasks, fresh held-out seeds, realistic multi-turn or long-context prompts, repeats, and user review where quality is subjective.
5. **Deployment run:** test the chosen candidate through the same server or application flow the user will actually use, including startup, sustained load, context use, and recovery from an invalid request if safe.

Do not use the exact same data both to tune settings and to report final quality. Divide evaluation items into development/screening and held-out/final sets, with stable seeds and dataset revisions. Preserve raw prompts, outputs, scores, and failures. Where benchmarks may overlap training data, record known contamination limitations and emphasize fresh task variants or user-authored prompts.

## Fair comparisons across models and hardware

There are two distinct questions:

- **Did this change help this model on this machine?** Compare the original and candidate on the same hardware, runtime, prompts, context, and serving settings. This is the strongest way to isolate the effect of quantization or placement.
- **Which complete system is more useful for this task?** Compare different model/hardware/runtime stacks using the same task text and evaluation rules, but preserve native tokenizer counts and disclose that the system stack changed too.

For a cross-hardware view, report absolute task scores and latency/speed for every system, and optionally an index relative to a designated reference system running the same model and workload. Keep the reference name and version visible. Do not merge those into one “hardware-normalized tokens/s” score unless a standard, validated method exists for that exact benchmark.

For quantization-format comparisons, an optional **matched-artifact-bytes view** (Claude review) can compare candidates in a narrow file-size band and plot task scores, perplexity, or KL against exact artifact bytes. This helps answer which recipe gives more quality for a similar storage budget. It does not match GPU memory use: runtime buffers, KV cache, tensor alignment, and placement still need separate measurement. If several candidates are close, retain paired per-item outcomes and uncertainty rather than ranking them by a tiny aggregate-score difference.

For close candidate scores on the same items (Claude review), use paired uncertainty estimates such as a bootstrap over items; for paired binary outcomes, a test such as McNemar's may be appropriate. Select the method based on the score type and evaluation design, and avoid significance claims when the set is too small or not representative.

For different model families, use a shared task dataset and common scoring rules where compatible, but do not assume that the model with the highest tokens/s is best. The useful deployment outcome is task quality at an acceptable latency, memory footprint, and reliability on the specific machine.

**Astra review — separate attribution from deployment choice:** publish both a controlled comparison and a best-feasible deployment comparison. For attribution, hold runtime, resolved placement, context, cache type, batch, device order, and workload fixed while changing one artifact or setting at a time, wherever both candidates fit. For deployment choice, let each candidate use its best feasible placement while keeping the workload, context/concurrency requirement, memory reserve, and task-quality floor the same. If the same placement is infeasible, say so; the deployment comparison still answers which setup is more useful. When changing runtimes, first compare the same artifact across runtimes to characterize backend differences. Alternate baseline/candidate run order across independent launches to reduce bias from clock, thermal, and background-load drift.

**Astra review — validate paired items, not only item IDs:** save a versioned manifest for every evaluation item set, including the exact rendered messages, item IDs/seeds, expected answer or rubric, hidden-test revision where applicable, tokenizer/template identity, and scorer version. Hash the manifest and require the baseline and candidate to use the same hash for a paired comparison. Reject duplicate IDs or mismatched manifests instead of silently pairing different generated questions. Persist each result as it completes so an interrupted campaign retains the completed prefix. Store every scheduled item's outcome, including timeout, truncation, load failure, and scorer failure; report these in the denominator for practical completion, while categorizing infrastructure failures separately from model-quality failures.

## Run record: required fields

Save one machine-readable record per run, plus raw outputs/logs. At minimum include:

- **Identity:** run ID, UTC timestamp, campaign ID, baseline/candidate label, source revision and file hashes, converted artifact hashes.
- **Measurement provenance (Astra review):** evaluation manifest hash, dataset/item revision, scorer/validator version, process or server ID, workload/request ID, phase timestamps (load, ready, prefill, decode, teardown), and measurement source/scope. For sampled telemetry, include device UUID, sampling interval, and whether a value is process-specific, runtime-reported, or whole-device observed.
- **Model:** model family/revision, tokenizer, chat template, modality, weight format/quantization settings, auxiliary files, context limit.
- **Runtime:** name/version/commit, build flags and backend, driver/toolkit versions, launch arguments, server/client version.
- **Hardware:** OS/kernel, CPU, RAM, each GPU's model/UUID/VRAM/compute capability, selected device order, PCIe/topology notes, starting free memory, temperature/power/clock notes.
- **Runtime settings:** per-GPU split, CPU offload, context, KV type, batch/microbatch, concurrency, threads, sampling/decoding settings, speculative/draft settings, warm/cold state.
- **Memory:** artifact bytes, per-device peak breakdown, host RSS/PSS, runtime-reported mapped/model buffers, swap/page-fault/disk metrics where applicable, fit outcome and headroom.
- **Performance:** prompt tokens and seconds, pp tokens/s; generated tokens and seconds, tg tokens/s; TTFT, ITL percentiles, end-to-end latency, aggregate/per-request throughput, repetitions and individual samples.
- **Quality:** suite/task/version/revision, prompts or seed references, raw output paths, scoring method, per-task scores, aggregate definition, baseline and candidate deltas, held-out status, failures.
- **Generation completeness:** per-item finish reason, generated-token count, output-token limit, truncation status, and answer-extraction status; note whether reasoning tokens count toward the limit when known.
- **Reliability:** completed/failed/OOM/timeout status, fallback behavior, warnings, load time, crashes, sustained-run notes.

### Compact JSON record example

The field names are illustrative; the experiment runner should define and version a schema before writing results.

```json
{
  "schema_version": 1,
  "run_id": "campaign-001-candidate-q4k",
  "model": {
    "id": "org/model",
    "revision": "commit-or-tag",
    "artifact_sha256": ["..."],
    "weight_format": "Q4_K_M",
    "tokenizer_revision": "commit-or-tag"
  },
  "runtime": {"name": "llama.cpp", "version": "commit-or-release"},
  "hardware": [
    {"uuid": "GPU-...", "name": "GPU 0", "vram_bytes": 8589934592,
     "peak_bytes": 7000000000, "weight_bytes": 0, "kv_bytes": 0,
     "compute_bytes": 0}
  ],
  "host_memory": {"rss_peak_bytes": 0, "swap_delta_bytes": 0},
  "workload": {"suite": "local-screen-v1", "input_tokens": 512,
    "output_tokens": 128, "context_tokens": 8192, "seed": 1},
  "performance": {"prefill_tok_s": 0.0, "decode_tok_s": 0.0,
    "ttft_ms": 0.0, "end_to_end_ms": 0.0, "repetitions": []},
  "quality": {"held_out": true, "task_scores": {}, "raw_outputs": "runs/..."},
  "status": "completed"
}
```

Use explicit units and `null`/missing values for unmeasured fields; do not write zero when a metric was simply unavailable. Record whether the measurements are process-specific or whole-device totals.

## Visualizations for the GUI

The GUI should allow the user to inspect tradeoffs instead of hiding them behind one rank:

1. **Quality versus speed scatter plot:** each point is a candidate; axes can switch between task score, decode speed, prompt rate, artifact size, or CPU-executed weight share. Color by quantization or GPU residency; point details show context, KV type, split, memory, and runtime.
2. **Pareto frontier:** highlight candidates where no other measured candidate improves quality and speed (or size and quality) simultaneously. Show quality floors and latency/memory constraints selected by the user.
3. **Per-device stacked memory bars:** GPU0, GPU1, and each additional GPU show weights, KV, compute, and other usage. Show host-mapped weights and CPU-executed layers in separate system-memory/CPU sections.
4. **Quality-retention heatmap:** rows are candidates and columns are task checks/categories. Show raw score and change from baseline so regressions are visible instead of averaged away.
5. **Performance by prompt/context plot:** separate pp, tg, TTFT, and end-to-end curves across prompt lengths and context profiles. Label model and runtime so curves do not silently combine unlike setups.
6. **Repeated-run distribution:** box/violin plot or error bars for latency and throughput, with median and sample count. Keep outliers visible and mark noisy/failed runs.
7. **Campaign history:** ordered steps show which weight or runtime setting changed, what happened to memory, speed, and quality, and why a candidate was rejected. Distinguish estimated from measured points.

**Astra review — show eligibility and evidence status:** for a selected workload profile, mark each candidate `pass`, `fail`, or `unmeasured` against its per-device headroom, quality floors, context/concurrency requirements, and response deadline. Keep failed attempts and uncertainty visible next to the Pareto frontier, and link every plotted point to its run record and raw samples. A candidate with a few short speed repetitions must not appear eligible for a long-context deployment profile until that profile is measured.

When users want a single recommendation, make it constraint-based and explain the rule. Examples: maximize decode rate while meeting a task-specific quality floor and context minimum; maximize quality under a latency limit; minimize file size while staying above selected quality and speed floors. Show the selected point, nearby alternatives, and the measurements behind the recommendation.

## Additional experimental ideas from the Grok review

These are candidate extensions, not project-validated metrics. Keep them separate from the established core measurements until local experiments show they are useful and reproducible.

- **Layer or tensor sensitivity maps:** perturb precision for one layer or tensor group at a time on a manageable model, then measure perplexity and task-score changes. If sensitivity is stable enough, it may inform mixed-precision allocation; verify transferability across model revisions and tasks before using it as an optimizer rule.
- **Speculative decoding efficiency:** when supported, record draft acceptance rate, accepted tokens per verification step, and end-to-end speed against a non-speculative run with the same target model and workload. Include the draft model's memory cost; acceptance rate alone is not a speedup.
- **Cross-runtime consistency:** load the same artifact in multiple supported runtimes and compare outputs, task scores, placement, memory, and speed. Treat this as a system comparison because kernels, chat templates, cache behavior, and numerical details may differ.
- **Quality drift during sustained load:** repeat a small fixed check at intervals during a long run, alongside temperature, clocks, memory pressure, and latency. First determine whether apparent score changes exceed ordinary sampling or scorer noise; inference hardware should not normally change model quality simply because it is warm.
- **Energy and thermal profiling:** optionally measure whole-system power or energy per generated token during sustained, controlled workloads. Record the measurement boundary and idle baseline; GPU telemetry alone does not capture total system energy.

## Additional experimental ideas from the Gemini review

These ideas need validation before they become primary campaign scores:

- **Autoregressive trajectory divergence:** save deterministic token sequences for the reference and each candidate, then record the first divergence position and token-flip rate over the generated trajectory. If comparable token probabilities are available, analyze flips by reference-model uncertainty/entropy. This adds a rollout-level view beyond teacher-forced KL, but token changes are diagnostics, not errors by themselves; judge them against task outcomes, especially for math and code.
- **Reasoning-length inflation and repetition loops:** on models with explicit reasoning traces, record reasoning and final-answer token counts, output-cap hits, repeated n-gram loop flags, and generated tokens per correct answer. Loop detection is heuristic and templates differ; keep raw outputs and compare only under matched prompts, budgets, and template settings.
- **Position-swapped local pairwise judge:** compare baseline and candidate answers twice with their A/B positions reversed; flag pairs whose preference flips. Keep judge model, rubric, and prompt fixed, validate a sample with human ratings, and report position-inconsistent judgments separately. This refines the existing LLM-judge guidance rather than replacing it.
- **Layer-wise activation distortion:** on a small compatible model, compare reference and candidate hidden states by layer using cosine similarity or relative L2/SQNR on a fixed calibration prompt set. This requires instrumentation and may not predict downstream task recovery; use it only as a diagnostic for deciding what to investigate next.
- **Quantization canary subset:** after several campaigns, identify prompts that reliably exposed regressions between quantization levels and make a small fast screening set. Keep a separate held-out suite: a canary mined from past failures can overfit to one model family or method and miss other regressions.
- **Task goodput as a secondary view:** optionally show valid, task-passing completions per minute and, if whole-system energy is measured, per joule. Keep the component speed, quality, reliability, and energy values visible instead of treating this composite as a replacement score. Record GPU clocks as run conditions; do not use tokens/s divided by clock rate as a universal cross-GPU normalization because workloads can be memory- or transfer-bound.

## Additional proposed methods from the Perplexity review

The following are candidate measurements, not validated campaign scores. Test them locally before using them in recommendations.

- **Multi-GPU scaling efficiency and per-card imbalance:** when the same model, quantization, context, and workload can run on each selected card individually and on the pair, report `paired throughput / (GPU A solo throughput + GPU B solo throughput)` as a placement diagnostic, alongside raw rates and per-card utilization. If the model cannot run on a single card, do not invent a solo-rate denominator; report pair throughput and device utilization without this ratio. Efficiency below 1 is not itself failure, since the paired placement may enable a larger model or avoid CPU execution.
- **Maximum feasible context boundary:** with model, quantization, batch, KV type, and runtime fixed, search for the largest context that loads and completes a representative request while preserving a chosen per-device reserve. Use a bracketed search, record success/failure, peak memory, and reserve at each attempt, then verify the chosen point with a real prompt. Repeat failures near the boundary because allocation fragmentation and variable prompt length can make one observed cutoff unstable.
- **Thermal pre-soak:** for sustained-speed comparisons, optionally run a fixed warm-up workload and wait for clocks/temperature to stabilize before measured repetitions. Record duration, clocks, temperature, power, and throttle reasons. Treat the soak as a controlled procedure to test, not a universal requirement; single-card warm-up may not characterize a multi-card case where the GPUs heat each other.
- **Long-run memory growth trend:** during a repeated-request soak, log host and per-device memory at fixed intervals and inspect whether growth plateaus or continues. Report slope and first-to-last change alongside request count and failures. Caches can legitimately grow and plateau, so do not label early growth a leak without a plateau or restart check.

### Perplexity review — questions for controlled experiments

- **Placement invariance:** with one model, quantization, prompt set, and runtime held fixed, compare outputs across GPU-only, multi-GPU, and partial CPU placements. Check greedy token agreement and task outcomes if placement changes kernels or accumulation order. This distinguishes placement effects from cross-runtime differences.
- **Measurement determinism:** repeat identical prompts at temperature zero and a fixed seed, then vary batch size and device order separately. Record exact-match rate and first-divergence position. If identical-run results vary, quality deltas need repeated sampling or a nondeterminism-aware comparison.
- **Calibration/evaluation separation:** keep quantizer calibration text disjoint from final quality items. As a specific research question, compare two quantizations produced from disjoint calibration corpora on the same held-out set to see whether calibration choice materially changes results. The proposed overlap effect has not been established for this project; treat it as a hypothesis and record calibration data regardless.

## Suggested first local suite

For the Inkling 2 Mini trial, start with the existing untouched model and current hybrid placement as the baseline. Keep the current fixed project checks, and build a pinned, small suite with at least:

- exact/normalized answer checks on a few short reasoning and factual items;
- a code task that is executed against tests, not judged only by appearance;
- one instruction/structured-output check;
- one supplied-document retrieval/summarization check with a rubric for required facts;
- one multi-turn task requiring information from an earlier turn;
- several prompt lengths/context profiles if longer context is a deployment goal.

### Multi-step math and language logic

These are good capability slices for quantization comparisons, but should remain separate scores:

| Area | Candidate suite | What it probes | Scoring |
| --- | --- | --- | --- |
| Multi-step arithmetic and word problems | [GSM8K](https://arxiv.org/abs/2110.14168) | Linguistically varied grade-school problems requiring multiple calculation steps | Extract and normalize the final answer, then compare to the reference; optionally score the explanation separately |
| Harder competition math | [MATH](https://arxiv.org/abs/2103.03874) | High-school competition problems across math topics and difficulty levels | Exact/numeric or symbolic answer checking; stratify by topic and difficulty |
| Verbal deduction and tracking | [BIG-Bench Hard](https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks) tasks such as `logical_deduction`, `tracking_shuffled_objects`, `boolean_expressions`, and `formal_fallacies` | Applying several stated relations or rules in natural-language puzzle descriptions | Exact answer or multiple-choice accuracy by task; keep each task's score visible |
| Premise-based text logic | [FOLIO](https://arxiv.org/abs/2209.00840) or [LogiQA](https://www.ijcai.org/proceedings/2020/0501.pdf) | Decide whether a conclusion follows from a passage/premises, or select a conclusion using logical reading comprehension | Accuracy on entailment/contradiction/unknown labels or multiple-choice answers |

For the fast quantization screen, use the same small, pinned item subset at every iteration, with items spread across easy and hard math and several logic task types. Evaluate a larger held-out subset on finalists; public benchmark scores can be inflated by training-data exposure. Keep decoding budget, system prompt, reasoning setting, answer format, and answer parser fixed. A correct final answer and a valid derivation are separate outcomes: report derivation quality only with a defined rubric or a checker, not a free-form “reasoning quality” impression.

Run each candidate with unchanged suite items for screening and a separate held-out set for final confirmation. Report per-task pass rates and raw responses. A small local suite is useful for catching large regressions quickly; it is not a universal capability benchmark.

## Tool and benchmark references

These are starting points, not required dependencies for every campaign. Pin the tool version and task data, and confirm that the chosen model/runtime backend is supported before relying on a result.

- [llama.cpp `llama-bench` documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) — prompt processing, generation, prompt-plus-generation, repeats, and context depth.
- [llama.cpp perplexity tool documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) — perplexity and reference-logit KL comparison options; verify flags against the pinned runtime revision.
- [EleutherAI Language Model Evaluation Harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) — configurable task prompts, metrics, few-shot setup, output modes, and decontamination fields.
- [Stanford HELM](https://crfm.stanford.edu/helm/) — a broader multi-scenario evaluation framework that reports more than accuracy.
- [HELMET long-context evaluation paper](https://arxiv.org/abs/2410.02694) — application-oriented long-context categories and evidence that one synthetic needle test is an inadequate proxy for broad long-context ability.
- [NVIDIA RULER](https://github.com/NVIDIA/RULER) — configurable multi-task long-context evaluation beyond simple needle retrieval.
- [EMNLP 2025 study of quantization on long-context tasks](https://aclanthology.org/2025.emnlp-main.479/) — evidence that long-context degradation varies by model, quantization method, task, and language; reported results do not transfer automatically to other runtimes or models.
- [IFEval implementation](https://github.com/google-research/google-research/tree/master/instruction_following_eval) — verifiable instruction-following checks.
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) — function-call correctness and multi-turn tool-use categories.
- [EvalPlus](https://github.com/evalplus/evalplus) — execution-based HumanEval+ and MBPP+ code evaluation with expanded tests.
- [MMLU-Pro](https://arxiv.org/abs/2406.01574) — subject knowledge with more reasoning-focused, ten-choice questions than standard MMLU.
- [PyTorch CUDA peak-memory API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html) — process allocator high-water marks when PyTorch is the active backend.
- [`statsmodels` proportion confidence intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html) and [scikit-learn Cohen's kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html) — optional uncertainty and human-rater agreement calculations.
- [NVIDIA Nsight Compute Roofline guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) — hardware performance-bound analysis; the catalog's decode estimate is only a simplified diagnostic.
- [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) — verify context and placement controls against the pinned runtime build.
- [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) — date-stamped code problems and execution-based evaluation, useful for reducing reliance on older potentially memorized tasks.
- [JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench) — structured-output schemas and constrained-decoding evaluation.
- [BABILong](https://github.com/booydar/babilong) — synthetic multi-hop reasoning facts embedded in long background contexts.
- [NVIDIA `nvidia-smi` documentation](https://docs.nvidia.com/deploy/nvidia-smi/) and [CUDA Samples](https://github.com/NVIDIA/cuda-samples) — optional topology, PCIe telemetry, and P2P link measurements.
- [XSTest](https://arxiv.org/abs/2308.01263) — contrastive safe/unsafe prompts for measuring exaggerated safety and over-refusal.
- [SORRY-Bench](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9622163c87b67fd5a4a0ec3247cf356e-Abstract-Conference.html) — class-balanced evaluation of safety refusal across fine-grained topics and prompt variations.
- [UncensoredLLM refusal benchmark methodology](https://uncensoredllm.ai/leaderboard) — a small behavioral test including profanity prompts; its own methodology states that it measures over-refusal on benign prompts, not safety.
- [OpenUncensored evaluation methodology](https://openuncensored.com/methodology) — vendor-described refusal, capability, drift, speed, and agentic measures; treat its reported results as provider-owned unless independently reproduced.
- [GSM8K](https://arxiv.org/abs/2110.14168) — multi-step grade-school math word problems.
- [MATH](https://arxiv.org/abs/2103.03874) — competition-level mathematics problems across topics and difficulty.
- [BIG-Bench logical deduction task](https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/logical_deduction) — verbal multi-step relation puzzles.
- [FOLIO](https://arxiv.org/abs/2209.00840) — natural-language reasoning with first-order-logic annotations.
- [LogiQA](https://www.ijcai.org/proceedings/2020/0501.pdf) — passage-based logical reasoning with multiple-choice answers.
- [MLCommons MLPerf Inference](https://docs.mlcommons.org/inference/) — standardized inference scenarios with defined datasets, quality targets, latency/throughput constraints, and rules; use as a design reference, while checking applicability to local mixed-GPU setups.
- [AIPerf metrics reference](https://github.com/ai-dynamo/aiperf/blob/main/docs/metrics-reference.md) — serving-side timing and throughput metrics for supported API-serving stacks.
