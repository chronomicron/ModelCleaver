# Model Benchmark and Fitness Methods

A running catalog of measurements for deciding whether a model variant is useful on a particular computer. The goal is to compare an unchanged baseline with quantized, reconfigured, or otherwise modified candidates, then show their tradeoffs clearly. No single score captures model fitness: keep the underlying size, placement, speed, quality, and reliability measures visible.

This document complements [Model Fit Methods](MODEL_FIT_METHODS.md), which catalogs ways to change model weights, runtime settings, and placement, and the [Optimization Playbook](OPTIMIZATION_PLAYBOOK.md), which describes the experiment workflow.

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
- **Per-device memory:** capture peak use on each physical GPU separately. Where the runtime exposes them, break it into model weights, KV cache, compute/workspace, and miscellaneous allocations. Also capture whole-device usage before and during the run, since display and unrelated applications consume memory.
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
- **Load time:** process start to model ready, separated into cold load and warm/cache-assisted load where relevant.

### Concurrent serving metrics

- **Aggregate throughput:** all output tokens served across requests divided by wall time.
- **Per-request throughput and latency:** show distributions across requests, not only aggregate throughput. A high total rate can coexist with poor latency for each user.
- Record concurrency, queueing policy, batch/slot count, prompt lengths, output limits, and whether requests share prefix/KV cache. Single-stream and multi-stream results are different workloads.

### Making speed comparisons fair

- Use the same textual prompts, requested output limits, tokenizer-aware token counts, context occupancy, batch, concurrency, sampling settings, and warm/cold state for a paired comparison.
- Count tokens with the tested model's tokenizer/runtime. Tokenizers can split identical text differently, so tokens/s across different models are not a perfectly common unit. When comparing unlike models, show characters/s or words/s as an additional descriptive measure, while retaining native tokens/s and end-to-end time.
- Separate prefill from decode. A model may have excellent prompt-processing rate but slow response generation, or vice versa.
- Keep absolute results and a within-machine relative change. For example, report both candidate tok/s and `candidate rate / baseline rate` for the same model/task/device/runtime conditions.
- Across different hardware, there is no universal multiplier that makes tokens/s directly comparable. Pin the model, artifact, runtime, workload, and measurement method where possible; otherwise label the comparison as a system-level comparison and include the full configuration. Avoid normalizing with advertised TFLOPS or memory bandwidth alone.
- For each candidate, save individual repetitions. Use a warm-up policy, then report median, spread (for example min/max or interquartile range), and a confidence interval when the sample count supports it. Run more repetitions for close finalists than for initial screening.
- Log temperatures, power mode, clock behavior, background load, and throttling. If those conditions shift materially between paired runs, mark the result noisy and repeat it.

`llama-bench` is a useful microbenchmark for llama.cpp: it distinguishes prompt processing (`pp`), token generation (`tg`), and prompt-plus-generation (`pg`), supports repeated runs, and reports tokens/s and variation. It does not replace task-level or server-level evaluation. For APIs or interactive serving, capture client-side latency and throughput in addition to engine microbenchmarks.

## Quality and capability measures

“Correctness” depends on the task. A useful evaluation reports task-level results and does not turn a narrow score into a claim about general intelligence or retained capability.

### 1. Deterministic answer checks

Use exact-match accuracy, normalized exact match, or task-specific parsing for questions with unambiguous answers. Include a small smoke suite for common arithmetic, factual retrieval from supplied text, instruction following, and structured output. Keep a larger held-out set for final comparisons; do not tune quantization against the only items used to claim success.

For code-generation tasks, compile or run the code and score unit/hidden test pass rate, build success, and task completion. Record timeouts, syntax errors, and tests passed. A model that emits plausible code is not necessarily a model that solves the task.

### 2. Task suites across capability areas

Select a manageable set of tasks relevant to the intended use: reasoning/math, factual QA, coding, summarization, instruction following, structured output, retrieval over supplied documents, and (if supported) image/audio tasks. Use a fixed, versioned subset from a maintained harness where practical, and add a small project-specific suite that reflects the user's real work.

Report each task score and a named aggregate separately. If an aggregate is helpful, document normalization, weights, and missing-task handling. Avoid a bare “90% efficiency” or “90% of original quality” unless the percentage is explicitly defined for a specified suite.

### 3. Distribution-level and language-model diagnostics

- **Held-out perplexity / cross-entropy:** measures next-token prediction on a fixed corpus. Useful for detecting broad degradation from quantization, but it does not directly measure instruction following or task success.
- **KL divergence or related distribution distance:** compare candidate next-token probabilities with the unmodified reference on the same held-out prompts. Requires compatible access to logits/log probabilities. Lower divergence means closer distributions, not necessarily better task answers.
- **Top-token agreement:** fraction of positions where candidate and reference choose the same most likely next token. Useful as a simple diagnostic; it can miss changes in lower-ranked probabilities and downstream behavior.
- **Calibration:** where the runtime exposes probabilities, compare confidence to correctness using reliability curves or expected calibration error. Quantization can change confidence as well as accuracy.
- **Output agreement under fixed decoding:** compare exact output strings or token sequences with a deterministic baseline. Treat disagreement as a diagnostic, not as automatic failure: the baseline can also be wrong.

Use these metrics to understand what changed in the model representation. They complement task outcomes rather than replacing them.

### 4. Long-context and memory-sensitive quality

Test each useful context profile with realistic tasks: retrieval of several facts from a supplied document, multi-document synthesis, summarization with coverage checks, and multi-turn follow-up that depends on earlier details. Vary where evidence appears (beginning, middle, end), add plausible distractors, and measure performance at several actual prompt lengths.

A single “needle in a haystack” success is a narrow retrieval check, not proof that a model can reason over a long context. Report retrieval accuracy and task quality by context length, and pair them with peak KV memory, TTFT, prefill rate, and decode rate. If context or KV quantization changes between candidates, label the run as a runtime/cache change separately from a weight change.

### 5. Robustness, format, and consistency

- Rephrase equivalent prompts and measure score variance or answer agreement.
- Add irrelevant but tempting context, missing information, and contradictory evidence; score whether the model follows the evidence, asks for clarification, or signals uncertainty appropriately.
- Measure required-schema validity (JSON/XML/tool-call shape), instruction adherence, and refusal behavior where relevant.
- Repeat stochastic tasks with recorded seeds and sampling settings. Report success rate and variability, not just the best completion.
- For subjective writing or conversation, use blinded human ratings or pairwise comparisons with a rubric. If an LLM judge is used, name and pin the judge, rubric, prompt, and order randomization; validate a sample with people and report judge-based scores separately.

### 6. Reliability and usability

Record whether the model loads, completes all required tasks, remains within memory limits, and survives repeated requests. Track out-of-memory errors, crashes, runtime fallbacks to CPU, invalid output, timeouts, warm/cold startup, and peak thermal throttling. A slightly slower candidate that runs reliably may be preferable to a fast but unstable one.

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

For different model families, use a shared task dataset and common scoring rules where compatible, but do not assume that the model with the highest tokens/s is best. The useful deployment outcome is task quality at an acceptable latency, memory footprint, and reliability on the specific machine.

## Run record: required fields

Save one machine-readable record per run, plus raw outputs/logs. At minimum include:

- **Identity:** run ID, UTC timestamp, campaign ID, baseline/candidate label, source revision and file hashes, converted artifact hashes.
- **Model:** model family/revision, tokenizer, chat template, modality, weight format/quantization settings, auxiliary files, context limit.
- **Runtime:** name/version/commit, build flags and backend, driver/toolkit versions, launch arguments, server/client version.
- **Hardware:** OS/kernel, CPU, RAM, each GPU's model/UUID/VRAM/compute capability, selected device order, PCIe/topology notes, starting free memory, temperature/power/clock notes.
- **Runtime settings:** per-GPU split, CPU offload, context, KV type, batch/microbatch, concurrency, threads, sampling/decoding settings, speculative/draft settings, warm/cold state.
- **Memory:** artifact bytes, per-device peak breakdown, host RSS/PSS, runtime-reported mapped/model buffers, swap/page-fault/disk metrics where applicable, fit outcome and headroom.
- **Performance:** prompt tokens and seconds, pp tokens/s; generated tokens and seconds, tg tokens/s; TTFT, ITL percentiles, end-to-end latency, aggregate/per-request throughput, repetitions and individual samples.
- **Quality:** suite/task/version/revision, prompts or seed references, raw output paths, scoring method, per-task scores, aggregate definition, baseline and candidate deltas, held-out status, failures.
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

When users want a single recommendation, make it constraint-based and explain the rule. Examples: maximize decode rate while meeting a task-specific quality floor and context minimum; maximize quality under a latency limit; minimize file size while staying above selected quality and speed floors. Show the selected point, nearby alternatives, and the measurements behind the recommendation.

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
- [EleutherAI Language Model Evaluation Harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) — configurable task prompts, metrics, few-shot setup, output modes, and decontamination fields.
- [Stanford HELM](https://crfm.stanford.edu/helm/) — a broader multi-scenario evaluation framework that reports more than accuracy.
- [HELMET long-context evaluation paper](https://arxiv.org/abs/2410.02694) — application-oriented long-context categories and evidence that one synthetic needle test is an inadequate proxy for broad long-context ability.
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
