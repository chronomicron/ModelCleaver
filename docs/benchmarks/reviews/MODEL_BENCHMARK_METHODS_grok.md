# Suggested Additions to Model Benchmark Methods

Review notes for [the maintained benchmark methods catalog](../methods/MODEL_BENCHMARK_METHODS.md). Focus is on practical, repeatable ways to compare a model before and after quantization, pruning, distillation, or other modifications, especially on older or mixed multi-GPU hardware (e.g., dual Pascal 8 GB cards).

These are proposals only. Nothing here has been measured on project hardware. Evidence levels are kept distinct: established (documented tooling or published protocols), promising (published but limited independent validation for our use case), and ideas that need local experiments.

---

## 1. Established methods with published documentation or results

### 1.1 Fixed-subset screening + held-out full evaluation with lm-evaluation-harness

**What it measures / what a result tells us**
Task-level accuracy (or other official metrics) on a pinned small subset for fast iteration, then a larger held-out subset for finalists. Shows which capabilities degrade under a weight or runtime change, broken out by task rather than a single aggregate.

**How to run it repeatably**
- Pin a small screening subset (e.g., 20–50 items spanning easy/hard items from GSM8K, a few BIG-Bench Hard logical tasks, ARC, HellaSwag, and a couple of code or instruction items).
- Use the same few-shot setting, system prompt, decoding parameters (temperature 0 or fixed seed + greedy sampling), max tokens, and answer extractor for every candidate.
- For finalists, expand to the official task splits or a larger stratified subset.
- Record exact harness version, task list, few-shot count, and model loading arguments.
- Prefer backends that can load the exact artifact under test (llama.cpp server + custom adapter, or HF/vLLM when the format is supported).

**Needs**
Local execution only for most tasks; no human grading or external API required for the standard automatic metrics. Reference answers come with the datasets.

**Runtime / resource cost**
Screening subset: minutes to low tens of minutes on dual 8 GB cards depending on model size and context. Full MMLU/GSM8K-scale runs are longer and may require batching or CPU offload.

**Limitations / pitfalls**
Public benchmarks can be contaminated; always keep a private held-out set. Aggregate scores hide task-specific collapses. Quantization sensitivity is often higher on multi-step reasoning than on short multiple-choice. Ensure the same tokenizer and chat template are used.

**Sources**
- https://github.com/EleutherAI/lm-evaluation-harness (README, task guide, GGUF/quantized model notes)
- Existing catalog already references the harness; this entry adds the explicit two-stage (screen → held-out) protocol and the requirement to pin every decoding and extraction detail.

### 1.2 KL divergence / next-token distribution distance on a fixed prompt set

**What it measures / what a result tells us**
How much the candidate’s next-token distribution has moved from a high-precision reference on the same prompts. Complements task accuracy: a model can keep accuracy while changing ranking or confidence. Useful early filter for aggressive quantizations.

**How to run it repeatably**
- Choose a fixed set of prompts (calibration-style or held-out text).
- Obtain log-probabilities (or full distributions where feasible) from both the reference (FP16/BF16 or the highest-precision available) and the candidate under identical context and decoding settings.
- Compute mean KL, top-1 agreement rate, and optionally rejection sampling rate or rank correlation.
- Report separately for prefill vs. generation if the runtime distinguishes them.

**Needs**
Access to logits/logprobs from both models. Reference model must be runnable (may require more memory or a different placement). Local only if both models fit; otherwise a high-precision teacher can be run on a stronger machine and logits cached.

**Runtime / resource cost**
Low to moderate: one forward pass per prompt per model. Caching reference logits makes subsequent candidate comparisons cheap.

**Limitations / pitfalls**
Requires compatible tokenization and the ability to extract probabilities. Low KL does not guarantee good downstream task performance; high KL does not always mean the task score will drop. Fireworks and similar reports note that task metrics can be noisier than KL for small changes.

**Sources**
- Fireworks research write-up on KL for quantization quality (2024): https://fireworks.ai/research/llm-quantization-quality-kl-divergence
- Catalog already mentions KL; strengthen with a concrete fixed-prompt protocol and prefill/generation split.

### 1.3 Per-device memory and placement logging with explicit host vs. GPU distinction

**What it measures / what a result tells us**
Exact weight, KV, compute-buffer, and other allocations on each physical GPU, plus host-resident / host-mapped weights and any CPU-executed layers. Critical for mismatched cards and for deciding whether a candidate truly “fits.”

**How to run it repeatably**
- Use runtime-reported numbers (llama.cpp logs, nvidia-smi during steady state, or equivalent) together with process memory (RSS, PSS).
- Record device order, tensor-split or layer-split ratios, and whether peer-to-peer is active.
- Distinguish: (a) weights resident on GPU, (b) host-mapped weights fetched over PCIe, (c) layers actually executed on CPU.
- Capture both cold and warm steady-state peaks, and under the target context length.

**Needs**
Only local tools (nvidia-smi, runtime logs, /proc or equivalent). No external services.

**Runtime / resource cost**
Negligible; can be automated around every benchmark run.

**Limitations / pitfalls**
Advertised VRAM is not usable VRAM. Runtime “fit” heuristics can change between versions. Always log the resolved placement, not just the requested flags.

**Sources**
Already partially covered; strengthen the “host-mapped vs CPU-executed” distinction and require device-order and topology logging for every multi-GPU run. llama.cpp multi-GPU docs and server logs are the primary practical sources.

### 1.4 Controlled long-context evaluation (beyond single needle)

**What it measures / what a result tells us**
Retrieval accuracy, multi-hop reasoning, and task quality as a function of actual prompt length and evidence position. Shows whether KV quantization or context-length changes preserve usable long-context ability.

**How to run it repeatably**
- Use application-oriented suites (HELMET categories or equivalent custom documents with multiple facts, distractors, and required synthesis).
- Vary evidence location (beginning / middle / end), add plausible distractors, and measure at several concrete lengths (2k / 4k / 8k / 16k).
- Pair every quality number with measured peak KV memory, TTFT, prefill rate, and decode rate.
- Keep the same documents and questions across candidates.

**Needs**
Local execution; documents and rubrics can be pinned. No API required for basic fact-coverage scoring.

**Runtime / resource cost**
Higher than short-context tasks; scales with context length and number of documents.

**Limitations / pitfalls**
A single needle-in-a-haystack success is insufficient (HELMET paper). Synthetic needles can overstate real multi-document ability.

**Sources**
- HELMET paper: https://arxiv.org/abs/2410.02694
- Catalog already warns against single-needle reliance; this entry supplies a concrete multi-length, multi-position protocol.

### 1.5 Reliability / stability under repeated load

**What it measures / what a result tells us**
Load success rate, OOM frequency, crash rate, timeout rate, malformed output rate, and run-to-run variance in latency and quality. Distinguishes a fast-but-fragile candidate from a slightly slower reliable one.

**How to run it repeatably**
- Fixed request sequence (or closed-loop load generator) at the target concurrency.
- Log every failure mode with the exact settings that produced it.
- Report median, p95, and inter-quartile range for latency/throughput; keep outliers visible.
- Include warm vs. cold starts and sustained runs that can trigger thermal throttling.

**Needs**
Local only.

**Runtime / resource cost**
Depends on number of repetitions; 10–50 requests per configuration is usually enough for screening.

**Limitations / pitfalls**
Thermal and background load affect results; record clocks, temperatures, and system load.

**Sources**
Standard practice in serving benchmarks; AIPerf metrics reference and MLPerf Inference rules provide design patterns even if the exact scenarios are not adopted.

---

## 2. Promising methods that are not yet well validated (for our hardware / workflow)

### 2.1 Quantization-induced degradation (QiD) tracking via perplexity + task delta

**What it measures / what a result tells us**
Relative increase in perplexity (or loss) and relative drop in task scores as a function of bit-width and method. Recent scaling-law work suggests QiD depends on model size, training tokens, and bit-width; tracking it on our models gives a local calibration of that relationship.

**How to run it**
Compute perplexity on a fixed held-out corpus (WikiText-style or domain-matched) and task scores on the pinned suite for the same candidates. Plot or table the deltas versus the high-precision baseline.

**Status**
Published scaling laws exist (e.g., low-bit quantization favors undertrained models). Not yet validated on the project’s models or Pascal hardware. Treat as a diagnostic, not a decision rule.

**Sources**
arXiv papers on QiD scaling (2024–2025); practical perplexity + GSM8K/HumanEval comparisons in community quantization studies.

### 2.2 LLM-as-judge with calibration against human ratings

**What it measures / what a result tells us**
Subjective quality (helpfulness, coherence, instruction adherence) on open-ended tasks where exact-match scoring is impossible.

**How to run it**
Pin the judge model, rubric, and prompt. Randomize order. Validate a sample of judgments against human ratings and report agreement. Keep judge scores separate from automatic metrics.

**Status**
Widely used but known to be noisy and biased; calibration is essential. Suitable only after a human-calibrated subset exists.

**Sources**
MT-Bench style protocols, Real Python evaluation harness tutorial, and the catalog’s existing guidance on LLM judges.

### 2.3 Energy and thermal profiling under sustained load

**What it measures / what a result tells us**
Whole-system power, energy per token, GPU/CPU temperatures, and throttling events. Shows whether a faster candidate is also more efficient or simply hotter.

**How to run it**
Use nvidia-smi, RAPL, or a wall-power meter during a fixed sustained generation workload. Record average and peak watts, joules per 1000 tokens, and any clock drops.

**Status**
Documented in recent characterization papers (performance/energy/quality joint studies). Practical on consumer hardware but requires careful isolation of background load. Optional for the first campaigns.

**Sources**
arXiv:2508.16712 (Systematic Characterization of LLM Quantization: Performance, Energy, and Quality) and on-device energy studies.

### 2.4 Speculative-decoding acceptance-rate and net-speed measurement

**What it measures / what a result tells us**
Draft acceptance rate, tokens accepted per verification step, and end-to-end tokens/s versus non-speculative baseline. Shows whether the extra memory and complexity of a draft or Medusa-style heads are worthwhile on the target hardware.

**How to run it**
Enable a supported draft configuration, fix the target model and context, measure acceptance and wall-clock speed on the same prompt set used for ordinary benchmarks.

**Status**
Supported in llama.cpp, vLLM, TabbyAPI, etc. Gains are workload-dependent; acceptance rates on Pascal dual-GPU setups are not yet measured by the project.

**Sources**
EAGLE/Medusa papers and runtime integration docs (2024–2026).

---

## 3. Ideas that sound useful but need experiments before we rely on them

### 3.1 Private “golden” regression suite with deterministic + rubric scoring

A small, hand-curated set of prompts that matter to the intended use (coding, agent tool use, multi-turn memory, structured output). Each item has either an exact/normalized answer or a short rubric. Run every candidate against the same suite and track pass/fail + score deltas.
**Why experiment first:** Construction and maintenance cost; risk of overfitting the suite to one model family.
**First experiment:** Expand the existing 5 local functional checks into 15–25 items with clear pass criteria and a frozen answer key/rubric.

### 3.2 Layer- or tensor-sensitivity maps for mixed-precision decisions

Measure per-layer or per-tensor contribution to perplexity or task degradation under aggressive quantization, then use the map to guide mixed-bit or selective higher-precision assignments.
**Why experiment first:** Computation cost; maps may not transfer across model families or downstream tasks.
**First experiment:** On a small open model, quantize one layer group at a time and record the resulting perplexity/task delta.

### 3.3 Continuous / online quality monitoring during long runs

Stream a rotating set of short checks while a model is under sustained load; flag sudden quality or latency regressions that may indicate thermal or memory-pressure effects.
**Why experiment first:** Implementation complexity; false-positive rate unknown on dual-Pascal hardware.
**First experiment:** Periodically inject a fixed 5-item check during a long generation loop and log score + latency drift.

### 3.4 Cross-runtime consistency checks

Run the identical GGUF (or other) artifact under two different runtimes (e.g., llama.cpp vs. another supported backend) with matched settings and compare quality and speed.
**Why experiment first:** Runtime differences in kernels, KV handling, and sampling can confound the comparison.
**First experiment:** Pick one candidate and one short suite; measure both runtimes side-by-side.

---

## Practical recommendations for the dual-Pascal case

1. Always record the full placement tuple: device order, split ratios, resolved per-GPU memory, host-mapped bytes, CPU-executed layers, context length, KV type, and batch/parallelism.
2. Keep a tiny, pinned screening suite (exact-match + one code execution + one multi-turn) that can finish in a few minutes; use it after every quant or placement change.
3. For any candidate that passes the screen, run the distributional metrics (KL or top-token agreement) against the high-precision reference if logits are obtainable.
4. Never collapse results into a single “% quality retained” number; report task-by-task deltas, speed, and memory side-by-side.
5. Treat energy, speculative decoding, and LLM-judge scores as secondary until the core size/memory/speed/automatic-quality loop is stable.

---

## Source list (selected)

**Established tooling and protocols**
- EleutherAI lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
- HELMET long-context evaluation: https://arxiv.org/abs/2410.02694
- Fireworks KL-divergence quantization study: https://fireworks.ai/research/llm-quantization-quality-kl-divergence
- llama.cpp multi-GPU and server documentation
- MLCommons MLPerf Inference rules (design reference)
- AIPerf metrics reference

**Promising characterization work**
- Systematic Characterization of LLM Quantization (performance, energy, quality): arXiv:2508.16712
- Low-bit quantization scaling-law / QiD papers (2024–2025)
- Community GGUF / AWQ / GPTQ quality tables (use only as leads)

**Existing project context**
- `../methods/MODEL_BENCHMARK_METHODS.md` (current catalog)
- `../../optimization/catalog/MODEL_FIT_METHODS.md` (methods being evaluated)
- `../../ideas/GROK_ideas.md` (collected Grok ideas)

---

*At the time this review was created, no changes had been made to the [maintained benchmark methods catalog](../methods/MODEL_BENCHMARK_METHODS.md).*
