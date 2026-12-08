# Benchmark Method Proposals for MODEL\_BENCHMARK\_METHODS.md

Review of additional benchmark methods for comparing a model before and after requantization, pruning, distillation, or other changes, with emphasis on older and mixed multi-GPU hardware.

## Gaps and corrections to the current file

- **llama-perplexity's built-in modes are not described.** The file mentions KL and top-token agreement as concepts, but llama.cpp's perplexity tool computes KL divergence, a "same top-p" agreement statistic, and multiple-choice/HellaSwag scoring directly. Those are the cheapest way to get the before/after diagnostics the file asks for.
- **Byte-matched comparisons are missing.** The file compares artifacts by name and size. Several recent writeups show that comparing at matched file size or matched bytes is more informative, and that perplexity and KL can rank the same files differently.
- **The "reasoning tokens inside max\_tokens" pitfall is not recorded.** Our own runs show it. In the default-reasoning attempts, the model's reasoning consumed the output budget, so several tasks ended with `finish_reason: "length"` and empty `content`. In the 1,024-token suite, the original model's code task and the candidate's first code attempt also hit the cap. Scoring must separate "invalid because truncated" from "wrong answer," and must state whether reasoning tokens count against the budget.
- **Long context is under-specified.** The file asks for several context lengths but does not name a standard synthetic benchmark. RULER is the established option, and a 2025 EMNLP study tests quantization directly on long inputs.
- **Instruction following and tool calling have no named benchmarks.** IFEval and BFCL are deterministic or executable and suit local use.
- **Code evaluation lacks a standard harness.** EvalPlus (HumanEval+/MBPP+) provides execution-based tests with stronger coverage than the original benchmarks.

## 1. Established methods with published documentation or results

### 1.1 llama-perplexity KL divergence and top-token agreement

- **Measures:** Per-token distribution distance between a candidate and a reference on the same corpus, plus the fraction of positions where both models put their highest probability on the same token. This answers "what changed in the output distribution" more directly than perplexity.
- **Procedure:** Run the reference (for example Q8\_0 or BF16) once with `--kl-divergence-base ref.kld` to save logits. Then run each candidate with `--kl-divergence-base ref.kld --kl-divergence` on the same text file, context, and chunk count. Pin the llama.cpp commit and use the same `-c`, `-ngl`, and `--chunks`.
- **Scoring:** Report mean KL with its uncertainty, top-token agreement, and the paired per-window difference. The tool assumes a Gaussian per-token KL and reports a confidence interval.
- **Reference model:** Required (the reference logits file).
- **Cost:** The logits file is very large. The llama.cpp documentation gives about 11 GiB for LLaMA 2 and 37 GiB for LLaMA 3 on WikiText-2 full test, so use `--chunks` to shrink it. Expect long runs on older GPUs; measure rather than assume.
- **Pitfalls:** The same tokenizer and vocabulary are required. KL and perplexity can disagree. One writeup found the file with the lowest perplexity had the highest KL, so report both. KL tells you the distribution moved, not whether any answer got worse.
- **Local use:** Yes, but use a shorter text window first.
- **Sources:** [llama.cpp perplexity README (mirror)](https://huggingface.co/Aliguinga01/rule_violation2/blob/main/llama.cpp/tools/perplexity/README.md); [PR #5076 KL-divergence](https://github.com/ggml-org/llama.cpp/pull/5076); [PR #4739 KL-divergence script](https://github.com/ggerganov/llama.cpp/pull/4739); [NobodyWho, "Your 2-bit model agrees with the API 90% of the time"](https://www.nobodywho.ai/posts/your-2-bit-model-agrees-with-the-api-90-of-the-time/) (blog; cites README figures for Llama 3 8B).

### 1.2 llama-perplexity multiple-choice and HellaSwag modes

- **Measures:** Accuracy on multiple-choice datasets (HellaSwag or MMLU-format files), computed with the same tool as perplexity, so no separate harness is needed.
- **Procedure:** Use the llama.cpp perplexity tool with its multiple-choice or HellaSwag option on a fixed file, sample count, and context. Repeat for the baseline and each candidate.
- **Reference model:** No. Answer keys are in the data.
- **Cost:** Lower than a full harness; scale with sample count.
- **Pitfalls:** These are log-likelihood scores, not generation scores. They do not test whether a model can produce a final answer in a chat format. Verify the exact flags in your pinned build; the excerpt I found came from a mirror of the README.
- **Local use:** Yes.
- **Sources:** [llama-perplexity overview (mirror)](https://factory.com/open-source-wikis/llama-cpp?page=tools%2Fperplexity.md); [llama.cpp README (mirror)](https://raw.githubusercontent.com/ggml-org/llama.cpp/b7360/README.md).

### 1.3 RULER: effective context length

- **Measures:** Effective context length, the longest context at which a model clears a threshold on 13 synthetic tasks (needle variants, multi-hop tracing, aggregation, and QA). Claimed context length is often much longer than effective length.
- **Procedure:** Run the RULER generator and evaluator at a ladder of lengths (for example 4K, 8K, 16K, 32K, 64K) against each candidate. Pair each length with measured KV memory, TTFT, prefill, and decode speed.
- **Scoring:** Per-task accuracy by length; the headline metric is the longest length above a threshold (the paper uses the Llama-2-7B 4K score, 85.6%, as a qualitative baseline).
- **Reference model:** Not required, but the original Llama-2-7B 4K baseline is useful for calibration.
- **Cost:** High at long lengths. The repository provides a Docker container built on an NVIDIA PyTorch image. Runtime is not measured here; on an 8 GB card, expect that only short lengths run at all.
- **Pitfalls:** Long-context runs may require RoPE scaling (the paper uses YaRN beyond 32K) that changes the model. Record the scaling setting. Many local runtimes cap context below the model's claimed length.
- **Local use:** Partial. Start with lengths the card can hold.
- **Sources:** [NVIDIA/RULER](https://github.com/NVIDIA/RULER); [RULER paper (arXiv 2404.06654)](https://arxiv.org/abs/2404.06654).

### 1.4 Quantized long-context evaluation (2025)

- **Measures:** Whether quantization hurts retrieval and generation with long inputs (≥64K tokens) and long outputs. This is a direct design reference for our context-length test.
- **Findings reported by the authors:** Retrieval drops grow with input length; 4-bit quantization shows the largest drop (about 23% on average across models at 128K); BNB-NF4 can lose up to 59% on ONERULER for Llama-3.1 70B; GPTQ-int8 showed degradation for Llama-3.1 70B.
- **Use here:** Pick the same length points and task families for our candidates, rather than extrapolating from one 70B model.
- **Reference model:** Not required beyond the baseline.
- **Pitfalls:** Results are for specific models and quantizers. They do not transfer to llama.cpp GGUF formats without testing.
- **Sources:** [Aclanthology, EMNLP 2025 (2025.emnlp-main.479)](https://aclanthology.org/2025.emnlp-main.479.pdf); [arXiv 2505.20276 (cited version)](https://arxiv.org/pdf/2505.20276).

### 1.5 IFEval: verifiable instruction following

- **Measures:** Compliance with about 25 types of verifiable instructions (word counts, forbidden words, required formats, and similar), with strict and loose prompt-level and instruction-level scores.
- **Procedure:** Load the dataset with `load_dataset("google/IFEval")` or the `if-verifiable` package, generate answers for each prompt at temperature 0, then run the checker. Report strict and loose scores separately.
- **Reference model:** No. Judge-free.
- **Cost:** Low: about 541 prompts, short outputs.
- **Pitfalls:** It measures only verifiable instructions. It says nothing about factual accuracy or helpfulness. The loose metric trades false negatives for false positives. The checker is heuristic, so report per-instruction results.
- **Local use:** Yes; deterministic.
- **Sources:** [google/IFEval dataset (Hugging Face)](https://huggingface.co/datasets/google/IFEval); [IFEval paper (arXiv 2311.07911)](https://arxiv.org/abs/2311.07911); [if-verifiable (PyPI)](https://pypi.org/project/if-verifiable/).

### 1.6 BFCL: function calling and multi-turn tool use

- **Measures:** Function-call validity and correctness (single-turn, parallel, and multiple calls), plus multi-turn and multi-step tool use in V3.
- **Procedure:** Run `bfcl generate` for the candidate's test categories, then `bfcl evaluate`. For local models, use a supported backend or a pre-existing endpoint with `--skip-server-setup`, and the `--local-model-path` option if needed. Keep the same categories and scoring for baseline and candidate.
- **Reference model:** No.
- **Cost:** Moderate; multi-turn categories take longer. Not measured here.
- **Pitfalls:** The local open-model path names vLLM and SGLang backends in its documentation. Pascal support in those backends is not verified in this review, so an OpenAI-compatible llama-server endpoint may be necessary; test it. Partial-eval scores may not match full-set results.
- **Local use:** Possible, but verify the backend first.
- **Sources:** [BFCL README](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/README.md); [bfcl-eval (PyPI)](https://pypi.org/project/bfcl-eval/).

### 1.7 EvalPlus (HumanEval+ and MBPP+)

- **Measures:** Pass rate on code problems with many more unit tests than the original HumanEval and MBPP. HumanEval+ has about 80× the original tests; MBPP+ about 35×.
- **Procedure:** Generate samples, save them as JSONL, then run `evalplus.evaluate` in the provided Docker image, or with `--mini` for a faster variant (HumanEval+ Mini is reported as about 47× smaller while similarly effective). Use greedy decoding for comparability.
- **Reference model:** No.
- **Cost:** Low to moderate; code execution takes time. Run inside the container.
- **Pitfalls:** Code execution is untrusted; use the sandbox. Check the dataset revision: MBPP+ dropped some broken tasks in a later version, which changes pass rates by a few points. Record the revision.
- **Local use:** Yes.
- **Sources:** [EvalPlus repository](https://github.com/evalplus/evalplus); [EvalPlus v0.2.1 release](https://github.com/evalplus/evalplus/releases/tag/v0.2.1); [bigcode-evaluation-harness docs (HumanEval+/MBPP+)](https://github.com/bigcode-project/bigcode-evaluation-harness/tree/main/docs).

## 2. Promising methods that are not yet well validated

### 2.1 Reasoning-length and truncation accounting

- **Measures:** Output length distribution, the share of responses that hit the output cap, and whether quantization lengthens or shortens reasoning. For reasoning models, a truncated answer is a reliability failure, not a wrong answer.
- **Evidence:** A 2025 study of quantized DeepSeek-R1 distillations reports that degradation concentrates on hard tasks with long responses, and one 2026 paper argues that quantized reasoning models lengthen their reasoning without a matching accuracy gain. These are recent and not yet replicated in our setup.
- **Our data:** Our own runs show the issue directly. The default-reasoning attempts ran out of tokens on several tasks, and the 1,024-token suite truncated code generation on both the original and the candidate.
- **Procedure:** For every task, record generated tokens, reasoning tokens if the server reports them, `finish_reason`, and whether the final answer parsed. Report correct, wrong, and truncated counts separately, and test two budgets (for example 1,024 and 4,096).
- **Reference model:** No.
- **Cost:** No extra runtime; it is bookkeeping on existing runs.
- **Pitfalls:** The separation between reasoning and final answer depends on the chat template and server. Check the raw response for each run.
- **Sources:** [Quantization Hurts Reasoning? (arXiv 2504.04823, COLM 2025)](https://arxiv.org/pdf/2504.04823); [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/pdf/2606.00206) (preprint, not yet verified in detail).

### 2.2 Equal-bytes and frontier comparison

- **Measures:** Whether a candidate is better than another format at the same file size, rather than comparing whatever file names happen to exist.
- **Procedure:** For a target size, build or select a few quant types near it, measure KL and task scores on the same data, and compare on a size-versus-quality plot. Use paired per-item or per-window differences with a sign or bootstrap test so that shared difficulty cancels.
- **Evidence:** A 2026 writeup demonstrates the approach for Qwen3-4B, where the lowest-perplexity file had the highest KL. The method is sound statistics applied to llama.cpp outputs; the writeup itself is not a peer-reviewed benchmark.
- **Pitfalls:** Matching bytes is not the same as matching memory. KV cache, buffers, and placement still differ.
- **Sources:** [Genrius writeup on fair quantized comparisons (DEV Community)](https://dev.to/genrius_ai/how-to-compare-quantized-llms-fairly-in-llamacpp-same-bytes-same-windows-same-gpu-240d).

### 2.3 Family-specific format checks for GGUF

- **Measures:** Whether a quantization format degrades a particular model family on reasoning or commonsense tasks, which may not generalize to other families.
- **Evidence:** A 2026 Bangla-language study reports that a GGUF W8A16 variant of one open-weight family degraded by up to 57% on reasoning tasks, while GPTQ variants of other families stayed within about 1.5%. This is one model family and one language, so treat it as a warning to test our own family rather than a general result.
- **Procedure:** For each new family, run the same reasoning subset in the source format and in the GGUF candidate before expanding the suite.
- **Sources:** [Quantization Effects on Bangla Language Understanding (arXiv 2608.24615)](https://arxiv.org/pdf/2608.24615).

### 2.4 Tokenizer-normalized speed reporting

- **Measures:** Characters or words per second alongside native tokens per second, so unlike tokenizers can be compared descriptively.
- **Status:** The file already says this under speed. Listed here only because the cost is trivial and no standard exists; treat it as a reporting convention, not a validated metric.

## 3. Ideas that need experiments before we rely on them

- **Decode throughput versus generated length.** Our server logs show decode slowing slightly over a 1,024-token response: the original baseline dropped from about 19.2 to 18.9 tokens/s, and the candidate from about 24.5 to 24.1. The change is small and from single runs, so measure it with repeated runs at several depths using llama-bench's depth option before treating it as a result.
- **Paired statistical tests for close candidates.** McNemar's test or a paired bootstrap on per-item outcomes would let us say whether two candidates differ, rather than comparing point scores. This is standard statistics, but we have not tested how many items our suite needs for a meaningful difference.
- **Reasoning budget as an explicit axis.** Run each candidate at a fixed budget and at a larger one, and check whether the difference is due to truncation. This would separate "the quantized model reasons longer" from "the quantized model is less accurate."
- **Cross-runtime consistency for one artifact.** The file lists this as an experimental idea. The first step is to check whether our llama.cpp build and any other supported runtime produce matching greedy outputs on the same prompts, before measuring anything else.

## Source list

- [llama.cpp perplexity README (mirror)](https://huggingface.co/Aliguinga01/rule_violation2/blob/main/llama.cpp/tools/perplexity/README.md), accessed this session.
- [llama.cpp PR #5076, KL-divergence](https://github.com/ggml-org/llama.cpp/pull/5076), 2024.
- [llama.cpp PR #4739, KL-divergence script](https://github.com/ggerganov/llama.cpp/pull/4739), 2024.
- [llama.cpp tools/perplexity overview (mirror)](https://factory.com/open-source-wikis/llama-cpp?page=tools%2Fperplexity.md), undated.
- [NobodyWho, top-token agreement write-up](https://www.nobodywho.ai/posts/your-2-bit-model-agrees-with-the-api-90-of-the-time/), about 35 days old per search metadata.
- [DEV Community, matched-bytes quantization comparison](https://dev.to/genrius_ai/how-to-compare-quantized-llms-fairly-in-llamacpp-same-bytes-same-windows-same-gpu-240d), about 43 days old per search metadata.
- [NVIDIA/RULER](https://github.com/NVIDIA/RULER) and [RULER paper, arXiv 2404.06654](https://arxiv.org/abs/2404.06654), 2024.
- [EMNLP 2025, quantized long-context evaluation](https://aclanthology.org/2025.emnlp-main.479.pdf), 2025.
- [arXiv 2505.20276](https://arxiv.org/pdf/2505.20276), 2025.
- [google/IFEval dataset](https://huggingface.co/datasets/google/IFEval) and [IFEval paper, arXiv 2311.07911](https://arxiv.org/abs/2311.07911), 2023.
- [if-verifiable (PyPI)](https://pypi.org/project/if-verifiable/), undated.
- [BFCL README](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/README.md) and [bfcl-eval (PyPI)](https://pypi.org/project/bfcl-eval/), latest README includes a January 2026 commit.
- [EvalPlus repository](https://github.com/evalplus/evalplus) and [v0.2.1 release](https://github.com/evalplus/evalplus/releases/tag/v0.2.1), undated.
- [bigcode-evaluation-harness docs](https://github.com/bigcode-project/bigcode-evaluation-harness/tree/main/docs), undated.
- [Quantization Hurts Reasoning? (arXiv 2504.04823, COLM 2025)](https://arxiv.org/pdf/2504.04823), 2025.
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/pdf/2606.00206), 2026, preprint.
- [Quantization Effects on Bangla Language Understanding (arXiv 2608.24615)](https://arxiv.org/pdf/2608.24615), 2026.

**Limits of this review:** Based on search snippets and README excerpts, not full papers or pinned repository code. Runtime and memory costs for RULER, BFCL, and EvalPlus are not measured for our hardware, and Pascal support in BFCL's local backends was not verified. No benchmark has been run on our machine.
