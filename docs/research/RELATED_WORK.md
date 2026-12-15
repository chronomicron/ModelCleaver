# Prior Work and Research Leads

Research checked on 2026-12-04. This note records existing tools and reported results that can guide Model Cleaver's experiments. Documentation describes supported features; issue reports and forum posts are leads, not independently reproduced results.

## Findings at a glance

1. **Multi-GPU inference is already supported by llama.cpp.** Its current guide describes layer splitting, per-device split ratios, memory fit targets, KV-cache placement, and an experimental tensor-split path.
2. **There is a very close Pascal datapoint.** A contributor reported a two-GTX-1070 layer-split test and a roughly 49% decode improvement from a local, model-specific state-placement patch on Inkling 2 Mini. The proposed fix is still an open pull request.
3. **Mismatched GPUs can work, but their memory and compute contributions differ.** A community post reports Qwen3.8-27B on an RTX 5060 Ti 16 GB plus GTX 1080 8 GB, using a custom build and uneven layer split.
4. **Pascal makes the software stack a first-class project risk.** NVIDIA CUDA 13 no longer supports offline compilation below compute capability 7.5; CUDA 12.9 still lists Pascal 6.1. Current bitsandbytes documentation lists some quantization features for compute capability 6.0+, while LLM.int8 requires 7.5+.
5. **Transformers/Accelerate is another placement path.** It supports explicit or automatically generated maps across GPU and CPU, with memory limits per device; sequential layer placement reduces transfers.

## Community experiment tracker

Keep external experiments as leads with the hardware, exact model/format, runtime settings, reported outcome, and what we would need to reproduce. Speeds and quality claims below are author-reported, not independently verified. This is a running tracker; add new entries here rather than mixing community numbers into Model Cleaver's own benchmark results.

| Date checked | Project / report | Setup and method | Reported result | Follow-up for Model Cleaver |
|---|---|---|---|---|
| 2026-12-03 | [llama.cpp issue #32718: two GTX 1070s and Inkling 2 Mini](https://github.com/ggml-org/llama.cpp/issues/32718) | 2 × GTX 1070 8 GB, Pascal; CUDA 12.9; Inkling-2-Mini `UD-IQ3_XXS`; uneven layer split; local state-placement and CUDA-graph patches. | Reports 11.4 to 17.0 tok/s after the patches, with greedy outputs matching on three prompts. Related upstream PR #33198 remains a separate, unmerged lead. | Highest-priority hardware analogue. Reproduce upstream first, then apply each patch separately and record graph splits, quality, speed, and memory. Details are documented below. |
| 2026-12-03 | [Qwen3.8-27B on RTX 5060 Ti + GTX 1080](https://www.reddit.com/r/LocalLLM/comments/1x5quun/running_qwen3827b_at_128k_context_on_an_rtx_5060/) | Mismatched 16 GB + 8 GB cards; custom llama.cpp CUDA build; uneven layer split `4,1`; Q8 KV; speculative decoding. | Community post reports ~21.9 tok/s at 128K. | Track as a mixed-generation placement example. The custom build and speculative decoding mean the speed cannot isolate the split strategy. |
| 2026-12-04 | [Doğukan Ürker: MiniCPM5-15B-A2.5B on RTX 3060](https://x.com/DogukanUrker/status/2128790762590531681) ([profile mirror](https://teapawt.org/DogukanUrker)) | One RTX 3060 12 GB, 16 GB system RAM; llama.cpp `b12950`; official `Q4_K_M` GGUF; Q4_0 K/V cache; 15B total / 2.5B active MoE. At 262K context, all layers on GPU (`-ngl 99`, no CPU-MoE offload, `-ub 1024`). At 524K context, `--n-cpu-moe 7`, `-ub 256`. | Reports ~128 tok/s decode and ~1900 tok/s prompt evaluation at 262K fully on GPU; ~84 tok/s and ~850 tok/s at 524K with 7 of 27 expert layers on CPU. The author says benchmarks are forthcoming. | Strong comparison for context/KV budgeting and selective MoE expert offload. Re-run with a pinned llama.cpp build and fixed prompts; capture per-device peak VRAM, system RAM, prompt/decode timings, quality, and exact model hash. The single newer 12 GB card and new model architecture differ from our Pascal pair. |
| 2026-12-04 | [Doğukan Ürker: Ternary Bonsai 2 27B on RTX 3060](https://teapawt.org/DogukanUrker) | One RTX 3060 12 GB; `Ternary-Bonsai-2-27B` at 1.72 bits/weight; custom PrismML `llama.cpp` fork and non-upstream ternary kernels; Q4 KV cache. | Reports 7.21 GB `PQ2_0` running at 220K context (~35 tok/s decode) and 5.95 GB `PTQ1_0` at 262K (~26 tok/s). The model maker separately claims 98.2% aggregate benchmark performance; that quality figure needs independent evaluation. | Investigate ternary/very-low-bit model formats as a model-specific path. Confirm Pascal kernel support, format compatibility, and quality on a fixed local task set before considering deployment. |

## Benchmark tools to evaluate

These are candidate tools for Model Cleaver's benchmark workflow; the project has not yet adopted or run all of them.

| Tool | Use | Notes |
|---|---|---|
| [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Standardized task-quality checks across knowledge, reasoning, commonsense, and other task groups | Pin the harness revision, task/dataset revisions, prompt format, few-shot count, tokenizer/chat template, and generation settings. The repo documents GGUF/llama.cpp serving integration; validate scoring and chat template behavior for the chosen backend before comparisons. Use small subsets for screening and broader suites for finalists. |
| [llama.cpp llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) | Repeatable prompt-processing (`pp`) and generation (`tg`) token throughput | Good first local speed measure. Fix token counts and runtime settings; it does not capture all server request metrics such as time-to-first-token. |
| [NVIDIA AIPerf](https://github.com/ai-dynamo/aiperf) | OpenAI-compatible server performance, including time-to-first-token, inter-token latency, request latency, and throughput | Optional later dependency for server-style testing. NVIDIA's GenAI-Perf docs now direct users toward AIPerf for ongoing development. |
| [MLCommons MLPerf Client](https://mlcommons.org/benchmarks/client/) | Standardized client-device LLM performance scenarios | Recognized external comparison suite, but its workloads may be too resource-intensive or incompatible for the first Pascal campaign. Consider after a simple local harness is stable. |
| [Terminal-Bench](https://www.tbench.ai/?version=2.1) | End-to-end completion rate on multi-step terminal-agent tasks | Future optional agentic benchmark, separate from ordinary answer quality, load/fit, and token speed. For the initial pilot, pin Terminal-Bench 2.1 to match the cited Swift-Qwen4 comparison. Compare an original model with its modified variants using the same task set, agent harness/version, prompts, tools, runtime settings, environment, limits, and repeat policy. Store exact artifact identity and report task success separately from wall-clock time, token use, and hardware measurements. Scores measure the model-plus-agent setup, not model weights in isolation. The 2.1 release revised 28 of 89 tasks from 2.0, so versions must not be mixed in a before/after comparison. |

For Model Cleaver, task-quality scores, prompt/decode speed, file size, per-device memory, and CPU spill should stay distinct. There is no single benchmark score that means a model retains a universal percentage of its capability. Use a small fixed local suite for fast iterations and standardized tasks for broader comparisons.

## Multi-GPU placement features

The [llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) documents:

- `layer` mode: contiguous layer ranges per GPU, with each layer's KV cache placed on its owning GPU. This is the documented default and most compatible path.
- `--tensor-split`: a ratio for how much of the model each selected GPU receives. Automatic layer splits use available memory; an explicit ratio can tune mismatched cards.
- `--fit-target`: per-device memory margins used by its memory-fit logic.
- KV-cache types such as `q8_0` and `q4_0`, subject to model/backend support.
- `tensor` mode: experimental, communication-heavy parallelism with architecture and KV-format limitations. The guide warns that it depends more on interconnect speed than layer mode.

This points to layer splitting as the first deployment baseline for our PCIe-connected consumer cards. Tensor splitting is worth a separate comparison only after a working layer-split result and a topology check.

Hugging Face [Accelerate big-model inference](https://github.com/huggingface/accelerate/blob/main/docs/source/concept_guides/big_model_inference.md) offers `device_map` choices (`auto`, `balanced`, `balanced_low_0`, `sequential`) or manual layer maps, plus `max_memory` limits for each GPU and CPU. Its guide recommends sequential placement to avoid unnecessary GPU-to-GPU transfers. This is a useful comparison path for model families or quantizers that work better in the Transformers ecosystem, but it should be benchmarked separately from GGUF/llama.cpp.

[ExLlamaV2](https://github.com/turboderp-org/exllamav2) also documents automatic multi-GPU splitting. Its current project description targets modern consumer GPUs; Pascal compatibility for our exact model, quant format, and toolchain is unverified, so it is an exploration candidate rather than an assumed baseline.

## Closest reported hardware result: two GTX 1070s

In [llama.cpp issue #32718](https://github.com/ggml-org/llama.cpp/issues/32718), a community tester reports:

- 2 × GTX 1070, Pascal `sm_61`, 8 GB each
- Windows 11 and CUDA 12.9; llama.cpp built for `sm_61`
- Inkling-2-Mini GGUF, `UD-IQ3_XXS`
- Layer split, 8K context, uneven `-ts 12,36`, 3 prompts × 384 generated tokens
- The default placement did not load because it assigned too many weights to one GPU after accounting for cache slots.
- A local change co-locating recurrent/cache state with the physical layer's weights reduced reported scheduler graph splits from 265 to 17 and decode rose from 11.4 to 17.0 tokens/sec (+49%). Peak VRAM was reported around 6.3/6.6 GB, and greedy outputs matched on the three prompts.

The tester notes that the 17-token/sec result also used a local CUDA-graphs-on-Pascal patch; without it, their upstream-placement run was 8.4 tokens/sec. The proposed co-location change is model-specific to Inkling's repeated passes. The related [pull request #33198](https://github.com/ggml-org/llama.cpp/pull/33198) was still open when checked. Treat the numbers as a reproduction lead, not as expected performance for our GTX 1070 Ti + GTX 1070 pair or for ordinary transformer models.

There is also a useful counterexample in the same issue: one tester saw Inkling's decode slow from 25 tokens/sec at prompt start to under 10 tokens/sec around 70K generated tokens on a two-GPU split, while single-GPU at a different micro-batch/context setup was faster. Placement, repeated model state, context growth, and scheduler splits can matter as much as raw weight fit.

## Mismatched-card report

A [community report](https://www.reddit.com/r/LocalLLM/comments/1x5quun/running_qwen3827b_at_128k_context_on_an_rtx_5060/) describes Qwen3.8-27B IQ3_S at 128K context on an RTX 5060 Ti 16 GB plus GTX 1080 8 GB. The author used a custom llama.cpp CUDA build, layer splitting with ratio `4,1`, Q8 KV cache, and MTP speculative decoding, and reported roughly 21.9 generated tokens/sec over a long run. The author says the initially attempted stock backend did not support the GTX 1080.

This is evidence that uneven layer splits can use a newer/older GPU pair, but the speed is not transferable: the faster card, custom build, model quant, cache, speculative decoding, and task length all differ from our setup. The post also illustrates why the smaller/slower GPU's cache allocation can make an apparently balanced split fail.

## Pascal build and quantization constraints

NVIDIA's [CUDA architecture guidance](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) says CUDA 13 removes NVCC offline compilation for architectures below compute capability 7.5. Its guidance is to keep CUDA Toolkit 12.9 for compiling applications targeting Pascal; the R580 driver branch continues to support pre-7.5 GPUs through its stated lifecycle. The [llama.cpp CUDA build configuration](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/CMakeLists.txt) identifies compute capability 6.1 as Pascal and includes it in its pre-CUDA-13 architecture list.

The [bitsandbytes installation guide](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx) currently lists compute capability 6.0+ for NF4/FP4 and 8-bit optimizer/quantization support, while LLM.int8 requires 7.5+. This makes some Transformers-based quantization/training experiments plausible on Pascal, but it does not guarantee that a particular PyTorch wheel, model, runtime, or two-GPU training path will work. Confirm the exact environment before relying on it.

## What this changes in our roadmap

- Add an explicit Pascal build profile. Verify the live system first; when compiling CUDA code for these cards, validate a pinned toolkit/build that actually emits `sm_61` code. Keep driver version and toolkit version as separate fields.
- Use a supported llama.cpp layer-split path as the initial inference baseline if it passes the compatibility check. Record per-GPU tensor split, layer placement, KV placement, memory fit margin, and scheduler graph/split counts where available.
- Benchmark each card alone, both cards together, and at least a few uneven split ratios. Select ratios from measured per-card memory and throughput, not advertised VRAM alone.
- Treat long-context decay and model architectures with repeated/recurrent state as explicit risk cases. Record speed at prompt start and after a fixed generated-token count, not just one short average.
- Keep custom patches and CUDA-graphs-on-Pascal experiments outside the baseline until we can reproduce them and verify output quality.
- Compare Transformers/Accelerate or other runtimes only as separate backend experiments with their own pinned software and model formats.

## Limits of this research

These sources establish that useful tooling and near-hardware experiments exist. They do not determine the effective capacity, compatibility, or speed of the current Linux Mint host. The reported GTX 1070 results use two GTX 1070s rather than a GTX 1070 Ti + GTX 1070 pair, Windows rather than Mint, a specific model, an 8K context, and a local patch. Our hardware scan and baseline runs remain necessary.

The MiniCPM5 and Ternary Bonsai results above are single-RTX-3060 reports on different model architectures and runtimes/settings. Treat them as leads for controlled reproduction, not as direct performance estimates for the current two-card setup. Community posts may describe newer model releases and custom kernels; preserve a tested-on date and exact source revision when we revisit them.
