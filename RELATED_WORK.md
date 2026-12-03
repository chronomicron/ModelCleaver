# Prior Work and Research Leads

Research checked on 2026-12-03. This note records existing tools and reported results that can guide Model Cleaver's experiments. Documentation describes supported features; issue reports and forum posts are leads, not independently reproduced results.

## Findings at a glance

1. **Multi-GPU inference is already supported by llama.cpp.** Its current guide describes layer splitting, per-device split ratios, memory fit targets, KV-cache placement, and an experimental tensor-split path.
2. **There is a very close Pascal datapoint.** A contributor reported a two-GTX-1070 layer-split test and a roughly 49% decode improvement from a local, model-specific state-placement patch on Inkling 2 Mini. The proposed fix is still an open pull request.
3. **Mismatched GPUs can work, but their memory and compute contributions differ.** A community post reports Qwen3.8-27B on an RTX 5060 Ti 16 GB plus GTX 1080 8 GB, using a custom build and uneven layer split.
4. **Pascal makes the software stack a first-class project risk.** NVIDIA CUDA 13 no longer supports offline compilation below compute capability 7.5; CUDA 12.9 still lists Pascal 6.1. Current bitsandbytes documentation lists some quantization features for compute capability 6.0+, while LLM.int8 requires 7.5+.
5. **Transformers/Accelerate is another placement path.** It supports explicit or automatically generated maps across GPU and CPU, with memory limits per device; sequential layer placement reduces transfers.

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
