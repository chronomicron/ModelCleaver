# Model Cleaver

Model Cleaver is a reproducible project for finding useful local language models that fit on limited-VRAM GPUs. It will compare model compression, GPU placement, context and KV-cache choices, and optional CPU offload, then report memory use, speed, and task quality.

The first test case is a Linux Mint computer with two older NVIDIA GPUs. The method and experiment records are intended to be repeatable with future model releases and other GPU combinations.

## Goal

Start with models slightly larger than the practical memory budget, reduce them only as much as needed, and place them across the available GPUs while retaining useful quality and speed.

Two 8 GiB cards provide 16 GiB of nominal combined capacity, not one shared memory pool. Each card must have room for its assigned weights, runtime buffers, and share of the KV cache. Model file size is recorded separately from actual per-GPU memory use.

For each model and hardware pairing, we want to answer:

- Does it fit fully on one GPU or across both GPUs?
- Which supported quantization and split settings fit at each tested context length?
- What are peak memory use, prompt-processing speed, and generation speed?
- How much task quality remains after each compression or runtime change?
- Does CPU or KV-cache offload help, and what speed or memory tradeoff does it introduce?

## Initial test hardware

These details are a **historical baseline**, not yet verified on the active machine:

| GPU | Recorded VRAM | Architecture | Compute capability |
| --- | ---: | --- | ---: |
| NVIDIA GeForce GTX 1070 Ti | 8 GiB | Pascal | 6.1 |
| NVIDIA GeForce GTX 1070 | 8 GiB | Pascal | 6.1 |

A saved diagnostic also reported that a basic Triton kernel ran on both cards. Before benchmarking, we must inspect the active GPUs, driver, CUDA/runtime stack, device connection, and available memory. Every result will record what was actually detected.

## Experiment method

Each experiment pairs a pinned **model profile** with a measured **hardware profile** and a fixed **workload profile**.

1. **Inspect hardware.** Record each GPU independently, usable memory, driver and runtime details, and the connection between cards.
2. **Pin a model candidate.** Record its source, exact revision, architecture, tokenizer or chat template, and original artifact hashes. Prefer candidates near or slightly above measured capacity over models that already fit easily or require extreme reduction.
3. **Create reduced variants from the original.** Begin with supported quantization levels and, where practical, mixed-precision variants. Do not repeatedly requantize an already reduced artifact.
4. **Try placements.** Measure each card alone, both cards together, and optional CPU layer offload. Try tensor splitting only when the chosen runtime and model support it.
5. **Vary context and KV-cache settings.** Record GPU-resident KV, quantized KV, and KV offload separately. CPU-executed layers and GPU access to host-resident weights are also distinct strategies.
6. **Measure and compare.** Use the same fixed prompts and task checks. Collect per-GPU and system-memory peaks, prompt-processing speed, and generation speed.

Compression methods have different costs and compatibility limits:

- **Quantization** reduces weight precision and is the first method to evaluate.
- **Mixed precision** keeps selected tensors or layers at higher precision when supported by the conversion and inference tools.
- **Structured pruning** changes model structure and must be exportable and supported by the target runtime.
- **Distillation** trains a smaller student to retain selected capabilities; it does not shrink the teacher in place.
- **LoRA and other fine-tuning** change task behavior but do not by themselves reduce the base model's inference footprint. Measure a merged and quantized result separately.

No compression or placement result is assumed to work until it has been run on the target hardware and checked for quality.

## What each benchmark records

- Model name, architecture, revision, source, tokenizer/chat template, and input/output hashes
- Original and transformed model file sizes, weight format, reduction settings, and conversion tool/version
- Inference runtime, version, build options, command line, and relevant environment settings
- GPU model, VRAM, compute capability when available, driver, CUDA/runtime version, device order, and interconnect
- Device placement and split settings, including CPU or host-memory offload
- Context length, prompt and generation lengths, batch settings, and KV-cache format/location
- Peak memory per GPU, system RAM use, whether all weights stayed on the GPUs, and OOM or fallback behavior
- Prompt-processing speed, generation speed, and repeat count
- Fixed task-quality checks, scores, and enough output detail to reproduce the evaluation

Changes to model weights are recorded separately from runtime-only changes. Fully GPU-resident and hybrid CPU/GPU results are reported separately.

## Planned milestones

1. **Hardware and runtime inventory:** verify the Linux Mint host and select a model/runtime combination with tested support for the cards.
2. **Capacity baseline:** measure representative candidates on each GPU alone and on both together at several context lengths. Include fully GPU-resident and optional hybrid runs.
3. **Compression and placement sweep:** compare reduced variants and supported splits around the fit boundary; report memory, speed, and quality together.
4. **Reusable profiles:** repeat the method for other model revisions and hardware combinations, including mismatched cards.
5. **Advanced reductions:** investigate structured pruning, distillation, fine-tuning, and specialized runtimes as separate experiments with their own compatibility and quality records.

The useful limit is not merely the largest model that starts. It is the largest configuration that meets stated memory, speed, context, and quality requirements.

## Reproducibility principles

- Pin model revisions, tools, runtimes, and relevant build settings.
- Preserve the original model artifact and create each reduced variant from that source.
- Keep raw logs and machine-readable measurements alongside summary tables.
- Compare configurations using the same hardware, context, prompts, and quality checks wherever possible.
- Report failures and unsupported combinations; do not infer support from advertised VRAM or a successful run on a different GPU generation.
- Treat every model and hardware pairing as a separate experiment that can be repeated later.

## Project status

This repository is at the planning stage. No model compatibility, compression quality, fit limit, or speed result is claimed yet. The first implementation should begin with read-only hardware discovery and a small, auditable benchmark path before adding automated model transformation or training workflows.
