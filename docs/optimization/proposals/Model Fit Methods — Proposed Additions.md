# Model Fit Methods — Proposed Additions

Review draft for the [maintained Model Fit methods catalog](../catalog/MODEL_FIT_METHODS.md). Compiled 7 December 2026. Nothing here has been run on the two-Pascal-GPU machine; all Pascal statements are either documented by a source or explicitly marked as a projection.

## How to read the evidence labels

- **Documented** — stated in official documentation, a paper, or the project's own README. Still not a guarantee on our hardware.
- **Compatible / candidate** — supported on paper for our stack, but no source confirms it on Pascal specifically.
- **Report** — a user, blog, or issue report. Useful lead, not verified.
- **Research method** — published technique, typically needing training or a research codebase.
- **Projection** — our inference from hardware facts. Not measured, not sourced as a result.

---

## 1. Short list: the most useful additions

1. **llama.cpp MoE expert-offload controls** (`--cpu-moe`, `--n-cpu-moe`, `-ot`, `--moe-cache-mib`). The single biggest gap: it lets a MoE model keep attention and shared weights on the GPUs while experts live in RAM or stream on demand ([llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)).
2. **PyTorch's Pascal ceiling (cu126 wheels) and the CUDA 12.x build requirement.** This constrains every PyTorch-based tool below and is not in the catalog ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)).
3. **The MMQ/DP4A path on Pascal, with `-DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_F16=OFF`.** Pascal's FP16 rate is 1/64 of FP32, so the INT8-DP4A path is not a micro-optimization, it is the main compute path ([GTX 1070 specs](https://www.techpowerup.com/gpu-specs/nvidia-geforce-gtx-1070-founders-edition.b10935), [P40 build notes](https://github.com/ggml-org/llama.cpp/discussions/25978)).
4. **P2P verification for the 1070 Ti + 1070 pair.** Same-architecture Pascal pairs have had P2P work on the stock 580 driver, which changes what tensor parallelism costs ([P2P guide, Pascal notes](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md)).
5. **HQQ** for calibration-free 4/3/2/1-bit weight quantization when no calibration set is available ([HQQ repo](https://github.com/mobiusml/hqq)).
6. **n-gram / prompt-lookup speculative decoding** in llama.cpp — speedup with no draft model, so no extra VRAM ([llama.cpp speculative decoding docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)).
7. **bitsandbytes 4-bit (NF4/FP4)** as a documented compute-capability-6.0+ path, distinct from LLM.int8() which needs 7.5 ([bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/installation)).
8. **ik_llama.cpp** as an alternative runtime with extra quantization types and better hybrid CPU/GPU behaviour ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)).
9. **KTransformers, PowerInfer, FlexGen, AirLLM** — four distinct offload architectures worth recording even though three look poor fits for Pascal ([KTransformers](https://github.com/kvcache-ai/ktransformers), [PowerInfer](https://github.com/Tiiny-AI/PowerInfer), [FlexGen](https://github.com/FMInference/FlexGen), [AirLLM](https://github.com/lyogavin/airllm)).
10. **PagedAttention and RadixAttention** as the reference designs for KV-cache memory management and prefix reuse ([PagedAttention paper](https://arxiv.org/html/2309.06180), [RadixAttention paper](https://arxiv.org/html/2312.07104)).
11. **Wanda and Minitron** to complete the pruning section: one-shot pruning without retraining, and structured pruning plus distillation ([Wanda](https://arxiv.org/html/2306.11695), [Minitron](https://arxiv.org/html/2407.14679v1)).
12. **Non-NVIDIA runtimes**: Vulkan, OpenVINO/NNCF, IPEX-LLM, MLC-LLM — needed for the "other vendors" requirement ([Vulkan notes](https://refusalrate.com/llama-cpp-vulkan), [OpenVINO weight compression](https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/weight-compression.html), [IPEX-LLM](https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Overview/KeyFeatures/inference_on_gpu.html), [MLC-LLM](https://llm.mlc.ai/docs/compilation/configure_quantization.html)).

---

## 2. Proposed Markdown section for the [Model Fit methods catalog](../catalog/MODEL_FIT_METHODS.md)

The items below are written to slot under the catalog's existing headings. Each carries the fields the catalog already uses, plus an evidence label.

### Runtime placement and memory use

#### MoE expert offload controls in llama.cpp

- **Method and benefit.** Keep attention, shared experts, and dense layers on the GPU while routing experts to system RAM or a bounded GPU cache. Affects GPU weight memory and placement; the model artifact is unchanged.
- **Weights, runtime, or both.** Runtime settings only.
- **Flags** (documented): `--cpu-moe` (all MoE expert tensors on CPU), `--n-cpu-moe N` (keep experts of the first N layers on CPU), `-ot` / `--override-tensor` for per-tensor placement patterns, `--moe-cache-mib` to cap the GPU-side expert cache, and `--moe-cache-cpu-share` to tune the host-side share ([llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)).
- **Tradeoffs.** Each expert that misses the cache is fetched over PCIe during decode, so token latency depends on cache hit rate and link bandwidth. Quality is unchanged because weights are not modified. Should be tested with `--moe-cache-mib` at several values, since too small a cache converts every token into a transfer.
- **Compatibility.** llama.cpp only, GGUF format. Requires an architecture the runtime recognizes as MoE. The `--n-cpu-moe` semantics are reported inconsistently: the server documentation describes the first N layers, while a community guide describes counting from the highest-numbered layers ([llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [MoE offload guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)). Confirm against the load log rather than trusting the flag name.
- **Pascal practicality.** Plausible and worth a test: the mechanism is PCIe traffic plus CPU work, not a tensor-core feature. Speed will be limited by PCIe and by how much of the model is dense. No Pascal-specific report found, so treat expected throughput as unknown.
- **First experiment.** Take one small MoE GGUF that does not fit in 16 GB combined VRAM, run `-ngl 99 --cpu-moe`, then repeat with `--n-cpu-moe` at 4, 8, 12 and `--moe-cache-mib` at 512/1024/2048. Record prompt-processing and decode tokens/s and peak VRAM per card.
- **Evidence level.** Documented for the flags; performance on Pascal unknown.
- **Sources.** [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (accessed 7 Dec 2026); [MoE expert streaming write-up](https://huggingface.co/blog/moe-expert-streaming) (accessed 7 Dec 2026).

#### KV cache placement and cap in llama.cpp

- **Method and benefit.** Move the KV cache out of VRAM (`-nkvo` / `--no-kv-offload`) or cap the host-side prompt cache (`--cache-ram`). Affects KV-cache memory and GPU placement.
- **Weights, runtime, or both.** Runtime only.
- **Tradeoffs.** Offloading KV frees VRAM for weights or larger batches but adds PCIe traffic on every attention read, which usually hurts decode more than it helps. The catalog already covers `--cache-ram`; the new element is that KV offload is a separate, documented switch ([llama.cpp server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)).
- **Compatibility.** llama.cpp, GGUF; interacts with the Flash Attention setting, so check the combination in the load log.
- **Pascal practicality.** Mechanism is architecture-neutral; the cost is bandwidth, and Pascal cards have no advantage there. Uncertain whether it ever beats simply using a smaller quant.
- **First experiment.** Same model, same context, `-nkvo` on versus off; measure decode tokens/s and VRAM headroom gained. If the VRAM gain does not buy a larger quant or longer context, drop the idea.
- **Evidence level.** Documented for the flag; no measured benefit claimed.
- **Sources.** [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (accessed 7 Dec 2026).

#### KTransformers (CPU/GPU hybrid MoE execution)

- **Method and benefit.** Runs MoE models with expert computation on CPU and attention/other work on GPU, with hand-written CPU kernels (AMX/AVX-class) for the expert path. Affects GPU weight memory, system RAM, and CPU work.
- **Weights, runtime, or both.** Runtime placement; optional quantized formats.
- **Tradeoffs.** Very large models become runnable on modest GPUs, but throughput is dominated by CPU math and memory bandwidth. Requires a specific stack and is oriented to recent Intel server CPUs and recent GPU features.
- **Compatibility.** The project documents DeepSeek-family MoE serving and a Python/PyTorch-based injection path ([KTransformers repo](https://github.com/kvcache-ai/ktransformers), [DeepSeek tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md)). Published at SOSP 2025 ([paper](https://dl.acm.org/doi/pdf/10.1145/3731569.3764843)).
- **Pascal practicality.** Poor fit. The design assumes modern CPU ISA extensions for the expert path and a recent PyTorch, and Pascal is outside PyTorch's current binary support ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)). Record as a reference architecture, not a candidate.
- **First experiment.** None proposed on the Pascal rig. If a modern box is available, the useful measurement is expert-path tokens/s versus llama.cpp `--cpu-moe` on the same model.
- **Evidence level.** Documented by authors and peer-reviewed; not reproduced here.
- **Sources.** [KTransformers](https://github.com/kvcache-ai/ktransformers) (accessed 7 Dec 2026); [SOSP 2025 paper](https://dl.acm.org/doi/pdf/10.1145/3731569.3764843) (2025).

#### PowerInfer (activation-locality hot/cold neurons)

- **Method and benefit.** Exploits the observation that a small set of neurons activates for most inputs; keeps "hot" neurons on GPU and computes "cold" ones on CPU. Affects GPU weight memory, system RAM, and CPU work.
- **Weights, runtime, or both.** Runtime placement plus an offline profiling pass that decides hot vs cold.
- **Tradeoffs.** The win depends entirely on activation sparsity, which in turn depends on the model using ReLU-style activations. Dense-activation models lose the benefit. Adds a profiling step and a custom runtime.
- **Compatibility.** Custom inference engine; the project's own models and evaluation are documented for ReLU-sparsified Llama variants ([PowerInfer repo](https://github.com/Tiiny-AI/PowerInfer), [PowerInfer-2 paper](https://arxiv.org/html/2406.06282v2)).
- **Pascal practicality.** Unlikely to be practical: it needs a PyTorch-era custom stack and the paper's gains are reported on newer consumer GPUs. Its idea, however, is a useful frame for reading activation-sparsity claims.
- **First experiment.** Not on the Pascal rig. The cheap analogue is measuring how much of a model's FFN actually matters per token, which the catalog's existing sensitivity work already covers.
- **Evidence level.** Documented research system; not reproduced.
- **Sources.** [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) (accessed 7 Dec 2026); [PowerInfer-2 paper](https://arxiv.org/html/2406.06282v2) (2024).

#### FlexGen (GPU/CPU/disk hierarchical offload)

- **Method and benefit.** Searches a placement plan across GPU, CPU, and disk, with 4-bit weight and KV-cache quantization, targeting throughput rather than latency. Affects GPU weight memory, KV memory, system RAM, and speed.
- **Weights, runtime, or both.** Both: quantizes weights and cache, and changes placement.
- **Tradeoffs.** Optimized for large batch sizes and offline throughput; single-stream latency is very poor. The published result is a throughput-oriented configuration, not an interactive one ([FlexGen paper](https://arxiv.org/html/2303.06865)).
- **Compatibility.** Research codebase from 2023 (ICML 2023), with its own model support ([FlexGen repo](https://github.com/FMInference/FlexGen)). Expect dependency rot.
- **Pascal practicality.** The idea (explicit placement search including disk) is directly relevant to a two-card 16 GB box, but the code is not a realistic runtime for Pascal today. Record the placement-search idea, not the implementation.
- **First experiment.** Not the code. Instead, borrow the framing: for a fixed model, enumerate placements (both GPUs / one GPU + RAM / both + RAM) and report the throughput-latency Pareto set, which the catalog's planner already recommends.
- **Evidence level.** Peer-reviewed research; implementation stale.
- **Sources.** [FlexGen paper](https://arxiv.org/html/2303.06865) (ICML 2023); [FlexGen](https://github.com/FMInference/FlexGen) (accessed 7 Dec 2026).

#### AirLLM (layer-by-layer disk streaming)

- **Method and benefit.** Loads and executes one transformer layer at a time from disk, so the resident set is a layer rather than the whole model. Affects GPU weight memory and system RAM; needs fast disk.
- **Weights, runtime, or both.** Runtime streaming; optional quantization of stored layers.
- **Tradeoffs.** Extremely slow — the project makes a feasibility claim, not a speed claim — and every token re-reads weights unless layers are cached. Disk endurance and capacity become constraints.
- **Compatibility.** Python package layered on PyTorch; documented for common Llama-family architectures ([AirLLM repo](https://github.com/lyogavin/airllm)).
- **Pascal practicality.** Blocked in practice by the PyTorch binary ceiling rather than by the GPUs ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)). Conceptually it is the extreme end of the offload spectrum and worth one line in the catalog as such.
- **First experiment.** None proposed; a single-token latency measurement would only confirm it is unusable interactively.
- **Evidence level.** Project claim (large model on small GPU); no independent benchmark found.
- **Sources.** [AirLLM](https://github.com/lyogavin/airllm) (accessed 7 Dec 2026).

#### Verify P2P before choosing a parallelism mode

- **Method and benefit.** Check whether the two cards can copy directly into each other's memory before assuming every cross-GPU transfer goes through host RAM. Affects placement, inference speed, and throughput. This is a measurement, not an optimization.
- **Weights, runtime, or both.** Neither; it changes which runtime strategy is worth trying.
- **Why it is not settled.** NVIDIA's driver disables P2P for GeForce boards by default, and CUDA refuses peer access between different architectures ([P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus), [Tom's Hardware](https://www.tomshardware.com/news/nvidia-confirms-geforce-cards-lack-p2p-support)). But a documented test rig got working P2P between two Pascal P106-090 cards on NVIDIA's stock 580 driver with no patch, verified byte-exact ([Pascal P2P notes](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md)). The same rig found no peer access for a mixed Pascal + Turing pair ([test-rig log](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/results/test-rig-session.md)).
- **Consequence for a GTX 1070 Ti + GTX 1070 pair.** Both are GP104, i.e. the same architecture, which is the case where peer access is not refused on architectural grounds. Whether it works depends on the driver branch and the PCIe topology. This is a projection from the compatibility notes, not a result.
- **First experiment.** Run `nvidia-smi topo -p2p r` and a P2P bandwidth test, then compare `--split-mode layer` against `--split-mode tensor` on the same model and report both. If peer access is absent, expect tensor parallelism to pay a host-RAM round trip per layer.
- **Compatibility.** CUDA only; a Vulkan build cannot use CUDA P2P, and the same guide notes Vulkan tensor parallel instead all-reduces through shared video memory ([compatibility notes](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/compatibility.md)).
- **Evidence level.** Documented for other Pascal cards; unknown for this pair.
- **Sources.** [P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) (accessed 7 Dec 2026); [Pascal and Volta notes](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md) (accessed 7 Dec 2026).

### Weight representation and quantization

#### HQQ (half-quadratic quantization)

- **Method and benefit.** Post-training weight quantization that needs no calibration data; the authors report 4-, 3-, 2- and 1-bit configurations. Affects model artifact size and GPU weight memory.
- **Weights, runtime, or both.** Weights (produces a quantized model); runtime kernel needed to execute it.
- **Tradeoffs.** Avoids the calibration-set dependency that GPTQ/AWQ-style methods carry, which matters when the target domain is unknown. Quality at very low bit widths is the risk, and the authors' comparisons are their own. Kernel support is narrower than GGUF's.
- **Compatibility.** PyTorch, with integrations in Hugging Face Transformers; the project documents CUDA kernel backends ([HQQ repo](https://github.com/mobiusml/hqq), [Transformers quantization docs](https://huggingface.co/docs/transformers/main//quantization)).
- **Pascal practicality.** Uncertain, for a stack reason rather than a math reason: HQQ needs a PyTorch that still ships sm_61 kernels, which now means a cu126 build ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)). Whether HQQ's kernels are compiled for Pascal is not documented — test before planning around it.
- **First experiment.** Quantize a small model to 4-bit and 2-bit with HQQ at a pinned cu126 PyTorch, then compare perplexity and tokens/s against the same model in GGUF Q4_K_M under llama.cpp. The interesting question is whether HQQ's 2-bit is usable where GGUF's 2-bit is not.
- **Evidence level.** Documented by authors; quality claims not independently reproduced here.
- **Sources.** [HQQ repository](https://github.com/mobiusml/hqq) (accessed 7 Dec 2026); [HQQ authors' write-up](https://mobiusml.github.io/hqq_blog/) (Nov 2023).

#### bitsandbytes 4-bit (NF4/FP4) and the LLM.int8() floor

- **Method and benefit.** 4-bit weight quantization with NF4 or FP4 data types, usable directly in PyTorch model loading. Affects artifact size and GPU weight memory.
- **Weights, runtime, or both.** Weights, executed by bitsandbytes kernels at runtime.
- **Tradeoffs.** Convenient and well integrated, but the fast paths assume modern tensor-core layouts; on Pascal, memory savings should be expected without the usual speedup. LLM.int8() is a separate feature with a higher hardware floor.
- **Compatibility (documented).** The project's installation notes give compute capability 6.0+ as the supported floor, with LLM.int8() requiring 7.5+ ([bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/installation), [bitsandbytes repo](https://github.com/bitsandbytes-foundation/bitsandbytes)). That makes NF4/FP4 the rare 4-bit path explicitly documented to include Pascal.
- **Pascal practicality.** Best documented candidate among PyTorch-native quantizers, subject to the cu126 wheel ceiling ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)). Whether throughput improves is a separate, unverified question.
- **First experiment.** Load the same model in NF4 and in bf16/fp16 under a cu126 PyTorch, measure peak VRAM and tokens/s. If VRAM drops and speed does not collapse, it is usable as a memory tool only.
- **Evidence level.** Documented for hardware support; no Pascal performance claim.
- **Sources.** [bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/installation) (accessed 7 Dec 2026).

#### torchao (int4/int8/float8 weight-only and QAT)

- **Method and benefit.** PyTorch-native quantization toolkit covering weight-only int4/int8, float8, and quantization-aware training. Affects artifact size, GPU weight memory, and in the QAT case model quality.
- **Weights, runtime, or both.** Both: it defines quantized tensor types and the kernels that run them.
- **Tradeoffs.** Tight PyTorch coupling means it inherits PyTorch's architecture support. The project reports substantial speed and memory gains for int4 Llama-3-8B on supported hardware ([torchao docs](https://docs.pytorch.org/ao/main/)) — those are project claims on unspecified hardware and should not be assumed portable.
- **Compatibility.** Recent PyTorch required. No minimum compute capability is stated in the documentation reviewed, so Pascal support is simply unknown.
- **Pascal practicality.** Two stacked uncertainties: the PyTorch wheel must still contain sm_61 kernels, and the int4 kernels must be compiled for it ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)). Low priority until someone reports it working.
- **First experiment.** Only after bitsandbytes NF4 is measured; run the same model through torchao int4 and compare. Do not budget time for it first.
- **Evidence level.** Documented toolkit; Pascal support undocumented.
- **Sources.** [torchao documentation](https://docs.pytorch.org/ao/main/) (accessed 7 Dec 2026).

#### SmoothQuant (W8A8)

- **Method and benefit.** Migrates quantization difficulty from activations to weights so both can be 8-bit, enabling integer matmuls. Affects GPU weight memory, activation memory, and speed.
- **Weights, runtime, or both.** Both: produces an 8-bit model and requires an INT8 kernel path.
- **Tradeoffs.** Published speedups and roughly halved memory are reported for tensor-core INT8 paths ([SmoothQuant paper](https://proceedings.mlr.press/v202/xiao23c), ICML 2023). Pascal has INT8 DP4A but no tensor cores, so those speedups are not expected to transfer — a projection, not a measurement.
- **Compatibility.** Reference implementations target FasterTransformer/TensorRT-style serving stacks, which are Ampere-and-later oriented. Not a llama.cpp format.
- **Pascal practicality.** Poor. The technique is worth knowing because it explains why W8A8 differs from weight-only quantization, but there is no documented Pascal path.
- **First experiment.** None proposed on this hardware.
- **Evidence level.** Peer-reviewed; not applicable to this stack as documented.
- **Sources.** [SmoothQuant, ICML 2023](https://proceedings.mlr.press/v202/xiao23c) (2023).

#### ik_llama.cpp quantization types (IQK, Trellis)

- **Method and benefit.** A llama.cpp fork adding quantization types not in upstream, plus repacking and CPU-oriented kernels. Affects artifact size, GPU weight memory via smaller quants, and speed.
- **Weights, runtime, or both.** Both: new quant formats and matching kernels.
- **Tradeoffs.** A fork tracks upstream with a lag, so features and bug fixes arrive late; its own README states the last upstream sync was August 2024 ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)). Quant types are incompatible with upstream tooling, which matters for reproducibility.
- **Compatibility.** GGUF-derived format, CUDA and CPU backends, with documented BitNet and MoE work ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)).
- **Pascal practicality.** Uncertain and worth a measurement: the fork's stated focus is CPU and hybrid CPU/GPU performance, which is exactly the shape of a two-8 GB-GPU plus system-RAM setup. Whether its CUDA kernels are tuned for Pascal is not documented.
- **First experiment.** Same model, same quant level, `llama-bench` under upstream and under the fork, on (a) both GPUs and (b) one GPU plus CPU offload. Report prompt-processing and decode separately.
- **Evidence level.** Documented fork; performance claims are the maintainer's.
- **Sources.** [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (accessed 7 Dec 2026).

#### MLC-LLM compiled quantization

- **Method and benefit.** Compiles a model plus quantization scheme into a device-specific library via Apache TVM, with `q4f16_1`-style 4-bit group quantization. Affects artifact size and GPU weight memory; the compilation step is also where device-specific code generation happens.
- **Weights, runtime, or both.** Both: a converted, quantized artifact plus a compiled library.
- **Tradeoffs.** Portability comes at the cost of a build step per model and per device, and a smaller quantization menu than GGUF: the documented set is `q0f16`, `q0f32`, `q3f16_1`, `q4f16_1`, `q4f32_1`, and an explicitly unstable `q4f16_awq` ([MLC-LLM quantization docs](https://llm.mlc.ai/docs/compilation/configure_quantization.html)).
- **Compatibility.** CUDA, ROCm, Vulkan, Metal, WebGPU backends, with `--device` selecting at compile and run time ([MLC-LLM repo](https://github.com/mlc-ai/mlc-llm)).
- **Pascal practicality.** Unknown but interesting: because code is generated per target, an sm_61 build is conceivable, and the Vulkan backend sidesteps CUDA entirely. No source found confirming Pascal works, so this is a lead rather than a candidate.
- **First experiment.** Compile one small model with `q4f16_1` for `cuda` and for `vulkan`, run both on one card, and record whether the library loads and what tokens/s results. A load failure is itself a useful negative result.
- **Evidence level.** Documented framework; Pascal support undocumented.
- **Sources.** [MLC-LLM quantization configuration](https://llm.mlc.ai/docs/compilation/configure_quantization.html) (accessed 7 Dec 2026); [MLC-LLM](https://github.com/mlc-ai/mlc-llm) (accessed 7 Dec 2026).

### Active inference memory (KV cache and context)

#### PagedAttention

- **Method and benefit.** Stores the KV cache in fixed-size blocks with a page table instead of contiguous per-sequence buffers, removing fragmentation and enabling cache sharing. Affects KV-cache memory and throughput.
- **Weights, runtime, or both.** Runtime memory management; no weight change.
- **Tradeoffs.** The paper reports that existing systems waste 60–80% of KV memory and that paging enables 2–4× throughput improvements ([PagedAttention paper](https://arxiv.org/html/2309.06180), SOSP 2023). Those numbers are measured against the systems the authors compared, not against llama.cpp today.
- **Compatibility.** Implemented in vLLM, which requires compute capability 7.5 or newer, so it is not a Pascal runtime ([vLLM GPU installation docs](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)).
- **Pascal practicality.** Not usable. Its value to the catalog is conceptual: it shows that KV allocation strategy, not just KV precision, is a first-class memory lever.
- **First experiment.** None on this hardware; instead record the design as the reason to prefer runtimes that bound KV growth per sequence.
- **Evidence level.** Peer-reviewed.
- **Sources.** [PagedAttention, SOSP 2023](https://arxiv.org/html/2309.06180) (2023).

#### RadixAttention / prefix sharing

- **Method and benefit.** Keeps KV blocks for shared prompt prefixes and reuses them across requests via a radix tree, so repeated system prompts and few-shot preambles are prefilled once. Affects KV-cache memory and prefill compute.
- **Weights, runtime, or both.** Runtime only.
- **Tradeoffs.** Gains scale with prefix reuse; a workload of unique long prompts sees little benefit while paying bookkeeping and memory-retention costs. Evaluated in the SGLang system ([RadixAttention paper](https://arxiv.org/html/2312.07104), NeurIPS 2024).
- **Compatibility.** SGLang, and comparable caching exists in other servers; not a llama.cpp feature in this form.
- **Pascal practicality.** Not directly usable, and SGLang-class servers sit behind the same modern-GPU requirement as vLLM. The practical Pascal analogue is llama.cpp's prompt cache and the catalog's existing history-management advice.
- **First experiment.** On the Pascal rig, the equivalent measurement is repeated-prefix latency with and without a warm prompt cache, which isolates the same effect at smaller scale.
- **Evidence level.** Peer-reviewed.
- **Sources.** [RadixAttention, NeurIPS 2024](https://arxiv.org/html/2312.07104) (2024).

### Inference speed methods

#### n-gram and prompt-lookup speculative decoding in llama.cpp

- **Method and benefit.** Generates draft tokens from the prompt or recent context instead of a draft model, then verifies them in one pass. Affects inference speed only; no extra model, so no extra weight memory.
- **Weights, runtime, or both.** Runtime only.
- **Tradeoffs.** Best on tasks that copy from context — summarization, editing, code repair, retrieval-grounded answers — and near-useless on open-ended generation. The documentation exposes several modes (`ngram-cache`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, plus model-based modes) and tuning flags ([llama.cpp speculative decoding docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)).
- **Compatibility.** llama.cpp with a GGUF model; model-based modes additionally need EAGLE-3 or MTP-capable artifacts, which most models do not ship.
- **Pascal practicality.** One of the better fits in this document: it adds no VRAM pressure, and the verification pass is ordinary batched compute. Acceptance rate is the thing to measure, and it is workload-dependent.
- **First experiment.** Fixed prompt with a long quoted document, one model, speculative off versus each n-gram mode; report tokens/s and acceptance rate. Repeat on an open-ended prompt to show the null result.
- **Evidence level.** Documented feature; no Pascal-specific speed claim.
- **Sources.** [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) (accessed 7 Dec 2026).

#### Lookahead decoding

- **Method and benefit.** Generates and verifies n-grams in parallel using Jacobi-style iteration, with no auxiliary model and no change to outputs. Affects inference speed.
- **Weights, runtime, or both.** Runtime only.
- **Tradeoffs.** Lossless with respect to the base model's output, but adds compute per step; the speedup depends on how many lookahead tokens are accepted. Presented at ICML 2024 ([Lookahead Decoding paper](https://arxiv.org/html/2402.02057)).
- **Compatibility.** Research implementation with its own runtime ([LookaheadDecoding repo](https://github.com/hao-ai-lab/LookaheadDecoding)); not a llama.cpp mode.
- **Pascal practicality.** The mechanism is compute-heavy and Pascal is compute-poor relative to its memory bandwidth, so a projection is that gains would be smaller than on newer cards. Unverified.
- **First experiment.** Not on the Pascal rig; use llama.cpp's n-gram modes first, since they test the same acceptance-rate question with supported tooling.
- **Evidence level.** Peer-reviewed research.
- **Sources.** [Lookahead Decoding, ICML 2024](https://arxiv.org/html/2402.02057) (2024); [reference implementation](https://github.com/hao-ai-lab/LookaheadDecoding) (accessed 7 Dec 2026).

#### LayerSkip (early exit plus self-speculative decoding)

- **Method and benefit.** Trains with layer dropout so early layers can produce usable drafts, then verifies with the full model. Affects inference speed, and the early-exit path can reduce active compute.
- **Weights, runtime, or both.** Both: requires a model trained this way, plus a runtime that implements the early-exit loop.
- **Tradeoffs.** Meta reports up to 2.16× on CNN/DM summarization, 1.82× on coding, and 2.0× on TOPv2 ([LayerSkip, Meta](https://ai.meta.com/research/publications/layerskip-enabling-early-exit-inference-and-self-speculative-decoding/)). Those are the authors' benchmarks on their released models; they do not transfer to an arbitrary checkpoint.
- **Compatibility.** Requires LayerSkip-trained checkpoints; not applicable to existing GGUF models.
- **Pascal practicality.** Blocked by model availability and by the PyTorch ceiling, not by the GPUs.
- **First experiment.** None proposed unless a LayerSkip checkpoint in the target size class appears.
- **Evidence level.** Published by the authors; not reproduced.
- **Sources.** [LayerSkip, Meta AI](https://ai.meta.com/research/publications/layerskip-enabling-early-exit-inference-and-self-speculative-decoding/) (Jun 2024).

### Change model structure

#### Wanda (pruning by weight times activation magnitude)

- **Method and benefit.** One-shot pruning that scores weights by magnitude times input activation norm, requiring no retraining and only a small calibration set. Affects parameter count in principle, artifact size only if the format stores sparse weights.
- **Weights, runtime, or both.** Weights (produces a pruned model), with no runtime change required.
- **Tradeoffs.** Unstructured pruning produces sparse tensors, and dense runtimes do not shrink or speed up for them. The paper's comparisons are against SparseGPT at matched sparsity ([Wanda paper](https://arxiv.org/html/2306.11695), ICLR 2024). Without a sparse kernel, this is a quality experiment, not a memory saving.
- **Compatibility.** PyTorch reference implementation; no GGUF path.
- **Pascal practicality.** Poor as a memory technique: semi-structured sparsity acceleration is a newer tensor-core feature, and Pascal lacks it, so expect dense speed. Marked as a projection.
- **First experiment.** Only if a training-capable box exists; otherwise note it as a method that changes weights without changing what the runtime can exploit.
- **Evidence level.** Peer-reviewed.
- **Sources.** [Wanda, ICLR 2024](https://arxiv.org/html/2306.11695) (2023).

#### Minitron (structured pruning plus distillation)

- **Method and benefit.** Prunes width, depth, and attention heads from a large teacher, then distills to recover quality, producing a genuinely smaller dense model. Affects artifact size, weight memory, and speed; the student needs no special runtime.
- **Weights, runtime, or both.** Weights, permanently.
- **Tradeoffs.** Requires a training pipeline and a teacher model, so it is a project rather than a setting. NVIDIA reports large compression with far fewer training tokens than training from scratch ([Minitron paper](https://arxiv.org/html/2407.14679v1), [NVIDIA Minitron repo](https://github.com/NVlabs/Minitron)).
- **Compatibility.** NeMo-based tooling; output is a standard dense checkpoint that can then be quantized normally.
- **Pascal practicality.** The output would be ideal for Pascal — a smaller dense model in GGUF is exactly what runs well there — but the process needs modern training hardware. Record as an upstream option, not a local one.
- **First experiment.** None locally. The cheap substitute is picking an already-smaller model in the same family, which the catalog's distillation section already implies.
- **Evidence level.** Published by authors; peer-reviewed companion work exists ([paper](https://arxiv.org/html/2408.11796)).
- **Sources.** [Minitron](https://arxiv.org/html/2407.14679v1) (Jul 2024); [NVIDIA Minitron](https://github.com/NVlabs/Minitron) (accessed 7 Dec 2026).

### Other vendors and other runtimes

#### Vulkan backend in llama.cpp

- **Method and benefit.** Runs GGUF models through Vulkan instead of CUDA, covering AMD, Intel, and NVIDIA GPUs with one build. Affects compatibility and speed.
- **Weights, runtime, or both.** Runtime only; same artifacts.
- **Tradeoffs.** Generally slower than a native CUDA build on NVIDIA, and it does not use CUDA P2P, so multi-GPU all-reduce goes through shared memory instead ([compatibility notes](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/compatibility.md)). But it removes the CUDA toolkit version constraint entirely.
- **Compatibility.** Cross-vendor; documented as a first-class llama.cpp backend ([Vulkan build notes](https://refusalrate.com/llama-cpp-vulkan)).
- **Pascal practicality.** Worth one build as a control: if a CUDA build fails or is mis-tuned, Vulkan gives a second data point on whether a slowdown is the model or the backend.
- **First experiment.** Same model, same flags, CUDA build versus Vulkan build on one card; report tokens/s for both. Keep whichever wins per workload.
- **Evidence level.** Documented backend; no Pascal-specific numbers.
- **Sources.** [llama.cpp Vulkan notes](https://refusalrate.com/llama-cpp-vulkan) (accessed 7 Dec 2026).

#### SYCL backend scope

- **Method and benefit.** Intel GPU acceleration path for llama.cpp. Affects compatibility and speed on Intel hardware.
- **Weights, runtime, or both.** Runtime only.
- **Tradeoffs.** The backend documentation is Intel-focused; treat non-Intel SYCL as unsupported rather than as a portability win ([llama.cpp SYCL docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)).
- **Compatibility.** Intel GPUs per the project docs.
- **Pascal practicality.** Not applicable to NVIDIA cards.
- **First experiment.** None.
- **Evidence level.** Documented.
- **Sources.** [llama.cpp SYCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) (accessed 7 Dec 2026).

#### OpenVINO / NNCF weight compression (Intel)

- **Method and benefit.** Compresses weights to INT8 or INT4, with mixed-precision ratios and optional data-aware modes, for Intel CPU, GPU, and NPU execution. Affects artifact size and memory.
- **Weights, runtime, or both.** Both: an exported compressed model plus the OpenVINO runtime.
- **Tradeoffs.** The documentation is explicit that INT4 is a mixed INT4/INT8 scheme with possible accuracy loss, and reports perplexity and size tables per model ([OpenVINO weight compression](https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/weight-compression.html)). Note also its caveat that INT4/INT8 compression may give no speedup on discrete GPUs.
- **Compatibility.** Intel hardware via Optimum Intel and NNCF; not an NVIDIA path ([Optimum Intel docs](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-optimum-intel.html)).
- **Pascal practicality.** Not applicable. Relevant only for the "other vendors" requirement in the catalog.
- **First experiment.** None on this rig.
- **Evidence level.** Documented, with vendor-published measurements.
- **Sources.** [OpenVINO LLM weight compression](https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/weight-compression.html) (accessed 7 Dec 2026).

#### IPEX-LLM low-bit inference (Intel)

- **Method and benefit.** Low-bit optimization (INT4/INT5/INT8) for PyTorch models on Intel CPUs and GPUs. Affects artifact size, memory, and speed.
- **Weights, runtime, or both.** Both.
- **Tradeoffs.** Intel-specific; also offers a llama.cpp backend integration, which is the more interesting entry point for cross-checking GGUF behaviour on Intel GPUs ([IPEX-LLM GPU inference](https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Overview/KeyFeatures/inference_on_gpu.html), [llama.cpp with IPEX-LLM](https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Quickstart/llama_cpp_quickstart.html)).
- **Compatibility.** Intel CPUs and GPUs.
- **Pascal practicality.** Not applicable.
- **First experiment.** None.
- **Evidence level.** Documented.
- **Sources.** [IPEX-LLM](https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Overview/KeyFeatures/inference_on_gpu.html) (accessed 7 Dec 2026).

### Pascal platform constraints (cross-cutting)

These belong together because they gate several methods above.

#### The PyTorch binary ceiling

- **Finding.** PyTorch 2.8 removed Maxwell and Pascal support from its CUDA 12.8 and 12.9 builds, with the release notes directing users to CUDA 12.6 for those architectures ([PyTorch 2.8.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0), [PyTorch dev discussion](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)). Community compatibility tables put the newest working build for Pascal at a cu126 wheel ([GPU compatibility tracker](https://gpucompat.com/errors/no-kernel-image-available/)).
- **Consequence.** Any PyTorch-based method — HQQ, bitsandbytes, torchao, AirLLM, PowerInfer, KTransformers — inherits a pinned, older PyTorch. Record the pin explicitly in any reproduction, because a plain `pip install torch` will produce a binary that cannot run on the card.
- **Evidence level.** Documented by PyTorch; the exact newest working version is a community report and moves over time.

#### CUDA 12.x for llama.cpp builds, and no sm_61 in prebuilt binaries

- **Finding.** CUDA 13.0 removed offline compilation below sm_75, so Pascal needs a CUDA 12.x toolkit, and CMake must be told the target explicitly with `-DCMAKE_CUDA_ARCHITECTURES=61` ([P40 build notes](https://github.com/ggml-org/llama.cpp/discussions/25978), [llama.cpp build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)).
- **Related negative result.** Official prebuilt Windows CUDA packages have been reported to lack sm_61, causing silent CPU fallback or failed layer offload ([llama.cpp issue](https://github.com/ggml-org/llama.cpp/issues/25909)). Treat self-building as the supported path.
- **Evidence level.** Documented for the toolkit change; the prebuilt-binary gap is a report.

#### FP16 is 1/64 rate, so prefer the INT8/DP4A path

- **Finding.** The GTX 1070's rated FP16 throughput is a small fraction of its FP32 rate, the classic 1:64 Pascal ratio ([GTX 1070 specifications](https://www.techpowerup.com/gpu-specs/nvidia-geforce-gtx-1070-founders-edition.b10935)). The same ratio is reported for the Tesla P40, with roughly 47 TOPS INT8 against about 183 GFLOPS FP16 ([P40 build notes](https://github.com/ggml-org/llama.cpp/discussions/25978)).
- **Consequence.** Work that lands in FP16 CUDA cores is disproportionately slow on these cards. The practical response is to route matmuls through the INT8/DP4A path, which on llama.cpp means building with `-DGGML_CUDA_FORCE_MMQ=ON` and `-DGGML_CUDA_F16=OFF` ([P40 build notes](https://github.com/ggml-org/llama.cpp/discussions/25978)).
- **Evidence level.** Hardware specification plus a community build report; not measured on our cards.

---

## 3. Methods that reported improvements

Promising claims that are not independently reproduced. Each entry states exactly what was reported, by whom, and what is missing. None of these is verified, and none was tested on our hardware.

### Pascal-targeted llama.cpp kernel patches

- **Reported.** A patch set targeting `ggml-cuda` for compute capability 6.1 reports "+38.1%" in its headline figure, tested on a GeForce GTX 1070 Founders Edition with 8 GiB at 256 GB/s, and lists the GTX 1070 Ti among supported cards ([sm_61 optimizations](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations)). A companion write-up describes a focused `ggml-cuda` tuning pass on the same card and publishes patches, benchmarks, and a harness ([tuning write-up](https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html)).
- **Who.** An independent developer publishing MIT-licensed patches; not an upstream llama.cpp change.
- **Missing.** What the 38.1% refers to (prefill, decode, or a specific shape) is not clear from the summary, there is no third-party replication, and there is no result for a two-GPU 1070 Ti + 1070 configuration. The patches are gated to `__CUDA_ARCH__ == 610`, which excludes sm_60 parts, so results will not generalize to a Tesla P100.
- **Why it matters to us.** It is the closest published work to our exact GPU. Worth reading before writing our own kernel experiments.

### Pascal patch set with P40 throughput and MTP acceptance figures

- **Reported.** A llama.cpp patch set for Pascal (SM 6.1) covering `mmq_y=96` and unrolling changes; related community reporting cites about 70.8 tokens/s on a Tesla P40 and roughly 79.3% MTP draft acceptance ([pascallama.cpp](https://github.com/madsteph74/pascallama.cpp)).
- **Who.** Independent patch authors, discussed in community channels.
- **Missing.** The repository itself is a patch set, not a benchmark report with methodology; the throughput and acceptance numbers circulated alongside it lack a reproducible harness, model, quant, and context length. Treat the numbers as unattributed until traced to a specific run log.

### KTransformers hybrid MoE serving

- **Reported.** The project documents serving DeepSeek-R1/V3-class MoE models with expert computation on CPU alongside a GPU, using optimized CPU kernels ([KTransformers](https://github.com/kvcache-ai/ktransformers), [DeepSeek tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md)). The design was published at SOSP 2025 ([paper](https://dl.acm.org/doi/pdf/10.1145/3731569.3764843)).
- **Who.** The KTransformers authors and the paper's reviewers.
- **Missing.** No independent replication in this review, and no Pascal result. The reported configurations assume modern Intel server CPUs and recent GPU features; the throughput claim does not carry over to a desktop Pascal box.

### PowerInfer throughput advantage

- **Reported.** The project reports large throughput gains over llama.cpp on a single consumer GPU by exploiting activation locality, keeping hot neurons on GPU and computing cold ones on CPU ([PowerInfer](https://github.com/Tiiny-AI/PowerInfer)).
- **Who.** The PowerInfer research group.
- **Missing.** The gains depend on ReLU-induced activation sparsity, which standard gated models do not have; there is no Pascal measurement, and the runtime is a research codebase. Do not read the headline multiplier as a general claim about dense models.

### FlexGen single-GPU large-model serving

- **Reported.** OPT-175B served on a single 16 GB GPU at roughly one token per second with a large batch, using 4-bit weights and KV cache with GPU/CPU/disk placement ([FlexGen paper](https://arxiv.org/html/2303.06865), ICML 2023).
- **Who.** The FlexGen authors.
- **Missing.** The result is a throughput configuration, not interactive latency, and it is from 2023 hardware and software. There is no Pascal result and the codebase is unlikely to build against a cu126 PyTorch without work.

### AirLLM large-model feasibility

- **Reported.** Running 70B-class models on a single 4 GB GPU by loading layers from disk one at a time ([AirLLM](https://github.com/lyogavin/airllm)).
- **Who.** The AirLLM project.
- **Missing.** No tokens/s figures accompany the headline in the material reviewed, no independent benchmark, and no discussion of disk throughput requirements. Feasibility is not usability.

### HQQ quality parity at low bit width

- **Reported.** Calibration-free quantization that the authors present as competitive with calibration-based methods, down to very low bit widths ([HQQ write-up](https://mobiusml.github.io/hqq_blog/), [HQQ repo](https://github.com/mobiusml/hqq)).
- **Who.** The HQQ authors.
- **Missing.** The comparisons are the authors' own, on their model set and evaluation. No Pascal kernel support is documented, and no independent perplexity comparison against GGUF quants was found.

### ik_llama.cpp performance claims

- **Reported.** The fork states better CPU and hybrid CPU/GPU performance than upstream, plus faster prompt processing for its quantization types and additional CUDA kernels ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)).
- **Who.** The fork's maintainer.
- **Missing.** Claims are relative to unspecified upstream commits and hardware, with no Pascal data. The fork also lags upstream (last sync stated as August 2024), so a comparison must pin both versions or it measures two different codebases.

---

## 4. Corrections to existing catalog entries

Each correction is a factual constraint that changes whether an entry is a viable path for the Pascal machine.

### vLLM TurboQuant presets — the entry implies a Pascal option that does not exist

**Correction.** vLLM's installation documentation states a minimum compute capability of 7.5 for GPU builds, which excludes all Pascal cards including sm_61 ([vLLM GPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)). The catalog's vLLM TurboQuant preset entry should say plainly that this is a lead for Volta-and-newer hardware only, and is not runnable on the two Pascal GPUs.

**Reason.** As written, a reader could spend time trying to install vLLM on a GTX 1070. The failure is at the hardware-support level, before any TurboQuant feature is reached.

### Flash/fused attention — two different things are being conflated

**Correction.** The `flash-attn` library's FlashAttention-2 kernels require Ampere or newer, so the library is not available on Pascal ([FlashAttention hardware note](https://www.runaihome.com/blog/flashattention-only-supports-ampere-gpus-fix-2026/), secondary source). llama.cpp's Flash Attention is a separate implementation inside ggml and its Pascal behaviour must be measured on its own. The catalog entry should not let one stand in for the other, and any Pascal claim about "flash attention" should name which implementation.

**Reason.** A reader could conclude llama.cpp Flash Attention is unavailable on Pascal because the standalone library is, or the reverse. Neither conclusion follows.

### EXL2 / EXL3 — downgrade Pascal practicality from "check" to "likely unsupported"

**Correction.** ExLlamaV2 and ExLlamaV3 do not publish a minimum compute capability in the documentation reviewed ([ExLlamaV2 overview](https://www.runlocalai.co/tools/exllamav2)), but community compatibility surveys list both as unavailable on Pascal, citing Ampere-era assumptions throughout ([obsolete-GPU lab notes](https://github.com/killollik/obsolete-gpu-ai-lab), report). An ExLlamaV3 issue thread also records the surrounding toolchain ceilings for sm_61: CUDA 13 dropping offline compilation below sm_75, and PyTorch dropping Pascal in its cu128 builds ([ExLlamaV3 issue](https://github.com/turboderp-org/exllamav3/issues/512)).

**Reason.** The honest status is "no primary confirmation of Pascal support, with multiple reports against it." That is weaker than the catalog's current framing and should be stated as such rather than as a maybe.

### GPTQ / AWQ — separate the memory saving from the speed expectation

**Correction.** The fast kernel path for GPTQ-family formats is Marlin, which requires SM 8.0 or newer, i.e. Ampere ([GPTQModel troubleshooting](https://github.com/ModelCloud/GPTQModel/wiki/Troubleshooting-and-FAQ), [kernel backend reference](https://github.com/ModelCloud/GPTQModel/wiki/Kernel-Backends-Reference)). On Pascal, these formats can still reduce stored size and VRAM footprint, but the usual speedup should not be assumed, and the GTX 1070's 1:64 FP16 rate makes any FP16 compute path a poor bet ([GTX 1070 specifications](https://www.techpowerup.com/gpu-specs/nvidia-geforce-gtx-1070-founders-edition.b10935)).

**Reason.** The catalog currently treats GPTQ/AWQ as a general quantization choice. The distinction between "saves memory anywhere" and "is fast on tensor-core hardware" is the difference between a useful experiment and a wasted afternoon.

### `GGML_CUDA_FORCE_MMQ` — it is a build option, and its effect on Pascal is disputed

**Correction.** In llama.cpp this is a CMake build option, not a runtime environment variable ([llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)). One report argues that setting it as an environment variable does nothing and that MMQ is already selected on compute capability 6.1 ([environment-variable investigation](https://dev.to/devbrewery/the-critical-env-var-that-did-nothing-1ohi)), while a measured report on a GTX 1660 found forcing MMQ did change behaviour and cost performance at larger batches ([measurement report](https://gist.github.com/Cavemanmining/b1ccb2d1d0e3b414eaab595346566731)). The catalog should present it as a build-time flag to test with a recorded outcome, not as a known win.

**Reason.** If the entry is read as a runtime toggle, the experiment silently does nothing and the negative result is misattributed to Pascal.

### Speculative decoding — name the available modes concretely

**Correction.** llama.cpp now documents a family of draft-generation modes rather than a single draft-model option: n-gram variants, `mod`, EAGLE-3, MTP, and DFlash, with `--spec-type` and `--spec-draft-*` tuning flags ([llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)). The catalog's entry should list these, because the n-gram modes are the only ones that cost no additional VRAM — which is decisive on an 8 GB card.

**Reason.** A reader following the current entry would look for a draft model, conclude the technique is too expensive for 8 GB, and miss the mode that fits.

### Magnitude GTX 1650 / NVFP4 entry — internally inconsistent, needs clarification before it is a target

**Correction (analytical, not sourced to a benchmark).** The existing entry describes a 44 GB NVFP4 artifact running on a 4 GB Turing card. NVFP4 is a Blackwell-era format, and the entry does not explain what executes it on Turing. Treat this as a claim requiring the author's runtime details before it becomes a replication target, and do not list it alongside measurable configurations.

**Reason.** Two of the entry's premises do not obviously fit together. Flagging it prevents the team from budgeting time to reproduce something that may be a description error rather than a result.

### Pascal-specific build and kernel tuning — add the two hard ceilings

**Correction.** Any entry telling readers to tune Pascal kernels should state up front that CUDA 13.0 removed offline compilation below sm_75, so a CUDA 12.x toolkit is required ([P40 build notes](https://github.com/ggml-org/llama.cpp/discussions/25978)), and that PyTorch's cu128 builds dropped Pascal, so a cu126 wheel is the ceiling for PyTorch-side tooling ([PyTorch 2.8 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)).

**Reason.** These are the two constraints most likely to stop a reproduction before it starts, and neither is discoverable from the catalog as written.

---

## 5. Source list

**Quantization methods and tools**

- HQQ repository — https://github.com/mobiusml/hqq (accessed 7 Dec 2026)
- HQQ authors' write-up — https://mobiusml.github.io/hqq_blog/ (Nov 2023)
- Hugging Face Transformers quantization docs — https://huggingface.co/docs/transformers/main//quantization (accessed 7 Dec 2026)
- bitsandbytes installation and hardware support — https://huggingface.co/docs/bitsandbytes/main/installation (accessed 7 Dec 2026)
- bitsandbytes repository — https://github.com/bitsandbytes-foundation/bitsandbytes (accessed 7 Dec 2026)
- torchao documentation — https://docs.pytorch.org/ao/main/ (accessed 7 Dec 2026)
- SmoothQuant, ICML 2023 — https://proceedings.mlr.press/v202/xiao23c (2023)
- ik_llama.cpp — https://github.com/ikawrakow/ik_llama.cpp (accessed 7 Dec 2026)
- MLC-LLM quantization configuration — https://llm.mlc.ai/docs/compilation/configure_quantization.html (accessed 7 Dec 2026)
- MLC-LLM repository — https://github.com/mlc-ai/mlc-llm (accessed 7 Dec 2026)
- OpenVINO LLM weight compression — https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/weight-compression.html (accessed 7 Dec 2026)
- OpenVINO with Optimum Intel — https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-optimum-intel.html (accessed 7 Dec 2026)
- IPEX-LLM GPU inference — https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Overview/KeyFeatures/inference_on_gpu.html (accessed 7 Dec 2026)
- IPEX-LLM with llama.cpp — https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Quickstart/llama_cpp_quickstart.html (accessed 7 Dec 2026)

**Placement, offload, and serving systems**

- llama.cpp server documentation — https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md (accessed 7 Dec 2026)
- MoE offload guide — https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide (accessed 7 Dec 2026)
- MoE expert streaming write-up — https://huggingface.co/blog/moe-expert-streaming (accessed 7 Dec 2026)
- KTransformers — https://github.com/kvcache-ai/ktransformers (accessed 7 Dec 2026)
- KTransformers DeepSeek tutorial — https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md (accessed 7 Dec 2026)
- KTransformers, SOSP 2025 — https://dl.acm.org/doi/pdf/10.1145/3731569.3764843 (2025)
- PowerInfer — https://github.com/Tiiny-AI/PowerInfer (accessed 7 Dec 2026)
- PowerInfer-2 paper — https://arxiv.org/html/2406.06282v2 (2024)
- FlexGen paper — https://arxiv.org/html/2303.06865 (ICML 2023)
- FlexGen — https://github.com/FMInference/FlexGen (accessed 7 Dec 2026)
- AirLLM — https://github.com/lyogavin/airllm (accessed 7 Dec 2026)
- vLLM GPU installation and hardware requirements — https://docs.vllm.ai/en/stable/getting_started/installation/gpu/ (accessed 7 Dec 2026)
- vLLM quantization support — https://docs.vllm.ai/en/stable/features/quantization/ (accessed 7 Dec 2026)

**KV cache and attention**

- PagedAttention, SOSP 2023 — https://arxiv.org/html/2309.06180 (2023)
- RadixAttention, NeurIPS 2024 — https://arxiv.org/html/2312.07104 (2024)
- FlashAttention hardware limitation note — https://www.runaihome.com/blog/flashattention-only-supports-ampere-gpus-fix-2026/ (accessed 7 Dec 2026, secondary)

**Speed**

- llama.cpp speculative decoding — https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md (accessed 7 Dec 2026)
- Lookahead Decoding, ICML 2024 — https://arxiv.org/html/2402.02057 (2024)
- Lookahead Decoding implementation — https://github.com/hao-ai-lab/LookaheadDecoding (accessed 7 Dec 2026)
- LayerSkip, Meta AI — https://ai.meta.com/research/publications/layerskip-enabling-early-exit-inference-and-self-speculative-decoding/ (Jun 2024)

**Structure and training**

- Wanda, ICLR 2024 — https://arxiv.org/html/2306.11695 (2023)
- Minitron — https://arxiv.org/html/2407.14679v1 (Jul 2024)
- Minitron companion paper — https://arxiv.org/html/2408.11796 (2024)
- NVIDIA Minitron — https://github.com/NVlabs/Minitron (accessed 7 Dec 2026)

**Pascal hardware and toolchain**

- GTX 1070 specifications — https://www.techpowerup.com/gpu-specs/nvidia-geforce-gtx-1070-founders-edition.b10935 (accessed 7 Dec 2026)
- PyTorch 2.8.0 release notes — https://github.com/pytorch/pytorch/releases/tag/v2.8.0 (2025)
- PyTorch architecture support update — https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128 (accessed 7 Dec 2026)
- GPU compatibility tracker — https://gpucompat.com/errors/no-kernel-image-available/ (accessed 7 Dec 2026, community report)
- llama.cpp build documentation — https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md (accessed 7 Dec 2026)
- Tesla P40 build and MMQ notes — https://github.com/ggml-org/llama.cpp/discussions/25978 (accessed 7 Dec 2026, community report)
- llama.cpp prebuilt sm_61 issue — https://github.com/ggml-org/llama.cpp/issues/25909 (accessed 7 Dec 2026, report)
- `GGML_CUDA_FORCE_MMQ` environment-variable investigation — https://dev.to/devbrewery/the-critical-env-var-that-did-nothing-1ohi (accessed 7 Dec 2026, report)
- Forced-MMQ measurement on GTX 1660 — https://gist.github.com/Cavemanmining/b1ccb2d1d0e3b414eaab595346566731 (accessed 7 Dec 2026, report)

**Kernels and backends**

- Marlin / GPTQ kernel requirements — https://github.com/ModelCloud/GPTQModel/wiki/Troubleshooting-and-FAQ (accessed 7 Dec 2026)
- GPTQModel kernel backend reference — https://github.com/ModelCloud/GPTQModel/wiki/Kernel-Backends-Reference (accessed 7 Dec 2026)
- ExLlamaV2 overview — https://www.runlocalai.co/tools/exllamav2 (accessed 7 Dec 2026, secondary)
- ExLlamaV3 Pascal support issue — https://github.com/turboderp-org/exllamav3/issues/512 (accessed 7 Dec 2026, report)
- Obsolete-GPU compatibility notes — https://github.com/killollik/obsolete-gpu-ai-lab (accessed 7 Dec 2026, report)
- llama.cpp Vulkan notes — https://refusalrate.com/llama-cpp-vulkan (accessed 7 Dec 2026)
- llama.cpp SYCL backend — https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md (accessed 7 Dec 2026)

**Pascal kernel patches and P2P**

- sm_61 llama.cpp optimizations — https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations (accessed 7 Dec 2026)
- sm_61 tuning write-up — https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html (3 Dec 2026)
- pascallama.cpp patch set — https://github.com/madsteph74/pascallama.cpp (accessed 7 Dec 2026)
- llama-cpp-pascal (GTX 1070) — https://github.com/joris-sta/llama-cpp-pascal (accessed 7 Dec 2026)
- P2P enablement guide — https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus (accessed 7 Dec 2026)
- Pascal and Volta P2P notes — https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md (accessed 7 Dec 2026)
- P2P compatibility table — https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/compatibility.md (accessed 7 Dec 2026)
- P2P test-rig session log — https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/results/test-rig-session.md (accessed 7 Dec 2026)
- GeForce P2P limitation report — https://www.tomshardware.com/news/nvidia-confirms-geforce-cards-lack-p2p-support (accessed 7 Dec 2026)

---

## 6. Suggested first experiments, in order

These are proposals, not results. Each isolates one variable so the outcome is attributable.

| Order | Experiment | Variable | What to record |
| --- | --- | --- | --- |
| 1 | Establish the baseline | One model, one quant, `-ngl 99`, layer split | Tokens/s prefill and decode, peak VRAM per card, system RAM used |
| 2 | Confirm the build actually targets Pascal | CUDA 12.x build with `-DCMAKE_CUDA_ARCHITECTURES=61`, versus the default build | Whether layers offload at all; the load log's architecture line |
| 3 | MMQ versus default kernels | `-DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_F16=OFF` | Same benchmarks, same model; note any crash or fallback |
| 4 | P2P capability | `nvidia-smi topo -p2p r`, P2P bandwidth test | Whether peer access is offered; if yes, layer split versus tensor split |
| 5 | Uneven split for mismatched cards | `--tensor-split` tilted toward the 1070 Ti | Whether the larger card's extra capacity buys context or quant level |
| 6 | MoE offload, if a suitable model is in scope | `--cpu-moe`, then `--n-cpu-moe`, then `--moe-cache-mib` sweep | Decode tokens/s versus cache size; the knee of the curve |
| 7 | Speculative decoding without a draft model | n-gram modes on a context-heavy prompt, then an open-ended prompt | Acceptance rate and tokens/s for both prompt types |
| 8 | KV precision versus KV placement | Quantized KV, then `-nkvo` | Which one buys usable context with less speed loss |

The measurement discipline the catalog already prescribes applies unchanged: one variable at a time, preserve raw logs, and report the Pareto set rather than a single best number.
