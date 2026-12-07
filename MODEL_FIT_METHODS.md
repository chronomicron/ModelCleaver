# Model Fit Methods Catalog

A running, test-oriented catalog of ways to run a capable model on smaller, older, or unusual hardware. This complements the [optimization playbook](OPTIMIZATION_PLAYBOOK.md), which defines the experiment and recommendation process.

- **Purpose:** find practical combinations of model format, runtime, placement, and model changes that fit a user's measured system while preserving useful task performance.
- **Evidence labels:** **Runtime option** means a runtime exposes the setting; **research method** means a published technique exists; **candidate** means worth trying; **tested here** is reserved for a result reproduced on a named hardware/runtime/model combination.
- A paper result or a supported command-line option is a lead, not proof that a particular model, runtime build, GPU architecture, or task will work well.
- Keep the original model immutable. Build each converted or structurally changed candidate from a pinned original revision, and record its hash.



## Quick map: what a method reduces

Many methods affect more than one resource. The detailed entries below explain the tradeoffs; use this map to find the relevant recipes.

| Main goal | Start with | What it can reduce | What it does not automatically reduce |
| --- | --- | --- | --- |
| Shrink the model file and weight storage | Lower-bit post-training quantization; importance-aware or mixed-precision quantization; codebook quantization | Artifact size and usually loaded weight memory | KV cache; runtime buffers; quality loss is model-dependent |
| Fit more weights in GPU memory without changing the artifact | Multi-GPU layer/tensor placement; CPU/RAM offload; runtime fit controls | Weight share held on each GPU | Total weight-file size; CPU offload may reduce speed |
| Reduce active VRAM while keeping the same weights | Shorter context; KV-cache quantization; fewer parallel sequences; lower batch | KV cache and/or temporary runtime allocations | Stored weight size |
| Reduce model parameters and compute structurally | Structured pruning; layer/width reduction; MoE expert reduction; low-rank factorization | Parameters, and potentially artifact size and compute | Compatibility or task quality; requires valid export/runtime support |
| Build a genuinely smaller model for target tasks | Distillation into a smaller student; task-focused training | Student weight size and inference compute | Training cost; broad capability may not transfer |
| Improve quality at a compressed size | Calibration-aware quantization; mixed precision; quantization recovery fine-tuning | Quantization error at a chosen size may be reduced | No guaranteed fit or quality result; it must be measured |
| Improve speed without shrinking weights | Better kernels, attention implementation, device ordering/topology, tuned placement | Runtime latency or throughput | Artifact size; sometimes these settings increase memory use |

### Recipe card format

When an idea is ready to become a reproducible recipe, add a short entry with:

- **Goal / resource reduced:** artifact bytes, GPU weight memory, KV/cache memory, temporary runtime memory, CPU work, or latency.
- **Starting point:** model/revision, source format, and baseline run.
- **Method and settings:** tool/runtime version, exact options, device selection and split.
- **Expected tradeoff:** quality, speed, RAM, compatibility, or training cost.
- **Evidence:** references and status (**proposal**, **documented**, **compatible**, **measured**, or **rejected**).
- **Result:** artifact size, peak memory per device and system RAM, prompt/generation speed, task-level quality, and logs.


## Methods to try

### Runtime placement and memory use — leaves model weights unchanged

- **Layer placement across selected GPUs** — assign contiguous layer groups to the available cards; measure per-GPU peaks and speed for each split. Layer sizes and non-weight buffers differ, so equal layer counts are only a starting point. *Changes:* per-GPU weight placement, possibly KV placement and speed; no artifact-size or model-quality change. **Runtime option; compatibility must be checked.**
- **Uneven splits for mismatched cards** — allocate more layers or weight share to a card with more usable memory or faster execution, then sweep nearby placements. Include device order in the run record. *Changes:* per-GPU fit and speed; no artifact-size change. **Candidate.**
- **llama.cpp tensor parallel (`--split-mode tensor`)** — experimental mode that splits weight tensors and KV across selected GPUs. Current upstream docs require Flash Attention, do not support quantized KV in this mode, disable auto-fit, and limit support to an architecture allow-list; NCCL improves cross-GPU reductions when the build includes it. The legacy `row` mode is deprecated. Compare with layer placement because interconnect cost can erase gains. **[Claude]** *Changes:* placement and speed, not artifact size. Check the exact pinned runtime/model before planning a run.
- **Pipeline/layer split ratios in llama.cpp** — use `--split-mode layer` with `--tensor-split` (`-ts`) ratios to place different layer shares on each GPU. Ratios follow the order in `--device`; the KV for each layer stays with its layer's GPU. The default layer mode is the more broadly compatible path. **[Claude]** Record selected device order and resolved ratios. `--main-gpu` is documented for choosing the sole card in `--split-mode none` (and for intermediate/KV placement with deprecated `row` mode); do not assume it selects the KV owner in normal `layer` mode.
- **Single-card placement and card ordering** — benchmark each GPU independently, both device orders, and supported groups. Different card speed, free memory, PCIe location, and runtime behavior can change the result. *Changes:* placement/speed only. **Candidate.**
- **Partial CPU/RAM offload** — keep some layers or expert weights in system memory and execute them on CPU, or use runtime-supported CPU/GPU offload. This can make a larger model usable or reserve GPU space for other parts, but CPU execution may reduce generation speed. Distinguish host-resident weights from CPU-computed layers in reports. *Changes:* GPU-resident share and speed; no artifact-size reduction. **Runtime option; measure.**
- **Memory mapping and streamed loading** — use memory-mapped/streamed model loading when supported to reduce load-time or host-RAM pressure. This does not compress weights or make a weight tensor resident in GPU memory by itself. *Changes:* load behavior/system memory, not model size. **Runtime-specific.**
- **MoE expert placement/cache and SSD streaming** — for mixture-of-experts models, investigate keeping shared layers and hot experts in GPU memory, warm experts in RAM, and cold experts on SSD, with runtime prefetch when supported. Magnitude is one current example of this approach. It does not shrink the model file; it tiers where weights reside and may trade memory for transfer latency. Measure expert transfers, RAM/SSD use, and CPU work under target prompts. **Architecture- and runtime-specific; see the reported result below.**
- **llama.cpp MoE expert offload and cache controls** — for supported GGUF MoE models, `--cpu-moe` / `--n-cpu-moe` place expert tensors in host RAM, `-ot` can override selected tensor placement, and `--moe-cache-mib` reserves GPU memory for frequently used host experts; `--moe-cache-cpu-share` controls how some misses are handled. This leaves weights unchanged and trades PCIe traffic, RAM, and GPU cache for fit. **[Perplexity] Documented runtime path; measure cache-hit behavior and decode speed.** The upstream `scripts/moe-cache-tune.py` can sweep cache/share settings and estimate a recommendation from measured runs; pin its llama.cpp commit and retain raw results. Check the startup log for actual placement because behavior is runtime- and model-version dependent.
- **SSD-streamed MoE experts (Flash-MoE)** — Flash-MoE projects demonstrate an Apple Silicon/Metal-specific design that streams routed expert weights from SSD on demand. This tiers placement and may enable models larger than resident memory; it does not shrink the artifact and transfer latency can limit speed. **[Claude] Research lead only for Metal systems; not a CUDA/Pascal option as documented.**
- **llama.cpp automatic memory fit (`--fit`, `--fit-target`, `--fit-ctx`)** — auto-fit adjusts supported unset runtime parameters against free memory per device, including placement and context size; `--fit-target` sets a per-device reserve and `--fit-ctx` sets the minimum context it may choose. `llama-fit-params` can print a candidate argument set. It can lower context or move selected tensors to CPU, so log its decisions and verify whether the result is fully GPU-resident. It changes placement/context, not the artifact. **[Gemini] Documented control; record resolved args and fit logs.**
- **Interconnect and topology** — record PCIe generation/width, peer-to-peer availability, slot arrangement, and any visible expansion link; compare split speed. Do not assume two connected GPUs communicate like one device. *Changes:* speed/communication behavior, not model size. **Measurement item.**
- **Verify GPU peer-to-peer access before choosing a split mode** — inspect topology and test CUDA peer access/bandwidth before assuming multi-GPU transfers bypass host RAM. Support depends on cards, driver, motherboard, and PCIe topology. **[Perplexity] Measurement item; unknown until tested on the selected GPUs.**
- **Distributed llama.cpp RPC devices** — `ggml-rpc-server` can expose remote accelerator or CPU backends to a main host, where llama.cpp can split work across local and remote devices. This expands placement across machines without reducing model size; network transport can slow token generation. Upstream describes RPC as proof-of-concept, fragile, and insecure: never expose it to an open network or use it for sensitive workloads. **[Gemini] Experimental multi-node lead; isolated trusted network only, measure before planning around it.**
- **Batch, parallel slots, and micro-batches** — lower concurrency or batch when temporary buffers or a KV cache for each sequence consumes memory. This trades throughput for a lower active memory requirement. *Changes:* runtime and cache memory; no weight-size change. **Runtime option.**
- **CPU/RAM tuning** — record RAM headroom, swap activity, CPU threads, NUMA placement (where relevant), and background load during hybrid runs. These can affect CPU-offload speed and stability, not the model's encoded weight size. **Measurement/tuning item.**
- **Pin PyTorch builds for Pascal** — PyTorch 2.8 removed Maxwell/Pascal support from its CUDA 12.8 and 12.9 builds; the CUDA 12.6 build retained it in the referenced release matrix. Recheck the exact PyTorch release before using HQQ, bitsandbytes, or another PyTorch-based tool, and record the wheel/build in results. **[Perplexity] Compatibility constraint, not a model optimization.**

### Weight representation and quantization — changes the model artifact

- **HQQ calibration-free quantization** — HQQ offers post-training weight quantization without a calibration dataset, including very low-bit options. It changes the artifact and needs a compatible execution path. **[Perplexity] Research/tool candidate; PyTorch/CUDA and Pascal kernel compatibility must be established before treating it as usable here.** Compare against a pinned GGUF quant at matched artifact size and task quality.
- **bitsandbytes low-bit weight quantization (NF4/FP4)** — a PyTorch loading path distinct from LLM.int8(), whose hardware requirements differ. The current install guide lists NVIDIA CC 6.0+ for the library overall; verify the exact 4-bit operation, PyTorch build, and model rather than assuming every feature follows that floor. **[Perplexity] Candidate; measure memory and speed, not just load success.**
- **ik_llama.cpp quantization formats and hybrid kernels** — an independent llama.cpp-derived runtime adds formats and CPU/GPU execution choices. Its formats may not be interchangeable with upstream llama.cpp, so pin the fork and converter revisions and check model support. **[Perplexity] Candidate for controlled comparison; do not assume reported performance applies to Pascal.**
- **MLC-LLM compiled quantization** — compiles a quantized model and runtime library for a selected device/backend, with CUDA and Vulkan options. This provides a cross-vendor comparison path, but Pascal support and the cost of building each model/device artifact are unverified. **[Perplexity] Compatibility experiment, not an established Pascal option.**
- **torchao weight-only quantization and QAT** — PyTorch's quantization toolkit includes int4/int8 weight-only approaches and quantization-aware training. Pascal support depends on both the selected PyTorch build and the specific kernel; no sm_61 compatibility is established here. **[Perplexity] Lower-priority compatibility lead.**
- **SmoothQuant (W8A8)** — shifts quantization difficulty between activations and weights to enable 8-bit matrix operations. It differs from weight-only quantization and its reported speed benefits rely on supported INT8 kernels; the cited tensor-core results do not establish a Pascal speedup. **[Perplexity] Research/reference method.**
- **Native ternary / BitNet-style models** — ternary models trained or continued-pretrained for {-1, 0, +1} weights can use specialized ~1.6–2.1-bit representations such as llama.cpp `TQ1_0` / `TQ2_0`. This is a model-family/architecture path, not a safe post-training conversion for an ordinary dense model; applying ternary quantization to unrelated weights may severely damage outputs. **[Gemini] Candidate only when a compatible ternary-trained checkpoint and fast runtime kernel are available.**
- **Trellis-operator quantization (TOQ) with post-quantization recovery** — a recent Qwen3.8-27B community model reports 2-bit trellis weights plus a distillation-trained correction to scales and rank-32 low-rank MLP gate projections, using 0.39M teacher tokens. It produces a nonstandard artifact for a dedicated engine. This differs from applying a generic GGUF quant and is a possible weight compression plus recovery recipe. **[Gemini] Promising report; see the measurements and runtime limits below.**
- **Standard post-training weight quantization** — convert weights from FP32/FP16/BF16 to a supported lower-bit representation, then benchmark several levels (for example, 8-, 6-, 5-, 4-, and 3-bit where the format/runtime offers them). Lower bits usually reduce artifact and weight memory, but quality and speed depend on model, quantizer, kernels, and hardware. **Candidate; test each format.**
- **GGUF / llama.cpp quantization families** — compare supported K-quants and importance-matrix variants in the exact llama.cpp build. The quantizer supports per-tensor overrides and size/bit targets in current documentation; confirm the installed tool has the needed options. **Runtime/tool-specific.**
- **Tensor-shape-aware quantization choices** — filter each tensor's bit ladder against the selected quantizer's actual block/row/column constraints and supported fallback types. Nominal BPW alone cannot predict exact tensor size or whether a type is valid. A Claude report cites an Inkling IQ3_S conversion where 24 expert tensors with 1,152 columns fell back to IQ4_NL because of block-size constraints; verify the pinned converter's log and tensor metadata for each run. **[Claude] Candidate for the planner; validate against the pinned converter.**
- **Importance-aware calibration** — use representative calibration text or an importance matrix to preserve weights/tensors that matter more to model outputs, rather than assigning every tensor the same precision. Compare against the same overall size/bit budget without calibration. **Research/tool option; calibration data matters.**
- **Sensitivity-guided bit allocation** — measure the quality change from quantizing one tensor class or layer range at a time against the chosen source, then spend extra bytes where they recover the most measured quality per byte. Cache sensitivity measurements by source-model hash and workload; choose bit assignments with a deterministic greedy or dynamic-programming search subject to per-device memory constraints. Importance matrices can guide allocation, but do not substitute for output-quality measurements. **[Claude] Proposed search method; validate sensitivity ranking and final candidates.**
- **Mixed precision by tensor or layer** — retain more bits for sensitive tensors, embeddings, output heads, or selected layers while using fewer bits elsewhere. Sweep a constrained allocation and measure quality versus size; extra metadata and runtime support matter. **Candidate.**
- **EXL2 / ExLlama-family mixed-bit quantization** — allocate different effective bits-per-weight across layers to target a chosen average size, then use a compatible ExLlama-family inference path. This changes the artifact and runtime; it is an alternative to GGUF, not a universally interchangeable file format. No sm_61 compatibility is established in the project documentation reviewed, so treat it as a low-priority lead for this Pascal setup unless a working build is demonstrated. **[Grok] Candidate for compatibility research; validate before converting.**
- **EXL3 / QTIP trellis quantization** — ExLlamaV3's EXL3 format is a separate option from EXL2, with a quantizer that uses calibration/Hessian information and a fused Viterbi kernel. The project documents CUDA 12.4+ dependencies and multi-GPU inference/quantization features; Pascal support is not established by that documentation. **[Claude] Candidate for comparison on supported NVIDIA hardware; first verify architecture, PyTorch, CUDA, and model compatibility.**
- **Rotation / transform-based post-training quantization (QuaRot, SpinQuant)** — apply orthogonal/Hadamard-style rotations to redistribute outliers before low-bit quantization; some rotations can be folded into weights, while some paths also transform activations or KV state. These methods may improve quality at aggressive precision, but they require a compatible conversion/calibration pipeline and kernels. **[Grok] Research method; test exported model and runtime compatibility.**
- **Named vector/lattice quantizers (AQLM, QuIP#)** — AQLM and QuIP# are concrete additive/vector-codebook approaches for very low-bit weight compression; QuIP# uses incoherence processing and lattice codebooks. They extend the codebook category above, but require compatible conversion and inference kernels. **[Grok] Research/tool candidate; compare effective BPW, task quality, and decode speed against GGUF IQ2/IQ3.**
- **GPTQ** — a post-training weight-quantization family that uses calibration and approximate second-order information. It may reduce stored weight memory, but do not assume optimized GPTQ kernels or faster inference are available on Pascal; check the runtime's selected kernel path. **Research method/tool ecosystem.**
- **AWQ** — activation-aware, weight-only quantization that protects salient channels using activation statistics. Validate the resulting format and kernels on the target inference runtime; distinguish a smaller artifact from faster inference on older cards. **Research method/tool ecosystem.**
- **Dense-plus-sparse outlier handling** — preserve a small set of sensitive/outlier weights at higher precision while quantizing the dense remainder (as in SqueezeLLM-style approaches). Sparse storage only helps if the target runtime has efficient support. **Research method; deployment support is decisive.**
- **Vector/additive codebook quantization** — encode groups of weights with learned or constructed codebooks for very low bits per weight. Can produce compact artifacts, but decoding cost, kernels, and model/runtime compatibility may limit practical speed. **Research candidate; test before adopting.**
- **Quantized embeddings and output tensors** — lower the precision of large embeddings/output tensors when supported by the converter and runtime. These tensors may have different quality sensitivity from ordinary transformer weights. **Mixed-precision candidate.**
- **Quantization-aware fine-tuning / recovery** — fine-tune a quantized model or apply a small recovery stage after compression to recover task performance. Adds training data, time, and compatibility requirements. **Candidate; compare to plain quantization.**
- **Quantized-source and per-tensor source-type audit** — identify whether the input is already quantized and record each tensor's source type. Prefer an official higher-quality source when available; do not assume a BF16 file is more faithful if the official release itself uses mixed/native low-bit tensors. Copy tensors unchanged when their source type already matches the candidate instead of quantizing them again. **[Claude] Candidate safeguard against compounding quantization error; check tool behavior and source provenance.**
- **Very-low-bit or ternary/binary formats** — investigate only where a maintained runtime/kernel supports the target architecture; extreme compression can cause a sharp task-quality or speed loss. **Research candidate, high risk.**

### Active inference memory — leaves the stored weight artifact unchanged

- **KV-cache quantization** — store keys/values at lower precision (such as supported 8-bit or 4-bit types) to reduce memory that grows with context and active sequences. Validate supported key/value formats, attention kernels, model architecture, and GPU backend; some split modes do not combine with quantized KV. *Changes:* runtime cache memory, potentially speed/quality; not weight-file size. **Runtime-specific.**
- **Advanced KV quantization** — compare KIVI with methods such as KVQuant and TurboQuant, which explore non-uniform, per-channel, or vector quantization for cache tensors. These are cache methods, not weight-file compression. Check for a maintained implementation in the chosen runtime and measure quality at the intended context. **[Grok] Research lead; paper results do not establish availability in our inference build.**
- **Hadamard-rotated KV and TurboQuant-style cache types** — rotations can redistribute cache values before low-bit encoding. A Claude report says a Hadamard KV rotation was merged upstream and that TurboQuant cache types remain in forks; confirm the exact upstream commit/build and backend before treating either as available. **[Claude] Runtime/fork-specific lead; CUDA support and Pascal behavior need testing.**
- **vLLM TurboQuant KV presets** — current vLLM documentation lists `turboquant_k8v4` and other TurboQuant cache dtypes, but vLLM's current NVIDIA install guide requires CC 7.5 or newer. Treat this as a future-hardware lead, not a runnable option on Pascal. **[Claude][Perplexity]**
- **Host prompt-cache cap and checkpoint spacing** — llama.cpp server exposes `--cache-ram` to cap prompt-cache RAM and checkpoint-count/spacing controls that affect reuse behavior. These settings trade host memory against repeated-prompt latency; they do not reduce model weights or GPU KV allocation. Defaults and option names are version-specific, so record the resolved server arguments. **[Claude] Runtime option; compare cache enabled/disabled with repeat prompts.**
- **KV-cache offload to system RAM** — llama.cpp's `--no-kv-offload` keeps the KV cache on the host instead of the GPUs. This may free VRAM for weights or a larger context, but host/device traffic can hurt decode speed; it is separate from the prompt cache controlled by `--cache-ram`. **[Perplexity] Documented runtime option; measure the memory-versus-latency tradeoff.**
- **KV-cache selection, eviction, and streaming policies** — H2O, SnapKV, StreamingLLM/attention sinks, and related approaches retain selected tokens rather than all history. They can lower cache growth, but may discard information needed by later prompts; evaluate retrieval, long-context QA, and multi-turn tasks. **[Grok] Research/runtime candidate; verify that the runtime exposes the policy.**
- **Shorter fixed context** — set a context length that matches the task instead of allocating a large automatic/default window. This can free cache/runtime memory for weights; long-context capability is reduced for that run. **Low-cost candidate.**
- **Context and history management** — trim old turns, summarize history, limit retrieved passages, or use a sliding-window policy when the model/runtime supports it. This reduces active tokens and KV-cache demand, but can discard information needed later. **Workflow/runtime candidate.**
- **Reduce simultaneous sequences** — lower server parallelism or the number of active conversations when each sequence allocates cache. This can make an otherwise fitting single-session setup viable. **Runtime option.**
- **Flash/fused attention and kernels** — use supported fused attention implementations to reduce temporary activation memory and sometimes improve speed. This does not shrink the stored weights; support is hardware-, format-, and build-dependent. Distinguish the external FlashAttention library from llama.cpp's own Flash Attention implementation; support claims for one do not establish support for the other. **Runtime/build option; verify the exact backend on Pascal. [Perplexity]**
- **Pascal-specific build and kernel tuning** — community llama.cpp patch sets explore SM 6.1 tile sizes, DP4A/unroll choices, compressed-KV attention, and other pre-tensor-core paths. Build upstream and patched revisions from recorded commits and compare the same workload; preserve a known-good build. Treat CUDA-graph behavior as version-, model-, and mode-specific: issue reports document failures in some Pascal tensor-split graph evaluations, not a universal rule that graphs are unsupported. **[Grok] High-priority hardware-specific candidate; reported gains still need controlled reproduction.**
- **Explicit Pascal CUDA target and MMQ build comparison** — CUDA 13 no longer supports NVCC offline compilation below CC 7.5, so build a Pascal-targeted llama.cpp binary with a compatible CUDA 12.x toolkit and explicit `sm_61` target when needed. `GGML_CUDA_FORCE_MMQ` and `GGML_CUDA_F16` are build options whose effects depend on model, batch, and runtime version; compare a recorded default build against an explicitly configured build instead of assuming they improve speed. **[Perplexity] Build recipe lead; verify GPU offload and benchmark each build.**
- **Separate bitsandbytes 4-bit from LLM.int8() support** — current bitsandbytes documentation lists CC 6.0+ for the library overall but gives LLM.int8() a CC 7.5+ floor. Check feature-specific requirements; the library-wide minimum alone does not establish that every quantization path runs on Pascal. **[Perplexity] Compatibility note.**
- **Do not equate external FlashAttention with llama.cpp Flash Attention** — the external FlashAttention library's architecture limits do not prove whether llama.cpp's own attention implementation works on Pascal. Name the library/backend and test its memory, quality, and speed separately. **[Perplexity] Compatibility note.**
- **Keep CUDA toolkit build support separate from driver runtime support** — NVIDIA says CUDA 13 removes NVCC offline compilation targets below CC 7.5, while applications built with CUDA 12.9 or earlier continue to run on hardware supported by the driver; NVIDIA identifies driver branch 580 as the final branch for pre-7.5 GPUs, with support through mid-2028. For Pascal builds, check the exact toolkit, compiler target, runtime libraries, and driver rather than treating “CUDA version” as one compatibility switch. **[Claude]** This is a compatibility constraint for the experiment plan, not a model-compression method.
- **Prompt length and generation cap** — use shorter prompts and output limits for fixed benchmark runs to bound active memory and make comparisons repeatable. **Workload control.**

### Inference speed methods — primarily affect tokens per second

- **Speculative decoding** — use a draft model or a no-extra-model prompt/context lookup mode to propose tokens for the target to verify. llama.cpp documents n-gram modes such as `ngram-cache`, `ngram-simple`, and `ngram-map-k`; these avoid loading a separate draft model but are most useful when outputs reuse text from the prompt/history. Other modes (for example EAGLE/MTP) may need model-specific artifacts or additional memory. Measure acceptance and end-to-end speed by task. **[Grok][Perplexity] Candidate; does not shrink target weights.**
- **Lookahead decoding and LayerSkip** — lookahead is a research decoding method that drafts/verifies token blocks without a separate model; LayerSkip needs checkpoints trained for early exits. Both are useful references, but neither is a drop-in setting for an arbitrary GGUF, and Pascal compatibility/performance is not established. **[Perplexity] Research leads; prioritize supported llama.cpp n-gram modes first.**
- **Repeat-count controls in looped architectures** — where a model/runtime explicitly exposes a recurrent or loop count, test whether fewer repeats reduce per-token compute or latency. If the same block's weights are reused, changing the count does not reduce stored weight size or weight VRAM; it may change output quality or behavior. Treat this as a model-specific speed/quality setting, and verify runtime support before considering it. **[Claude] Research candidate for looped models such as the Inkling architecture; not a memory-saving technique.**

### Change model structure — creates a new architecture/artifact

- **Structured pruning** — remove complete attention heads, MLP channels/blocks, or other coupled structures so the exported model is physically smaller and can use dense kernels. Requires architecture-aware tooling and usually recovery fine-tuning; arbitrary zeroing may not save runtime memory or improve speed. **Research method; high compatibility risk.**
- **Layer pruning / depth reduction** — identify and remove selected transformer layers, then evaluate and, where useful, fine-tune the shortened model. Fewer layers can reduce weights and compute, but quality loss can be uneven and model metadata/export must match the changed architecture. **Research method; high quality risk.**
- **Width reduction / slicing** — reduce hidden dimensions and corresponding matrices consistently, then export a valid smaller architecture and recover performance if possible. **Research method; substantial engineering and compatibility work.**
- **MoE expert reduction** — remove or merge experts, reduce active experts, or redesign routing where the architecture and tooling permit. Removing experts can reduce stored weights; changing only top-k routing may reduce compute but not stored weights. **Architecture-specific candidate.**
- **Low-rank factorization / matrix decomposition** — approximate large matrices with smaller factors. The parameter savings must exceed factor/metadata overhead, and inference kernels must execute the factors efficiently. Often needs fine-tuning or calibration. **Research candidate.**
- **Weight sharing / tying** — share compatible repeated parameters (for example, embeddings and output projection when architecture permits), or redesign repeated blocks. This may require architecture changes and retraining; do not assume an existing checkpoint can simply be tied without quality impact. **Architecture-specific research candidate.**
- **Vocabulary/tokenizer or embedding reduction** — reduce vocabulary or embedding tables only for a carefully defined domain and compatible tokenizer/model rebuild. Tokenizer changes can make old checkpoints incompatible and harm general language coverage. **Specialized high-risk option.**
- **Architecture conversion** — convert to a smaller supported model structure or runtime format where a validated converter exists. Treat conversion correctness, tokenizer/template fidelity, and supported operators as separate checks. **Tool-specific.**
- **Unstructured sparsity** — zero individual weights using magnitude or saliency criteria. It only saves deployment memory/speed if the format and inference kernels exploit the sparsity; otherwise the dense tensor often remains the same size operationally. **Research candidate.**
- **Wanda pruning** — rank weights using weight magnitude and input-activation norms, then prune with a calibration sample. Unstructured zeros reduce deployment size only if the chosen format and runtime encode and exploit sparsity; otherwise this is primarily a quality/structure experiment. **[Perplexity] Research lead.**
- **Minitron-style structured pruning plus distillation** — remove width, depth, or heads and distill from a stronger teacher to produce a smaller dense student. This can yield a conventional deployable model, but requires training resources and quality evaluation; it is not a quick inference-time setting. **[Perplexity] Research lead.**

### Other runtime and research-system leads — compatibility varies

- **KTransformers** — CPU/GPU hybrid execution for supported MoE models, with CPU expert kernels. Useful as a reference for expert placement, but its documented workloads and optimized stack target newer platforms; do not plan it as a Pascal deployment without explicit compatibility evidence. **[Perplexity] Reference architecture.**
- **PowerInfer** — uses activation locality to place frequently active neurons on GPU and compute less active ones on CPU. Benefits depend on architecture and activation sparsity; the research system does not establish suitability for current dense models or Pascal. **[Perplexity] Research lead.**
- **FlexGen and AirLLM** — research/project approaches to GPU/CPU/disk offload and layer-by-layer streaming. They demonstrate placement-search and feasibility ideas, but can prioritize batch throughput or model feasibility over interactive latency and may have aged dependencies. **[Perplexity] Reference approaches; require fresh runtime and performance checks.**
- **PagedAttention and RadixAttention** — reference designs for KV block allocation and shared-prefix reuse. Published system results do not mean the corresponding servers run on Pascal; use supported llama.cpp cache controls for current-hardware tests. **[Perplexity] Design references, not confirmed Pascal runtimes.**
- **Other-vendor paths: Vulkan, OpenVINO/NNCF, IPEX-LLM, and SYCL** — retain these as compatibility paths for future AMD, Intel, or mixed-vendor profiles. They are not NVIDIA compression settings; compare backend support and model format separately. **[Perplexity] Cross-vendor roadmap leads.**

### Train a smaller model from a stronger one

- **Knowledge distillation** — train a smaller student using teacher logits, generated examples, or both. The student has a genuinely smaller architecture and can be designed around target hardware, but this is a new training project requiring data, compute, evaluation, and a compatible student runtime. **High potential; higher cost.**
- **Task-focused synthetic data** — use a teacher (local, remote, or otherwise available) to create examples for specific tasks, then fine-tune a smaller student. Keep task-specific scores and data provenance; success on the target tasks does not establish broad capability retention. **Candidate.**
- **On-policy / response distillation** — let the student generate trajectories and train it to match teacher preferences or distributions on those trajectories. Can target generation behavior but requires teacher access and a training pipeline. **Research candidate.**
- **Continued pretraining on a focused corpus** — adapt a smaller student to a domain after choosing the architecture; this is capability specialization, not a direct shrink operation on the teacher. **Candidate with data/licensing checks.**

### Fine-tuning and adapters

- **LoRA / QLoRA** — adapt a base model with low-rank trainable adapters; QLoRA reduces training memory by quantizing the frozen base. Useful for behavior/domain changes, but adapters alone generally do not reduce the base model's inference footprint. **Training technique, not weight shrinkage.**
- **Merge adapter, then quantize** — merge adapters into a copied base checkpoint and quantize the merged result for deployment. This can simplify serving and avoid loading a separate adapter, but does not guarantee a smaller artifact or preserve quality; compare against quantizing the untouched base. **Candidate.**
- **Adapter composition or selective loading** — load only the task adapter required at runtime if supported. This can reduce task-specific extra weights versus separate full fine-tunes, but the base model is still required. **Deployment option.**

### Search and campaign tactics

- **Baseline first** — benchmark the unchanged model in its normal usable setup, including CPU/RAM spill, before changing weights or runtime settings.
- **One variable at a time for screening** — separate artifact changes (quantization/pruning) from runtime changes (split, context, KV type, batch). Later test promising combinations.
- **Search around the fit boundary** — test adjacent quantization levels and split ratios; retain the largest or highest-quality candidate that meets the user's measured memory, speed, and task-quality targets.
- **Compare GPU-only and hybrid points** — treat all-GPU placement as one waypoint. A hybrid result may be preferable if it preserves quality or improves speed for a user's objective.
- **Use a deterministic candidate planner** — enumerate only formats and settings supported by the pinned toolchain; record OOM, unsupported combinations, incomplete runs, and successes. An optional model advisor may suggest the next trial between benchmark runs, while the harness independently validates and scores it.
- **Header-first fit screening and runtime probe** — read model tensor metadata and estimate candidate byte counts before building or downloading full variants when possible. Use estimates only to prune obviously poor candidates; verify finalists with the chosen runtime's fit/memory probe or actual load, since buffers, KV placement, and tensor constraints affect real per-device use. Label results estimated, probed, or measured. **[Claude] Candidate to reduce search time, not a substitute for a load test.**
- **Cache tensor variants for repeated recipes** — if the converter and file format can be handled safely, quantize each source tensor/type combination once and reuse it to assemble multiple candidate recipes. This can reduce repeated conversion time, not the final model's memory footprint. Preserve metadata, sharding, tensor order, hashes, and load/quality checks; fall back to supported whole-model conversion if splicing is unreliable. **[Claude] Engineering candidate; validate round-trip correctness before using in a campaign.**
- **Preserve repeated measurements** — record warmups, repeats, temperatures, background GPU/CPU load, per-GPU peaks, system RAM, prompt-processing speed, generation speed, and task-level quality.
- **Do not compound lossy conversions** — branch each candidate from the pinned source checkpoint instead of repeatedly quantizing an already quantized output.
- **Report the Pareto set** — show candidates that trade model quality, speed, artifact size, GPU-resident weights, CPU work, and memory differently; avoid collapsing everything into one unexplained “efficiency” number.

## Methods that reported improvements

These are promising published or publicly reported results that are not yet independently reproduced by Model Cleaver. Keep them in the catalog because a promising lead may reveal a useful path even before it is verified. “Unverified” means it needs follow-up, not that it should be discarded. Preserve the exact claim, source, limitations, and a practical next check.

- **Tiered MoE expert streaming (Magnitude) — user-submitted X post, report only.** Tom Greenwald reports a “Qwen 4 35B-A3B” model at about 11 generated tokens/second on a GTX 1650 with 4 GB VRAM, using a 44 GB NVFP4 model; treat the exact model/checkpoint name as reported and verify it before replication. The described policy keeps hot experts in VRAM, warm experts in system RAM, and cold experts on SSD, predicting and prefetching experts before use. The Magnitude repository independently documents this general VRAM/RAM/NVMe tiering and prefetch design. This is a model-placement/streaming method, not a 44 GB-to-4 GB weight-file compression result.
  - **Source:** [Original X post](https://x.com/tomgreenwald/status/2129388286355660860); [post text mirrored by OffMedian](https://offmedian.com/kol/tomgreenwald); [Magnitude repository](https://github.com/magnitudedev/magnitude).
  - **What is unverified here:** exact model revision and artifact hash; GPU/CPU/RAM/NVMe details beyond the stated GPU; context and prompt/output lengths; how tokens/sec was measured; memory peaks by tier; quality scores and comparison baseline; independent reproduction. The claim names a GTX 1650, so it does not establish compatibility or performance on our Pascal GTX 1070 pair.
  - **Additional check before replication:** the post's “NVFP4” label and 4 GB Turing card do not explain which runtime decodes/executes the weights or where that work occurs. Request the exact artifact, runtime, kernel path, and per-tier memory log before treating it as a directly reproducible configuration.
  - **Follow-up experiment:** check the current Magnitude release, supported Qwen4 architecture and NVIDIA requirements; if compatible, record its exact model/config and run a fixed prompt suite while logging per-GPU VRAM, host RAM, disk reads, prompt-processing speed, generation speed, and task scores. Compare against a llama.cpp hybrid baseline on the same workload. Do not assume the tool or model supports Pascal until verified.

- **Magnitude release performance claims — project-reported, not independently reproduced.** A Claude report cites Magnitude release/PR notes claiming up to 1.88× faster decode and about 2.6 GB less host memory on large MoE models. These headline figures need their model, hardware, runtime, and baseline pinned before comparison; they do not establish performance on Pascal. **[Claude]** Keep separate from the GTX 1650 user report above.
  - **Sources:** [Magnitude repository](https://github.com/magnitudedev/magnitude); [0.3.0 release](https://github.com/magnitudedev/magnitude/releases/tag/@magnitudedev%2Fcli@0.3.0); [reported benchmark PR #289](https://github.com/magnitudedev/magnitude/pull/289).

- **TurboQuant-style KV cache forks — author-reported results.** A Claude report points to TurboQuant/TQ3 cache implementations claiming roughly 4.6× K-cache compression, and to a TurboQuant+ fork publishing 4.6× cache compression with perplexity comparisons on an M5 Max. The fork's displayed Wikitext-2, 512-token table reports turbo3 at 4.6× versus F16 and +1.06% perplexity versus its Q8_0 cache baseline; other model/weight combinations may differ. These are KV-cache results, not weight compression, and are not Pascal/CUDA results. **[Claude]**
  - **Sources:** [TurboQuant+ benchmark table and implementation](https://github.com/TheTom/turboquant_plus); [llama.cpp TurboQuant discussion](https://github.com/ggml-org/llama.cpp/discussions/20969); [unixsysdev llama-turboquant fork](https://github.com/unixsysdev/llama-turboquant).
  - **Follow-up:** verify which cache types exist in upstream versus forks, then compare cache-on/cache-off quality, memory, and speed on the same model/context/runtime. The Claude report also mentions larger perplexity changes for some model/weight combinations; retain the exact benchmark matrix rather than generalizing a single percentage.

- **Flash-MoE SSD expert streaming — author-reported Apple Silicon results.** The Claude report cites about 4.4 tokens/s for a 397B MoE on a 48 GB MacBook and about 11.5 tokens/s for a 35B-A3B model on a 16 GB M4 Mac mini. These are project-author claims for an Apple/Metal SSD-streaming engine; they do not transfer to CUDA/Pascal and lack independent reproduction here. **[Claude]**
  - **Sources:** [danveloper/flash-moe (primary project cited for the results)](https://github.com/danveloper/flash-moe); [tayoun/flash-moe (related fork/variant)](https://github.com/tayoun/flash-moe).

- **NVIDIA tensor-parallel scaling claim — vendor report on RTX systems.** A Claude report cites an NVIDIA COMPUTEX article claiming up to about 2× memory capacity and 1.8× compute performance with two RTX GPUs. Treat this as a vendor result tied to its stated setup, not a forecast for Pascal, llama.cpp, or this project's interconnect. **[Claude]**
  - **Source:** [NVIDIA COMPUTEX 2026 article](https://developer.nvidia.com/blog/build-personal-ai-agents-on-windows-pcs-with-new-tools-from-microsoft-and-nvidia/).

- **Unsloth Dynamic GGUFs — maintainer-reported quality comparisons.** Unsloth's documentation reports Dynamic V3/V3.1 results for named Qwen and DeepSeek model variants, including quality comparisons at similar quantized sizes. These are useful leads for mixed-precision/dynamic GGUF quantization, particularly at low bitrates. **[Grok]** The reports are not independent measurements on Model Cleaver hardware; inspect the task definitions and metric meaning before comparing percentages, then reproduce against a standard imatrix quant from the same source checkpoint at matched file size/BPW.
  - **Sources:** [Unsloth Dynamic GGUF documentation](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md); [Qwen model GGUF listings](https://huggingface.co/unsloth).
  - **Follow-up:** pin the source model, quantizer revision, output hashes, and task suite; compare the Dynamic candidate and standard imatrix GGUF under the same runtime, context/KV settings, prompts, and hardware.
- **Pascal-targeted llama.cpp patches — project and community reports.** Public forks describe SM 6.1-specific MMQ tile/unroll settings and custom quantized or compressed-KV kernels. **[Grok]** These are worthwhile leads for the GTX 1070/1070 Ti, but repository descriptions and community posts do not establish speed or quality on our two-card setup.
  - **Sources:** [pascallama.cpp](https://github.com/madsteph74/pascallama.cpp); [llama-cpp-pascal](https://github.com/joris-sta/llama-cpp-pascal); [llama.cpp Pascal tensor-split issue](https://github.com/ggml-org/llama.cpp/issues/27577).
  - **Follow-up:** record upstream and patch commit hashes; compile both with explicit sm_61 support; compare graph settings and relevant kernels on the same model, prompt/context, split, and quality suite. Record failed builds/crashes as results too.

- **SM 6.1 llama.cpp optimization report — single-card claim.** A community patch project reports a +38.1% headline result on a GTX 1070 and lists GTX 1070 Ti support. The summary does not establish which workload/metric the percentage represents. **[Perplexity] Report lead; not independently reproduced.**
  - **Sources:** [SM 6.1 optimization patches](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations); [Pascal tuning write-up](https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html).
  - **Follow-up:** inspect patch and harness, then reproduce single-card first with pinned model/quant/build and prefill/decode metrics before testing on the mismatched pair.

- **Other author/project-reported leads from the Perplexity review.** HQQ reports competitive low-bit quality without calibration data; AirLLM advertises 70B-class feasibility on a 4 GB GPU through layer streaming; FlexGen reports OPT-175B service on a 16 GB GPU in a throughput-oriented, large-batch setup. These illustrate different tradeoffs, not expected Pascal performance. **[Perplexity] Reports/research; no local reproduction.**
  - **Sources:** [HQQ](https://github.com/mobiusml/hqq); [AirLLM](https://github.com/lyogavin/airllm); [FlexGen paper](https://arxiv.org/html/2303.06865).

- **Qwen3.8-27B TOQ-v1 — author-reported 2-bit trellis plus recovery.** The model card reports an 8.84 GiB artifact with 6.17 GiB of model weights on GPU; the BF16 token embedding table (about 2.5 GB) remains in system RAM, so this is not a fully GPU-resident artifact. The author describes QTIP-family trellis quantization plus a small logit-distillation correction, and requires the custom `mango-toq` engine rather than stock llama.cpp. Reported MMLU is 77.78 ±1.06 versus 82.56 for a 13.3 GiB UD-IQ4_XS reference and 72.87 for a roughly 6.4 GiB UD-IQ2_XXS reference; the comparisons used different runtimes for TOQ versus baselines, and the card says no same-engine control was run. Its Wikitext-2 PPL is reported 10.9% higher than the 4-bit reference on the same engine. **[Gemini] High-value lead with a detailed but author-produced evaluation; not independently reproduced.**
  - **Runtime/compatibility note:** the card claims CUDA graphs on Pascal and Turing, but its published speed table is for RTX 3060 Ti / GTX 1660 Super, with a GTX 1080 used for the vision encoder; it provides no measured generation speed for the GTX 1080 or our GTX 1070 pair. Linux source build is also described as untested. The artifact is not compatible with stock llama.cpp despite the GGUF extension.
  - **Sources:** [Qwen3.8-27B-TOQ-v1 model card and evaluation](https://huggingface.co/federico-anastasi/Qwen3.8-27B-TOQ-v1); [mango-toq custom engine](https://github.com/Federico-Anastasi/mango-toq).
  - **Follow-up:** inspect the engine and model license/revision; verify tensor loading, offload, and CUDA graph behavior on a single GTX 1070 before considering the two-card setup. Compare with matched prompts/tasks and the same engine where possible, recording GPU and host-resident tensors separately.

- **BitNet b1.58 and ternary inference reports.** Microsoft describes BitNet as an inference approach for natively ternary models, while llama.cpp's `TQ1_0` / `TQ2_0` are compact ternary-oriented formats. These are not evidence that an ordinary dense checkpoint can be converted to 1.58-bit without major quality loss. **[Gemini] Documented method family; checkpoint and kernel compatibility determine usefulness.**
  - **Sources:** [Microsoft BitNet project](https://github.com/microsoft/BitNet); [BitNet paper](https://arxiv.org/abs/2502.11880); [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md).

## Reference shelf

Primary papers and runtime documentation to start from. These are research leads and feature references; exact compatibility still needs to be checked for the model and build under test.

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- [SqueezeLLM: Dense-and-Sparse Quantization](https://arxiv.org/abs/2306.07629)
- [Extreme Compression of Large Language Models via Additive Quantization](https://arxiv.org/abs/2401.06118)
- [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)
- [LLM-Pruner: On the Structural Pruning of Large Language Models](https://arxiv.org/abs/2305.11627)
- [ShortGPT: Layers in Large Language Models are More Redundant Than You Expect](https://arxiv.org/abs/2403.03853)
- [SliceGPT: Compress Large Language Models by Deleting Rows and Columns](https://arxiv.org/abs/2401.15024)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)
- [SpinQuant: LLM quantization with learned rotations](https://arxiv.org/abs/2405.16406)
- [QuIP#: Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396)
- [ExLlamaV2 EXL2 format and quantization documentation](https://github.com/turboderp-org/exllamav2/blob/master/README.md)
- [ExLlamaV3 inference/quantization project](https://github.com/turboderp-org/exllamav3)
- [NVIDIA CUDA architecture support guidance](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)
- [Medusa multi-head speculative decoding](https://arxiv.org/abs/2401.10774)
- [EAGLE-3 speculative decoding](https://arxiv.org/abs/2503.01840)
- [KVQuant](https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html)
- [TurboQuant](https://arxiv.org/abs/2504.19874)
- [H2O KV-cache eviction](https://proceedings.neurips.cc/paper_files/paper/2023/file/6ceefa7b15572587b78ecfcebb2827f8-Paper-Conference.pdf)
- [SnapKV](https://arxiv.org/abs/2404.14469)
- [Unsloth Dynamic GGUF documentation](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md)
- [Magnitude inference engine](https://github.com/magnitudedev/magnitude)
- [pascallama.cpp patches](https://github.com/madsteph74/pascallama.cpp)
- [llama-cpp-pascal patches](https://github.com/joris-sta/llama-cpp-pascal)
- [llama.cpp Pascal tensor-split issue](https://github.com/ggml-org/llama.cpp/issues/27577)
- [llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
- [llama.cpp automatic fit parameter tool](https://github.com/ggml-org/llama.cpp/blob/master/tools/fit-params/README.md)
- [llama.cpp RPC backend](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md)
- [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
- [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [TurboQuant+ KV-cache fork and benchmark notes](https://github.com/TheTom/turboquant_plus)
- [vLLM TurboQuant KV-cache implementation and presets](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/turboquant/)
- [Flash-MoE SSD-streamed expert inference (Apple Silicon)](https://github.com/danveloper/flash-moe)
- [llama.cpp MoE cache guide and tuning script](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- [HQQ quantization](https://github.com/mobiusml/hqq)
- [bitsandbytes installation and GPU support](https://huggingface.co/docs/bitsandbytes/main/installation)
- [ik_llama.cpp fork](https://github.com/ikawrakow/ik_llama.cpp)
- [MLC-LLM quantization configuration](https://llm.mlc.ai/docs/compilation/configure_quantization.html)
- [PyTorch CUDA architecture support update](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)
- [vLLM GPU installation requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- [P2P testing notes for Pascal GPUs](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md)
- [Wanda pruning](https://arxiv.org/html/2306.11695)
- [Minitron pruning and distillation](https://arxiv.org/html/2407.14679v1)
- [llama.cpp speculative decoding modes](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- [torchao quantization](https://docs.pytorch.org/ao/main/)
- [SmoothQuant paper](https://proceedings.mlr.press/v202/xiao23c)
- [Lookahead Decoding paper](https://arxiv.org/html/2402.02057)
- [LayerSkip project and trained-model requirement](https://ai.meta.com/research/publications/layerskip-enabling-early-exit-inference-and-self-speculative-decoding/)
- [PagedAttention paper](https://arxiv.org/html/2309.06180)
- [RadixAttention paper](https://arxiv.org/html/2312.07104)
- [KTransformers](https://github.com/kvcache-ai/ktransformers)
- [PowerInfer](https://github.com/Tiiny-AI/PowerInfer)
- [FlexGen](https://github.com/FMInference/FlexGen)
- [AirLLM](https://github.com/lyogavin/airllm)
- [Vulkan backend notes for llama.cpp](https://refusalrate.com/llama-cpp-vulkan)
- [OpenVINO/NNCF LLM weight compression](https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/weight-compression.html)
- [IPEX-LLM GPU inference](https://ipex-llm-latest.readthedocs.io/en/latest/doc/LLM/Overview/KeyFeatures/inference_on_gpu.html)
- [Microsoft BitNet inference project](https://github.com/microsoft/BitNet)
- [QTIP trellis quantization paper](https://arxiv.org/abs/2406.11235)
- [Qwen3.8-27B TOQ-v1 model card](https://huggingface.co/federico-anastasi/Qwen3.8-27B-TOQ-v1)
- [mango-toq custom inference engine](https://github.com/Federico-Anastasi/mango-toq)

## Adding ideas from another AI or researcher

Treat outside suggestions as **proposals** until their source, supported model/runtime, and measured behavior are checked. Add citations and explain which resource the method changes. Do not turn a claimed quality-retention percentage into a project result without reproducing it on named tasks. Use the recipe card format above; preserve existing entries and append or cross-reference rather than replacing the catalog.

## Adding an idea or result

Add a bullet under the closest heading. For each new idea, try to record:

- Method and tool/paper reference
- Whether it changes the weight artifact, GPU placement, active cache, or only speed
- Expected quality/runtime tradeoff and architecture/runtime limits
- Evidence status: documented, compatible, measured, or rejected
- Exact model revision, format, runtime/build, hardware, settings, memory, speed, and task-level quality for any local result
