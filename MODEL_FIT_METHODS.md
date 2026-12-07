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
- **Tensor parallel / tensor splitting** — divide tensor work across cards when the runtime and architecture support it. Compare against layer placement: communication and interconnect speed can erase gains, and support constraints may differ. *Changes:* weight placement and speed; no artifact-size change. **Experimental/runtime-specific.**
- **Single-card placement and card ordering** — benchmark each GPU independently, both device orders, and supported groups. Different card speed, free memory, PCIe location, and runtime behavior can change the result. *Changes:* placement/speed only. **Candidate.**
- **Partial CPU/RAM offload** — keep some layers or expert weights in system memory and execute them on CPU, or use runtime-supported CPU/GPU offload. This can make a larger model usable or reserve GPU space for other parts, but CPU execution may reduce generation speed. Distinguish host-resident weights from CPU-computed layers in reports. *Changes:* GPU-resident share and speed; no artifact-size reduction. **Runtime option; measure.**
- **Memory mapping and streamed loading** — use memory-mapped/streamed model loading when supported to reduce load-time or host-RAM pressure. This does not compress weights or make a weight tensor resident in GPU memory by itself. *Changes:* load behavior/system memory, not model size. **Runtime-specific.**
- **MoE expert placement/cache and SSD streaming** — for mixture-of-experts models, investigate keeping shared layers and hot experts in GPU memory, warm experts in RAM, and cold experts on SSD, with runtime prefetch when supported. Magnitude is one current example of this approach. It does not shrink the model file; it tiers where weights reside and may trade memory for transfer latency. Measure expert transfers, RAM/SSD use, and CPU work under target prompts. **Architecture- and runtime-specific; see the reported result below.**
- **Runtime fit/memory controls** — use documented auto-fit targets, GPU-layer limits, main-device selection, and tensor/layer split controls. Record the exact resolved settings; auto-fit behavior can change between versions. *Changes:* placement and runtime reserve, not artifact size. **Runtime option.**
- **Interconnect and topology** — record PCIe generation/width, peer-to-peer availability, slot arrangement, and any visible expansion link; compare split speed. Do not assume two connected GPUs communicate like one device. *Changes:* speed/communication behavior, not model size. **Measurement item.**
- **Batch, parallel slots, and micro-batches** — lower concurrency or batch when temporary buffers or a KV cache for each sequence consumes memory. This trades throughput for a lower active memory requirement. *Changes:* runtime and cache memory; no weight-size change. **Runtime option.**
- **CPU/RAM tuning** — record RAM headroom, swap activity, CPU threads, NUMA placement (where relevant), and background load during hybrid runs. These can affect CPU-offload speed and stability, not the model's encoded weight size. **Measurement/tuning item.**

### Weight representation and quantization — changes the model artifact

- **Standard post-training weight quantization** — convert weights from FP32/FP16/BF16 to a supported lower-bit representation, then benchmark several levels (for example, 8-, 6-, 5-, 4-, and 3-bit where the format/runtime offers them). Lower bits usually reduce artifact and weight memory, but quality and speed depend on model, quantizer, kernels, and hardware. **Candidate; test each format.**
- **GGUF / llama.cpp quantization families** — compare supported K-quants and importance-matrix variants in the exact llama.cpp build. The quantizer supports per-tensor overrides and size/bit targets in current documentation; confirm the installed tool has the needed options. **Runtime/tool-specific.**
- **Importance-aware calibration** — use representative calibration text or an importance matrix to preserve weights/tensors that matter more to model outputs, rather than assigning every tensor the same precision. Compare against the same overall size/bit budget without calibration. **Research/tool option; calibration data matters.**
- **Mixed precision by tensor or layer** — retain more bits for sensitive tensors, embeddings, output heads, or selected layers while using fewer bits elsewhere. Sweep a constrained allocation and measure quality versus size; extra metadata and runtime support matter. **Candidate.**
- **GPTQ** — a post-training weight-quantization family that uses calibration and approximate second-order information. Check architecture and export/runtime support before selecting it. **Research method/tool ecosystem.**
- **AWQ** — activation-aware, weight-only quantization that protects salient channels using activation statistics. Validate the resulting format and kernels on the target inference runtime. **Research method/tool ecosystem.**
- **Dense-plus-sparse outlier handling** — preserve a small set of sensitive/outlier weights at higher precision while quantizing the dense remainder (as in SqueezeLLM-style approaches). Sparse storage only helps if the target runtime has efficient support. **Research method; deployment support is decisive.**
- **Vector/additive codebook quantization** — encode groups of weights with learned or constructed codebooks for very low bits per weight. Can produce compact artifacts, but decoding cost, kernels, and model/runtime compatibility may limit practical speed. **Research candidate; test before adopting.**
- **Quantized embeddings and output tensors** — lower the precision of large embeddings/output tensors when supported by the converter and runtime. These tensors may have different quality sensitivity from ordinary transformer weights. **Mixed-precision candidate.**
- **Quantization-aware fine-tuning / recovery** — fine-tune a quantized model or apply a small recovery stage after compression to recover task performance. Adds training data, time, and compatibility requirements. **Candidate; compare to plain quantization.**
- **Very-low-bit or ternary/binary formats** — investigate only where a maintained runtime/kernel supports the target architecture; extreme compression can cause a sharp task-quality or speed loss. **Research candidate, high risk.**

### Active inference memory — leaves the stored weight artifact unchanged

- **KV-cache quantization** — store keys/values at lower precision (such as supported 8-bit or 4-bit types) to reduce memory that grows with context and active sequences. Validate supported key/value formats, attention kernels, model architecture, and GPU backend; some split modes do not combine with quantized KV. *Changes:* runtime cache memory, potentially speed/quality; not weight-file size. **Runtime-specific.**
- **Shorter fixed context** — set a context length that matches the task instead of allocating a large automatic/default window. This can free cache/runtime memory for weights; long-context capability is reduced for that run. **Low-cost candidate.**
- **Context and history management** — trim old turns, summarize history, limit retrieved passages, or use a sliding-window policy when the model/runtime supports it. This reduces active tokens and KV-cache demand, but can discard information needed later. **Workflow/runtime candidate.**
- **Reduce simultaneous sequences** — lower server parallelism or the number of active conversations when each sequence allocates cache. This can make an otherwise fitting single-session setup viable. **Runtime option.**
- **Flash/fused attention and kernels** — use supported fused attention implementations to reduce temporary activation memory and sometimes improve speed. This does not shrink the stored weights; support is hardware-, format-, and build-dependent. **Runtime/build option.**
- **Prompt length and generation cap** — use shorter prompts and output limits for fixed benchmark runs to bound active memory and make comparisons repeatable. **Workload control.**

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
- **Preserve repeated measurements** — record warmups, repeats, temperatures, background GPU/CPU load, per-GPU peaks, system RAM, prompt-processing speed, generation speed, and task-level quality.
- **Do not compound lossy conversions** — branch each candidate from the pinned source checkpoint instead of repeatedly quantizing an already quantized output.
- **Report the Pareto set** — show candidates that trade model quality, speed, artifact size, GPU-resident weights, CPU work, and memory differently; avoid collapsing everything into one unexplained “efficiency” number.

## Methods that reported improvements

These are promising published or publicly reported results that are not yet independently reproduced by Model Cleaver. Keep them in the catalog because a promising lead may reveal a useful path even before it is verified. “Unverified” means it needs follow-up, not that it should be discarded. Preserve the exact claim, source, limitations, and a practical next check.

- **Tiered MoE expert streaming (Magnitude) — user-submitted X post, report only.** Tom Greenwald reports Qwen 4 35B-A3B at about 11 generated tokens/second on a GTX 1650 with 4 GB VRAM, using a 44 GB NVFP4 model. The described policy keeps hot experts in VRAM, warm experts in system RAM, and cold experts on SSD, predicting and prefetching experts before use. The Magnitude repository independently documents this general VRAM/RAM/NVMe tiering and prefetch design. This is a model-placement/streaming method, not a 44 GB-to-4 GB weight-file compression result.
  - **Source:** [Original X post](https://x.com/tomgreenwald/status/2129388286355660860); [post text mirrored by OffMedian](https://offmedian.com/kol/tomgreenwald); [Magnitude repository](https://github.com/magnitudedev/magnitude).
  - **What is unverified here:** exact model revision and artifact hash; GPU/CPU/RAM/NVMe details beyond the stated GPU; context and prompt/output lengths; how tokens/sec was measured; memory peaks by tier; quality scores and comparison baseline; independent reproduction. The claim names a GTX 1650, so it does not establish compatibility or performance on our Pascal GTX 1070 pair.
  - **Follow-up experiment:** check the current Magnitude release, supported Qwen4 architecture and NVIDIA requirements; if compatible, record its exact model/config and run a fixed prompt suite while logging per-GPU VRAM, host RAM, disk reads, prompt-processing speed, generation speed, and task scores. Compare against a llama.cpp hybrid baseline on the same workload. Do not assume the tool or model supports Pascal until verified.

## Reference shelf

- [Magnitude inference engine (expert streaming across GPU, RAM, and SSD)](https://github.com/magnitudedev/magnitude)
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
- [llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
- [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
- [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Adding ideas from another AI or researcher

Treat outside suggestions as **proposals** until their source, supported model/runtime, and measured behavior are checked. Add citations and explain which resource the method changes. Do not turn a claimed quality-retention percentage into a project result without reproducing it on named tasks. Use the recipe card format above; preserve existing entries and append or cross-reference rather than replacing the catalog.

## Adding an idea or result

Add a bullet under the closest heading. For each new idea, try to record:

- Method and tool/paper reference
- Whether it changes the weight artifact, GPU placement, active cache, or only speed
- Expected quality/runtime tradeoff and architecture/runtime limits
- Evidence status: documented, compatible, measured, or rejected
- Exact model revision, format, runtime/build, hardware, settings, memory, speed, and task-level quality for any local result
