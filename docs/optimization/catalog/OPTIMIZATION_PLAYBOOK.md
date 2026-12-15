# Model Optimization Playbook

This is a working catalog of methods for running useful language models on smaller or older GPU setups. It distinguishes techniques that change model weights from runtime settings and hardware/build choices. Entries are research-backed leads until they are measured with a pinned model, runtime, workload, and hardware profile.

## How to use this list

For each experiment, record the model and source revision, original and output artifact hashes, runtime/build, driver and toolkit, selected devices, exact settings, peak memory on every GPU and in system RAM, prompt and generation speed, and fixed task-quality results. Change one major dimension at a time. Preserve the original model and branch every converted variant from it.

Use these status labels in future results:

- **Documented:** the tool exposes the method.
- **Compatible:** the exact runtime build and model are confirmed to support it.
- **Measured:** run on named hardware with saved settings and results.
- **Rejected:** incompatible, unstable, too slow, or below the agreed quality floor.

"Documented" is not evidence that a method works well on a particular card or model.

## Benchmark and recommendation method

Keep quality, speed, model-file size, loaded/peak memory, and CPU spill as separate dimensions. For each candidate, run the same short fixed task suite first, then use a standardized harness on finalists. `lm-evaluation-harness` is a practical starting point for broad task coverage; pin its commit, task/dataset revisions, few-shot settings, tokenizer/chat template, and generation options. Retain task-level scores and the local project checks instead of describing results as a single percentage of general capability.

For llama.cpp, use repeated `llama-bench` prompt-processing (`pp`) and generation (`tg`) runs with fixed token lengths and settings. If measuring an API server, add AIPerf for time-to-first-token, inter-token latency, request latency, and throughput. Compare a source model's ordinary hybrid baseline with every candidate on the same hardware, prompt, context, batch, and cache settings whenever supported. Run and save a baseline first; generate every weight candidate independently from the pinned original.

Rank candidates on a graph/table with task quality and speed as primary axes and model size, CPU spill, and per-GPU peak memory available in point details. A Pareto frontier can show candidates that cannot improve one metric without worsening another. A user may prefer a nearly-GPU-resident hybrid candidate if it preserves more quality or is faster than the fully GPU-resident option; full GPU placement is a waypoint, not an automatic winner. Recommendations should state their measured basis and honor a user-selected quality floor or speed preference.

Before long campaigns, offer a quiet-system preflight: recommend rebooting or closing unnecessary applications, inspect active GPU memory/processes, CPU load, RAM/swap, and temperatures, then label noisy runs. Do not force a reboot or stop unrelated processes. Save each completed run so overnight campaigns can resume after interruption.

### Deterministic planner outline

The campaign runner should be a deterministic, versioned state machine. An optional model advisor may propose experiments, but the runner validates and executes proposals, and the benchmark—not the advisor—scores outcomes. Record the state transitions and inputs so a campaign can be replayed:

1. **Inventory/preflight:** snapshot devices, runtime capabilities, free memory, context/KV options, and background load.
2. **Baseline:** run the selected original model with the agreed workload and quality checks.
3. **Generate candidates:** enumerate compatible quantization formats and runtime-only placement/context/cache settings separately; derive every weight variant from the pinned original.
4. **Screen:** reject unsupported formats and configurations that violate measured per-device budgets; run the short fixed benchmark on remaining candidates.
5. **Evaluate finalists:** run broader quality checks and repeated speed/memory measurements for candidates near the quality floor or fit boundary.
6. **Advisor proposal (optional):** after a candidate has been benchmarked and unloaded, provide the advisor the hardware profile and accumulated results. In a self-guidance trial, use that candidate as the advisor; separate-advisor models may be tested as another condition. Accept only structured proposals drawn from the compatible candidate space; record refusals/invalid proposals. The advisor is inactive during inference measurements.
7. **Choose/stop:** present the Pareto frontier and marginal gains. Stop when no candidate improves the user-selected objective enough, quality falls below the configured floor, or the compatible search space is exhausted.

Use deterministic tie-breakers and never silently invent an objective. The user can choose, for example, maximize generation speed while retaining at least a selected quality score, or minimize CPU-executed layers while remaining within a speed tolerance. Show the rule, measured inputs, and rejected alternatives behind each recommendation. A sample recommendation should identify quantization and split settings, context/KV settings, artifact size, per-GPU peaks, quality delta, speed delta, and CPU weight placement. Distinguish weights stored in host memory but fetched by GPU from layers actually executed on CPU; “14% CPU share” is too ambiguous unless the metric is defined.

Measure diminishing returns from successive candidates (such as quality-score change per GiB saved or tokens/sec gained per additional quality point lost), but retain the underlying dimensions and task-level results. The graph should show the measured frontier and the chosen point, rather than implying one universal best model.

When testing model-guided optimization, treat the advisor's search efficiency as a separate benchmark: under the same initial profile and candidate/time budget, record valid proposals, rejected proposals, completed candidate trials, advisor latency, and trials/time to first meet the target. Compare with the deterministic-search control. Do not credit the advisor for a lucky result from a different candidate set, and repeat stochastic advisor campaigns. The candidate's inference quality and speed are still measured only after the advisor is unloaded.

### Test suite and graph contract

For each pass, preserve an unchanged-model baseline and evaluate candidates with the same prompt set, context, chat template, generation cap, sampling settings, and runtime whenever the comparison allows it. Use the small fixed local suite for fast screening, a pinned `lm-evaluation-harness` subset for broader task quality on finalists, and `llama-bench` for repeated prompt-processing (`pp`) and generation (`tg`) speed. An API server campaign may add AIPerf's TTFT, ITL, request latency, and throughput metrics. Keep the benchmark configuration and versions in the run record. The harness supports task-specific metrics and reproducible task configurations; `llama-bench` exposes repeated pp/tg runs; AIPerf documents client timing metrics. See [lm-evaluation-harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md), [llama-bench README](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md), and [AIPerf metrics reference](https://github.com/ai-dynamo/aiperf/blob/main/docs/metrics-reference.md).

Do not call task accuracy “general correctness.” Keep the individual task scores and a named aggregate, if one is used. Include each candidate as a measured point after a complete run; distinguish incomplete, OOM, and estimated-only candidates. The chart's axes and point metadata should make it possible to inspect quality vs generation speed, or switch to quality vs artifact size / GPU-resident weights / device peak memory. Placement category, context, and KV type must be visible in point details. A companion stacked view should show per-device weights, KV, compute, and other memory, with host-mapped weights and CPU-executed layers shown separately. This lets users see how successive quantization and placement passes move the model toward the GPUs while quality and speed change.

The graph should support objective-specific extrema rather than a single “maximum”: maximize speed subject to a user-set quality floor and context, minimize artifact size subject to quality and speed floors, or maximize GPU residency without crossing those floors. A knee or diminishing-return marker is informative but not itself a recommendation; the state machine selects the candidate that satisfies the chosen constraints and records the rule and evidence.

## Methods that change runtime memory or placement

| Method | What it can change | Main tradeoff or compatibility check | First useful measurement |
| --- | --- | --- | --- |
| Shorter context | KV-cache and some temporary memory | Less conversation/history available; quality can fall if needed context is truncated | Compare 2K, 4K, 8K contexts with the same task set and prompt lengths |
| Fewer parallel sequences | Number of simultaneous KV caches | Lower concurrent throughput | Compare one sequence with the intended server concurrency |
| Smaller prompt batch / microbatch | Prompt-processing scratch/workspace | May reduce prompt-processing speed | Sweep physical microbatch while holding context and generation fixed |
| KV-cache quantization | Memory used by attention keys/values | Runtime/model support varies; can change output quality or speed | Compare F16, Q8, then supported lower-bit K/V formats at identical contexts |
| Flash Attention | Attention temporary/workspace memory and often long-context throughput | Kernel support depends on backend, GPU generation, model, cache format, and split mode | Confirm it is enabled in logs, then compare peak memory and speed on/off |
| Layer placement across GPUs | Per-device weight allocation and pipeline use | Cards can have different speed, free memory, and link bandwidth; layer count is not a reliable byte count | Sweep valid split points/ratios and record peak per-device memory |
| Tensor/row splitting | Parallel work within layers | More communication; architecture and runtime restrictions; tensor mode may restrict KV formats and auto-fit | Try only after layer split works; compare latency and throughput with topology recorded |
| CPU layer or expert offload | Moves selected weight storage/execution away from GPU | Usually slower; distinguish CPU-executed layers from host-mapped weights fetched by GPU | Record exact layers/tensors, CPU RAM, CPU use, PCIe traffic if available, and token speed |
| GPU selection/order | Which detected devices a runtime may use and how split ratios map to them | Device order differs between tools; display/other workloads consume memory | Record UUID, bus ID, runtime device order, and selected device list |
| Runtime auto-fit | May adjust context or layer offload to satisfy a memory target | It may change runtime settings rather than reduce model weights; verify final resolved settings | Save startup logs and compare chosen context, layers, and per-device peaks |
| CPU or disk offload | Permits loading beyond GPU capacity, sometimes beyond RAM | Disk paging is generally a capacity fallback, not a speed optimization | Measure RAM, disk reads, and generation speed separately from full-GPU runs |

llama.cpp documents layer, row, and tensor modes, per-device split ratios, context and batch controls, KV cache types, and automatic fit options. Its current multi-GPU notes mark tensor splitting experimental, restrict it for some architectures, and document KV-cache and Flash Attention constraints. Confirm the exact installed build before using a flag. See [multi-GPU documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), [CLI options](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md), and [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Methods that change the model artifact

| Method | Potential benefit | Cost, risk, or prerequisite | First useful measurement |
| --- | --- | --- | --- |
| Weight quantization ladder | Directly reduces stored weight bytes; lower-bit formats can make a too-large model deployable | Quality, compatibility, speed, and actual bits-per-weight vary by format and model | Starting from the highest-quality source, compare Q8/Q6/Q5/Q4 and lower only as needed |
| Importance-aware quantization | Spends limited precision on tensors/features that matter more to representative activations | Requires representative calibration data and a compatible quantizer; calibration can be task-biased | Build an importance matrix from a small, disclosed calibration set; compare against the same quant without it |
| Mixed precision / tensor-specific quantization | Keeps sensitive tensors at higher precision while reducing others | More conversion settings and compatibility surface; may increase size enough to miss the target | Compare one tensor-group change at a time and record output size, memory, speed, and quality |
| Nested 4-bit quantization | Can reduce quantization metadata/storage further in supported bitsandbytes workflows | Framework-specific and mainly useful to its supported loading/training path; do not assume GGUF parity | Compare exact checkpoint and runtime against plain NF4/FP4 |
| Structured layer pruning | Removes selected layers and reduces artifact size | Changes architecture/metadata; can break loading or materially harm quality; current llama.cpp option is advanced | Test a copy of the source, verify model loads, then run fixed capability checks before any deployment claim |
| Distillation into a smaller student | Can reduce model architecture and total inference footprint while targeting selected capabilities | Requires a teacher, data, training compute, and careful evaluation; student is a new model, not a smaller copy | Define target tasks first; compare student to teacher and quantized teacher on those tasks |
| LoRA / QLoRA fine-tuning | Changes task behavior with less training memory than full fine-tuning | Adapter alone does not replace or shrink the base model; merge and quantize for a standalone deployment | Compare base, adapter, merged artifact, and merged+quantized artifact on the same tasks |
| Modality-specific component removal | May skip unneeded projectors/encoders for text-only use when the runtime permits it | Removes corresponding image/audio/video capability; model packaging/runtime support varies | Compare text-only path with and without the component and document lost modalities |
| File sharding / split GGUF | Helps distribute or manage files and conversion memory | Sharding a file does not itself reduce the model's total weights or runtime memory | Record shards as one model artifact group; measure loaded memory independently |

llama.cpp's quantizer supports mixed tensor types, target bits-per-weight/size, calibration importance matrices, and advanced layer-pruning options. Its docs warn that requantizing an already low-bit artifact can severely harm quality; create each variant from the same higher-precision source. The importance-matrix workflow is documented in [quantization](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize) and [imatrix](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix). Use perplexity as one diagnostic, not a substitute for fixed task checks; llama.cpp notes perplexity is not directly comparable across different tokenizers in its [perplexity guide](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity).

### Local measurement: Inkling 2 Mini requantization

On 2026-12-04, the local llama.cpp build requantized a separate copy of the existing 17.63 GB `Q4_K_XL` GGUF using `--allow-requantize` and an `IQ3_S` target. The candidate was 12.61 GB (28.5% smaller), with 24 of 744 tensors falling back to IQ4_NL. At 8K context and a matched 512 MiB fit margin, CPU-mapped model buffers fell from 4,601.44 MiB to 189.79 MiB; prompt speed measured 121.41 to 191.39 tokens/sec and generation 20.52 to 25.68 tokens/sec. The five functional checks scored 4/5 on the original and 5/5 on the candidate; this small suite is not a broad quality-retention claim. The original file hash remained unchanged. Full commands, hashes, raw outputs, memory logs, and limitations are in the [Inkling 2 Mini experiment record](../../../experiments/inkling-2-mini/README.md).

For Transformers/bitsandbytes, Hugging Face documents NF4, FP4, nested quantization, and 4-bit compute dtype choices in its [quantization guide](https://huggingface.co/docs/transformers/main/quantization). Its current [bitsandbytes installation matrix](https://huggingface.co/docs/bitsandbytes/installation) says NF4/FP4 and 8-bit optimizer/quantization support starts at NVIDIA compute capability 6.0, while LLM.int8() needs 7.5. That minimum does not guarantee a particular wheel contains Pascal kernels: check the wheel's CUDA build targets or build the package for the actual device.

Hugging Face PEFT explains merging a LoRA adapter into the base with `merge_and_unload()` in its [LoRA guide](https://huggingface.co/docs/peft/main/conceptual_guides/lora). TRL documents teacher/student training with [Generalized Knowledge Distillation](https://huggingface.co/docs/trl/main/en/distillation_trainer). Neither technique should be reported as a deployment-size reduction until the final saved student or merged-and-quantized artifact is measured.

## Hardware, runtime build, and topology

These methods do not compress a model, but can determine whether a runtime works and how much speed is retained:

- **Build for the real GPU architecture.** Record GPU compute capability separately from the driver's reported CUDA compatibility and the toolkit used to compile the runtime. Current llama.cpp CUDA source states CUDA 13 dropped `compute_61` compilation and suggests building with CUDA 12 for Pascal `sm_61`; confirm the build log and actual device execution. See [llama.cpp CUDA source](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu) and [build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).
- **Check packaged wheel architecture targets.** A library may advertise support for a compute capability while a specific CUDA wheel omits that target. Record package version, wheel/CUDA variant, and successful kernel execution on each GPU.
- **Inspect PCIe topology before parallelism claims.** Record `nvidia-smi topo -m`, link width/speed where available, and whether P2P is supported. Layer parallelism transfers less between devices than tensor parallelism in many workloads; tensor parallelism can be limited by the interconnect. Treat P2P settings as opt-in experiments: llama.cpp warns that some motherboard/BIOS/IOMMU combinations can be unstable.
- **Record external GPU/expansion paths.** A riser or external enclosure may expose more GPUs but can change PCIe lane count, bandwidth, and P2P behavior. Measure the path; do not infer performance from GPU count.
- **Reduce unrelated VRAM use where practical.** Record idle free memory before and after closing other GPU workloads. This recovers runtime headroom but does not shrink model weights.
- **Use allocator knobs only for the matching framework.** PyTorch's `PYTORCH_ALLOC_CONF` options can affect its caching allocator and fragmentation; they do not change llama.cpp's allocator or the model file. Track allocated/reserved memory and avoid claiming a weight reduction. See [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html).

For this project's two Pascal cards, the CUDA 13 versus `sm_61` finding makes the exact Unsloth/llama.cpp build an early compatibility check. The `nvidia-smi` CUDA field is not proof of which `nvcc` toolkit or architecture targets built an inference binary.

## Plausible approaches that are not memory wins by themselves

- **LoRA adapter files alone:** small adapter storage does not remove the base model needed at inference.
- **GGUF shard splitting:** changes files, not parameter count or total weight bytes.
- **More system swap:** does not create VRAM; it may turn an OOM into very slow paging.
- **`empty_cache`/allocator cleanup:** may return unused cached blocks in a framework; it cannot free live tensors or lower stored weights.
- **Speculative decoding:** may improve generation speed in compatible setups, but it adds a draft model and is not a way to fit the target weights into less memory.
- **Quantization metadata or a smaller filename:** judge by actual tensor bytes and loaded runtime buffers, not a label alone.

## Community recipes to inspect and adapt

These are reported configurations, not validated presets. Keep the original command and source link with any reproduction. The MiniCPM5 run below is documented in the [community tracker](../../research/RELATED_WORK.md#community-experiment-tracker) and the author's [post](https://x.com/DogukanUrker/status/2128790762590531681) ([readable profile mirror](https://teapawt.org/DogukanUrker)). It uses one RTX 3060 12 GB, MiniCPM5-15B-A2.5B `Q4_K_M`, and llama.cpp build `b12950`.

### Long context and selective expert offload

Reported 262K-context configuration, with all model layers on GPU:

```sh
llama-server \
  -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -ngl 99 -c 262144 -fa on --jinja \
  -np 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  -b 2048 -ub 1024
```

Reported 524K-context configuration, with seven of 27 expert layers on CPU:

```sh
llama-server \
  -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -ngl 99 --n-cpu-moe 7 -c 524288 -fa on --jinja \
  -np 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  -b 2048 -ub 256
```

The author reports ~128 tok/s decode and ~1900 tok/s prompt evaluation for the 262K all-GPU run, and ~84/~850 tok/s for the 524K run. These settings illustrate several knobs worth understanding:

- `-c` sets the context capacity. The 524K profile asks the runtime to retain twice the tokens of the 262K profile, increasing KV-cache demand.
- `--cache-type-k` and `--cache-type-v` select lower-bit KV-cache storage, here `q4_0`; verify the exact runtime/model supports it and check output quality.
- `--n-cpu-moe 7` moves a selected number of MoE expert layers to CPU. This changes placement, not the underlying model artifact, and may reduce speed.
- `-ub` sets the physical microbatch. Reducing it from 1024 to 256 can reduce prompt-processing workspace, with a likely prompt-speed tradeoff.
- `-np 1` limits the server to one parallel sequence, avoiding multiple simultaneous KV allocations.
- `-fa on` requests Flash Attention; confirm in the startup log that the backend actually enables it for the target GPU and cache format.

For a controlled test, do not compare only the two headline runs: context, CPU expert placement, and microbatch all changed. On one model and hardware profile, hold context and workload fixed while changing one setting at a time; record resolved settings, VRAM on each GPU, system RAM, prompt speed, decode speed, and task quality. Then combine compatible settings and repeat. The single RTX 3060 result does not predict Pascal compatibility or dual-GPU performance.

### Very-low-bit ternary weights

The tracker also records PrismML's Ternary Bonsai 2 27B report: 1.72-bit weights in `PQ2_0` or `PTQ1_0`, run through a custom llama.cpp fork with non-upstream kernels. This is a model-and-runtime-specific quantization path, not a generic GGUF setting. Before treating it as an option, check whether the format and kernels support the target Pascal cards, identify the exact source revision, and compare quality against a higher-precision source on fixed tasks. The reported 98.2% aggregate quality figure comes from the model maker and is not independently verified here.

## Suggested experiment order for the first local campaign

1. Re-capture hardware, free VRAM, topology, driver, Python/CUDA runtime, inference binary version, and its build targets. For Pascal, explicitly confirm an `sm_61`-capable build path.
2. Save the ordinary Inkling-2-Mini hybrid load as the baseline, including exact CPU/GPU tensor placement, context, KV type, memory per device/system, prompt speed, generation speed, and fixed task checks.
3. Without changing the model file, sweep context, batch/microbatch, and supported KV-cache formats. Save resolved runtime settings for each run.
4. Compare measured GPU splits on each card individually and together. Start with layer placement and weighted ratios; try tensor mode only if model architecture and build support it.
5. For multi-GPU runs, repeat a matched order test with the same physical GPUs reversed. Record UUID/PCI bus identity, runtime order, resolved layer/tensor split, and per-card peak memory. Reverse explicit split ratios too, so each physical card receives the same intended share. Order can affect automatic allocation or mapping, so measure it rather than assuming it helps.
6. Quantize from the same original source in descending bit levels. Add an importance matrix or mixed tensor types only after establishing plain-quant baselines.
7. Evaluate CPU/expert offload separately as a speed/quality tradeoff. Keep it distinct from all-weights-on-GPU results.
8. Only if quantization and placement fail the chosen quality target, branch to structured pruning or distillation. Treat a LoRA run as behavior adaptation; measure its merged/quantized result for deployment size.

This order favors quick, reversible experiments before model-changing methods. Update it as compatible runtimes and measured results accumulate.
