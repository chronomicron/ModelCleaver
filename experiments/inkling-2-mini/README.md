# Inkling 2 Mini first fit experiment

## Goal

Find a useful Inkling 2 Mini configuration that keeps the model weights on the two GTX 1070-series GPUs, then compare it with the current hybrid baseline. Preserve the original artifact and report weight changes separately from runtime setting changes.

## Source model: unchanged

- Path: `/home/omoikane/AIML/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf`
- Size: 17,629,760,736 bytes (17.63 GB decimal)
- SHA-256: `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`
- Source type: already-quantized mixed GGUF (`Q4_K_XL` filename; the loader log reports an overall `Q8_0` file type with mixed tensor types). Do not use it as the only quality-preserving source for lower-bit quantization.
- Candidate outputs must go under a separate `candidates/` directory; never write over the source.

## Hardware and runtime record

Captured from the active host on 2026-12-04 before this experiment:

- NVIDIA GeForce GTX 1070 Ti, 8,192 MiB; Pascal, compute capability 6.1
- NVIDIA GeForce GTX 1070, 8,192 MiB; Pascal, compute capability 6.1
- Driver 580.178.04; `nvidia-smi` reports CUDA compatibility 13.0
- Unsloth llama.cpp server and benchmark binaries: build 12858, commit `35002c6ef`; CUDA architecture list `500,610`; GNU 11.4.0
- Idle snapshot while no model server was active: GPU 0 used 890 MiB, GPU 1 used 115 MiB

## Controlled baseline (2026-12-04)

The original file hash matched before and after the run. No model weights were changed.

### Speed

`llama-bench` used the same source, both cards in layer-split mode, an 8K minimum context, a 1,024 MiB fit margin per device, F16 K/V, Flash Attention, 22 CPU threads, and three repetitions. Batch 2,048 / microbatch 2,048 failed while reserving prompt-processing buffers; that failed attempt is retained in `runs/attempt-2048.*`. The valid run lowered the batch to 512 / microbatch 128:

- Prompt processing, 512 tokens: **113.80 tokens/sec** (standard deviation 0.82)
- Generation, 128 tokens: **19.68 tokens/sec** (standard deviation 0.03)

Raw results: `runs/baseline-speed.json`; tool output: `runs/baseline-speed.log`.

### Placement and memory

The controlled server used 8,192 context, one slot, batch 512 / microbatch 128, F16 K/V, Flash Attention, reasoning off, automatic fit, and a 1,024 MiB target margin per GPU.

- llama.cpp reported 25/25 layer units offloaded. That count does **not** mean every weight tensor is in VRAM.
- Model buffers: CUDA0 **5,242.48 MiB**, CUDA1 **6,411.01 MiB**.
- CPU-mapped model buffers: **5,148.19 MiB total**.
- K/V buffers: CUDA0 **117 MiB**, CUDA1 **339 MiB**; recurrent state adds about 3.65 MiB across the cards.
- Compute buffers: CUDA0 **701.23 MiB**, CUDA1 **46.10 MiB**.
- The server process showed about **6,194 MiB / 6,914 MiB** on the GPUs at one `nvidia-smi` sample. One-second samples during the task run peaked at **7,028 MiB / 7,031 MiB total device use**, including desktop and other processes.
- Host process memory: RSS/PSS about **17.1 GiB**, of which about **16.2 GiB was file-backed mapped pages** and **0.86 GiB anonymous**. RSS includes the mapped GGUF pages and should not be interpreted as 17.1 GiB of CPU-computed model weights.

The verbose placement and allocator output is in `runs/baseline-server.log`; GPU samples are in `runs/baseline-gpu-samples.csv`.

### Fixed task checks

The five prompts in `quality_tasks.json` ran at temperature 0 with up to 1,024 generated tokens, one slot, reasoning disabled, and the same server build. **4/5 checks passed.** Arithmetic, exact formatting, reading recall, and multi-step arithmetic passed. The code-generation check did not return code before reaching the 1,024-token cap; the raw response and separate reasoning field are retained in `runs/baseline-quality.json`. The cap and suite remain fixed for candidate comparisons.

Earlier capped attempts are retained as `runs/attempt-quality-*.json`; they are not used for the 4/5 score.

## First weight candidate

The local quantizer's dry run estimated 12,014.06 MiB from this 16,801.62 MiB source. The actual candidate is **12,609,634,272 bytes (12.61 GB decimal)**, a **28.5% file-size reduction**. Quantization took 481.8 seconds on the 22-thread CPU configuration. The source SHA-256 still matches the original. Candidate SHA-256 is in `runs/candidate-iq3s.sha256`.

The command required `--allow-requantize` because the local source was already quantized; llama.cpp warns that this can severely reduce quality. The 3.8657 effective BPW output is mixed: 201 tensors IQ3_S, 24 IQ4_NL fallback tensors, one Q6_K, and 518 F32 tensors. This is a lossy local requantization experiment, not a quality-preserving conversion. The source was read-only input; the output is a separate candidate file. Large GGUF candidates are git-ignored.

Command used:

```bash
/home/omoikane/.unsloth/llama.cpp/build/bin/llama-quantize \
  --allow-requantize \
  /home/omoikane/AIML/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  experiments/inkling-2-mini/candidates/Inkling-2-Mini-requant-IQ3_S.gguf \
  IQ3_S 22
```

The complete command output is in `runs/quantize-iq3s.log`; the no-write size estimate is in `runs/quantize-iq3s-dryrun.log`.

### Matched before/after run

To compare under the same current desktop load, both source and candidate were run with a 512 MiB fit target, 8K context, F16 KV, Flash Attention, 512/128 batch/ubatch, 22 threads, and the same two-GPU layer split. Each speed result is the mean of three repetitions.

| Model and settings | GPU model buffers | CPU-mapped model buffers | Prompt tokens/sec | Generation tokens/sec | Fixed checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Q4_K_XL, fit margin 512 MiB | 12,200.25 MiB | 4,601.44 MiB | 121.41 ± 0.69 | 20.52 ± 0.07 | 4/5 |
| Requantized IQ3_S target, fit margin 512 MiB | 11,824.29 MiB | 189.79 MiB | 191.39 ± 1.07 | 25.68 ± 0.19 | 5/5 |

In this paired run, the candidate was **57.6% faster on prompt processing** and **25.2% faster on generation**. The 5-task suite is a small functional check, not a general model-quality percentage. The original repeatedly failed to return code before the 1,024-token cap. The candidate returned a Python function at 952 tokens; it parsed and passed the stated `Hello, GPU-world!` example.

The candidate fit margin 512 MiB placement was CUDA0 **5,730.97 MiB**, CUDA1 **6,093.32 MiB**, and CPU-mapped **189.79 MiB**. KV buffers were 228 MiB per card and compute buffers 62.92 / 127.04 MiB. llama.cpp reported 25/25 layer units offloaded. The remaining CPU-mapped amount was unchanged when the fit margin was raised to 1,024 MiB, so lowering that margin alone did not move those tensors. Treat this as near-full GPU placement, not proof that every weight tensor is on GPU.

Matched run artifacts:

- `runs/baseline-fit512-speed.json`, `runs/baseline-fit512-quality.json`, `runs/baseline-fit512-server.log`
- `runs/candidate-fit512-matched-speed.json`, `runs/candidate-fit512-matched-quality.json`, `runs/candidate-fit512-matched-server.log`
- `runs/baseline-fit512-gpu-samples.csv`, `runs/candidate-fit512-matched-gpu-samples.csv`

An earlier candidate-only trial at a 1,024 MiB margin measured 187.66 prompt / 24.50 generation tokens/sec and scored 4/5. The 512 MiB fit-margin candidate trial measured 192.40 / 25.71 and scored 5/5. That result is recorded separately because the runtime fit margin changed.

Background processes were left running. The paired run's one-second whole-device samples ranged from 7,529–7,590 MiB on GPU0 and 7,211–7,213 MiB on GPU1 for the original, and 7,183–7,218 / 6,675–6,677 MiB for the candidate. These include display and other applications; the llama.cpp server logs and process-specific allocations are separate from these whole-device totals.

Historical Unsloth server log (2026-12-03, retained as context but not used as the controlled baseline):

- 8,192 context; Flash Attention enabled; batch and microbatch 2,048; one server slot
- Reported 25/25 loop layer units offloaded, while still reporting 6,241.69 MiB of CPU-mapped model buffers and 5,023.68 / 5,536.31 MiB of model buffers on GPU 0 / GPU 1
- One logged request reported 158.08 prompt tokens/sec and 15.66 generated tokens/sec; that was an interactive request, not the fixed comparison workload

## Controlled before/after protocol

1. Capture SHA-256, exact runtime build, active GPU memory, and the fixed workload before changing any model weights.
2. For a direct before/after pair, run `llama-bench` against the untouched source and each candidate with a fixed 512-token prompt / 128-token generation test, three repetitions, the same two devices, an 8K minimum context, 512 MiB fit target per device, F16 K/V cache, Flash Attention, batch 512, and microbatch 128. The first source-only baseline at a 1,024 MiB margin is retained separately.
3. Run the fixed task set in `quality_tasks.json` through the same llama.cpp build at 8K context, temperature 0, reasoning off, one server slot, and a 1,024-token response cap. Save raw outputs and score them using the listed checks.
4. Only after the baseline is saved, create a separately named candidate. Prefer converting from the highest-precision available checkpoint. Requantizing the existing low-bit GGUF is an explicitly labeled fallback because llama.cpp warns it can severely reduce quality.
5. Repeat the exact speed and quality runs for every candidate. Record the resolved offload placement and peak memory separately for each GPU and system RAM.

## Run files

- `quality_tasks.json`: fixed functional checks and scoring rules
- `run_quality.py`: dependency-free runner for the five local-server prompts
- `runs/`: raw speed, server logs, generated outputs, and measured summaries
- `candidates/`: derived GGUF files only; the source file remains outside this folder
- Source SHA-256 capture is stored in `runs/source.sha256`

The original model remains unchanged. The IQ3_S candidate remains separate under `candidates/`, is excluded from Git by `candidates/.gitignore`, and has been tested. Any further weight or runtime changes must be saved as new experiment variants and compared with the same fixed workloads.

## Next evaluation steps

The current five-task suite and `llama-bench` runs are the fast local screening baseline. They are useful for regressions and speed comparisons, but the five checks do not establish a general retained-capability percentage. Before broad recommendations, add a pinned subset of `lm-evaluation-harness` tasks covering several capability areas, then use a larger task set for finalists. Keep tokenizer/chat template, task and dataset revisions, few-shot setting, temperature, output cap, and runtime fixed; retain task-by-task scores and raw outputs.

For each surviving model variant, graph task scores against generation speed (and optionally prompt-processing speed). Expose artifact size, CPU-mapped or CPU-executed weights, per-GPU peak memory, context, and full/partial GPU residency in point details. Compare the original hybrid load, a near-full-GPU candidate, and full-GPU candidates when available. A faster hybrid result that retains more quality may be preferable to forcing the last weights onto the GPUs.

### GPU-order comparison

Run a matched order test on the original and the IQ3_S candidate:

1. Use the same two physical GPUs, model, context, KV type, batch, prompt suite, and runtime build. Record PCI bus IDs/UUIDs so runtime indices cannot be confused with physical cards.
2. Run with the current order (`CUDA0,CUDA1`) and then reverse the explicit device order (`CUDA1,CUDA0`). For a manually specified split, reverse the split proportions along with the device order so each physical card receives the same intended share.
3. Capture resolved layer/tensor placement, GPU memory samples by physical device, host RAM, prompt/generation speed, and quality checks. Repeat each measurement and note any OOM/fallback.
4. Compare the results as a device-order effect only if all other settings and system load stayed comparable. If load differs materially, mark the run noisy and repeat.

For longer future campaigns, the GUI should run a preflight that reports GPU memory/processes, CPU load, system RAM/swap, and temperatures. It can recommend a reboot or closing unnecessary applications, but should let the user proceed and mark a noisy run rather than stopping other processes. Save each completed run, heartbeat, and log so a paused or overnight campaign can resume.

### Optional model-as-advisor experiment

The advisor can be part of the search benchmark. In a self-guidance condition, use the candidate model itself to advise its next iteration; optionally compare a separate advisor model. After each candidate's fixed quality, speed, and memory run completes, unload it and provide the advisor with the same hardware profile and accumulated run records. Have it return a structured next-candidate proposal (quantization, split, context/KV settings) from the supported search space. Validate the proposal in the deterministic runner, create weight variants from the pinned source, then load and benchmark the candidate without the advisor active.

Measure advisor performance separately from the candidate model: number of valid/rejected proposals, candidate trials and elapsed advisor time to reach the fixed quality/fit/speed target, and best result under a fixed trial budget. Compare repeated advisor-guided searches against a deterministic-search control with the same available configurations. The advisor must not set the scoring rules, change task prompts, or declare its own suggestion successful; the fixed external checks and measured runs decide that.
