# GROK Ideas — ModelCleaver

Working notes for fitting modern models (starting with Inkling-2-Mini) onto non-standard multi-GPU hardware, especially dual older cards with ~14 GB usable VRAM total.

Last updated: 2026-12-04

---

## 1. Project snapshot (as of current GitHub)

**Repo:** https://github.com/chronomicron/ModelCleaver

**Core goal:** Take a model that is *slightly* larger than the practical per-GPU + combined budget, reduce it only as much as needed, place it across selected GPUs, and keep measurable quality + speed. Prefer measured results over advertised VRAM claims.

**Hardware under test:**
- GTX 1070 Ti 8 GB + GTX 1070 8 GB (Pascal, CC 6.1)
- Nominal 16 GB combined; practical usable ~14 GB after overhead, display, buffers, KV
- Driver 580.x / CUDA 13 compatibility reported by nvidia-smi; actual compile target must still emit `sm_61`

**First controlled experiment (experiments/inkling-2-mini):**
- Source: 17.63 GB `Inkling-2-Mini-UD-Q4_K_XL.gguf` (already mixed quant)
- Candidate: requantized with `--allow-requantize` → IQ3_S target → **12.61 GB** (28.5% smaller)
- Matched 8K context, 512 MiB fit margin, layer split, F16 KV, Flash Attention:
  - Original: GPU buffers ~12.2 GB, CPU-mapped ~4.6 GB, 121 pp / 20.5 tg t/s, 4/5 checks
  - Candidate: GPU buffers ~11.8 GB, CPU-mapped **~190 MiB**, 191 pp / 25.7 tg t/s, **5/5 checks**
- Important caveat: requantizing an already low-bit GGUF is lossy; llama.cpp itself warns about this. Treat IQ3_S result as a useful data point, not the quality ceiling.

GUI is still a scaffold (hardware/software/model discovery, profile persistence, three-panel dark UI). Optimization worker, automated campaigns, and real measurement capture are future work.

---

## 2. High-value next experiments (priority order)

### A. Better source for quantization (highest leverage)
- Prefer highest-precision available checkpoint (BF16 / FP16 / official mixed NVFP4+MXFP8 if convertible) over the existing Q4_K_XL.
- Branch every new quant from the high-precision source. Never chain quantizations.
- Build an importance matrix (imatrix) on a small, disclosed calibration set that matches intended use (coding / agent / chat). Compare:
  - Plain IQ3_S / IQ3_XXS / IQ4_NL / Q4_K_M / Q5_K_M
  - Same targets with imatrix
- Record effective BPW, tensor-type histogram, and the same fixed quality suite + llama-bench numbers.

### B. GPU-order and split-ratio sweep
- Same physical cards, same model, same context/KV/batch.
- Run `CUDA0,CUDA1` vs `CUDA1,CUDA0`.
- For explicit `--tensor-split` / layer ratios, reverse the ratios when reversing device order so each physical card still receives the intended share.
- Capture: resolved placement logs, per-UUID peak memory, scheduler graph splits (if visible), speed, quality.
- Hypothesis: the 1070 Ti vs 1070 difference + PCIe topology can make “balanced by layer count” suboptimal.

### C. KV-cache and context budget
- F16 → Q8_0 → Q4_0 (and any supported lower) at fixed context.
- Measure remaining weight budget and quality delta.
- Test a ladder of contexts (2K / 4K / 8K / 16K) once a near-full-GPU candidate exists.
- Record whether KV lives on the same GPU as its layers.

### D. Near-zero CPU-mapped weights
- Current best candidate still has ~190 MiB CPU-mapped.
- Try tighter fit margins, different split ratios, and (if runtime supports) forcing more tensors onto GPU.
- Distinguish:
  - Host-mapped weights fetched by GPU (PCIe traffic)
  - Layers actually executed on CPU
- Goal: document the configuration that first reaches “all weights GPU-resident” (or prove it is not reachable at useful context).

### E. Reproduce the community Pascal lead
- llama.cpp issue #32718 + related PR #33198 (state co-location for looped models + optional CUDA-graphs-on-Pascal).
- Reproduce upstream first, then apply patches one at a time.
- Measure graph-split count, decode speed, quality, and memory on *this* 1070 Ti + 1070 pair.
- Keep patched builds clearly labeled and outside the baseline profile until quality is verified.

### F. Broader quality suite
- Keep the 5 local functional checks for fast regression.
- Add a pinned `lm-evaluation-harness` subset (several capability areas) for finalists.
- Never collapse results into a single “% capability retained” number. Report task-by-task scores + speed + memory + CPU spill as separate dimensions.

---

## 3. GUI / automation ideas

### Deterministic planner (already aligned with roadmap)
- State machine, not an LLM advisor.
- Explicit stages: inventory → baseline → candidate generation → screen → evaluate → recommend.
- Version the rules; log every transition and the measured inputs that caused it.
- User-selectable objectives, e.g.:
  - Max generation speed subject to quality floor X
  - Minimize CPU-mapped / CPU-executed weights subject to speed tolerance
  - Pareto view of quality vs speed with size / spill / per-GPU peaks as hover details

### Preflight & campaign runner
- Quiet-system check: GPU processes/memory, CPU load, RAM/swap, temps.
- Recommend (do not force) reboot / close apps; label noisy runs.
- Resumable campaigns with heartbeats, pause/stop, per-run artifacts, and a final before/after report.
- Fit-plan panel should show *estimates* clearly distinguished from measured results until a run completes.

### Hardware page enhancements
- Stable identity: UUID + PCI bus ID, not just runtime index.
- Topology / peer-to-peer visibility when queryable.
- Idle vs under-load free memory.
- Highlight mismatched cards (different free VRAM, different clocks, different generation).

### Model discovery
- Already scans HF cache + Unsloth local storage.
- Surface published artifact sizes + exact revision + license.
- Flag “slightly larger than current measured capacity” candidates automatically.
- Never auto-download or overwrite; only list local artifacts and propose conversion targets.

### Visualization
- Quality vs speed scatter (Pareto frontier).
- Per-GPU memory stacked bars (weights / KV / compute / other).
- Before/after table that always includes the original hybrid baseline.

---

## 4. Technical notes specific to this setup

### Pascal / CUDA reality
- CUDA 13 drops offline compilation for < 7.5. Keep a known-good CUDA 12.9 (or earlier) toolkit for any local builds that must emit `sm_61`.
- Driver can be newer; toolkit used for compilation is the critical variable.
- bitsandbytes claims some 4-bit support from CC 6.0, but wheel contents and kernel presence must be verified; do not assume.

### Inkling-2-Mini architecture quirks
- Looped transformer: 24 stored layers, middle blocks run 3× → 48 applications per token.
- Sparse MoE (8 of 128 experts).
- Recurrent / repeated state makes naïve layer placement and scheduler graph splits more expensive than a plain dense model.
- Any placement optimization that co-locates state with the physical layers that own it is high-value (see community PR).

### Measurement hygiene
- File size ≠ loaded memory ≠ peak memory.
- “25/25 layers offloaded” does **not** mean zero CPU-mapped tensors.
- Always record:
  - Model buffers per CUDA device
  - CPU-mapped model buffers
  - KV + compute buffers
  - Process RSS vs file-backed vs anonymous
  - Whole-device nvidia-smi samples (including display)
- Change one major dimension at a time (artifact vs placement vs context/KV vs runtime).

### Split strategy defaults
1. Layer split (most compatible).
2. Explicit ratios derived from measured free memory, not equal layer counts.
3. Tensor/row split only after layer split is solid and topology is known (higher communication cost on consumer PCIe).

---

## 5. Longer-term / advanced ideas

- Structured pruning of selected loop blocks or experts (exportability and quality risk must be measured).
- Distillation to a smaller student that preserves the coding/agent strengths; treat as a new model, not a shrink of the teacher.
- Selective modality stripping (text-only path) if vision projector is not needed.
- Runtime comparison track: Transformers + Accelerate `device_map` / `max_memory` as a separate backend experiment.
- ExLlamaV2 or other specialized kernels only after Pascal compatibility is confirmed for the exact quant format.
- Campaign that treats “mismatched cards” as a first-class case (different VRAM, different generation, different free memory under load).

---

## 6. Immediate concrete actions for the Inkling experiment

1. Locate or download a higher-precision source checkpoint if available; otherwise document that only the mixed GGUF exists.
2. Run imatrix calibration on a small coding-oriented set; produce IQ3_S / IQ4_NL / Q4_K_M candidates from the best source.
3. Execute the GPU-order swap test on both original and current IQ3_S candidate.
4. Sweep a few explicit split ratios around the current automatic placement and record per-UUID peaks.
5. Attempt Q8_0 or Q4_0 KV at 8K and measure remaining headroom.
6. Expand the quality suite to a pinned lm-eval subset once the local 5-check suite stabilizes.
7. Capture a clean “all weights on GPU” configuration (or the closest achievable) and lock it as a named profile.

---

## 7. Design principles to keep

- Every reduced artifact is branched from a pinned original; hashes are recorded.
- Fully GPU-resident, host-mapped, and CPU-executed results are reported as distinct categories.
- Estimates and measured numbers are never mixed without a label.
- The useful limit is the largest configuration that meets the user’s stated memory / speed / context / quality requirements — not the largest file that merely starts.
- The GUI and planner must remain explainable and deterministic so the same inputs produce the same recommendation path.

---

*This file is a living scratchpad. Update it after each measured experiment with new numbers, rejected approaches, and revised priorities.*

---

## 8. Target audience & product framing

**Who this is for:** Home AI lab builders who own older or mismatched consumer GPUs (Pascal / Turing / early Ampere pairs, dual 8 GB cards, 6+10 GB mixes, etc.). They cannot buy a single 24/48 GB card but can still cobble together usable local inference by quantizing carefully and splitting across the cards they already have.

**What the tool should feel like:**
- A practical “model tailor” rather than a generic launcher.
- Detects real usable memory (not just advertised VRAM).
- Proposes the least-damaging reductions that make a slightly-too-large modern model fit.
- Shows clear before/after: tokens/sec, quality checks, how much is still on CPU, per-card peaks.
- Lets the user decide the trade-off (more speed vs more quality vs more context) instead of hiding it behind a single “best” score.

Success metric for a home lab user: “I can run this newer model locally at usable speed and quality on the hardware I already own, without constant OOMs or 5 tok/s.”

---

## 9. Methodologies for fitting slightly larger models on older multi-GPU setups

### Core principle
Treat the cards as **independent memory budgets**, not one big pool. A 17 GB model on two 8 GB cards is never “16 GB available.” Each card must hold its share of weights + its share of KV + runtime buffers + any display overhead.

### Practical fitting ladder (ordered by preference)

1. **Measure the real budget first**
   - Idle free memory per card under normal desktop load.
   - Peak memory of a known small model at the target context.
   - Subtract a safety margin (512–1024 MiB is common; tighter margins can reclaim more weight space but risk OOM under load spikes).

2. **Start from the highest-precision source available**
   - Prefer BF16/FP16 or the official mixed-precision checkpoint.
   - Only fall back to requantizing an already-quantized GGUF when no better source exists (and label it clearly).

3. **Quantization ladder (least → most aggressive)**
   - Q6_K / Q5_K_M / Q4_K_M / IQ4_NL / IQ3_S / IQ3_XXS / lower
   - Always build importance-matrix (imatrix) variants when the toolchain supports it.
   - Mixed-precision / tensor-type overrides: keep attention or output layers higher bit if the quantizer allows.
   - Stop as soon as the candidate fits with acceptable quality/speed; do not over-quantize.

4. **Placement strategies (multi-GPU)**
   - **Layer split (default, most compatible):** contiguous blocks of layers on each card. KV usually follows its layers.
   - **Explicit ratios:** derived from measured free memory, not equal layer counts. Example: slower or smaller card gets fewer layers or a lower ratio.
   - **Uneven splits for mismatched cards:** intentionally bias more weight toward the stronger/faster/larger card.
   - **Tensor / row split:** only after layer split works; higher PCIe traffic; often slower on consumer boards.
   - **Selective CPU offload:** last resort for the remaining tensors that refuse to fit. Distinguish host-mapped (GPU still computes) vs CPU-executed layers.

5. **Runtime memory reclaimers**
   - Shorter context or quantized KV cache (F16 → Q8 → Q4).
   - Smaller batch / micro-batch.
   - Flash Attention when the backend + architecture support it on the target GPUs.
   - Fit-target / auto-fit margins (tighter margins force more weights onto GPU but can fail under concurrent desktop use).

6. **Verification loop**
   - Same prompts, same context, same quality suite before and after every change.
   - Record file size, loaded buffers per device, CPU-mapped amount, peak nvidia-smi, pp/tg speed, task scores.
   - Reject any candidate that falls below the user’s quality floor even if it “fits.”

### “Cobble together enough memory” checklist
- [ ] Per-card usable VRAM measured under realistic load
- [ ] Model branched from pinned high-quality source
- [ ] Quantization target chosen from measured gap (not guessed)
- [ ] Layer or ratio split tuned to the actual free memory of each card
- [ ] KV quantized or context reduced if weight budget is still tight
- [ ] Final configuration leaves a small safety margin on every card
- [ ] Quality and speed measured against the hybrid baseline

---

## 10. Mixed cards & tensor-core differences — does it matter?

### Your current pair
Both cards are Pascal (GTX 1070 / 1070 Ti). Neither has Tensor Cores. Compute capability is identical (6.1). Differences are mainly:
- Memory bandwidth / clock differences (1070 Ti is faster)
- Slight VRAM usage asymmetry under the same workload
- Possible PCIe lane or topology asymmetry

For pure weight placement this is mostly a **memory + bandwidth** problem, not a tensor-core problem.

### Future / common home-lab mixes that *do* involve tensor cores
Many users will eventually pair:
- Older Pascal/Turing card (no or limited tensor cores) + newer RTX card (tensor cores present)
- Two cards of different generations (e.g. 1080 + 3060, 1660 + 4060, etc.)

**Impact of tensor cores on this tool’s goals:**

| Aspect | Practical effect on ModelCleaver-style fitting |
|--------|-----------------------------------------------|
| Weight storage | Almost none. Quantized weights are just bytes; tensor cores do not magically increase VRAM. |
| Matmul / attention speed | Significant on the card that has them. FP16/BF16 and some quantized kernels run faster on tensor-core GPUs. |
| Kernel availability | Some modern kernels (certain Flash Attention variants, advanced quant kernels, speculative decoding paths) may be missing or slower on the non-tensor-core card. |
| Split strategy | Prefer putting more compute-heavy layers or the critical path on the tensor-core card when the runtime allows asymmetric placement. |
| Build / runtime | A single binary must support the lowest common architecture, or the user must run separate processes (harder). Pascal still forces careful CUDA toolkit pinning. |

**Recommendations for the tool when cards differ in tensor-core presence:**
1. Detect and display “Tensor Cores: yes/no” and compute capability per device.
2. Default to layer split with an explicit bias toward the stronger card (higher free memory *or* tensor cores *or* higher measured throughput).
3. Never assume a kernel that works on the newer card also works optimally on the older one.
4. Offer a “compatibility mode” that sticks to kernels known to exist on the lowest CC in the selected set.
5. When measuring, always report per-card utilization and speed contribution so the user sees whether the older card is becoming a bottleneck.

### Broader mixed-GPU lessons
- Free memory under load is more important than advertised size.
- The slower card often determines the overall generation speed in a pipeline/layer-split setup.
- PCIe generation and lane count between the cards matter more once you move beyond pure layer split.
- Display / desktop processes usually sit on one card; the tool should detect which one and prefer putting less critical weight on it or leaving extra margin there.

---

## 11. Future leads & research directions

### Near-term (actionable with current stack)
- Importance-matrix + mixed-precision quantization from the best available source.
- Automated split-ratio search guided by measured free memory and a simple cost model (memory pressure + estimated bandwidth).
- KV-cache quantization sweep at fixed quality checks.
- Long-context decay measurement (speed at token 0 vs token 4k/8k/16k) — especially relevant for looped models like Inkling.
- Clean “all weights on GPU” profile vs best hybrid profile; let the user choose.

### Medium-term
- Support for intentionally mismatched pairs (different VRAM, different generations) as a first-class hardware profile.
- Runtime abstraction so the same experiment can be repeated on llama.cpp, a Transformers + Accelerate path, and later ExLlama-style backends.
- Small expert/MoE-aware offload (keep hot experts on GPU, cold ones on CPU or the weaker card).
- Pre-computed “fit recipes” for popular model families on common dual-8 GB / 8+12 GB / 6+8 GB combinations, always verified on real hardware.

### Longer-term / research-adjacent
- Structured pruning of loop blocks or low-utility experts, with export that still loads in the target runtime.
- Lightweight distillation aimed at the same task suite the user cares about (coding, local agents, etc.).
- Automatic detection of architecture-specific state (recurrent, looped, sliding-window) and placement rules that keep that state with its owning layers.
- Community contribution of measured profiles so other home-lab users can start from a known-good point instead of rediscovering the same quant + split combination.

### Methodological principles to preserve
- One change at a time.
- Always branch from a pinned original artifact.
- Always keep quality, speed, size, and CPU spill as separate reported dimensions.
- Prefer the smallest reduction that meets the user’s stated goals over the most aggressive quant that still “runs.”
- Document failures and unsupported combinations; they are as valuable as successes for the next person with similar hardware.

---

## 12. Concrete “whittle & fit” playbook for a new model

When a user picks a model that is 10–40 % larger than their measured multi-GPU budget:

1. Snapshot hardware (per-card free memory, topology, CC, tensor-core presence).
2. Pin the model revision and prefer the highest-precision downloadable weights.
3. Generate a short quantization ladder (Q5 → Q4 → IQ4 → IQ3) ± imatrix.
4. For each candidate, try:
   - Automatic layer split
   - 2–3 explicit ratios biased toward the stronger card
   - Same with Q8 KV and with Q4 KV
5. Run the fixed local quality suite + llama-bench (or equivalent).
6. Present a small table or Pareto view:
   - Fully GPU-resident candidates
   - Near-GPU candidates (small CPU-mapped remainder)
   - Best hybrid if nothing fully fits
7. Let the user lock a profile (quant + split + context + KV) and re-run later when the model or drivers change.

This is the core loop the GUI should eventually automate while remaining inspectable and deterministic.

---

*End of expanded ideas section. Continue appending measured results and revised priorities after each experiment.*

---

## 13. Architecture support goals (beyond pure Pascal)

**Target matrix the tool should eventually handle:**

| Scenario | Example | Key challenges |
|----------|---------|----------------|
| Homogeneous older | 2× GTX 1070 / 1080 | No tensor cores, limited modern kernels, CUDA toolkit pinning |
| Homogeneous modern | 2× RTX 3060 / 4060 | Tensor cores present, better kernel support, still consumer PCIe |
| Mixed generation | GTX 1080 + RTX 3060, 1070 + 4060, etc. | Different CC, different free memory, different kernel availability, one card may lack tensor cores |
| Mismatched VRAM | 6 GB + 12 GB, 8 GB + 16 GB | Explicit uneven splits required; weaker card becomes the bottleneck |
| Multi-vendor later | NVIDIA + AMD / Intel | Completely different runtimes; treat as separate backend experiments |

**Detection requirements for the hardware inventory:**
- Compute capability per device
- Tensor Core presence (Yes / No / generation)
- Free vs total VRAM under realistic desktop load
- PCIe generation / link width if queryable
- Which card is driving the display
- Stable identity (UUID + bus ID) so runtime index reordering does not confuse results

**Runtime policy for mixed sets:**
- Default to the lowest common architecture for a single process/binary when possible.
- Prefer layer-split with explicit bias toward the stronger card (more VRAM *or* tensor cores *or* higher measured throughput).
- Surface a clear warning when a kernel (Flash Attention variant, certain quant kernels, speculative decoding) is only available on one of the selected cards.
- Allow the user to force “compatibility mode” that sticks to kernels known to exist on every selected device.

---

## 14. Complete catalog of ways to compact a model / free GPU memory

Grouped by what actually changes. Every technique should be measurable (size, per-GPU peak, speed, quality) and reversible (original artifact preserved).

### A. Weight quantization (primary lever)
- Standard GGUF ladder: Q8_0 → Q6_K → Q5_K_M → Q4_K_M → Q4_K_S → IQ4_NL → IQ3_S → IQ3_XXS → IQ2_XXS / lower
- Importance-matrix (imatrix) guided quantization — almost always better quality at the same bit rate
- Mixed-precision / tensor-type overrides (keep attn_output, token_embd, or final layers higher bit)
- Official low-bit formats from the model authors (NVFP4, MXFP8, etc.) when convertible
- Requantization of an already-quantized file — allowed but labeled as higher risk; prefer high-precision source
- Bitsandbytes / Transformers NF4, FP4, nested quantization (separate backend track)
- Extreme low-bit or ternary formats (research / custom kernels only; quality and Pascal/Ampere support must be verified)

### B. Structural reduction of the model itself
- **Layer / block pruning** — remove entire layers or loop blocks (especially relevant for looped models like Inkling). Must still export and load in the target runtime.
- **Expert pruning / expert dropping** (MoE) — remove low-utility experts or reduce the number of active experts per token.
- **Width pruning / channel pruning** — thinner FFN or attention dimensions (harder to keep runtime-compatible).
- **Distillation** — train a smaller student that preserves the capabilities the user cares about. The student is a new model; measure it independently.
- **Modality stripping** — drop vision / audio projectors when the user only needs text. Can reclaim hundreds of MB to a few GB depending on the architecture.
- **Vocabulary / embedding trimming** — rare; only if a domain-specific smaller vocab is acceptable.

### C. Runtime placement & memory management (no weight change)
- Layer split across selected GPUs (default)
- Explicit tensor-split / ratio split biased to stronger card
- Tensor / row parallelism (higher communication cost; test only after layer split works)
- CPU layer offload (record exactly which layers)
- Host-mapped weights that the GPU still computes (distinct from CPU-executed layers)
- KV-cache quantization (F16 → Q8_0 → Q4_0)
- KV-cache offload to system RAM or disk (last resort for context, not for speed)
- Shorter context window
- Smaller batch / micro-batch / number of parallel sequences
- Flash Attention / memory-efficient attention kernels when available on the selected devices
- Fit-target / auto-fit margins (tighter = more weights forced onto GPU, higher OOM risk under desktop load)
- Device order experiments (which physical card is CUDA0)
- Speculative decoding / draft models (can improve effective tokens/sec; does not reduce weight size)

### D. Hybrid & advanced techniques
- Selective expert offload (hot experts on GPU, cold on CPU or weaker card)
- Pipeline parallelism style scheduling if the runtime supports it cleanly
- Quantized KV + quantized weights together (compound savings)
- Partial layer fusion or kernel fusion that reduces temporary buffers (runtime-dependent)
- Custom state placement for looped / recurrent architectures (keep repeated state with the layers that own it — see community Pascal work)
- Multi-process / multi-instance approaches only when single-process multi-GPU is insufficient (higher complexity)

### E. What does *not* meaningfully shrink the inference footprint by itself
- LoRA / QLoRA adapters (unless merged *and* the merged result is then quantized)
- Changing the chat template or system prompt
- “Offloading to disk” as a primary strategy (usually too slow for interactive use)
- Simply renaming or sharding the GGUF file

---

## 15. Recommended optimization workflow (measure → tweak → re-measure)

This is the loop the GUI and any automated campaign should implement:

```
1. Hardware + software snapshot
2. Pin model (revision, hash, highest-precision source preferred)
3. Establish hybrid baseline (current best usable config, even if some CPU spill)
4. Generate candidate ladder
      - quant variants (from high-precision source)
      - placement variants (ratios, device order)
      - KV / context variants
5. Screen candidates with fast local suite (speed + 5–10 functional checks)
6. Promote survivors to broader quality suite + repeated speed runs
7. Present Pareto view:
      - quality vs tokens/sec
      - with size, CPU spill, per-GPU peaks as secondary dimensions
8. User locks a profile or continues iterating
9. Save full provenance (hashes, commands, logs, measurements)
```

**Rules that keep the process trustworthy:**
- Change one major axis at a time when possible.
- Never overwrite the original artifact.
- Always report fully-GPU, near-GPU, and hybrid results as separate categories.
- Never collapse everything into a single “% of original quality” number.
- Record failures; they teach the next run what not to try.

---

## 16. Extra ideas for squeezing more model into multiple older GPUs

Beyond the standard quant + layer-split path:

1. **Asymmetric expert / layer placement for MoE**  
   Put the most frequently activated experts on the stronger card; leave rare experts on the weaker card or CPU.

2. **Context-tiered configurations**  
   Offer the user two locked profiles: “fast 4K–8K fully on GPU” and “long-context hybrid”. Same weights, different KV/context settings.

3. **Progressive quantization**  
   Keep the first and last few layers at higher precision (they often matter more for quality) while quantizing the middle more aggressively.

4. **Runtime buffer tuning**  
   Some backends let you control scratch / compute buffer sizes. Reducing them can free tens to hundreds of MB per card at a possible speed cost.

5. **Display-aware placement**  
   Automatically leave extra margin on the card that is driving the monitor, or prefer putting less critical layers there.

6. **Warm-up / steady-state measurement**  
   Some models (especially looped or long-context) slow down after many generated tokens. Measure both early and late speed so the user is not surprised.

7. **Shared vocabulary / embedding tricks** (advanced)  
   In multi-model setups, techniques that share embeddings across models can save memory; lower priority for single-model fitting.

8. **Custom CUDA graphs or kernel workarounds for older architectures**  
   Only as explicitly labeled experimental builds (see the Pascal state-co-location work). Never make them the silent default.

9. **Pre-computed “fit recipes” database**  
   Once enough real measurements exist, ship known-good quant + split + KV combinations for popular models on common dual-8 GB, 8+12 GB, and mixed Pascal/Ampere pairs. Always mark them “verified on hardware X on date Y”.

10. **User-defined quality floor + speed floor**  
    The optimizer stops when both floors are met with the least aggressive reduction, instead of always chasing the absolute smallest file.

---

## 17. Metrics the tool must always capture

For every candidate configuration:

- Model identity: name, revision, source hash, original vs candidate file size, quant type, effective BPW if available
- Hardware: per-device name, UUID, CC, tensor-core flag, total/free VRAM, which card owns the display
- Placement: split mode, ratios or layer ranges, device order, CPU-mapped amount, CPU-executed layers (if any)
- Runtime: exact binary/version/build flags, context length, batch/ubatch, KV type, Flash Attention on/off
- Memory: model buffers per GPU, KV buffers per GPU, compute buffers, peak whole-device nvidia-smi samples, host RSS / file-backed / anonymous
- Speed: prompt-processing tokens/sec, generation tokens/sec (mean ± std of repeats), optionally time-to-first-token
- Quality: scores on the fixed local suite + any broader harness tasks; raw outputs retained
- Provenance: full command lines, environment, timestamp, whether the run was labeled “noisy”

These records are what turn one-off experiments into a reusable knowledge base for other home-lab users with similar hardware.

---

## 18. Summary of the compaction philosophy

> Start with a model that is only *slightly* too large.  
> Reduce it by the smallest amount that makes it fit usefully.  
> Place the remaining weights intelligently across the cards the user already owns.  
> Measure quality and speed separately at every step.  
> Prefer a slightly larger hybrid that stays high-quality over an aggressively quantized model that loses the capabilities the user actually wants.  
> Support both homogeneous older cards and mixed tensor-core / non-tensor-core pairs without assuming they behave the same.

This is the operating doctrine for everything ModelCleaver should automate and expose.


---

## 19. GUI design recommendations (early scaffolding stage)

The current GUI is a modular three-panel scaffold (category cards left, work area center, optimization-plan panel right, terminal-style output below). Dark graphite styling with teal highlights is already established. The following recommendations are intended to be implemented *before* heavy feature work so the architecture does not have to be rewritten later.

### 19.1 Core user journey the GUI must support

1. **See my hardware** — clear, trustworthy inventory of every GPU (identity, free memory, CC, tensor cores, display ownership).
2. **See what models I already have** — local artifacts only; no silent downloads.
3. **Pick a candidate that is slightly too large** — guided by measured capacity, not marketing VRAM.
4. **Watch an optimization campaign** — baseline → candidates → measurements → recommendation.
5. **Understand the trade-off** — visual Pareto / reduction curve, not a single magic score.
6. **Lock a profile** — quant + placement + context + KV settings that can be re-run later.
7. **Inspect provenance** — every number is traceable to a command, hash, and log.

Everything in the UI should serve this loop. Features that do not help a user complete it can wait.

### 19.2 The central graph family (highest priority visualization)

The user explicitly wants to see a **gradual reduction in footprint with changing effectiveness**, and the point where further reduction starts to “lobotomize” the model.

#### Primary chart: Quality / Speed vs Model Footprint

- **X-axis:** Effective footprint (candidate file size, or better: total GPU-resident weights + CPU-mapped weights, or peak multi-GPU memory).
- **Y-axis (dual or selectable):**
  - Generation tokens/sec (and optionally prompt-processing tokens/sec)
  - Quality score on the fixed local suite (and later the broader harness)
- Each point is one measured candidate configuration.
- The original hybrid baseline is always plotted as a distinct marker (e.g. open circle or vertical reference line).
- A clear visual indication of the “knee” or Pareto frontier — the region where further size reduction yields diminishing or negative returns on quality/speed.
- Hover / click a point to reveal:
  - Exact quant type and BPW
  - Per-GPU memory breakdown
  - CPU-mapped / CPU-executed amount
  - Context, KV type, split ratios
  - Individual task scores (not just an aggregate)

This single interactive scatter (or connected line when candidates form a deliberate ladder) is the most important visual in the whole application. It directly answers: “How far can I push the model before it becomes less useful?”

#### Secondary chart: Per-GPU memory composition

Stacked bar or stacked area for each candidate (or for the currently selected candidate):

- GPU 0: weights | KV | compute buffers | other
- GPU 1: weights | KV | compute buffers | other
- CPU / host: mapped weights | executed layers | system overhead

Color coding should make “weights forced onto CPU” immediately visible. This answers “which GPU got what” and whether the split is balanced or intentionally asymmetric.

#### Optional tertiary views
- Speed vs quality only (classic Pareto, footprint available on hover)
- Context length vs usable weight budget (helps users choose between “fast short context” and “long context hybrid” profiles)
- Before/after paired comparison when the user is looking at one specific optimization step

### 19.3 Design principles that should be locked in early

**Estimates vs measurements must never look the same.**  
Planning numbers (fit estimates, theoretical sizes) use a distinct visual treatment (dashed lines, muted colors, “estimate” badges). Measured results use solid, high-contrast styling. Mixing them is the fastest way to destroy trust.

**Fully-GPU, near-GPU, and hybrid are different categories.**  
Use consistent icons or row colors so a user can instantly see whether a candidate still spills to CPU.

**One change at a time in the UI narrative.**  
When the campaign runs, the interface should make it obvious which axis was varied (quantization ladder, then placement, then KV, etc.). Do not dump a cloud of unrelated points without grouping or sequencing.

**Provenance is one click away.**  
Every data point links to the raw log, the exact command line, the model hash, and the quality raw outputs. Power users will demand this; casual users can ignore it.

**No silent AI advisor.**  
Recommendations come from the deterministic planner (state machine + measured rules). The UI can explain *why* a candidate was ranked highly (“highest generation speed among candidates that stayed ≥ 4/5 on the local suite and kept CPU-mapped weights under 300 MiB”), but it must not invent justifications.

**Resumable, interruptible campaigns.**  
Start / Pause / Stop are already present but disabled. When implemented they must work with saved intermediate results so an overnight run can be paused and continued.

### 19.4 Layout and panel responsibilities (refinements to the existing scaffold)

**Left category cards**  
Keep the high-level navigation (Hardware, Software, Models, Fit Plan, Quantization, Placement, Benchmarks, Campaign, Results). Add a persistent “Current Profile” summary card that shows the locked quant + split + context once one exists.

**Center work area**  
- Hardware page: cards for each GPU with free/total memory, CC, tensor-core badge, display indicator, and a small sparkline or last-known utilization if available.
- Models page: already scans local folders — add a clear “measured capacity” comparison so the user can see which local models are under / near / over budget.
- Campaign / Results page: this is where the primary Quality-Speed-vs-Footprint graph lives, together with the candidate table.
- Make the center area the home of interactive charts; avoid burying them in the right panel.

**Right optimization-plan panel**  
- Shows the current campaign state machine step.
- Lists the candidate ladder that will be (or is being) tested.
- Displays the active objective (e.g. “Max generation speed subject to quality ≥ 4/5 and CPU-mapped < 500 MiB”).
- When a recommendation is ready, shows the chosen candidate with a short plain-language explanation and a “Lock as profile” button.
- Keep Start / Pause / Stop here; they control the worker, not the charts.

**Bottom terminal / output panel**  
- Already has good properties (scroll preservation, session log on disk, clear-view vs open-log-folder).
- Add lightweight structured event lines (“Candidate IQ3_S finished — 25.7 tg t/s, 5/5 checks, 190 MiB CPU-mapped”) that can be filtered or clicked to jump to the corresponding point on the graph.

### 19.5 Early technical decisions that will be painful to reverse later

1. **Charting library**  
   Choose one that supports interactive scatter + hover details + export, and that works cleanly inside the Qt/PySide (or whatever the current stack is) environment. Decide before the first real campaign data exists.

2. **Result storage format**  
   Versioned JSON/JSONL run records (already outlined in the roadmap) should be the single source of truth for both the table and the graphs. The GUI should never keep a parallel in-memory-only representation that can drift.

3. **Candidate identity**  
   Every point on a graph needs a stable ID that ties back to model hash + quant settings + placement settings + runtime flags. This makes “compare these two runs” and “re-run this exact config” trivial later.

4. **Units and dual axes**  
   Decide early whether footprint is shown in GiB file size, GiB loaded weights, or peak multi-GPU memory. Showing more than one is fine; switching the X-axis definition later will break saved views and user muscle memory.

5. **Color & accessibility**  
   The dark graphite + teal palette is distinctive. Ensure color is never the only way to distinguish fully-GPU vs hybrid vs failed candidates (use shape or icon as well). Colorblind-safe palettes for the stacked memory bars.

6. **Empty states and first-run experience**  
   On a machine with no models and no prior runs, the Results graph area should explain what will appear there and how to start the first baseline, rather than showing a blank plot.

### 19.6 Specific graph interactions worth building

- Click a point → highlight the corresponding row in the candidate table and show the per-GPU stacked bar for that config.
- Select two points → show a side-by-side delta (size change, speed change, quality change, CPU spill change).
- “Show only Pareto frontier” toggle.
- “Show only fully-GPU-resident” filter.
- Export the current view as PNG/SVG and the underlying data as CSV/JSON for external analysis.
- Annotation: user can pin a note to a point (“this one felt best in real chat”).

### 19.7 What the GUI should deliberately *not* try to do early

- Automatic model downloading or weight mutation without an explicit user-confirmed step.
- Real-time training or distillation UI (those are later, separate experiment types).
- A single “Optimize for me” button that hides all intermediate measurements.
- Live rewriting of the model while a campaign is running (too easy to corrupt the original).
- Complex 3D visualizations; two well-designed 2D charts will communicate more.

### 19.8 Suggested implementation sequence for the visualization layer

1. Define the run-record schema and write a couple of hand-crafted JSON results from the existing Inkling experiment.
2. Build a read-only Results page that can load those records and render the Quality/Speed-vs-Footprint scatter + the per-GPU stacked bars.
3. Wire the candidate table so clicking a row highlights the graph point and vice versa.
4. Only after that loop feels solid, connect the live campaign worker so new points appear as measurements finish.
5. Add the Pareto / filter / comparison interactions last.

This order keeps the most important user-facing insight (the reduction curve and the “don’t lobotomize past here” knee) visible even while the automated optimizer is still incomplete.

---

## 20. One-sentence design north star for the GUI

> Show the user a clear picture of how much model they can keep, how fast it runs, how much quality they still have, and exactly which of their GPUs is holding which pieces — then let them lock the configuration that sits at the useful maximum before further squeezing starts to hurt.

