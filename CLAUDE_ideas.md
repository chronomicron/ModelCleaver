# CLAUDE_ideas.md: product & engineering notes (Model Cleaver), v2

Reframed around the actual product: **a GUI that takes a non-standard multi-GPU rig (e.g. 2x GTX 1070, ~14 GB usable) plus a modern model slightly too big for it (e.g. 17 GB Inkling-2-Mini), and automatically finds the recipe (weight formats + per-GPU placement + context/KV settings) that fits the most model on the GPUs while keeping the most capability.** Inkling-2-Mini is test case #1, not the product. (v1 of this file was too focused on the one experiment; its bug/validity findings are folded in at the end.)

## 1. The core problem, stated precisely

Given:
- **Devices** d1..dn, each with a *measured* usable budget (free VRAM after desktop/other processes), speed, and link.
- **Model** = list of tensors (name, shape, current type) + architecture metadata.
- **Workload** = required context length, batch/ubatch, KV type, optional quality floor / speed preference.

Find: for each tensor, a quant type; for each layer, a device (contiguous ranges in layer-split mode); such that for every device
`weights(d) + KV(d) + compute_buffer(d) + margin <= budget(d)`
maximizing capability retained (minimize sensitivity-weighted quantization error), tie-broken by speed.

This is a **bit-allocation knapsack over tensor classes x layers, wrapped around a contiguous-range partition across devices**. It is small enough to solve deterministically (DP / greedy with exact checks) with no LLM in the loop, which matches your planner rule.

Example from your own logs (2x1070): free ~14.9 GiB total. Minus KV ~0.45 GiB, compute ~0.2 GiB, a ~1 GiB safety margin => target recipe size ~12.9-13.2 GiB. The IQ3_S candidate is 11.73 GiB, so ~1.2-1.5 GiB of quality is still purchasable. The product should compute that number automatically and spend it.

## 2. Architecture for the automation (what to build)

### 2.1 Fit estimator that never loads the model
- Read the GGUF **header only** (tensor table + KV metadata). Local files via `gguf-py` or a small stdlib parser; remote files via HTTP **range requests**, so the model catalog can show fit predictions *before downloading* 17 GB.
- Per-tensor byte cost for any candidate type = `n_elements * bpw(type)/8` (block-size aware; include the "ncols not divisible by 256 -> fallback type" rule that bit you on `ffn_down_exps`; encode these constraints per type).
- KV cost from metadata: layers, kv heads, head dim, SWA window/pattern, ctx, K/V type. (Inkling: 8 global layers = 32 MiB per 1K tokens at F16, 40 SWA layers fixed 200 MiB.)
- Compute-buffer cost depends on ubatch, device position, and architecture; do not model it from scratch. **Calibrate against llama.cpp's own fit pass**: the server log already prints projected per-device memory after a no-alloc probe in seconds (`common_params_fit_impl`). Run that probe as the oracle for the top candidates; keep the analytic estimator only for pruning. [verify whether this build also ships a standalone fit-params tool]
- Output a confidence tag per number: estimated / probed / measured (matches your roadmap's three states).

### 2.2 Recipe search (the "cleaver")
- Classify tensors generically by name pattern into classes: token embedding, output head, attention (q/k/v/o/gate/rel), router/gate_inp, dense FFN, routed experts (gate_up, down), shared expert, norms/small f32. Put arch quirks (Inkling's 3x loop block, SWA layers, shortconv) in small **architecture adapters**, so a new model family = one adapter file, not a new engine.
- Each class/layer gets an ordered **bit ladder** (e.g. Q8_0, Q6_K, Q5_K, Q4_K/IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_*) filtered by what the runtime build supports on that GPU arch.
- Start from the *cheapest recipe that fits*, then **greedily upgrade** the tensor with the best (error reduction per extra byte) until the per-device budgets are full. Always re-check budgets per device because moving a layer boundary shifts bytes between cards.
- Free upgrades first: anything that is **not in VRAM** (the token embedding runs on the CPU, so Q8_0 there costs zero VRAM; in your run it was left at IQ3_S).
- Placement: DP over contiguous layer ranges per device in a chosen device order, with per-device budgets and (optionally) speed weights. Output `--tensor-split` plus resolved layer counts, and verify with the probe.
- MoE rigs get a second axis: **expert offload to CPU** (`--n-cpu-moe`, tensor overrides) vs **more aggressive experts quant**. Present both as points on the same tradeoff curve; do not hard-code "all on GPU is best".

### 2.3 Sensitivity measurement (makes the allocation principled)
- Cheapest signal first: imatrix statistics per tensor. Better: **per-class KL-divergence ablation** vs the source: quantize one class/layer-range low, leave the rest high, measure KLD on a small fixed text. Cache results keyed by model hash so the cost is paid once per model, and reusable by every user of that model.
- Use the result to order the upgrade list in 2.2 (e.g. Inkling blocks 6-17 execute 3x via the loop and are probably more sensitive).

### 2.4 Make candidates cheap: tensor-level cache + splicing
- Whole-model requant took ~8 minutes on 22 threads, so a 20-candidate sweep is hours. Instead quantize **each (tensor, type) once**, cache the bytes, and **assemble recipes by splicing** cached tensors into a new GGUF (gguf-py). Candidate generation becomes seconds, so the search can try hundreds of recipes with the estimator and only build/benchmark the top few.
- If splicing proves fragile, fall back to `llama-quantize --tensor-type` per-recipe, but still prune with the estimator first so you never quantize something predicted not to fit.

### 2.5 Evaluate in tiers (quality "retained", honestly defined)
1. **KL-divergence and top-1 agreement vs the source** on fixed text: minutes, deterministic, the right primary metric for "how much ability did we keep".
2. Small local task suite (fix the reasoning-token problem, section 6).
3. lm-eval subset for finalists only.
Always report quality *relative to the source model on the same suite*, never an absolute "percent of capability".

### 2.6 Source selection matters as much as the quant
- Detect and warn when the input GGUF is already quantized (your Q4_K_XL has native NVFP4 experts + Q8_0 attention; requantizing is double-quantization). The GUI should offer to fetch the highest-precision source available (BF16/Q8 GGUF or HF checkpoint) and show the quality cost of not doing so.
- For tensors that are already at a type the recipe wants, **copy bytes unchanged** instead of requantizing.

## 3. Product design

### 3.1 The wizard (maps onto your existing pages)
1. **Hardware**: all GPUs, measured free VRAM, UUID/PCI, compute capability, topology (`nvidia-smi topo -m`), per-GPU **microbenchmarks** (memory bandwidth, PCIe copy speed) so speed weights come from measurement, not model names. Let the user tick which GPUs to use (already built).
2. **Software**: find runtimes (`llama-server/bench/quantize/perplexity`) in configurable dirs, read the CUDA arch list from their banner (your log: `ARCHS = 500,610`) and check it covers each GPU. If not, explain the fix (e.g. Pascal needs a CUDA 12.x build). Detect existing Unsloth/LM Studio/Ollama installs and reuse them.
3. **Model**: catalog of current popular models with *predicted fit tier* per GPU set from header-only reads:
   - A: fits as-is. B: fits with a recipe (the product's sweet spot, "slightly larger"). C: fits only with expert/CPU offload. D: doesn't fit.
   Sort by "largest model in tier B"; that is the headline feature for non-standard rigs.
4. **Goals**: required context length, minimum quality (KLD/task floor), prefer speed vs quality, allow CPU offload yes/no.
5. **Run** (unattended, resumable): probe, estimate, build top-K, measure, evaluate, rank. Heartbeat, pause/stop, logs (already scaffolded).
6. **Result**: Pareto chart (quality vs tokens/s; point details: size, per-GPU peak, CPU bytes, context). One-click **export**: ready-to-run `llama-server` command, split settings, and the GGUF.

### 3.2 Shareable fit profiles (likely your moat)
A portable JSON "fit card" = hardware profile + model hash + recipe + measured results + runtime build. Users with odd rigs (1070+3060, 3x P40, 2x 2080 Ti on risers) could import a card that matches theirs and skip hours of search, or submit new ones. This also supplies real-world data to validate the estimator. Keep it opt-in and anonymous; schema versioned.

### 3.3 Things unique to non-standard rigs to handle explicitly
- **Unequal cards**: device order and split ratios (record UUID, not index), different free memory per card because one drives the display; recommend idle-VRAM recovery (display on another GPU) as a noise/headroom note.
- **Mixed architectures** (Pascal + Ampere): the runtime build must support all; some kernels (Flash Attention variants, FP4/BF16 paths) differ per arch. Surface "this quant is emulated on that card" warnings.
- **Slow links** (PCIe x1 risers, mining boards): layer split only, never tensor split; measured link speed gates which modes the planner schedules.
- **Pipeline reality**: layer split runs cards sequentially for single-user decode (your GPU CSV shows ~50% each), so total VRAM helps capacity, not speed. Say so in the UI so users do not expect 2x.

## 4. Roadmap adjustments

1. **First milestone = automate what you just did by hand**: parse the existing logs into run records (fixtures in `experiments/inkling-2-mini/runs/`), build the CLI runner, and have the Benchmarks page display saved runs. This validates the schema and gives the GUI real data.
2. **Second = header-only estimator + probe oracle**, checked against your 4 known load results (baseline/candidate x 2 fit margins). If the estimator predicts those within a few percent, trust it for pruning.
3. **Third = bit-allocation planner + tensor splice cache**, then KLD ablations.
4. **Then** catalog + fit tiers, fit cards, and other models/rigs. Defer pruning/distillation (Phase 8) entirely; the recipe search will probably cover most of the value.
5. Add a **second test model and second rig** (even a single-GPU config or a CPU-offload config of this same box) early, so the abstractions do not overfit to Inkling + 2x1070.

## 5. Direct advice for the current Inkling-2-Mini exercise
- Goal framing: maximize capability under ~12.9-13.2 GiB of weights (not "as small as possible"). The IQ3_S result left ~1.3 GiB unused.
- Recipe levers, in order: (a) imatrix (`imatrix_unsloth.gguf`; none was passed), (b) embedding to Q8_0 (runs on CPU; zero VRAM), (c) attention + router (`ffn_gate_inp`) at Q6_K/Q8_0 (~+0.35 GiB total), (d) spend the rest on `gate_up_exps`, prioritizing the looped blocks 6-17 (they execute 3x), (e) keep `down_exps` at IQ4_NL (forced by the 1152-column constraint anyway).
- The 189.79 MiB CPU-mapped buffer is the token embedding, not a spill; with (b) it grows by design and that is fine.
- Verify decode speed is latency/launch-bound rather than bandwidth-bound [verify]: if so, bigger quants of the same tensors cost little speed, and the quality-per-byte upgrades above are nearly free.
- Sweep `-ub` upward now that compute buffers are small; test decode at depth (4K/16K) since related work reports Inkling slowing with context.

## 6. Experiment-validity and code findings carried over from v1

**Validity**
- Quality suite: with "reasoning off" the model still emits hidden reasoning (~95% of tokens on trivial prompts); `code_generation` fails whenever reasoning+code > 1024. Same weights scored 4/5 and 5/5 at different fit margins, so the README's 4/5 -> 5/5 is noise. Fix: truly disable thinking via the template's effort setting, record reasoning vs content tokens, raise cap to 4096, treat `finish_reason: length` as inconclusive, implement automatic scoring (the runner currently only saves raw output), repeat runs.
- The suite is saturated; it cannot detect quantization damage. Add KLD/top-1 agreement vs source (`llama-perplexity --kl-divergence`).
- A/B/A/B interleave speed runs; store UTC everywhere (GPU CSVs are local time, JSON is UTC); sample per-process VRAM, not just whole-device; normalize model paths and embed SHA-256 in each run record; remove/repair truncated `attempt-2048.json`; add a long-depth decode test.

**Code**
- BUG: `ui/main_window.py` uses `QFileDialog` without importing it (profile Save/Load crash).
- `ModelsPage.scan()` ignores folder changes made while a scan is running (add a rescan-pending flag).
- `hardware.py`: `platform.processor()` is usually empty/`x86_64` on Linux; read `model name` from `/proc/cpuinfo`.
- `diagnostics.py`: only finds `llama-server` on PATH; your real tools live in `~/.unsloth/llama.cpp/build/bin/`. Add configurable runtime dirs and check bench/quantize/perplexity too.
- Hardware/Tools/Diagnostics pages run subprocesses on the UI thread at startup and run diagnostics twice; move to the `QRunnable` pattern and cache.
- llama-server in the runner should use `--api-key` (logs warn: no key, CORS open).
- No tests: start with pure-function parsers (server log -> per-device buffers/splits, llama-bench JSON, quantize log -> per-class sizes, GPU CSV -> peaks) using the existing logs as fixtures; add pytest/ruff as dev extras and an offscreen-Qt smoke test.

## 7. Next 7 actions
1. Fix the `QFileDialog` import.
2. Log/bench/quantize parsers + `RunRecord` schema with the existing runs as fixtures.
3. Header-only GGUF reader + per-tensor size table; reproduce the known 5,730 / 6,093 MiB per-GPU model buffers from the estimator.
4. Per-class KLD ablation harness on Inkling (cache by model hash).
5. Greedy bit-allocation planner with the per-device budget check; generate a ~13 GiB recipe.
6. Tensor-splice builder (or `--tensor-type` fallback); build, probe, benchmark the recipe against the IQ3_S candidate and the baseline.
7. Wire the result into the Fit Plan / Benchmarks pages and export a `llama-server` command.

---

# 8. Rig Advisor: "is my gear weird, old, or unbalanced?" (added v3)

Your next rig (RTX 3060 12 GB + another 8 GB RTX) is the perfect second test case: it is **unequal in capacity (12 vs 8), probably unequal in bandwidth, and a different architecture from the 1070s**. The GUI should explain this to the user in plain language and turn it into planner constraints.

## 8.1 Advisor = a rule engine over the hardware profile
Deterministic, unit-testable rules. Each rule has `id, severity (info/warn/blocker), condition, message, suggested fix, effect on planner`. Output is a short "Your rig" report shown on the Hardware page before any model is chosen.

Example rules:
- **Arch support:** compute capability < 7.5 (Pascal 6.1) => needs a CUDA 12.x-built runtime (CUDA 13 dropped offline compile for <7.5); check the runtime's `ARCHS` banner covers *every* selected GPU (your log: `ARCHS = 500,610`). Mixed Pascal+Ampere => build must list both 61 and 86.
- **Feature gaps:** Pascal has no tensor cores, no useful FP16 throughput, no BF16/FP8/FP4. Warn that NVFP4/MXFP4/BF16 tensors are emulated or converted; recommend IQ/K-quants. Ampere (8.6) has tensor cores and BF16; Blackwell is the only native FP4.
- **Capacity imbalance:** ratio of free VRAM between cards (12:8 => ~60/40). Planner uses it as the split; advisor explains why equal splits fail (the small card OOMs first, as in the Qwen-on-5060Ti+1080 report).
- **Bandwidth imbalance:** memory bandwidth drives decode speed. 8 GB RTX cards differ by 2x: 3050 8GB ~224 GB/s, 4060 ~272, 3060 Ti/3070/2060S ~448; 3060 12GB ~360; 1070 ~256. The GUI must know or measure which one it is (see 8.4) rather than assuming "8 GB RTX = fast".
- **Display/desktop tax:** a GPU driving the monitor loses ~0.9 GB (your GPU0 vs GPU1 free memory: ~6.95-7.16 vs 7.9 GiB). Advise moving the display to the iGPU/other card or logging out of the compositor for runs; show the exact MiB regained.
- **PCIe link:** read `pcie.link.gen.current` and `pcie.link.width.current` per GPU (`nvidia-smi --query-gpu`). Warn on x1/x4 or Gen1 links; second slots on consumer boards are often chipset x4. Layer split tolerates this; tensor split does not.
- **Topology/P2P:** from `nvidia-smi topo -m`; warn if cards are behind different root complexes (no P2P, higher cross-card latency).
- **Power/thermals/PSU:** record TDP sum vs user-entered PSU; advisory only.
- **System RAM:** CPU-offloaded experts and mmap need RAM; warn if RAM < model size when offload is chosen.
- **Single-user reality check:** layer split is sequential for decode, so two cards give capacity, not 2x speed (your CSV: ~50% util on each). State expected speed as a range based on the *slowest bytes*, not the sum of cards.

## 8.2 "What-if" / upgrade planner (your actual use case)
Let the user enter **hypothetical** hardware and run the same estimator, without owning it:
- Pick cards from a bundled **GPU spec table** (name, arch, compute capability, VRAM, bandwidth, tensor cores/BF16, TDP, typical price band); allow manual override. Versioned JSON, community-extendable.
- Show side-by-side: Current rig vs Planned rig vs "keep old card as a third GPU", each with usable-VRAM estimate, model-fit tier list, and predicted tokens/s band.
- Rough numbers for your three cases (using measured overheads; mark as estimates):
  - **2x 1070 (now):** ~14.9 GiB free (your logs). Inkling source needs ~16.4 GiB weights + ~0.45 KV + ~0.2-0.8 compute + margin, so a recipe is mandatory (the IQ3_S work).
  - **3060 12 GB + 8 GB RTX:** ~19-20 GiB nominal, roughly 18-19 GiB free after overhead. Budget for weights after KV/compute/margin is ~16+ GiB, so Inkling at its source quality is **borderline/near-fits with little or no requant**, and the planner would spend the extra ~4 GiB on *higher-bit* recipes (quality up) or **larger models**: the ~20-24 GiB-at-Q4 class becomes the "slightly too big" tier B target.
  - **3060 + 8 GB RTX + one 1070 as third card:** +~7 GiB capacity but adds a slow Pascal stage, forces a CUDA-12.x multi-arch build, and the 1070 sets the pace for its layers. The advisor should quantify "extra GiB vs speed lost vs build complexity" and let the user decide.
- Output: "Worth it?" summary, e.g. which model sizes/quant levels become available, expected quality gain from higher-bit recipes, and what stays unchanged.

## 8.3 Heterogeneous placement rules the planner should encode
Decode is pipeline-sequential, so total token time ~ sum over devices of (bytes on device / that device's bandwidth) + per-boundary latency. That gives two objectives:
- **Decode speed (tg):** minimize sum(b_d / BW_d) subject to b_d <= cap_d. Greedy rule: **fill the fastest card to its cap first**, put the remainder on slower ones. (With 3060 12 GB at 360 GB/s and, say, an 8 GB 3060 Ti at 448 GB/s, the faster 8 GB card should be *full*, the 3060 takes the rest.)
- **Prompt speed (pp):** llama.cpp pipeline parallelism (log: `pipeline parallelism enabled, sched copies = 4`) overlaps microbatches across stages, so balance **time per stage** (b_d / BW_d equal) instead. Note it also costs extra compute buffer (127 MiB on CUDA1 in your candidate).
- Let the user pick the objective (interactive chat = tg; long-document/RAG = pp) and show both predictions.
- Device **order** matters (which card gets early layers, the output head, and the big compute buffer): the output layer and the largest compute buffer should sit on the card with the most spare room. Test both orders and record UUIDs (already in your roadmap).
- Keep a **safety margin per device**, bigger on the card with display attached or the smaller card; derive it from measured idle usage, not a constant.

## 8.4 Measure, do not guess
Ship a 30-60 s **hardware microbenchmark**: device memory bandwidth (large copy kernel), host<->device copy over the actual link, cross-GPU copy, and a short matmul. Use results to (a) confirm which SKU a name maps to, (b) fill bandwidth weights for 8.3, (c) detect throttling and bad links. Cache by GPU UUID. This is also what makes unknown or future cards work without a database update.

## 8.5 Advice text style (what the user sees)
Plain, ranked, actionable, with numbers:
1. "Your two cards are very different: 12 GB / ~360 GB/s and 8 GB / ~448 GB/s. Best split for chat speed: 8 GB card full, 3060 gets the rest."
2. "Your monitor is on the 8 GB card and uses 0.9 GB. Moving it to the 3060 frees 0.9 GB there and lets Inkling use a higher-quality recipe (+X points KLD)."
3. "Second slot runs at PCIe 3.0 x4: fine for layer split, avoid tensor split."
4. "Your old 1070 as a third card adds 7 GiB but would make generation ~Y% slower; not recommended unless the model needs it."
Each message links to the measured evidence (which log/probe produced it).

## 8.6 Data model additions
- `GpuSpec` (static table) and `GpuMeasured` (microbench + live) separate; `HardwareProfile` = list of `{uuid, spec, measured, link, selected}` + host info (RAM, PCIe topology, display attachment).
- `Advice` records saved with the run so recommendations are reproducible and diffable between old and new rigs.
- **Rig migration:** when the profile detects new GPUs, offer "re-fit my saved models for the new rig": reuse the cached tensor quantizations and sensitivity data, re-run only the planner. Your upgrade then costs minutes, not days.

## 8.7 Roadmap impact
- Move **hardware advisor + GPU spec table + microbenchmark** into the first milestone alongside the run engine; it is cheap, visible, and directly serves the "weird rig" promise.
- Build the planner's **objective switch (tg vs pp)** and **capacity-aware fastest-first fill** from the start; do not bake in equal-card assumptions.
- Add the **new rig as test fixture #2** the day it arrives: capture the same logs (server, bench, GPU samples) for Inkling at (a) the original Q4_K_XL, (b) the IQ3_S candidate, (c) the planner's higher-bit recipe. Compare predicted vs measured tokens/s and per-GPU memory; that validates the speed model, not just the fit model.
- Until the new cards arrive, a **what-if run on paper** is possible: feed the estimator the spec table values for 3060 12 GB + candidate 8 GB card and generate the recipe it would choose; compare with the real result later.

## 8.8 Open questions for you
- Which exact 8 GB RTX is it (3050 / 3060 Ti / 3070 / 2060 Super / 4060)? Bandwidth differs up to 2x and flips the "fill fastest first" answer.
- Will the 1070s stay in the machine (slots, PSU, board lanes)? That decides whether the 3-GPU what-if is relevant.
- Primary use: interactive chat (tg-bound) or long prompts/RAG (pp-bound)? It sets the default planner objective.
- Target context length you actually need (it directly trades against weight bits via KV memory).

---

# 9. The budget multi-GPU use case: "cobble old cards together to match one big modern GPU" (added v4)

Product statement: **a person with 2, 3 or 4 older/cheap GPUs picks the newest model that is a bit bigger than their combined VRAM, and Model Cleaver whittles it (quantization recipe + per-card placement + context settings) until it fits and still works well.** Note for wording in the UI: this is *fitting/compression*, not weight training; avoid calling it "fine tuning" so users do not expect retraining.

## 9.1 What "equivalent to one big GPU" really means (set expectations in the UI)
- **Capacity adds up (minus overhead); speed does not.** In layer-split mode a token passes through the cards in sequence, so per-token time ~ sum over cards of (bytes on card / that card's bandwidth). Three 256 GB/s cards holding 24 GB behave like **one 256 GB/s card with 24 GB**, not like a 24 GB, 900 GB/s card. Show this as an honest estimate.
- Speed model to implement: `tg ~= efficiency * BW_eff / active_bytes_per_token`, where `BW_eff` is the byte-weighted harmonic mean of the cards' bandwidths and `efficiency` is **calibrated per architecture from the first benchmark** (your Inkling runs give the first data point; it looked launch-bound rather than bandwidth-bound, so keep it an empirical factor). MoE models read only the active experts per token, so they are the sweet spot for old cards: big capacity need, small bandwidth need.
- Where more cards *do* help speed: multiple concurrent users/requests and long prompts (pipeline parallelism overlaps microbatches). Offer a "concurrency" input that changes the predicted throughput and the `-np` slot count (each slot costs KV memory).

## 9.2 Overhead per extra card (diminishing returns the planner must model)
From your logs, each device pays: CUDA context (~0.2 GiB idle delta on CUDA1), compute buffers (63-701 MiB depending on position and ubatch, pipeline-parallel copies enlarge them), KV share, safety margin (~0.5 GiB). Rough usable per card ~ VRAM - 1.0 to 1.5 GiB.
- 2 x 8 GB => ~14-15 GiB usable (measured); 4 x 8 GB => ~27-28 GiB (not 32).
- Show a **"marginal GiB per added card"** chart so users see when adding another card stops being worth it.
- Pipeline-parallel scheduler copies grow with device count; for 3-4 cards, consider disabling pipeline parallelism when VRAM is tight and single-user decode is the goal [verify the exact llama.cpp option on the pinned build].

## 9.3 N-way planner (2 to 4+ devices)
- Placement = **partition of the (stored) layer sequence into N contiguous ranges, one per device in a chosen order**, DP over boundaries with per-device budgets (weights + KV for its layers + its compute buffer + margin). Search device orders (N! is at most 24 for 4 cards) and keep the best by objective.
- Joint objective with recipe allocation: iterate "allocate bits -> partition -> re-check budgets" until stable; the partition changes what each card can hold, which changes which tensors can be upgraded.
- Heterogeneous speeds: fastest-first fill for tg; stage-balanced for pp (section 8.3). With 3-4 cards the DP handles both with a cost function, not special cases.
- Special architectures (Inkling's looped block) are handled in the adapter: stored layers vs executed layers differ, so KV and compute per stored layer must be counted correctly.

## 9.4 Cheap-card knowledge base (ship as a versioned spec table; values approximate, verify before shipping)
| Card | VRAM | Bandwidth (GB/s) | Arch / CC | Notes for the advisor |
|---|---|---|---|---|
| GTX 1070 / 1070 Ti | 8 GB | ~256 | Pascal 6.1 | your current cards; CUDA 12.x build, driver branch lifecycle |
| GTX 1080 Ti | 11 GB | ~484 | Pascal 6.1 | good VRAM/GB/s per cost; no tensor cores |
| Tesla P40 | 24 GB | ~346 | Pascal 6.1 | 24 GB cheap; passive cooling (needs a blower/shroud), EPS power, needs Above-4G decoding, weak FP16 |
| Tesla P100 | 16 GB | ~732 | Pascal 6.0 | fast HBM2, good FP16 |
| Tesla M40 | 24 GB | ~288 | Maxwell 5.2 | cheapest GB, oldest; support dropped in newer CUDA/driver branches |
| RTX 2060 12GB | 12 GB | ~336 | Turing 7.5 | tensor cores, still supported by CUDA 13 |
| RTX 3060 | 12 GB | ~360 | Ampere 8.6 | best budget modern 12 GB (your upgrade) |
| RTX 3060 Ti / 3070 | 8 GB | ~448 | Ampere 8.6 | fast but small |
| RTX 3090 | 24 GB | ~936 | Ampere 8.6 | the "one big GPU" baseline users compare against |
| RX 580 8GB (Vulkan) | 8 GB | ~256 | AMD GCN | only via Vulkan backend; mixed-vendor is a stretch goal |
- Columns to add: tensor cores, BF16/FP16 rate, FA support, TDP, slot width, passive/active cooling, minimum driver/CUDA, **support status** (current / legacy / dropped).
- **Prices: do not hard-code.** Let the user enter local prices (or optional online lookup), because used-market prices move. Then compute **GiB per dollar, GB/s per dollar, watts per GiB**.

## 9.5 Rig builder / buying advisor
Inputs: target model (or "newest model within X% of my VRAM"), budget, case/PSU/board constraints, desired speed. Output: ranked cards-and-count combos that reach the needed *usable* GiB, with:
- predicted tg/pp range, power draw, cost, cost per usable GiB
- feasibility flags: free slots, PCIe lanes (chipset x4 slots), physical clearance, PSU wattage and connectors, cooling for passive datacenter cards, BIOS options (Above-4G decoding / Resizable BAR for 3+ GPUs)
- software flags: driver branch lifecycle for old architectures (Pascal/Maxwell support is ending in newer driver branches; pin a branch and say so), CUDA build matrix for mixed generations
- a "versus one modern card" comparison (e.g. 3 x P40 vs 1 x 3090 vs 2 x 3060) showing capacity, speed, cost, and noise/power, so the cheap-cluster tradeoff is explicit.
- Mining-era hardware reality: x1 risers are fine for layer split. Only activations cross cards: hidden state per token is `n_embd * 2 bytes` (Inkling: 2304 -> ~4.6 KB), and a 128-token ubatch ~0.6 MB per hop, trivial even on PCIe 3.0 x1. Say this explicitly; it removes a common fear. (Tensor split is the mode that needs fast links.)

## 9.6 Model finder: "newest model slightly bigger than my rig"
- Compute **usable budget U** from hardware (section 9.2), then show models with source size in `(U, ~1.5 x U]` as tier B, sorted by release date/popularity. Pull candidates from the HF API (trending + recency) and prefer repos that already publish GGUF variants; read **GGUF headers via range requests** to know tensor sizes without downloading.
- **Required reduction** `r = U / source_bytes`; map to expected quality cost with a generic prior (bits-per-weight vs KLD curve per quant type, refined by the user's own measurements). Rough guard rails to encode as defaults (tune with data): >= ~4.5 bpw effective = very little loss, ~3.5-4.5 = small, ~2.5-3.5 = noticeable, < ~2.5 = steep. If the needed bpw is below the guard rail, **say "too big" and suggest the next smaller model** instead of delivering a bad recipe.
- **Compare adjacent models**: a larger model at ~3.5-4 bpw usually beats a smaller one at 8 bpw, but not at ~2 bpw. Offer to run the same quick KLD/task check on both and show the result.
- **Prefer MoE** models for old multi-GPU rigs (capacity-hungry, bandwidth-light) and show expected active bytes per token. Flag architectures the pinned runtime does not support, or supports only on newer GPUs (e.g. native FP4/FP8).
- Start from the **closest published quant** (e.g. an existing UD/IQ GGUF) and only requantize the tensor classes that need it, using the tensor-splice cache (section 2.4). For a model class that many users want, publish/cache the sensitivity data so the next user with a different rig skips the expensive part.
- Context is a first-class slider: show how many tokens of context each recipe leaves room for per KV type (F16/Q8/Q4), per rig.

## 9.7 Testing the multi-GPU logic without owning 4 GPUs
- **Virtual rigs:** run the planner against synthetic hardware profiles (e.g. 4 x 8 GB, 3 x P40, 12+8+8) and unit-test the partition/DP and budget math. Validate "reality" on your real 2-GPU box by *capping* each device's usable budget in the runtime (artificially smaller rigs) and comparing predicted vs probed/measured memory.
- Add fixtures from each real rig you get: 2 x 1070 (have it), 3060 + 8 GB RTX (soon), any 3rd card. Store as fit cards (section 3.2).
- Property tests: every plan never exceeds any device budget; adding a device never reduces feasible model size; reversing device order with identical specs gives equivalent results.

## 9.8 Failure modes the GUI should detect and explain
- A device OOMs because a different card drives the display or has another process (live free-VRAM re-check immediately before launch).
- Runtime build lacks one of the GPUs' architectures (ARCHS check).
- Link/riser problems: card falls to x1/Gen1, resets, or disappears mid-run; thermal throttling on passive cards; PSU brownout. Log GPU clocks/temps/power during runs and flag throttling in the result (a "noisy run" label).
- Driver/CUDA drift after an OS update on legacy cards; store the working driver and runtime versions in the fit card and warn on mismatch.
- Recipe falls below the quality guard rail: refuse, explain, propose alternatives (smaller model, CPU expert offload, shorter context, add a card).

## 9.9 Roadmap implications
1. Generalize every data structure from "two GPUs" to **N devices** now (lists keyed by UUID, no `gpu0/gpu1` fields). Your `HardwareSnapshot` already holds a tuple of GPUs; keep that discipline in run records and plans.
2. Implement the **partition DP + speed model + virtual rigs** before the GUI planner screens; they are testable on a laptop.
3. Spec table + cost-per-GiB calculator + rig-builder page can ship early as standalone value even before the quantization engine is finished.
4. Prioritize **MoE + GGUF + llama.cpp layer split** for v1 (best fit for cheap old multi-GPU rigs). Keep an adapter boundary so ExLlama/vLLM/Transformers-Accelerate paths can be added later.
5. Stretch: Vulkan/AMD mixed rigs; CPU expert offload as the "add RAM instead of another card" option (cheap and often the best first step for 1-2 GPU users).

## 9.10 One-sentence pitch to keep the project focused
"Tell us your odd pile of GPUs; we tell you what's weird about it, find the newest model that's slightly too big for it, and shrink it to fit across every card as intelligently as the hardware allows."
