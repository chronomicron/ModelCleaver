# Claude_Roadmap.md — what is missing, and which CLI apps to build

**Status:** advice and proposal, written Dec 17, 2026 after reading the public repo at commit `b5fc928`. Nothing here is implemented unless it says "exists". I read code and docs; I did not run anything, so every claim about an external tool (llama.cpp flags, Pascal behavior) is a lead to verify on the pinned build, not a fact.

**Design principle (added after your clarification):** the tool must be **model-agnostic and hardware-agnostic**. Your current model (swift-qwen4) and your GPUs will both change. Inkling-2-Mini appears below only as a *recorded regression fixture* (its logs exist and have known answers); no tool may depend on it, and every acceptance test should pass on any model once its fixtures exist. See section 15 for the revisions this implies.

**Section 16 is the governing architecture and supersedes sections 5–15 wherever they conflict.** Sections 5–15 describe today's stack (NVIDIA cards, llama.cpp, GGUF) in tool-by-tool detail. Under section 16 those become *reference adapters* around a core that knows none of them. The principles in 5–15 (measure, don't guess; one dimension per trial; model-side versus rig-side; overnight safety) all still hold.

**How this relates to other docs.** This file is a maintained synthesis, not a replacement. It builds on `docs/optimization/roadmaps/*`, `docs/project/ROADMAP.md`, `docs/reviews/Mentat_Mods.md` and the earlier `docs/ideas/CLAUDE_ideas.md` (which is collected input, not binding). Where an idea already exists there I point to it rather than repeat it. Suggested home: `docs/project/Claude_Roadmap.md`, linked from `docs/README.md`.

---

## 1. Where the project stands

| Area | Exists today | Missing |
| --- | --- | --- |
| Observe | `mc-models` (loaded-model placement), `mc-fit` (load and fit report), `mc-speed`, `mc-quality` (saved-answer scoring) | Startup timing; GUI launch of `mc-fit`; a quality signal that can detect quantization damage |
| Plan | `mc-placement` (offline, plan-only layer split) | Producers for its inputs (real hardware snapshot, real capability fixture, real artifact record); anything that predicts fit |
| Act | Nothing as a CLI. The Services page owns server start/stop inside the GUI; the IQ3_S candidate was made by hand with `llama-quantize` | A campaign-owned server launcher, a recorded quantization pipeline, context/KV experiments |
| Decide | Nothing | Candidate generation, a resumable campaign runner, Pareto/recommendation reporting, an export of the finished result |

In one sentence: **the project can measure and plan, but it cannot yet act or decide.** The product in your description (pick a model, whittle it, place it) needs the "act" and "decide" columns, plus real producers for the planner's inputs.

## 2. What to do next (short version)

Do these in order. Each step is small, testable, and leaves the repo working.

1. **Fix the known GUI bug.** `ui/main_window.py` calls `QFileDialog` (lines ~454 and ~485) but its `PySide6.QtWidgets` import list does not include it, so profile Save/Load will raise `NameError`. One-line fix; add a test that imports the module.
2. **Build the three input producers**: `mc-hw`, `mc-runtime`, `mc-artifact` (section 5). `mc-placement` already expects their outputs, and today those are hand-written synthetic fixtures.
3. **Build `mc-serve`** (campaign-owned server start/stop) and **`mc-trial`** (one start → fit → speed → quality → stop cycle that calls your existing CLIs).
4. **Acceptance test for steps 2–3:** reproduce a hand-run baseline for a model you already have records for (today that is your Inkling-2-Mini run, used purely as a fixture) automatically (about 121 prompt / 20.5 generation tokens/sec at the 512 MiB fit margin) within the run-to-run spread you recorded. If the automation cannot reproduce your manual result, nothing built on it can be trusted.
5. **Add `mc-ppl`** (KL-divergence and perplexity versus the source model) so quality can be compared honestly. The 5-task suite cannot detect quantization damage by itself.
6. **Add `mc-weights`** wrapping `llama-quantize` with provenance, and use it to reproduce the IQ3_S candidate. Fix the *source* problem first (section 4, rule 5).
7. **Add `mc-estimate`** (header-only fit prediction) and check it against your four known load results.
8. **Add `mc-recipe`** (per-tensor bit-allocation planner), then **`mc-campaign`**, **`mc-report`**, **`mc-pack`**.

Everything after step 4 is optimization. Steps 1–4 are what make the results believable.

## 3. The whole loop in CLI terms

```
mc-hw ─────────► hardware_snapshot ─┐
mc-runtime ────► capability_fixture ┤
mc-artifact ───► artifact_record ───┼─► mc-estimate ─► (candidate generator, a library)
mc-preflight ──► noise gate ────────┘                         │
                                                              ▼
                                       mc-campaign  (SQLite state machine, resumable)
                                          │  per trial:
                                          ├─► mc-placement / mc-context   (runtime-only variants, plans)
                                          ├─► mc-recipe → mc-weights      (weight variants, new artifact)
                                          ├─► mc-serve                    (campaign-owned server)
                                          └─► mc-fit, mc-speed, mc-quality, mc-ppl  (evidence)
                                                              │
                                                              ▼
                                       mc-report (Pareto, knee, recommendation) ─► mc-pack (deliverable)
```

The GUI prepares configs, launches these asynchronously, and displays their reports. It never becomes the source of measurement truth. That matches your existing `tools/AGENTS.md` conventions, which every tool below should follow: versioned JSON config and result, atomic writes, bounded inputs, explicit "unavailable" values, and no silent installs or service changes.

## 4. Rules for the "whittling" search

1. **Climb a ladder from cheapest/least risky to most.** (a) runtime-only: device order and split, fit margin, batch/ubatch, context, KV type, KV offload, flash attention; (b) weights: quant types per tensor class from the best source, imatrix; (c) structure: pruning, layer removal, distillation (much later).
2. **Exhaust a rung before climbing.** Your own data shows why: lowering the fit margin changed placement, but the CPU-mapped weights stayed put until the weights changed (4.6 GiB → 0.19 GiB with IQ3_S).
3. **One dimension per trial.** Runtime changes keep the artifact hash fixed; weight changes make a new artifact with its own identity and lineage.
4. **Measured beats estimated.** The estimator prunes the search; only measurements justify a recommendation. Keep the `estimated / probed / measured` tags on every number.
5. **Start from the best available source.** Your first candidate was requantized from an already-quantized Q4_K_XL file, and llama.cpp warns that this can severely reduce quality. The tool must detect an already-quantized input, warn, copy tensors that already have the target type unchanged, and offer to use a higher-precision source (BF16/F16/Q8) when one exists.
6. **Never conclude from a tiny suite.** Report quality relative to the source on the same tests, with task-level results visible, not one percentage.

---

## 5. Phase A — Producers of inputs (small, read-only, build first)

These make the planner's inputs real. All four are read-only and safe to run any time.

### 5.1 `mc-hw` — hardware snapshot  *(proposed; library exists)*

**Job:** write a `model_cleaver.hardware_snapshot` v1 JSON file from the live machine.
**Why missing:** `hardware.scan_hardware()` works and the GUI shows it, but there is no CLI contract, and `mc-placement` can only read a snapshot someone wrote by hand (`examples/placement/hardware_snapshot.json` is synthetic).
**Inputs:** none required; optional `--gpus UUID,UUID` filter, `--output`.
**Output must include:** per GPU: UUID, PCI bus ID, name, compute capability, total and free VRAM, driver, whether a display or desktop session uses it, per-process VRAM when exposed; host: CPU model, cores, RAM and swap total/free; link and topology (PCIe generation/width, `nvidia-smi topo -m` style relations) when readable. Capture time in UTC.
**Rules:** no root needed; fields the system hides stay `null` with a reason; idle versus busy is recorded, not assumed. Bind every device to its UUID, never to a runtime index.
**Done when:** the real snapshot passes the exact schema `mc-placement` validates; two back-to-back runs differ only in timestamps and free memory; it runs on a machine with no NVIDIA GPU.
**Fix on the way:** `hardware.py` still fills the CPU name from `platform.processor()`, which is often empty on Linux; read `model name` from `/proc/cpuinfo`.
**Later option:** a separate `--probe-links` mode (copy bandwidth between cards, host-to-device speed) so split ratios come from measurement instead of card names.

### 5.2 `mc-runtime` — register a runtime build and probe its capabilities  *(proposed)*

**Job:** produce the `model_cleaver.runtime_capability_fixture` v1 that `mc-placement` consumes, from an exact local llama.cpp build.
**Why missing:** the only fixture in the repo says "synthetic example only; replace with evidence from the exact local build". Your runtime (the Unsloth llama.cpp build, build 12858 per the experiment README) is the thing every result depends on.
**Inputs:** a build directory or executable overrides for `llama-server`, `llama-bench`, `llama-quantize`, `llama-perplexity`, `llama-imatrix`.
**Output must include:** exact version and commit, CUDA architecture list from the banner (yours reported `500,610`), which of the five tools exist, supported options parsed from `--help` (split mode, tensor split, cache types, KV offload, flash attention, MoE offload, automatic fit), and for each feature an evidence label: `advertised_in_help` or `probed_working`. Also a coverage check: does the architecture list cover each GPU's compute capability from `mc-hw`?
**Rules:** advertised is not working (your `AGENTS.md` already says this). A separate, explicit `--smoke` mode may load a tiny model to confirm a feature; it is never run implicitly. The tool never builds, installs or updates anything; building a Pascal-capable CUDA build is a documented manual step.
**Done when:** the fixture for your build replaces the synthetic one in `mc-placement`'s example, and a deliberately mismatched architecture list produces a clear failure message.

### 5.3 `mc-artifact` — read, identify and register a model artifact  *(proposed)*

**Job:** one tool for artifact identity, with three subcommands: `inspect` (header only), `register` (hash and lineage record), `verify` (re-check recorded hashes).
**Why missing:** nothing in the repo yet reads a GGUF's internal structure. Every fit prediction, every quantization recipe and every placement plan needs the layer count and a per-tensor size table. `mc-placement` today takes the layer count "caller-supplied".
**`inspect`:** read only the GGUF header (bounded), never the weights. Report architecture, layer count, embedding width, attention and KV heads, trained context, expert counts, sliding-window pattern, tokenizer/chat-template presence, and a table of every tensor (name, shape, type, bytes) with totals by class (embedding, output head, attention, router, dense FFN, routed experts, shared expert, norms). Flag **already quantized, mixed types**, and tensors whose width forces a fallback type.
**`register`:** stream SHA-256 over every shard, detect a file changing while it is hashed, write a versioned sidecar next to (never into) the model folder with parent links and transformation provenance. This is the `mc-variant register` idea from `docs/reviews/Mentat_Mods.md`; I recommend using the name `mc-artifact` so the same tool serves sources and candidates.
**Rules:** read-only on weights; output path must not alias any input; unknown ancestry stays `null` with a reason.
**Done when:** it reproduces your recorded sizes (source 17,629,760,736 bytes; candidate 12,609,634,272 bytes), the hashes in `runs/source.sha256` and `runs/candidate-iq3s.sha256`, and the 24 fallback-type tensors noted for the IQ3_S candidate; `inspect` on the 17 GB file finishes in seconds.
**Note:** `mc-modelmanager` in `docs/project/ROADMAP.md` (organize and copy files into a family/variant library) is a different, optional job. Build `mc-artifact` first; the manager can consume its records later.

### 5.4 `mc-preflight` — decide whether a run will be clean  *(proposed)*

**Job:** check the machine before a trial or campaign and say pass, warn or fail, with reasons.
**Checks:** per-GPU memory already used and by which processes (your idle snapshot showed 890 MiB on GPU 0 from the desktop), CPU load, free RAM and swap, thermal-throttle counters (the Benchmarks page already reads these), free disk where outputs and candidates will be written, and whether the ports and devices a campaign needs are free.
**Rules:** it never stops or changes other processes; it only labels a run `clean` or `noisy`, which `mc-trial` copies into its record. Disk-space needs are an input (a quantization needs room for the output file and scratch).
**Done when:** the same machine state yields the same verdict twice, and a busy GPU produces `noisy` rather than a failure.

---

## 6. Phase B — Planners and predictors (pure functions, offline, no GPU needed)

These read reports and emit plans. Keeping them offline and deterministic is what lets you unit-test the "intelligence" of the product without ever loading a model.

### 6.1 `mc-estimate` — predict fit before loading anything  *(proposed)*

**Job:** given an artifact record, a hardware snapshot, a capability fixture and a requested configuration (placement plan, context, batch/ubatch, K/V types, margin), predict per-device weights, KV cache, compute buffers and total, and place the model in a tier: **A** fits as-is, **B** fits with a recipe (the product's sweet spot), **C** fits only with CPU/expert offload, **D** does not fit.
**Why:** it lets the search discard hopeless candidates in milliseconds instead of minutes, and it lets the GUI show "will this model fit?" for a catalog entry.
**Rules:** every number carries `estimated`, `probed` or `measured`; an estimate is never shown as a measurement. KV size comes from architecture metadata (layers, KV heads, head width, sliding-window pattern, context, cache type). Compute buffers are hard to model from scratch, so calibrate against llama.cpp's own no-allocation memory-fit pass if your pinned build offers one *(verify)*, and keep the analytic estimate only for pruning.
**Done when:** set the tolerance **in advance** (for example 5% per device), then check it against your four recorded loads (original and IQ3_S, at 1,024 and 512 MiB fit margins; the 512 MiB IQ3_S placement was 5,730.97 / 6,093.32 MiB model buffers plus 189.79 MiB CPU-mapped). Report misses honestly; a predictor that is wrong in a known direction is still useful if the bias is documented.

### 6.2 `mc-recipe` — per-tensor quantization planner  *(proposed)*

**Job:** produce a quantization recipe: which type each tensor class (and layer range) gets, so the model fits the per-device budgets while keeping as much quality as possible. Offline; it never touches weights.
**Method (deterministic, no LLM in the loop):** start from the cheapest recipe that fits, then repeatedly upgrade the tensor with the best quality gain per extra byte, re-checking every device budget each time because moving a layer boundary shifts bytes between cards. Tensors that do not live in VRAM are cheap upgrades *(verify which tensors your runtime keeps on the CPU)*. Per-type constraints (for example a type unavailable because a tensor width is not a multiple of the block size) are encoded as data, not guessed. Architecture quirks go in small per-family adapters so a new model family adds one file, not a new engine. See `docs/ideas/CLAUDE_ideas.md` section 2.2 for the longer argument.
**Inputs:** artifact record, hardware snapshot, capability fixture, workload (context, ubatch, KV type), margin, optional sensitivity table (7.3).
**Output:** `recipe_result` v1: per-class type assignments, predicted bytes per device with confidence tags, the budget that bound the choice, and the alternatives rejected. `status: planned` until a weight job runs it.
**Done when:** a uniform "IQ3_S everywhere" request reproduces your hand-made candidate's predicted size, and a budget-limited request yields a recipe whose per-class breakdown you can read and argue with.
**Note:** this tool is the heart of "automatically whittle". It only becomes trustworthy after `mc-artifact`, `mc-estimate` and `mc-ppl` exist.

### 6.3 `mc-context` — context and KV-cache experiments  *(proposed; designed in `KV_CACHE_ROADMAP.md`)*

**Job:** change one working-memory setting at a time (context length, parallel slots, batch/ubatch, K and V cache types, KV offload) and report KV and compute buffers per device, with speed and quality links. The weights never change.
**My advice on order:** begin with `--plan-only` and observation of an already-ready endpoint (cheap, safe), then use `mc-serve` for controlled sweeps. Include a **decode-at-depth** test (for example at 4K and 16K tokens of context). Related-work reports suggest some models slow down with context length; that is a claim to measure on your hardware, not assume.
**Done when:** for one fixed artifact it produces a measured table of context × cache type → per-device KV and compute buffers, with failures recorded as results.

### 6.4 Planned extensions to `mc-placement` (not a new tool)

1. `--render-args`: print the exact `llama-server` arguments a plan implies, without running anything. Small and immediately useful, and `mc-pack` needs it.
2. An observer that compares the plan's requested layer ranges with what `mc-models` observed, per device UUID.
3. Candidate generation: a bounded set of coarse-then-refined splits around the last stable one, in a chosen device order. Include the order reversal your experiment README already specifies.

---

## 7. Phase C — Actors (things that change state; each needs explicit user intent)

### 7.1 `mc-serve` — start, watch and stop a campaign-owned server  *(proposed)*

**Job:** start one `llama-server` with exact arguments, wait for a verified ready state, record how long that took, and stop it cleanly. This is the missing piece for unattended trials and also fills the "startup timing" gap in `mc-fit`.
**Subcommands:** `start`, `status`, `stop`.
**Behavior:** map selected GPU UUIDs to the runtime's device selection before launch; write a process record (PID, full arguments, environment subset, start time, log path); poll readiness and confirm the served model ID; record request-to-ready time and outcome (`ready`, `failed`, `timed_out`, `cancelled`), separating cold start from warm-cache reload when known; bind to loopback and use an API key (the earlier ideas notes point out the server logs warn about no key and open CORS).
**Rules (from your `AGENTS.md` and the overnight-campaign design):** it only stops processes it started; if the port or a GPU is held by someone else, it stops and records the conflict instead of killing anything; cancellation is bounded and cleans up the process tree; partial logs are kept on failure.
**Done when:** start → ready → stop works on a small model with the ready time recorded; interrupting mid-start leaves no orphan and a readable partial record; an occupied port is refused with a clear message.
**GUI note:** the Services page can keep its interactive controls at first. Share the readiness-detection code instead of rewriting it, and move the page onto `mc-serve` later.

### 7.2 `mc-weights` — create a derived weight artifact  *(proposed; designed in `WEIGHT_REPRESENTATION_ROADMAP.md`)*

**Job:** run a recipe (or a single target type) through the pinned `llama-quantize` into a **new, separately identified artifact**, and record exactly what happened.
**Stages:** (1) `--plan-only`: validate source, recipe, free disk and RAM, and the tool's supported types; (2) execute into a unique staging folder, validate, then publish; never overwrite the source or an existing output.
**Output:** a new `artifact_record` with parent link, tool version and exact arguments, calibration inputs (imatrix) by path and hash, **requested versus realized** tensor types (including fallbacks), final size and hash.
**Rules:** hash the source before and after and fail if it changed; an already-quantized source requires an explicit "allow requantize" choice that is written into the record and shown by the GUI; tensors already at the target type are copied unchanged whenever the tool allows it.
**Optimization later:** whole-model requantization took about 8 minutes on your 22 threads, so a 20-candidate sweep costs hours. If that becomes the bottleneck, cache each (tensor, type) once and splice recipes together (`CLAUDE_ideas.md` section 2.4). Do not start there; prove the simple wrapper first.
**Done when:** it reproduces the IQ3_S candidate with the same realized types (201 IQ3_S, 24 IQ4_NL fallback, 1 Q6_K, 518 F32) and size, and the source hash is unchanged.

### 7.3 `mc-sensitivity` — measure which tensors matter  *(proposed, second generation)*

**Job:** produce a per-tensor-class sensitivity table that `mc-recipe` uses to decide where extra bits go: importance-matrix statistics first (cheap), then optional KL-divergence ablations (quantize one class low, the rest high, measure the damage), cached by artifact hash so the cost is paid once per model.
**Depends on:** `mc-weights`, `mc-ppl`, `mc-artifact`. Build it after the first end-to-end campaign works; the recipe planner can run without it using sensible default ladders.

---

## 8. Phase D — Judges (a quality signal that can actually detect damage)

### 8.1 `mc-ppl` — perplexity and KL-divergence against the source  *(proposed)*

**Job:** wrap the pinned `llama-perplexity` to measure how far a candidate's output distribution has drifted from the source model on a fixed text, in two steps: `baseline` (run the source and save its reference data) and `compare` (run a candidate against that saved reference). Report mean/median/high-percentile KL divergence, top-1 token agreement and perplexity.
**Why:** your five-task suite is a useful smoke test but cannot detect quantization damage: the repository itself shows the same IQ3_S candidate scoring 4/5 at one fit margin and 5/5 at another. KL divergence versus the source is deterministic, takes minutes, and is the right primary signal for "how much did we keep".
**Rules:** pin the text file by hash and the context/chunk settings; record which model was the baseline. If the source is itself quantized (as the Q4_K_XL file is), say so plainly: you are measuring drift from that file, not from the original full-precision model. The reference data can be large, so check free disk first. It runs its own process on the GPUs, so it cannot overlap a running server; `mc-trial` must sequence it after `mc-serve stop`. Verify the exact flag names on your pinned build before coding the adapter.
**Done when:** baseline and the IQ3_S candidate yield KL and top-1 numbers on identical text, and repeating the run gives identical results.

### 8.2 Fixes to `mc-quality` (extension, not a new tool)

From the earlier review notes and your own README, before trusting any task score:
1. Record reasoning tokens separately from answer tokens; with "reasoning off" the model reportedly still emitted hidden reasoning, and the code task fails whenever reasoning plus code passes the 1,024-token cap.
2. Treat `finish_reason: length` as **inconclusive**, not as a failed answer.
3. Repeat each prompt and report the spread. One run per prompt cannot separate a real change from noise.
4. Keep the small suite as screening; add a pinned `lm-evaluation-harness` subset for finalists only (already planned in `Benchmark_methods_3.md`).

---

## 9. Phase E — Deciding and delivering

### 9.1 `mc-trial` — one complete, reproducible trial  *(proposed)*

**Job:** execute exactly one configuration end to end and emit a single linked record. It contains **no measurement logic of its own**; it only sequences your existing tools: `mc-preflight` → `mc-serve start` → `mc-fit` capture → warm-up (excluded from timing) → `mc-speed` → `mc-quality` capture and score → `mc-serve stop` → `mc-ppl compare`.
**Output:** `trial_result` v1 with status (`completed`, `failed`, `partial`, `cancelled`, `timed_out`), the noisy/clean label, and links to every child report by path, run ID, schema and hash. A load failure or out-of-memory is a recorded result, never retried silently; a retry is a new trial ID with its reason.
**Rules:** support interleaving baseline and candidate trials (A/B/A/B) so drifting desktop load does not bias one side; store UTC timestamps everywhere.
**Done when:** it reproduces your hand-run baseline, and killing it mid-trial leaves a readable partial record plus no orphan server.

### 9.2 `mc-campaign` — the resumable search  *(proposed; designed in `OVERNIGHT_FIT_CAMPAIGN.md`)*

**Job:** own a campaign manifest and one SQLite database, generate candidate trials deterministically, run them through `mc-trial`, and stop on stated limits.
**Follow the existing design:** one artifact per campaign database; tables for campaign, trial, device and host observations, evaluations and an append-only event log; pin artifact hashes, hardware snapshot, runtime build, workload, scorer and acceptance floor in the manifest and reject mismatches before launching anything; a requantized artifact starts a **new** campaign linked to its parent.
**My advice on scope:** build version 0 as *baseline + a sweep of one dimension* (for example fit margin, then split ratios), with pause, resume and stop. Add the GPU-KV phase, quality screening and the weight-change loop afterwards. The candidate generator should be a pure library function so it can be tested with synthetic inputs and no hardware.
**Rules:** one resident model at a time; unload only what the campaign started; enforce per-GPU reserve, host-RAM limit, timeout and maximum trials; a crash never turns an incomplete trial into a success.
**Done when:** `kill -9` at any point, then resume, produces a consistent database; an overnight run on the Inkling model yields a trial table you can read.

### 9.3 `mc-report` — compare, rank, recommend  *(proposed)*

**Job:** read a campaign database or run folders and compute (not draw) the results the GUI shows: the measured Pareto frontier, its knee, and answers to stated goals such as "fastest candidate above this quality floor" or "smallest artifact above these floors".
**Rules:** label each requested workload `pass`, `fail` or `unmeasured`; show repeat spread and do not rank differences inside the noise; estimates look different from measurements; every point links to its exact run record; task-level scores stay visible so an average cannot hide a regression.
**Output:** JSON for the GUI plot plus a human-readable markdown report.
**Done when:** from your raw records it regenerates the matched before/after table in `experiments/inkling-2-mini/README.md`, and says which differences exceed the recorded spread.

### 9.4 `mc-pack` — turn the winner into something usable  *(proposed)*

**Job:** export the chosen trial as a folder a person can run: the derived model (or its path and hash), the exact `llama-server` command (from `mc-placement --render-args`), a short README with measured numbers and caveats, and a **fit card** (hardware profile, model hash, recipe, measured results, runtime build). The fit card is the shareable idea in `CLAUDE_ideas.md` section 3.2, opt-in, with usernames and paths scrubbed.
**Rules:** no network access and no uploading; never include secrets; verify hashes at export.
**Done when:** the exported script reproduces the recorded placement on the same machine.
**Why it matters:** this is the step that turns the project from "a benchmark" into "a tool that tailors a model to your hardware".

---

## 10. Phase F — Later, after the first end-to-end campaign works

| Tool | Job | Why it waits |
| --- | --- | --- |
| `mc-source` | Resolve a model repository, list files and sizes, pin the revision and hashes, predict fit from header-only HTTP range reads, and download only on an explicit command with resume and hash check | You can fetch the first test model by hand. It becomes important when you want the highest-precision source for quantizing (rule 5) and a catalog of "will it fit" predictions. Downloads stay explicit; this tool must never run silently. |
| `mc-advisor` | Optional AI advisor that proposes the next experiment from recorded results, validated by the deterministic runner | The README already requires a deterministic control to compare against. Build the control (`mc-campaign`) first. |
| `mc-structure` | Pruning, layer removal, distillation (`STRUCTURAL_CHANGES_ROADMAP.md`) | Highest compatibility and quality risk. The recipe search will probably capture most of the value first. |
| `mc-modelmanager` | Organize local model files into a family/variant library | Optional housekeeping from `docs/project/ROADMAP.md`; consumes `mc-artifact` records later. |

---

## 11. Changes to existing tools and shared code

### 11.1 Shared code to build **before** the new CLIs multiply

Every new tool needs the same plumbing. If each one carries a private copy, fixes will drift apart. I saw private helpers such as `_write_result_atomic` and `_load_config` inside `load_fit_evaluator.py`; check whether `speed_evaluator.py` and `quality_evaluator.py` have their own copies. Consolidate into `tools/shared/` (which already holds `output_safety.py`):

1. **Contracts:** the common result envelope (schema name and version, run ID, status, selection, provenance, evidence, unknowns), a bounded versioned-JSON loader and a validator.
2. **Atomic write and bounded read** helpers.
3. **Process runner:** start a child, stream output, support cancellation, kill the whole process tree, with timeouts. `mc-serve`, `mc-weights` and `mc-ppl` all need it.
4. **Identity types:** GPU UUID, artifact ID, run ID, hash records.
5. **Ledger/lineage:** one small module that records parent/child links between artifacts and reports, so `mc-campaign` and `mc-report` do not parse human text.

Keep these Qt-free, as `src/AGENTS.md` requires.

### 11.2 Existing CLIs

| Tool | Change |
| --- | --- |
| `mc-fit` | Startup timing comes from `mc-serve`, not from `mc-fit` itself; let `mc-fit` link a startup record. Add GUI launch. |
| `mc-speed` | Support A/B interleaving, a decode-at-depth sweep, per-process VRAM sampling (not only whole-device), and UTC timestamps everywhere. |
| `mc-quality` | Section 8.2. |
| `mc-models` | No change needed now. |
| `mc-placement` | Section 6.4. |

### 11.3 GUI work (the GUI only launches CLIs and shows their reports)

1. Benchmarks page launches `mc-fit`.
2. New **Fit Plan** page: shows the tier (A/B/C/D) from `mc-estimate`, the proposed recipe from `mc-recipe`, and the predicted per-device memory, clearly marked as estimates.
3. Enable the optimization panel's Start/Pause/Stop to drive `mc-campaign`, with preflight, heartbeat and log views (already scaffolded).
4. New **Results** page: draw the Pareto view from `mc-report` output. The CLI computes; the GUI draws.
5. An **Export** action that runs `mc-pack`.
6. A wizard that follows your five-step flow: hardware, software, model, goals, run, result (`CLAUDE_ideas.md` section 3.1 sketches it).

### 11.4 Engineering housekeeping

1. Fix the `QFileDialog` import now (section 2, step 1).
2. Turn your existing logs into parser tests: server log → per-device buffers, `llama-bench` JSON, quantize log → per-class sizes, GPU sample CSV → peaks. The files in `experiments/inkling-2-mini/runs/` are ready-made fixtures with known answers.
3. Add a **second model and a second hardware configuration** early (even just a single-GPU run on this same machine). Otherwise the abstractions will fit Inkling-2-Mini and two GTX 1070-series cards and nothing else.
4. Check `pyproject.toml` for test and lint dev dependencies; there are tests in `tests/` but I did not verify how they are run.

---

## 12. Build order at a glance

| # | Tool | Needs first | Size* | Risk | Unlocks |
| --- | --- | --- | --- | --- | --- |
| 0 | Shared contracts/process/ledger code; `QFileDialog` fix | — | S | Low | Everything below |
| 1 | `mc-hw` | 0 | S | Low | Real inputs to `mc-placement` |
| 2 | `mc-runtime` | 0 | S–M | Low | Verified capabilities |
| 3 | `mc-artifact` | 0 | M | Low | Layer counts, tensor tables, identity |
| 4 | `mc-preflight` | 1 | S | Low | Clean/noisy labels |
| 5 | `mc-serve` | 0, 2 | M | Medium (process control) | Unattended trials, startup timing |
| 6 | `mc-trial` | 4, 5 + existing CLIs | M | Medium | Reproducing your baseline |
| 7 | `mc-ppl` | 2, 3 | M | Medium (flag drift) | A real quality signal |
| 8 | `mc-weights` | 3, 7 | M | Medium (disk, hashes) | Recorded candidates |
| 9 | `mc-estimate` | 1, 2, 3 | M | Medium (accuracy) | Pruning, fit tiers |
| 10 | `mc-recipe` | 9 | M–L | Medium | Automatic whittling |
| 11 | `mc-context` | 5, 6 | M | Medium | KV/context tuning |
| 12 | `mc-campaign` | 6, 9, 10 | L | High (state machine) | Unattended search |
| 13 | `mc-report` | 12 | M | Low | Pareto and recommendations |
| 14 | `mc-pack` | 6, 13 | S–M | Low | The deliverable |
| 15 | `mc-sensitivity`, `mc-source`, `mc-advisor`, `mc-structure` | 12 | L each | High | Second-generation features |

*Size is a rough relative guess (S/M/L), not a time estimate.

**First real milestone (steps 0–6):** the machine can reproduce your hand-run baseline on its own, with a recorded start-up time and a clean/noisy label. **Second (steps 7–8):** it can reproduce your IQ3_S candidate with provenance and a quality number that means something. **Third (steps 9–14):** it can search, report and export. Do not skip ahead to the search before the first two milestones hold.

## 13. Questions I would settle before building

1. **Source model.** For your current target (swift-qwen4), which published files exist (full precision, Q8, community quants), and is there disk and RAM to quantize from the best one? This question repeats for every new model, so the tool should answer it (section 15.3), not you.
2. **Runtime scope.** Stay llama.cpp-only until the first end-to-end campaign works? I recommend yes; Ollama and other runtimes can come later as adapters.
3. **Quality floor.** What does "useful" mean to you in numbers: a KL-divergence ceiling, a task-suite floor, or both? The report tool needs this to answer "fastest above the floor".
4. **Disk budget.** Where do derived candidates live and how many may a campaign keep? Candidates are 10+ GB each.
5. **Platform.** Linux-only for now (as the docs say)? That keeps the process-control and device-mapping code simple.

## 14. Main risks

1. **Scope creep:** about fifteen tools is a lot. The build order is designed so each step delivers something usable by itself; stop and use it before starting the next.
2. **Estimator error:** a wrong fit prediction wastes trials but must not cause wrong conclusions; that is why measured evidence is always the authority.
3. **Quality measurement:** a small task suite is easy to over-read. Prefer KL-divergence versus the source, repeats and task-level scores.
4. **Runtime drift:** llama.cpp options change between builds. Pin the build, keep capability evidence per build, and re-run `mc-runtime` after any update.
5. **Noisy hardware:** a desktop session on one GPU skews memory and speed. Always record the preflight verdict next to each result.
6. **Overfitting to one model and one rig:** add a second model and rig early (section 11.4).

---

*End of current advice. I will append new tools and corrections here as they come up; each addition should say which section it changes.*

---

## 15. Revision: improvements for a changing model, a changing rig, and an unattended overnight run

Written after you clarified that the model and the GPUs will both change, and that the ideal run is overnight with the machine otherwise idle. These items change priorities in sections 5–14. Items marked *(verified)* I checked against a source; items marked *(verify)* are my understanding.

### 15.1 Split everything into a model-side layer and a rig-side layer

This is the most important structural change. Today the plan treats "model + hardware" as one search. It is two.

| Layer | Depends on | Examples | Reuse |
| --- | --- | --- | --- |
| **Model profile** | the artifact hash (and runtime build, because kernels affect numerics slightly) | tensor table and class sizes, size ladder per quantization type, quality-versus-size curve (KL divergence per recipe), sensitivity table | Computed **once per model**. Survives any hardware change. |
| **Rig fit** | the hardware snapshot, driver, runtime build, deployment profile | layer split and device order, tensor-class residency, context/KV settings, speed, memory | Recomputed when the rig changes. |

Consequences:
1. When you **buy or swap a GPU**, only the rig fit re-runs. The expensive quality work (quantize, measure KL divergence) is reused, because a recipe's quality does not depend on which GPU runs it.
2. When you **change the model**, a new model profile is built, then the rig fit runs against it.
3. A campaign pins a **rig fingerprint** (GPU UUIDs, names, compute capability, VRAM, driver, runtime build). If the fingerprint differs on resume, the campaign stops with a clear message instead of mixing results.
4. Add to the ledger/lineage module (11.1): cache keys, a cache lookup, and an explicit "this result is reused from profile X" label in reports.
5. A concrete CLI consequence: `mc-campaign refit --profile <model profile> --rig <hardware snapshot>`.

### 15.2 Onboarding a new model should need zero code for known architectures

1. `mc-artifact inspect` must work from GGUF metadata and tensor names alone. Classify tensors by generic name patterns; anything it cannot classify goes into an `unclassified` bucket with a warning, never a silent guess. Per-family adapters are for genuine quirks only.
2. **Placement has to be more than contiguous layer ranges.** The repo's own docs describe your current model family as a mixture-of-experts model with a very large auxiliary "Engram" embedding table and recurrent-style layers, and cite an Unsloth guide that keeps that table on SSD with llama.cpp memory-mapped/lazy loading and a per-tensor override *(reported in `MODEL_FIT_METHODS.md`; not verified here)*. Whatever the specifics, the lesson is general: modern models contain big tables and expert sets that are best placed **by tensor class** (GPU, host RAM, memory-mapped SSD), not by layer number. So:
   - `mc-placement` needs a second mode: layer ranges **plus per-tensor-class residency overrides** (for example experts to CPU, a big table to host/SSD).
   - `mc-recipe` and `mc-estimate` must treat residency as a variable (a tensor in host RAM costs no VRAM but costs speed).
   - Make **expert offload versus heavier quantization** two points on the same trade-off curve, as the earlier ideas notes suggest, and let measurement decide.
3. **Onboarding checklist** (a short document and a test): `mc-artifact inspect` runs, the classes sum to the file size, the runtime build loads a tiny version of the architecture, and the estimator's prediction is checked against one real load.

### 15.3 Re-think "whittle it ourselves": published quants first

For a model that changes often, the cheapest first move is usually to pick among **already-published quantizations** of that model, not to quantize it yourself. Local quantization earns its keep when no published file hits your per-device budget well (for example a mixed recipe sized exactly to your cards).

1. Move `mc-source` up the build order, right after `mc-artifact`. Its first job is read-only: list a repository's files, read each GGUF's header via HTTP range requests, and predict fit **without downloading** tens of gigabytes.
2. Downloads stay explicit and resumable, with hash verification and a disk-space check. A campaign manifest that names a download counts as your request; nothing downloads implicitly.
3. Campaign phase 0 compares the published candidates that fit. Local quantization (`mc-recipe` → `mc-weights`) then tries to beat the best published one.

### 15.4 Always run control arms, so you can say whether the tool helped

Without a control you cannot tell whether the tool beats what a person gets for free. Every campaign should record:
1. **B0:** stock runtime automatic fit with the best published quant that loads.
2. **B1:** the same with a typical community mixed-precision recipe, if one exists for the model.
3. Then the tool's candidates. `mc-report` states the improvement over B0 and B1 in speed, quality at equal size, and context length.

### 15.5 Make "deployment profile" part of the manifest

Results are only valid for the condition they were measured under. Your earlier idle snapshot showed about 0.9 GiB used on one card by the desktop. A configuration tuned for a headless overnight server can be a different configuration from one tuned for "desktop on while I use the model".

1. Add `deployment_profile` to the campaign manifest: `exclusive_headless` or `desktop_alongside`.
2. Measure and recommend under the profile you will actually use; optionally re-measure the top few candidates under the other profile.
3. `mc-preflight` verifies the profile (for example: no display session on the selected GPUs for `exclusive_headless`) and records the result with each trial.

### 15.6 Overnight, exclusive-machine mode

1. **Headless and detached.** The campaign must not be a child of the GUI. Run it as an independent process (for example a transient user service; *(verify)* the best mechanism on Linux Mint) with a lock file and a status file. The GUI is for configuring and reviewing; closing it must not kill the run, and with the GUI closed it is not consuming GPU or RAM.
2. **Environment fingerprint check on every trial.** Record the kernel, NVIDIA driver, runtime build hash and model hashes at start; if any of them differs at a later trial (for example an automatic package update ran overnight), mark the run invalid and stop. This is simpler and more robust than trying to disable every scheduled job.
3. **Preflight for exclusivity (`mc-preflight --exclusive`):** no other GPU processes, no pending sleep/suspend (inhibit it for the run), automatic update and maintenance timers noted, enough disk and RAM, nothing on the planned port. It reports and refuses; it never kills anything.
4. **Display:** stopping the desktop session frees VRAM, but doing it automatically is risky. Document the manual steps and let the preflight confirm the result.
5. **Thermals and power:** poll temperatures and throttle counters; pause or abort above a stated threshold; record any power limit you set.
6. **Watchdogs:** per-trial timeouts; detect a hung GPU or driver error and **stop with a clear report** instead of retrying forever; cap consecutive failures; stop if disk fills; keep the supervisor from being a victim of the kernel's out-of-memory killer.
7. **Resume only on request.** After a reboot, state is in the database but nothing restarts a model on its own.
8. **Morning summary:** one report file with what ran, what failed and why, the best configuration found so far, and what was not covered.

### 15.7 Plan the campaign around a time budget

An overnight window is finite, and loading tens of gigabytes from disk dominates each trial.
1. The manifest gets `time_budget`. After the baseline, `mc-campaign` estimates per-trial cost and tells you up front what it can cover.
2. **Successive screening:** stage 1 is cheap (estimate, then a memory probe or load with early abort on out-of-memory), stage 2 a short speed run, stage 3 full quality only for survivors.
3. **Anytime behavior:** order trials so the most promising come first; at every moment the best-so-far is a valid recommendation, so a run cut short is still useful.

### 15.8 Offer three effort levels

Most model changes do not need an overnight run.
| Level | Time | What it does | Output |
| --- | --- | --- | --- |
| Quick | minutes | estimate, one memory probe, one measured load | a launch command with measured placement, labeled "not tuned" |
| Standard | about an hour | published-quant comparison, a small split/margin sweep, short speed | a recommended published quant plus split |
| Overnight | hours | the full campaign including local recipes and quality | the Pareto set and a packaged result |

### 15.9 Make the quality reference feasible

KL divergence needs a reference model to compare against. For a model bigger than your hardware, the full-precision reference may not run here at all.
1. Define a **reference ladder**: the highest-precision file that can run on this machine, possibly with heavy CPU offload (slow but unattended and only needed once per model and text).
2. Record the reference's identity with every quality number; all claims read "relative to reference X".
3. Reference data can be many gigabytes depending on text length and vocabulary size *(verify on your build)*; choose the text length and check free disk in `mc-preflight` before starting.
4. Cache the reference in the model profile (15.1) so it is computed once.

### 15.10 Buying a new GPU: build the "what-if" and the rig check now

1. **Driver and toolkit limits (verified).** NVIDIA states that driver branch 580 is the last to support GPUs before compute capability 7.5 (Maxwell, Pascal, Volta), and that the CUDA 13 toolkit no longer compiles for them. Its guidance for continuing to support those cards is driver 580 with the CUDA 12.9 toolkit. Your recorded driver (580.x) fits that. *My inference (verify):* a mixed rig of Pascal cards plus a new card needs one driver that supports both and a llama.cpp build compiled for both architectures (so a CUDA 12.x build with both architecture targets). If a card you are considering requires a driver newer than branch 580, it probably cannot share a machine with the Pascal cards. Check NVIDIA's support list for the card before buying.
2. **`mc-runtime` rig check:** compare the build's architecture list with every GPU's compute capability (already specified) and also warn on driver-branch conflicts.
3. **`mc-estimate --what-if`:** add hypothetical devices (marked `hypothetical`) to a hardware snapshot and report how the fit tier changes for your current model ("what would a 12 GB card add?"). This is the upgrade-planner idea in `CLAUDE_ideas.md` section 8.2, and it falls out of the estimator for free.
4. **Mixed cards:** record order and split by UUID and measured speed. With layer split the slowest card paces generation, so extra VRAM adds capacity more than speed *(stated in the repo's earlier notes; confirm by measurement)*.

### 15.11 Speed up development with tiny fixtures

You cannot afford to load a 17+ GB model every time a parser changes.
1. Write a small **synthetic GGUF generator** (fake tensors, valid header) so `mc-artifact`, `mc-estimate` and `mc-recipe` are tested in milliseconds.
2. Keep one **tiny real model** (a few hundred MB) for end-to-end pipeline smoke tests of `mc-serve`, `mc-trial` and `mc-weights`, on CPU or a single GPU, in minutes.
3. Every CLI gets `--plan-only` or `--dry-run` where it can, and real recorded outputs (including your existing experiment logs) become regression fixtures.

### 15.12 What this changes in the build order

| Change | Where |
| --- | --- |
| Acceptance tests use "a fixture model", not a named model | sections 2, 5–9 |
| `mc-source` (header-only fit prediction first, explicit download second) moves from Phase F to right after `mc-artifact` | 10, 12 |
| Model-profile cache keyed by artifact hash and runtime build | 11.1 ledger |
| `mc-placement` gains tensor-class residency overrides; `mc-recipe`/`mc-estimate` treat residency as a variable | 6, 15.2 |
| `mc-estimate --what-if` for hypothetical hardware | 6.1 |
| `mc-preflight --exclusive`, environment fingerprint, deployment profile | 5.4, 15.5–15.6 |
| `mc-campaign` runs detached, with status and lock files, a time budget, control arms, and `refit` | 9.2, 15.4, 15.7 |
| `mc-runtime` also checks driver-branch conflicts | 5.2, 15.10 |
| Tiny fixtures (synthetic GGUF and a tiny real model) before the big-model work | 11.4, 15.11 |

**What I would do differently if starting today:** build the model-profile/rig-fit split and the tiny-fixture dev loop first, because every later tool is cheaper to write and test once those exist, and because they are what make "change the model" and "change the GPU" routine instead of a rewrite.

---

*End of the current revision. Append further changes below, each naming the section it modifies.*

---

## 16. Governing architecture: a stable core plus adapter CLIs

### 16.0 What was wrong with sections 5–15, and the test that fixes it

Sections 5–15 treated today's technology as the design: "GPU" meant an NVIDIA card with its own VRAM, "runtime" meant llama.cpp, "model" meant a GGUF file full of quantized tensors, "placement" meant contiguous layer ranges, "speed" meant tokens per second. Your requirement is different: the model will change (qwen4 today, qwen8 later), the hardware will change completely (2x GTX 1070 now, cards that do not exist yet in 2035), and **new standalone CLIs must be addable to handle the new architectures**.

So the design test is this, which I will call the **2035 test**:

> Can a new device generation, a new model architecture or file format, a new runtime with new settings, and a new quality metric each be added by writing a new standalone CLI, **without changing any core code**?

If the answer is no for any of the four, the design is wrong. Everything below exists to make the answer yes.

### 16.1 What the core knows, and what it must never know

**The core knows only:**
1. The **contracts** (versioned JSON schemas) and how to validate them.
2. The **adapter registry** (find, describe, check adapters).
3. The **search engine**: campaign, trial, ledger/lineage, time budget, resume.
4. **Reporting** over declared metrics (Pareto, knee, recommendation).
5. A **schema-driven GUI shell**.

**Its vocabulary is small and generic:** Device, MemoryPool, Link, Artifact, Component, Knob, Metric, Trial, Evidence, Unknown.

**The core must never hard-code any of these assumptions** (each is true today and may be false later):
- a "GPU" is a separate card with its own memory (unified-memory machines, NPUs and accelerators with other memory structures exist);
- VRAM is the thing that limits you (it could be bandwidth, power, or a pool the core has not heard of);
- layers are placed in contiguous ranges, and tokens per second is the speed measure;
- a model is a pile of block-quantized tensors in one file format;
- KV memory grows linearly with context;
- one process serves one model on one machine;
- vendor names, compute-capability numbers and quantization type names mean anything to the core (they are opaque strings the adapters understand).

### 16.2 Adapter kinds: the extension points

Each kind answers one question. Each adapter is a standalone CLI (any language) named `mc-<kind>-<name>`.

| Kind | Question it answers | Reference adapter for today | Replaces in sections 5–15 |
| --- | --- | --- | --- |
| `probe` | What devices, memory pools and links exist here? | `mc-probe-nvidia`, `mc-probe-host` | `mc-hw` |
| `format` | What is in this artifact, and what is its identity? | `mc-format-gguf` | `mc-artifact` |
| `runtime` | How do I start, observe and stop this model on these devices, and which settings can I change? | `mc-runtime-llamacpp` (Ollama separately) | `mc-runtime`, `mc-serve`, `mc-models`, apply part of `mc-placement` |
| `transform` | How do I create a derived artifact (smaller, different encoding, pruned)? | `mc-transform-llamacpp-quant` | `mc-weights` |
| `eval` | What does this metric say about a running candidate? | fit, speed, quality, perplexity/KL adapters | `mc-fit`, `mc-speed`, `mc-quality`, `mc-ppl` |
| `model` (optional) | How much memory and time will this architecture need on this runtime? | `mc-model-<family>` as needed | internals of `mc-estimate` |
| `export` | How do I turn a chosen result into something runnable? | `mc-export-llamacpp` | `mc-pack` |

**Core CLIs** (not adapters; they only orchestrate through contracts): `mc-campaign`, `mc-trial`, `mc-report`, `mc-preflight`, `mc-registry` (list, describe, doctor), `mc-conformance` (test an adapter), `mc-adapter` (scaffold a new one). Planners such as placement and recipe search are generic algorithms over declared knobs and pools, with room for adapter-supplied strategies.

Your existing `mc-models`, `mc-fit`, `mc-speed`, `mc-quality` and `mc-placement` mix generic report logic with llama.cpp and Ollama specifics. Do **not** rewrite them now: put them behind adapter wrappers first, and move the generic parts into the core gradually.

### 16.3 The adapter contract (every adapter, any language)

1. **`--describe`** prints a JSON self-description: adapter name, version and kind; contract schema version; what it supports (formats, device vendors and architectures as patterns, runtime versions); its input and output schemas; the **knobs** it exposes; the **metrics** it produces; external tools it needs; what it reads, writes and starts; and an `evidence` label per claim (`advertised`, `probed`, `measured`).
2. **`--selftest`** runs a quick check that needs no hardware.
3. **Operation:** `--config FILE --output FILE`; a versioned result envelope (status, selection, provenance, evidence, unknowns); progress as JSON lines on stderr; exits within a bounded time on SIGTERM; atomic output; writes only to declared directories.
4. **Unknown-field rule:** ignore unknown fields and **preserve** them when passing data on. Additive changes never break a consumer; only a major version bump does.
5. **Provenance:** every result records the adapter's name, version and executable hash.

Generic data shapes (illustrative; the adapters define the actual values):

```json
// A device is a set of memory pools and links, never "VRAM".
{"device_id": "stable-opaque-id", "vendor": "opaque", "arch": "opaque",
 "pools": [{"pool_id": "p0", "kind": "device_local",
            "capacity_bytes": 0, "free_bytes": 0, "bandwidth_bytes_per_s": null}],
 "links": [{"to": "host", "kind": "opaque", "bandwidth_bytes_per_s": null}],
 "extensions": {"vendor_specific": {}}}

// A knob is a declared setting the search may change.
{"name": "<runtime-defined>", "affects": "runtime | artifact | structure",
 "type": "enum | int | float | bool | map", "values_or_range": [],
 "change_cost": "live | restart | rebuild_artifact | retrain",
 "risk": "none | speed | quality | compatibility",
 "ladder": "how the values order by savings/risk", "evidence": "advertised"}

// A metric is a declared measurement the report can use as an axis.
{"name": "<eval-defined>", "unit": "any", "better": "higher | lower",
 "noise": "how repeat spread is reported", "kind": "measured | estimated"}
```

### 16.4 The search runs on declared knobs, not named features

The "cheapest and least risky first" ladder from section 4 becomes data: the campaign orders knobs by `change_cost` and `risk` as the adapters declare them. A 2035 runtime that adds a new cache type or split mode only has to list it in `--describe`; the campaign will find it and try it. The rule "one dimension per trial" is enforced by the core, because it knows which knob a trial changed.

### 16.5 Measurement is the authority; estimators are optional accelerators

If no `model` adapter covers a new architecture, the core still works by **propose, run, observe, compare to the pools' budgets**. It is slower, but never wrong. The fallback chain is: exact `model` adapter, then a generic estimator over declared pool sizes, then measure-only. Anything not known stays `unknown`; nothing is guessed. This is what makes the tool safe on a future architecture nobody has written an estimator for yet.

### 16.6 Discovery, trust and safety

1. Adapters are found in a user adapter folder, a project folder, and `PATH` entries named `mc-<kind>-<name>`. `mc-registry list | describe | doctor` shows what is installed and whether each adapter passes its self-test.
2. The tool **never installs adapters or their dependencies**. Before first use it shows the adapter's path, version, hash and declared side effects; you approve each one.
3. Adapters run as **subprocesses**, never imported into the GUI process, with bounded input and output and declared write folders.
4. If an adapter changes during a campaign, the environment fingerprint check (15.6) stops the run.

### 16.7 The GUI renders what adapters describe

Device trees, knob forms, metric axes and Pareto plots are drawn from `--describe` data and result schemas. A new adapter appears in the GUI with a basic rendering without GUI code changes; a hand-built page is optional polish. Hand-built pages stay only for core flows (campaign control, results, export).

### 16.8 Make adapter writing easy and verifiable

1. **`ADAPTER_AUTHORING.md`:** the contract, with one worked example per kind.
2. **`mc-adapter new --kind runtime --name foo`:** scaffold with the contract implemented and TODOs.
3. **`mc-conformance <adapter>`:** runs contract tests against fixtures: valid `--describe`, schema validity, atomic output, SIGTERM handling, unknown-field preservation, no writes outside declared folders. An adapter that passes is usable. This is how a new architecture gets supported, whether you write the adapter, I write it in a later session, or a vendor ships one.

### 16.9 Fake adapters prove the design before any real GPU is involved

Build **synthetic adapters** first: a fake `probe` that reports invented devices and memory pools, a fake `format` with an invented architecture, a fake `runtime` that simulates memory use and speed deterministically from the config, and a fake `eval` with an invented metric. They let you test the whole campaign engine in seconds with no hardware, and they are how the 2035 test becomes an automated test, not a hope.

### 16.10 The 2035 test as acceptance checks

Run each against a core binary whose hash does not change:
1. **New hardware:** add a fake device generation with unfamiliar pools (for example a unified pool plus a small fast pool) through a new `probe` adapter only; the planner and report must handle it.
2. **New model architecture or format:** add a fake format with an invented tensor structure through `format` (and optionally `model`) adapters only.
3. **New runtime with new settings:** add a fake runtime that declares knobs the core has never seen; the campaign must search them.
4. **New metric:** add a fake `eval` metric; it must appear as a Pareto axis and in the report.
5. **Unknown-field preservation:** a future field passes through every stage untouched.

### 16.11 Revised build order

| Step | Build | Why first |
| --- | --- | --- |
| 0 | Contract schemas, registry (`mc-registry`), conformance harness, adapter scaffold, fake adapters | Everything else depends on them, and they need no GPU |
| 1 | Core `mc-campaign` and `mc-trial` v0 running against the **fake** adapters | Proves the engine and the 2035 test before touching hardware |
| 2 | Wrap today's stack as reference adapters: `probe-nvidia`, `probe-host`, `format-gguf`, `runtime-llamacpp`, the existing evaluators | Real hardware, real results |
| 3 | `eval` adapter for perplexity/KL divergence; `transform` adapter for quantization | The quality signal and the first derived artifact |
| 4 | Core `mc-report`, `mc-preflight`, and `export` adapter; generic planners | Decide and deliver |
| 5 | Schema-driven GUI pages; optional `model` adapters | Polish and acceleration |

### 16.12 What survives from the earlier sections

All the **principles** survive because they are generic: measured versus estimated labels; one dimension per trial; model-side versus rig-side profiles (15.1); deployment profile; time budget, control arms and effort levels; overnight safety (15.6). The **tool descriptions** in sections 5–10 become the spec for the matching reference adapter. The driver and CUDA findings in 15.10 become knowledge inside the NVIDIA probe and llama.cpp runtime adapters, not the core.

### 16.13 Honest limits

1. A new adapter **kind** is a core change, by design: rare and versioned. Keep the list in 16.2 short.
2. A fundamentally different problem (multi-machine serving, training-time optimization, energy as the main constraint) may need new core vocabulary. Keep `extensions` fields open and treat power or energy as a pool or metric to avoid it where possible.
3. I cannot know what 2035 hardware looks like. The design is generic by construction, but it should be re-checked whenever a real new architecture arrives; the conformance tests are the early warning.

---

*End of the current revision. Append further changes below, each naming the section it modifies.*
