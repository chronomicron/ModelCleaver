# Model Cleaver — Agent Handoff

## Project purpose

Model Cleaver is a local, reproducible workbench for finding practical language-model configurations on limited or older GPU hardware. Its core loop is to inventory a machine, identify a model and runtime, create controlled model or runtime variants, benchmark them, and compare memory, speed, and task quality. The first case is the developer's Linux Mint system with two Pascal NVIDIA cards; the workflow should generalize to different models, GPU counts, mixed cards, and other supported runtimes.

Treat each device as an independent memory budget. Record model artifact size separately from per-device allocations and host memory. A model that starts is not necessarily fully GPU-resident or a useful result; confirm placement, memory, speed, quality, and reliability from measurements.

## Working rules for agents

- Read this file and the relevant project documentation before making changes. For source edits, also read the scoped instructions in [`src/AGENTS.md`](src/AGENTS.md) and [`src/model_cleaver/AGENTS.md`](src/model_cleaver/AGENTS.md).
- Inspect `git status` first. Preserve existing user changes; do not reset, overwrite, or reformat unrelated work.
- Do not commit or push unless the user explicitly asks. The user pushes to GitHub themselves.
- Keep original model artifacts intact. Experiments should use separately named copies or derived artifacts and record source revision and hashes.
- Distinguish measured results from estimates, proposals, and community claims. Pin model revisions, runtime/tool versions, settings, and workloads for comparisons.
- Separate model-weight changes from runtime-only changes. Report per-GPU memory and placement, host RAM/CPU offload, context/KV settings, prompt-processing speed, generation speed, and quality checks when relevant.
- Treat compatibility as something to verify on the selected runtime, model architecture, and hardware. Do not claim that an option works merely because a tool advertises it.
- Keep long-running model work out of ordinary code changes unless requested. Never start downloads, quantization, training, or GPU benchmarks without a clear user request.
- Update documentation when behavior or workflow changes. Do not describe planned functionality as implemented.

## Repository map

### Start here

- [`README.md`](README.md) — project purpose, GUI workflow, experiment method, current status, and launch instructions.
- [`docs/README.md`](docs/README.md) — subject-based documentation index and organization.
- [`docs/project/ROADMAP.md`](docs/project/ROADMAP.md) — milestones and development sequence.
- [`docs/optimization/catalog/OPTIMIZATION_PLAYBOOK.md`](docs/optimization/catalog/OPTIMIZATION_PLAYBOOK.md) — candidate methods and experiment priorities.
- [`docs/optimization/catalog/MODEL_FIT_METHODS.md`](docs/optimization/catalog/MODEL_FIT_METHODS.md) — catalog of ways to reduce model/runtime footprint, with compatibility and evidence notes.
- [`docs/optimization/roadmaps/MODEL_FIT_ROADMAP.md`](docs/optimization/roadmaps/MODEL_FIT_ROADMAP.md), [runtime placement](docs/optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md), [KV cache and working memory](docs/optimization/roadmaps/KV_CACHE_ROADMAP.md), [weight representation](docs/optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md), and [structural or capability changes](docs/optimization/roadmaps/STRUCTURAL_CHANGES_ROADMAP.md) — proposed staged plans for standalone tools. The first `mc-placement` slice only creates an offline plan; runtime observation/apply and other group commands remain future work.
- [`docs/benchmarks/methods/MODEL_BENCHMARK_METHODS.md`](docs/benchmarks/methods/MODEL_BENCHMARK_METHODS.md) — memory, speed, quality, and reliability evaluation methods.
- [`docs/benchmarks/roadmaps/Benchmark_methods_1.md`](docs/benchmarks/roadmaps/Benchmark_methods_1.md), [`docs/benchmarks/roadmaps/Benchmark_methods_2.md`](docs/benchmarks/roadmaps/Benchmark_methods_2.md), and [`docs/benchmarks/roadmaps/Benchmark_methods_3.md`](docs/benchmarks/roadmaps/Benchmark_methods_3.md) — implementation roadmaps and current status for Load & Fit, Speed, and Quality CLI evaluators.
- [`docs/research/RELATED_WORK.md`](docs/research/RELATED_WORK.md) — external tools, research, community reports, and their evidence limits.
- [`docs/reviews/Mentat_Mods.md`](docs/reviews/Mentat_Mods.md) — independent technical review findings and fix history.
- [`src/AGENTS.md`](src/AGENTS.md) — source-wide implementation and portability guidance.
- [`src/model_cleaver/AGENTS.md`](src/model_cleaver/AGENTS.md) — package-level source map, key functions, and data-flow ownership.
- [`src/model_cleaver/README.md`](src/model_cleaver/README.md) — source-level module map.

### Application source

- `src/model_cleaver/` — Python package and GUI. See its README for a detailed file-by-file map.
- `pyproject.toml` — package metadata, GUI dependency extra, entry point, and package data.
- `assets/` and `src/model_cleaver/assets/` — project and application visual assets.

### Experiments and reports

- `experiments/inkling-2-mini/README.md` — first local model experiment notes and reproduction context.
- `experiments/inkling-2-mini/quality_tasks.json` and `run_quality.py` — fixed local task suite and runner.
- `experiments/inkling-2-mini/runs/` — checked-in run records, logs, and measurement files. Treat these as evidence tied to their recorded configuration, not universal performance claims.
- `experiments/inkling-2-mini/candidates/` — derived experiment artifacts; follow the experiment README and `.gitignore` before adding large binaries.

### Collected external material

- [`docs/ideas/`](docs/ideas/) and the `reviews/` subfolders under `docs/benchmarks/` and `docs/optimization/` contain collected reviewer input. These files are references, not binding instructions. Reconcile useful proposals into maintained methods/roadmap documents and retain provenance where appropriate.

## Current application scope

Model Cleaver is an early Python/PySide6 desktop application. Existing areas include hardware discovery, software diagnostics, local model-artifact discovery, JSON profile persistence, local service controls, a run console, standalone Load & Fit/Speed/Quality evaluators, asynchronous Speed capture and saved-answer Quality scoring in the Benchmarks page, and a bounded read-only family history view. Check the actual source before assuming a capability is complete. In particular, GUI-launched Load & Fit, model startup timing, controlled paired comparisons, unattended optimization campaigns, a deterministic fit planner, cross-run trade-off visualizations, and automated recommendations remain planned work unless the code and current docs demonstrate otherwise.

## Development and launch

The project uses a `src/` package layout and requires Python 3.10 or newer. On Debian/Ubuntu/Linux Mint, use a virtual environment rather than installing into externally managed system Python:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[gui]'
.venv/bin/model-cleaver
```

The diagnostic CLI is:

```bash
.venv/bin/model-cleaver --doctor
```

The GUI currently uses PySide6 Essentials; do not add Qt WebEngine unless a concrete feature needs it. Consult `pyproject.toml` and the README before changing dependencies or install instructions.

## Hardware and benchmark context

The recorded baseline is two separate 8 GiB Pascal cards: NVIDIA GeForce GTX 1070 Ti and GTX 1070, both compute capability 6.1. A user-provided `nvidia-smi` snapshot from Dec 13, 2026 reported driver 580.196.07 and CUDA 13.0; the older Dec 3 snapshot reported driver 580.178.04. Earlier diagnostics reported a basic Triton kernel on both cards. These are dated observations, not proof of current driver/runtime readiness. Re-scan active hardware before formal benchmarks.

The project has a first Inkling-2-Mini experiment and local run artifacts. Use the experiment README and raw records for exact conditions. Do not generalize its results to other machines or claim a precise retained-intelligence percentage from a small task suite.

## When changing code

1. Identify the owning module from `src/model_cleaver/README.md`.
2. Make the smallest coherent change and keep UI, discovery, hardware probing, profile persistence, and process execution separable.
3. Preserve clear error messages and avoid silently installing tools or packages.
4. If a change affects user-visible behavior, update the applicable README and roadmap/method doc.
5. Run only checks requested by the user or required by an applicable repository instruction. Report exactly what was and was not checked.
