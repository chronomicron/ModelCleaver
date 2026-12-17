# Documentation index

The project overview and quick-start instructions remain in the root [README](../README.md). Repository and source-agent instructions stay beside the code they govern: [root handoff](../AGENTS.md), [source guidance](../src/AGENTS.md), and the [package guide](../src/model_cleaver/README.md).

## Project planning

- [Development roadmap](project/ROADMAP.md) — project phases, current implementation state, and planned work.
- [Claude roadmap synthesis](project/Claude_Roadmap.md) — proposed CLI/tool roadmap and adapter-based architecture; advice and unverified runtime claims remain proposals until checked.

## Benchmarks

- [Benchmark methods](benchmarks/methods/MODEL_BENCHMARK_METHODS.md) — measurement definitions and evaluation practices for fit, speed, quality, and reliability.
- [Load & Fit roadmap](benchmarks/roadmaps/Benchmark_methods_1.md), [Speed roadmap](benchmarks/roadmaps/Benchmark_methods_2.md), and [Quality roadmap](benchmarks/roadmaps/Benchmark_methods_3.md) — standalone evaluator contracts, implementation phases, and current gaps.
- `benchmarks/reviews/` — collected external proposals and reviews of benchmark methodology. These are reference material, not project requirements.

## Model optimization

- [Model Fit methods catalog](optimization/catalog/MODEL_FIT_METHODS.md) — candidate runtime, placement, and model-change methods with evidence labels.
- [Model Fit roadmap overview](optimization/roadmaps/MODEL_FIT_ROADMAP.md) — proposed shared workflow and staged development order for future fit tools.
- [Runtime placement and settings roadmap](optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md) — proposed runtime configuration and device-placement tool.
- [Overnight Model Fit Campaign](optimization/roadmaps/OVERNIGHT_FIT_CAMPAIGN.md) — proposed local, resumable placement and quantization evaluation cycle with SQLite trial history.
- [KV cache and working memory roadmap](optimization/roadmaps/KV_CACHE_ROADMAP.md) — proposed context, cache, concurrency, and working-memory tool.
- [Weight representation roadmap](optimization/roadmaps/WEIGHT_REPRESENTATION_ROADMAP.md) — proposed quantization and artifact-conversion tool.
- [Structural or capability changes roadmap](optimization/roadmaps/STRUCTURAL_CHANGES_ROADMAP.md) — proposed pruning, architecture, distillation, and adapter tool.
- These are planning documents; `mc-placement` has an offline plan-only first slice, while runtime apply and the other proposed group-specific commands are not implemented.
- [Optimization playbook](optimization/catalog/OPTIMIZATION_PLAYBOOK.md) — experiment design and candidate comparison process.
- `optimization/proposals/` — draft additions to maintained catalogs.
- `optimization/reviews/` — collected reviewer notes and proposals, not verified presets.

## Research and collected ideas

- [Related work](research/RELATED_WORK.md) — external tools, papers, community reports, and their evidence limits.
- `research/papers/` — locally retained papers referenced by the research and methods documents.
- `ideas/` — collected broad product and engineering notes from external reviewers. Treat as input, not binding instructions.

## Review history

- [Mentat technical review](reviews/Mentat_Mods.md) — findings, completion status, and fix history.
- [Claude code review](reviews/Claude_codereview.md) — partial static review notes (through Part 3); claims have not been independently verified.

## Experiment records

The first local experiment remains next to its artifacts in [experiments/inkling-2-mini](../experiments/inkling-2-mini/README.md). Other evidence and configuration fixtures remain in their existing `benchmarks/`, `examples/`, and `experiments/` folders; they are data, not maintained overview documents.
