# Source Tree Guidance

These instructions apply to code and resources below `src/`. The project-level purpose, workflow, and repository rules are in [`../AGENTS.md`](../AGENTS.md). The Python package has its own function and module map in [`model_cleaver/AGENTS.md`](model_cleaver/AGENTS.md), with a broader file-by-file guide in [`model_cleaver/README.md`](model_cleaver/README.md).

## Implementation boundaries

- Keep core discovery, measurement, profile, and report logic independent of Qt when practical. UI modules should coordinate and display these operations rather than become the source of measurement truth.
- Keep operating-system-specific discovery and process details behind the relevant backend modules. Linux is the current target; avoid putting Linux path or command assumptions directly into shared UI behavior.
- Keep the standalone `mc-models`, `mc-fit`, `mc-speed`, and `mc-quality` interfaces usable from a terminal. Their implementations live under `model_cleaver/tools/`; preserve installed command names, JSON schemas, and explicit unavailable/unknown states when reorganizing or changing report behavior. See [`tools/README.md`](model_cleaver/tools/README.md).
- The Services page owns local runtime process/API state. The Models page requests model actions through its runtime/service interfaces. Benchmark evaluators observe an already-ready endpoint or run their configured benchmark process; they do not silently start or stop user services.
- Keep model artifacts read-only during discovery and inspection. A transformation must create or identify a separate output and record its provenance.
- Do not treat inventory, process presence, an HTTP response, a filename hint, or whole-device utilization as proof of model compatibility or exact placement.

## Before changing source

1. Read the package-specific agent guide and [`model_cleaver/README.md`](model_cleaver/README.md) to find the owning module and public caller.
2. Check repository status and preserve all unrelated working-tree changes.
3. Follow the existing config/result schema, timeout, bounded-input, and atomic-write patterns in the relevant standalone evaluator.
4. Update the source map and the relevant root README, roadmap, or methods document when behavior changes.
5. Run only checks requested by the user or required by repository guidance, and report what was checked.
