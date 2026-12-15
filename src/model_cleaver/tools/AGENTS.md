# Standalone Tool Guidance

These rules apply to `tools/`. Read the package-wide instructions in [`../AGENTS.md`](../AGENTS.md) and the tool conventions in [`README.md`](README.md).

- Keep each command independently runnable and Qt-independent.
- Preserve installed command names and existing JSON contracts when reorganizing modules.
- Put implementation modules under `inventory/`, `benchmarks/`, or `fit/`; put genuinely shared CLI helpers under `shared/`.
- Keep inventory observers read-only. Do not add implicit service lifecycle actions or model downloads.
- Keep an artifact-changing operation explicit, source-preserving, output-verified, and provenance-recorded.
- Update the source map, command entry points, GUI caller paths, and relevant roadmap when adding or moving a command.
- Do not add dependencies globally for one optional adapter; check existing tools and declare any future dependency only with a concrete use case.
