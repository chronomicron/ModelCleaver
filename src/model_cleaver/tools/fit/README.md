# Standalone model-fit tools

This directory owns terminal-first model-fit operations. The initial `mc-placement` milestone is implemented as an offline planner only. It does not start or stop services, probe a GPU, read model weights, apply runtime settings, run benchmarks, or modify artifacts. It consumes caller-supplied JSON inputs and writes a separate versioned plan report.

## Initial command: `mc-placement`

Run `mc-placement --config placement.json --plan-only --output plan.json`. Add `--json` to print only the resulting JSON report to stdout while still saving it. The config schema is `model_cleaver.placement_config` v1; the output schema is `model_cleaver.placement_result` v1. See [`examples/mc_placement_config.json`](../../../../examples/mc_placement_config.json) and its synthetic input fixtures under `examples/placement/`.

The planner resolves an artifact component reference, saved hardware snapshot, exact llama.cpp build, and capability fixture. It maps an ordered list of physical GPU UUIDs and requested share percentages to contiguous ranges of the supplied layer count, and records a reserve in bytes for each device. A one-device plan is valid. Reordering devices changes which UUID receives each range and changes the plan ID. The deterministic `plan_id` excludes the fresh attempt `run_id`.

The capability fixture may confirm layer-split support or leave it unknown. An explicit unsupported result rejects the request; missing evidence stays unknown. Even when the fixture reports support, the plan is never eligible for apply and does not claim that the selected model fits. Observed placement, peak VRAM, speed, and quality are explicitly unavailable. Snapshot capacity is context, not a live reservation or a fit calculation.

Artifact paths are references only. The planner does not open or hash weight files. It bounds and reads only the config, saved hardware snapshot, and capability fixture; output paths are checked against all referenced inputs before atomic report writing. Config-relative input/output paths are resolved against the config file; a CLI `--output` override is resolved from the current working directory.

The next work can add additional offline options and fixtures, then a separately scoped runtime observer. Runtime apply, fresh probing, candidate sweeps, GUI integration, artifact transformation, lineage sidecars, and campaigns remain out of this initial CLI.

See the [Model Fit roadmap](../../../../docs/optimization/roadmaps/MODEL_FIT_ROADMAP.md), [Runtime Placement roadmap](../../../../docs/optimization/roadmaps/RUNTIME_PLACEMENT_ROADMAP.md), and [Mentat recommendations](../../../../docs/reviews/Mentat_Model_Fit_Recommendations.md).
