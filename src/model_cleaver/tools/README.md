# Standalone tools

The commands in this package are terminal-first operations. Each command has one job, accepts explicit inputs, and writes a versioned JSON report that scripts and the GUI can consume. The GUI may prepare a config, start a command asynchronously, and display that command's report; measurement and tool behavior stay in the command package.

## Current commands

| Purpose | Command | Implementation |
| --- | --- | --- |
| Inspect loaded local models and runtime placement | `mc-models` | [`inventory/model_inspector.py`](inventory/model_inspector.py) |
| Capture a Load & Fit snapshot | `mc-fit` | [`benchmarks/load_fit_evaluator.py`](benchmarks/load_fit_evaluator.py) |
| Measure or import speed results | `mc-speed` | [`benchmarks/speed_evaluator.py`](benchmarks/speed_evaluator.py) |
| Score captured answers | `mc-quality` | [`benchmarks/quality_evaluator.py`](benchmarks/quality_evaluator.py) |
| Build an offline llama.cpp layer-placement plan | `mc-placement` | [`fit/placement.py`](fit/placement.py) |
| Explore an experimental task suite | — | [`benchmarks/cleaverbench.py`](benchmarks/cleaverbench.py) |

The command names are registered in the root [`pyproject.toml`](../../../pyproject.toml). Existing `python -m model_cleaver.<legacy-module>` invocations remain as compatibility entry points while new code should import or invoke the organized modules shown above.

## Package areas

- `inventory/` contains read-only commands that snapshot local runtime or environment state. Hardware and software discovery libraries remain in the main package until they have standalone CLI contracts.
- `benchmarks/` contains fit, speed, quality, and experimental benchmark commands.
- `fit/` contains offline model-fit planners and future explicit operations; `mc-placement` is currently plan-only and reads saved hardware/capability JSON. See its [roadmap note](fit/README.md).
- `shared/` contains support used by multiple command groups, such as safe report destination validation. It does not own a user-facing command.

## Command conventions

- Keep command modules Qt-independent and usable without a GUI session.
- Give every operation explicit config and output paths; use a versioned result schema and atomic writes where the operation produces a report.
- Keep measured, runtime-reported, estimated, and unavailable values distinct. Bind reports to exact model/runtime/run identities when relevant.
- Print a short human summary by default; provide machine-readable JSON and clear exit status for scripts. Progress belongs on stderr when a long task needs it.
- Never install dependencies, alter model artifacts, or control a user service implicitly. A future operation that writes a derived artifact must use an explicit output, preserve its source, and record provenance.
- Put shared behavior in focused library modules and runtime-specific behavior behind adapters. Keep each command independently callable; don't turn the package into one all-purpose CLI.

## Adding a command

1. Put its implementation under the area matching its responsibility.
2. Define config/result schemas, identity, status, and failure behavior before adding a long-running adapter.
3. Add a console entry in `pyproject.toml` without renaming existing commands.
4. Document its CLI and report in the relevant roadmap and source map.
5. Let the GUI call the command through its public entry point and consume the exact report path recorded for that run.
