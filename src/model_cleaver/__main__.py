"""Command-line entry point for Model Cleaver. Routes --doctor to standard-library
checks and imports the PySide6 application lazily for normal startup, so diagnostics
remain usable when the GUI extra is absent. Prints setup guidance to stderr and
returns process exit codes; it does not install dependencies.
Entry point: `main()` via the `model-cleaver` console script; imports `ui.app.run()` for GUI startup.
Version history: see Git history for this file."""

from __future__ import annotations

import argparse
import sys

from model_cleaver.diagnostics import format_report, run_diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(prog="model-cleaver")
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="check Python packages and external tools without opening the GUI",
    )
    args = parser.parse_args()

    if args.doctor:
        report = run_diagnostics()
        print(format_report(report))
        return 0 if all(item.ok for item in report) else 1

    try:
        # Keep the doctor path independent from PySide6 and all other GUI imports.
        from model_cleaver.ui.app import run
    except ImportError as exc:
        print(
            "The Model Cleaver GUI cannot start because a GUI dependency is missing.\n"
            "Install the GUI extra in this Python environment with:\n"
            "  python -m pip install -e '.[gui]'\n"
            "Run that command from the Model Cleaver checkout.\n"
            "Then run `model-cleaver --doctor` to inspect the environment.",
            file=sys.stderr,
        )
        print(f"Import detail: {exc}", file=sys.stderr)
        return 2
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
