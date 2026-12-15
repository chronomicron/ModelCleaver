"""Compatibility entry point for the relocated ``mc-fit`` tool."""

from .tools.benchmarks.load_fit_evaluator import *  # noqa: F401,F403
from .tools.benchmarks.load_fit_evaluator import main

if __name__ == "__main__":
    raise SystemExit(main())
