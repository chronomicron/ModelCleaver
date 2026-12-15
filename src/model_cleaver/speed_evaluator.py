"""Compatibility entry point for the relocated ``mc-speed`` tool."""

from .tools.benchmarks.speed_evaluator import *  # noqa: F401,F403
from .tools.benchmarks.speed_evaluator import main

if __name__ == "__main__":
    raise SystemExit(main())
