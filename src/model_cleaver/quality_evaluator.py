"""Compatibility entry point for the relocated ``mc-quality`` tool."""

from .tools.benchmarks.quality_evaluator import *  # noqa: F401,F403
from .tools.benchmarks.quality_evaluator import main

if __name__ == "__main__":
    raise SystemExit(main())
