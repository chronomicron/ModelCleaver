"""Compatibility entry point for the relocated CleaverBench prototype."""

from .tools.benchmarks.cleaverbench import *  # noqa: F401,F403
from .tools.benchmarks.cleaverbench import main

if __name__ == "__main__":
    raise SystemExit(main())
