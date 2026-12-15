"""Compatibility entry point for the relocated ``mc-models`` tool."""

from .tools.inventory.model_inspector import *  # noqa: F401,F403
from .tools.inventory.model_inspector import main

if __name__ == "__main__":
    raise SystemExit(main())
