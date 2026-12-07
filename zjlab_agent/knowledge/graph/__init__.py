"""Graph and references for optimization techniques."""

from importlib import import_module


def __getattr__(name: str):
    if name in {"code_samples", "docs"}:
        return import_module(f"zjlab_agent.performance.database.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
