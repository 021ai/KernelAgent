"""Resolve legacy optimization and performance imports after their relocation."""

import importlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys


_MOVED_MODULES = (
    ("zjlab_agent.optimization.components.searching.legacy_attempts", "zjlab_agent.optimization.search.legacy.attempts"),
    ("zjlab_agent.optimization.components.searching.sampling", "zjlab_agent.optimization.search.legacy.sampling"),
    ("zjlab_agent.optimization.components.searching.mutation", "zjlab_agent.optimization.search.legacy.mutation"),
    ("zjlab_agent.optimization.components.searching.history", "zjlab_agent.optimization.search.archive"),
    ("zjlab_agent.optimization.components.searching.strategy", "zjlab_agent.optimization.search.policies"),
    ("zjlab_agent.optimization.components.searching", "zjlab_agent.optimization.search"),
    ("zjlab_agent.optimization.components.orchestrator", "zjlab_agent.optimization.execution"),
    ("zjlab_agent.optimization.components.benchmarking", "zjlab_agent.measurement.benchmark"),
    ("zjlab_agent.optimization.components.profiling", "zjlab_agent.measurement.ncu"),
    ("zjlab_agent.optimization.components.prescribing", "zjlab_agent.diagnostics.advice"),
    ("zjlab_agent.performance.database.code_samples", "zjlab_agent.knowledge.triton_examples"),
    ("zjlab_agent.performance.database.docs", "zjlab_agent.knowledge.references"),
    ("zjlab_agent.performance.database", "zjlab_agent.knowledge.graph"),
    ("zjlab_agent.performance.diagnose_prompt", "zjlab_agent.diagnostics.signals"),
    ("zjlab_agent.performance.roofline", "zjlab_agent.diagnostics.roofline"),
    ("zjlab_agent.performance.profiler", "zjlab_agent.measurement.counters"),
)


class _RelocatedModule(Loader):
    def __init__(self, target, spec):
        self.target = target
        self.target_spec = spec

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):
        # Keep the canonical loader available for package-resource lookups.
        module.__spec__ = self.target_spec

    def get_code(self, fullname):
        return self.target_spec.loader.get_code(self.target)


class _RelocatedFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        for old, current in _MOVED_MODULES:
            if fullname != old and not fullname.startswith(old + "."):
                continue
            canonical = current + fullname[len(old):]
            try:
                destination = find_spec(canonical)
            except ModuleNotFoundError:
                return None
            if destination is None:
                return None
            return spec_from_loader(
                fullname,
                _RelocatedModule(canonical, destination),
                origin=destination.origin,
                is_package=destination.submodule_search_locations is not None,
            )
        return None


_FINDER = _RelocatedFinder()


def install_relocated_imports() -> None:
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
