"""L2 export gate (gate 2): certify / leakage audit / production pipeline.

The second gate of the dual-gate methodology.  Gate 1 (M2.1) certifies that
entries are real (probe-reproducible); gate 2 certifies that samples are
exportable (they carry delivery evidence).  This package lives alongside
``experience/`` without touching it.

``pipeline.run_export()`` is the production entry point: it chains gate 2,
the SFT/RL renderers, output validation and the leakage audit into one call
so the renderers are no longer reachable only from tests.
"""
from __future__ import annotations

from .pipeline import ExportResult, MIN_PURITY, run_export

__all__ = ["ExportResult", "MIN_PURITY", "run_export"]
