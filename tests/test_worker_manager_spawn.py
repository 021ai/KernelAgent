"""M1.2-T5: WorkerManager generation workers use the platform ctx.

musa → Event/Queue/Process all come from the spawn context; cuda stays
bit-for-bit with the pre-M1.2 global default; success_event semantics hold.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triton_kernel_agent.manager import WorkerManager  # noqa: E402


def _make_manager(platform: str, tmp_path: Path) -> WorkerManager:
    return WorkerManager(
        num_workers=1,
        max_rounds=1,
        log_dir=str(tmp_path),
        openai_model="gpt-5",
        target_platform=platform,
        kernel_backend="triton",
    )


class TestGenerationWorkersUsePlatformCtx:
    def test_musa_event_queue_from_spawn_ctx(self, tmp_path):
        mgr = _make_manager("musa", tmp_path)
        assert mgr._mp_primitives.method == "spawn"
        spawn_ctx = mp.get_context("spawn")
        assert mgr._mp_primitives.ctx == spawn_ctx
        # Event/Queue/Process factories are the spawn ctx's own.
        assert mgr._mp_primitives.Event.__self__ is spawn_ctx
        assert mgr._mp_primitives.Queue.__self__ is spawn_ctx
        assert mgr._mp_primitives.Process is spawn_ctx.Process

    def test_cuda_matches_pre_m12_global_default(self, tmp_path):
        # Regression anchor: cuda keeps the global default context and the
        # module-level factories (bit-for-bit pre-M1.2 behaviour).
        mgr = _make_manager("cuda", tmp_path)
        assert mgr._mp_primitives.method == "default"
        assert mgr._mp_primitives.ctx == mp.get_context()
        assert mgr._mp_primitives.Event is mp.Event
        assert mgr._mp_primitives.Queue is mp.Queue
        assert mgr._mp_primitives.Process is mp.Process

    def test_success_event_semantics_preserved(self, tmp_path):
        mgr = _make_manager("musa", tmp_path)
        # success_event starts clear, can be set/cleared (semantics hold).
        assert not mgr.success_event.is_set()
        mgr.success_event.set()
        assert mgr.success_event.is_set()
        mgr.success_event.clear()
        assert not mgr.success_event.is_set()
