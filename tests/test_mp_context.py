"""M1.2-T1: mp_context — musa forces spawn, primitives share one context."""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triton_kernel_agent.platform.mp_context import (  # noqa: E402
    MP_METHOD_ENV,
    mp_context_for,
    primitives_for,
)


class TestMusaForcesSpawn:
    def test_musa_primitives_shared_ctx(self):
        p = primitives_for("musa")
        assert p.method == "spawn"
        # All four factories bound to the *same* spawn context.  Queue/Lock/
        # Event are ctx bound methods; Process is the ctx's Process class.
        assert p.ctx == mp.get_context("spawn")
        assert p.Queue.__self__ is p.ctx  # type: ignore[attr-defined]
        assert p.Lock.__self__ is p.ctx  # type: ignore[attr-defined]
        assert p.Event.__self__ is p.ctx  # type: ignore[attr-defined]
        assert p.Process is p.ctx.Process

    def test_xpu_primitives_shared_ctx(self):
        p = primitives_for("xpu")
        assert p.method == "spawn"
        assert p.ctx == mp.get_context("spawn")
        assert p.Process is p.ctx.Process

    def test_cuda_default_is_global(self):
        # Regression anchor: cuda keeps the global default context.
        p = primitives_for("cuda")
        assert p.method == "default"
        assert p.ctx == mp.get_context()
        # Module-level factories (bit-for-bit pre-M1.2 behaviour).
        assert p.Queue is mp.Queue
        assert p.Lock is mp.Lock
        assert p.Event is mp.Event
        assert p.Process is mp.Process

    def test_musa_context_for_is_spawn(self):
        assert mp_context_for("musa") == mp.get_context("spawn")
        assert mp_context_for("cuda") == mp.get_context()


class TestForkBackdoorClosed:
    def test_fork_env_on_musa_raises(self, monkeypatch):
        monkeypatch.setenv(MP_METHOD_ENV, "fork")
        with pytest.raises(ValueError, match="forbidden"):
            primitives_for("musa")

    def test_fork_env_on_xpu_raises(self, monkeypatch):
        monkeypatch.setenv(MP_METHOD_ENV, "fork")
        with pytest.raises(ValueError, match="forbidden"):
            primitives_for("xpu")

    def test_spawn_env_on_cuda_allowed(self, monkeypatch):
        # Env may *tighten* cuda to spawn (debugging), never loosen musa.
        monkeypatch.setenv(MP_METHOD_ENV, "spawn")
        p = primitives_for("cuda")
        assert p.method == "spawn"

    def test_bad_env_value_raises(self, monkeypatch):
        monkeypatch.setenv(MP_METHOD_ENV, "not_a_method")
        with pytest.raises(ValueError, match="not in"):
            primitives_for("cuda")

    @pytest.mark.parametrize("method", ["default", "forkserver"])
    def test_spawn_only_platforms_reject_other_contexts(self, monkeypatch, method):
        monkeypatch.setenv(MP_METHOD_ENV, method)
        with pytest.raises(ValueError, match="forbidden"):
            primitives_for("xpu")

    def test_forkserver_uses_available_host_context(self, monkeypatch):
        monkeypatch.setenv(MP_METHOD_ENV, "forkserver")
        if "forkserver" in mp.get_all_start_methods():
            assert mp_context_for("cuda").get_start_method() == "forkserver"
        else:
            with pytest.raises(ValueError, match="unavailable on this host"):
                mp_context_for("cuda")
