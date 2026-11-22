"""Multiprocessing context selection per platform (M1.2-F2).

Single selection point for process context and IPC primitives.  The
spawn-safety core constraint: Queue/Lock/Event/Process **must** come from
the *same* ``BaseContext`` — mixing primitives across contexts (e.g. a
fork-context Queue with a spawn-context Process) deadlocks or corrupts.

Precedent in-repo: ``worker_util.py::_run_test_multiprocess`` already uses
``mp.get_context("spawn")`` with the comment "avoid inheriting the parent's
CUDA context…Spawn does fork+exec, giving each child a clean process".
This module generalises that fix to the three bare-mp call sites
(``nvidia.py``, ``opt_manager.py``, ``manager.py``).

Platform policy (``mp_method_by_platform``):
- ``cuda`` → ``"default"``: fall back to the global ``multiprocessing``
  module (bit-for-bit regression anchor; current production behaviour).
- ``musa`` → ``"spawn"``: MUSA refuses re-initialisation in forked
  subprocesses ("Cannot re-initialize MUSA in forked subprocess",
  README L99-101).  Spawn is **mandatory** and cannot be downgraded to
  fork via env var — no backdoor on a known-bad path.
- ``xpu`` → ``"spawn"``: same rationale as MUSA (defensive; M1.4).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from typing import Any

#: Env var that may *override* the per-platform method — except it can
#: never downgrade a spawn-mandatory platform (musa/xpu) to fork.
MP_METHOD_ENV = "KERNELAGENT_MP_METHOD"

#: Methods accepted by ``mp.get_context`` that we allow.
_ALLOWED_METHODS = frozenset({"default", "spawn", "spawnserver", "fork"})

#: Platforms where fork is a known-bad path (MUSA re-init error).
_SPAWN_MANDATORY_PLATFORMS = frozenset({"musa", "xpu"})

#: Default policy table (mirrors OrchestrationConfig.mp_method_by_platform).
DEFAULT_MP_METHOD_BY_PLATFORM: dict[str, str] = {
    "cuda": "default",
    "musa": "spawn",
    "xpu": "spawn",
}


@dataclass(frozen=True)
class CtxPrimitives:
    """IPC primitives bound to a single ``BaseContext``.

    All four factories (``Lock``/``Queue``/``Event``/``Process``) are
    bound methods of ``ctx`` so callers cannot accidentally mix contexts.
    """

    Lock: Any
    Queue: Any
    Event: Any
    Process: Any
    ctx: BaseContext
    method: str  # resolved method name ("default" | "spawn" | "spawnserver")


def _resolve_method(platform_name: str, cfg: Any | None) -> str:
    """Resolve the mp start method for ``platform_name``.

    Priority: explicit cfg table > env var > built-in default table.
    Env var can *tighten* (e.g. force spawn on cuda for debugging) but can
    **never** downgrade a spawn-mandatory platform to fork.
    """
    table = DEFAULT_MP_METHOD_BY_PLATFORM
    if cfg is not None:
        table = getattr(cfg, "mp_method_by_platform", table) or table
    method = table.get(platform_name, "default")

    env_method = os.environ.get(MP_METHOD_ENV)
    if env_method:
        env_method = env_method.strip().lower()
        if env_method not in _ALLOWED_METHODS:
            raise ValueError(
                f"{MP_METHOD_ENV}={env_method!r} not in {sorted(_ALLOWED_METHODS)}"
            )
        # No backdoor: refuse to downgrade a spawn-mandatory platform.
        if platform_name in _SPAWN_MANDATORY_PLATFORMS and env_method == "fork":
            raise ValueError(
                f"{MP_METHOD_ENV}=fork is forbidden on platform "
                f"{platform_name!r} (known-bad path: MUSA/XPU cannot "
                f"re-initialise in a forked subprocess)"
            )
        method = env_method

    if platform_name in _SPAWN_MANDATORY_PLATFORMS and method == "fork":
        # Config table itself tried to pin fork on a bad path.
        raise ValueError(
            f"mp_method 'fork' is forbidden on platform {platform_name!r}"
        )
    if method not in _ALLOWED_METHODS:
        raise ValueError(f"mp_method {method!r} not in {sorted(_ALLOWED_METHODS)}")
    return method


def mp_context_for(platform_name: str, cfg: Any | None = None) -> BaseContext:
    """Return the ``BaseContext`` for ``platform_name``.

    ``"default"`` returns the global default context (regression anchor —
    on Linux this is fork, matching current production behaviour for cuda).
    """
    method = _resolve_method(platform_name, cfg)
    if method == "default":
        return mp.get_context()  # global default (fork on Linux)
    return mp.get_context(method)


def primitives_for(platform_name: str, cfg: Any | None = None) -> CtxPrimitives:
    """Return IPC primitives all bound to one context for ``platform_name``.

    For ``"default"`` we bind the module-level ``mp`` factories so the
    cuda path is bit-for-bit identical to the pre-M1.2 code.
    """
    method = _resolve_method(platform_name, cfg)
    if method == "default":
        ctx = mp.get_context()
        return CtxPrimitives(
            Lock=mp.Lock,
            Queue=mp.Queue,
            Event=mp.Event,
            Process=mp.Process,
            ctx=ctx,
            method="default",
        )
    ctx = mp.get_context(method)
    return CtxPrimitives(
        Lock=ctx.Lock,
        Queue=ctx.Queue,
        Event=ctx.Event,
        Process=ctx.Process,
        ctx=ctx,
        method=method,
    )
