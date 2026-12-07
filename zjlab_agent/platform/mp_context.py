"""Resolve multiprocessing and IPC factories for each target platform."""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from typing import Any

MP_METHOD_ENV = "KERNELAGENT_MP_METHOD"
_ALLOWED_METHODS = frozenset({"default", "spawn", "forkserver", "fork"})
_SPAWN_ONLY_PLATFORMS = frozenset({"musa", "xpu"})

DEFAULT_MP_METHOD_BY_PLATFORM: dict[str, str] = {
    "cuda": "default",
    "musa": "spawn",
    "xpu": "spawn",
}


@dataclass(frozen=True)
class CtxPrimitives:
    """Factories that share a multiprocessing context."""

    Lock: Any
    Queue: Any
    Event: Any
    Process: Any
    ctx: BaseContext
    method: str


def start_method_error(platform_name: str, method: Any) -> str | None:
    """Validate the method against the portable platform policy."""
    if not isinstance(method, str) or method not in _ALLOWED_METHODS:
        return f"{method!r} not in {sorted(_ALLOWED_METHODS)}"
    if platform_name in _SPAWN_ONLY_PLATFORMS and method != "spawn":
        return f"{method!r} is forbidden on platform {platform_name!r}; use 'spawn'"
    return None


def _resolve_method(platform_name: str, cfg: Any | None) -> str:
    configured = getattr(cfg, "mp_method_by_platform", None) or {}
    platform_default = DEFAULT_MP_METHOD_BY_PLATFORM.get(platform_name, "default")
    method = configured.get(platform_name, platform_default)
    override = os.environ.get(MP_METHOD_ENV)
    if override:
        method = override.strip().lower()

    error = start_method_error(platform_name, method)
    if error:
        source = MP_METHOD_ENV if override else "mp_method_by_platform"
        raise ValueError(f"{source}: {error}")
    return method


def _runtime_context(method: str) -> BaseContext:
    if method == "default":
        return mp.get_context()
    supported = mp.get_all_start_methods()
    if method not in supported:
        raise ValueError(f"Start method {method!r} is unavailable on this host: {supported}")
    return mp.get_context(method)


def mp_context_for(platform_name: str, cfg: Any | None = None) -> BaseContext:
    """Return the multiprocessing context for the target platform."""
    return _runtime_context(_resolve_method(platform_name, cfg))


def primitives_for(platform_name: str, cfg: Any | None = None) -> CtxPrimitives:
    """Use one context and preserve the global factories for the CUDA default."""
    method = _resolve_method(platform_name, cfg)
    ctx = _runtime_context(method)
    factories = mp if method == "default" else ctx
    return CtxPrimitives(
        Lock=factories.Lock,
        Queue=factories.Queue,
        Event=factories.Event,
        Process=factories.Process,
        ctx=ctx,
        method=method,
    )
