#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Translate generation and fusion execution into the router result contract."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from zjlab_agent.targets.backends import KernelBackendConfig
from zjlab_agent.targets.devices import PlatformConfig


class _GenerationAgent(Protocol):
    def cleanup(self) -> None:
        ...


_Agent = TypeVar("_Agent", bound=_GenerationAgent)


@contextmanager
def generation_session(
    factory: Callable[..., _Agent],
    platform: PlatformConfig,
    backend: KernelBackendConfig,
    *,
    no_cusolver: bool,
    test_timeout_s: int,
    **options: Any,
) -> Iterator[_Agent]:
    """Release a successfully constructed agent for either fusion generation path."""
    agent = factory(
        **options,
        target_platform=platform,
        kernel_backend=backend.name,
        no_cusolver=no_cusolver,
        test_timeout_s=test_timeout_s,
    )
    try:
        yield agent
    finally:
        with suppress(Exception):
            agent.cleanup()


@dataclass
class RouteResult:
    route: str
    success: bool
    details: dict[str, Any]
    kernel_code: Any = None


def run_route(
    route: str, stage: str, action: Callable[[], dict[str, Any]]
) -> dict[str, Any] | RouteResult:
    try:
        return action()
    except BaseException as error:
        return RouteResult(route, False, {
            "stage": stage, "error": str(error), "exception": type(error).__name__,
        })


def generation_result(payload: dict[str, Any] | RouteResult) -> RouteResult:
    if isinstance(payload, RouteResult):
        return payload
    details = {"session_dir": payload.get("session_dir")}
    if payload.get("success"):
        details = {"worker_id": payload.get("worker_id"), "rounds": payload.get("rounds"), **details}
        return RouteResult("kernelagent", True, details, payload.get("kernel_code"))
    return RouteResult("kernelagent", False, {"message": payload.get("message"), **details})


def pipeline_result(payload: dict[str, Any] | RouteResult, *, verify: bool) -> RouteResult:
    if isinstance(payload, RouteResult):
        return payload
    composition = payload.get("composition") or {}
    passed = bool(composition.get("verify_passed", not verify))
    source = None
    with suppress(Exception):
        artifact = composition.get("composed_path")
        if artifact:
            path = Path(artifact)
            if path.is_file():
                source = path.read_text(encoding="utf-8")
    return RouteResult("fuser", passed, payload, source)
