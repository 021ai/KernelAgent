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
"""Prepare a run workspace for fusion entry points."""

from __future__ import annotations

import os
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


class PathSafetyError(Exception):
    pass


def resolve_problem_file(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise PathSafetyError(f"problem path must be absolute: {path}")
    try:
        candidate = path.resolve()
        mode = candidate.stat().st_mode
    except FileNotFoundError as error:
        raise PathSafetyError(f"problem path does not exist: {path}") from error
    if stat.S_ISREG(mode):
        return candidate
    raise PathSafetyError(f"problem path must be a regular file: {path}")


@dataclass(frozen=True)
class RunWorkspace:
    run_id: str
    run_dir: Path
    workers: Path
    orchestrator: Path


def prepare_run_workspace(base: Path, *, create_parents: bool = False) -> RunWorkspace:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"run_{stamp}_{uuid.uuid4().hex[:8]}"
    base.mkdir(parents=create_parents, exist_ok=True)
    directory = base / run_id
    workspace = RunWorkspace(run_id, directory, directory / "workers", directory / "orchestrator")
    directory.mkdir()
    workspace.orchestrator.mkdir()
    workspace.workers.mkdir()
    (directory / "shared" / "digests").mkdir(parents=True)
    return workspace


@dataclass(frozen=True)
class WorkerWorkspace:
    root: Path
    input: Path
    prompts: Path
    responses: Path
    artifacts: Path
    runs: Path
    logs: Path

    @property
    def latest_artifacts(self) -> Path:
        return self.artifacts / "latest"


def prepare_worker_workspace(root: Path) -> WorkerWorkspace:
    paths = {
        name: root / name
        for name in ("input", "prompts", "responses", "artifacts", "runs", "logs")
    }
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    workspace = WorkerWorkspace(root, **paths)
    workspace.latest_artifacts.mkdir(exist_ok=True)
    return workspace


def load_local_environment() -> None:
    """Load the fusion CLI's local environment without replacing existing values."""
    try:
        for raw in (Path.cwd() / ".env").read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not separator or not key:
                continue
            if len(value) > 1 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except Exception:
        return
