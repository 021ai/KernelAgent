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

"""Ordered search history with atomic JSON snapshots."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from zjlab_agent.artifacts.files import write_json_snapshot

from zjlab_agent.optimization.search.archive.models import ProgramEntry, ProgramMetrics
from zjlab_agent.optimization.search.archive.store import ProgramIndex


def _read_record(record: dict[str, Any]) -> ProgramEntry:
    timestamp = record.get("created_at")
    return ProgramEntry(
        program_id=record["program_id"],
        kernel_code=record["kernel_code"],
        metrics=ProgramMetrics(time_ms=record.get("metrics", {}).get("time_ms", float("inf"))),
        problem_id=record["problem_id"],
        parent_id=record.get("parent_id"),
        generation=record.get("generation", 0),
        ptx_hash=record.get("ptx_hash"),
        created_at=datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else datetime.now(),
    )


def _write_record(entry: ProgramEntry) -> dict[str, Any]:
    return {
        "program_id": entry.program_id,
        "kernel_code": entry.kernel_code,
        "metrics": {"time_ms": entry.metrics.time_ms},
        "problem_id": entry.problem_id,
        "parent_id": entry.parent_id,
        "generation": entry.generation,
        "ptx_hash": entry.ptx_hash,
        "created_at": entry.created_at.isoformat(),
    }


class JSONProgramDatabase(ProgramIndex):
    """Store one entry per ID and publish complete ordered snapshots."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        super().__init__({})
        self.load()

    @property
    def programs(self) -> dict[str, ProgramEntry]:
        return self.entries

    @programs.setter
    def programs(self, entries: dict[str, ProgramEntry]) -> None:
        self.entries = entries

    def save(self) -> None:
        target = self.path.resolve()
        snapshot = [_write_record(entry) for entry in self.programs.copy().values()]
        write_json_snapshot(target, {"programs": snapshot}, default=str)

    def load(self) -> None:
        try:
            with self.path.open(encoding="utf-8") as stream:
                records = json.load(stream).get("programs", [])
        except FileNotFoundError:
            return

        # Decode before mutating so malformed snapshots never apply a prefix.
        self.merge(_read_record(record) for record in records)
