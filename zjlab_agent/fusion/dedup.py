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
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def register_digest(
    shared_digests_dir: Path, sha256: str, worker_id: str, iter_index: int
) -> tuple[str, str | None]:
    """Publish a complete ownership record or read the existing worker's record."""
    shared_digests_dir.mkdir(parents=True, exist_ok=True)
    record = shared_digests_dir / f"{sha256}.json"
    payload = {"sha256": sha256, "owner_worker_id": worker_id, "iter": iter_index, "ts": time.time()}
    # Link a fully written record into the registry without replacing an owner.
    # Another worker can read the record as soon as it sees the directory entry.
    with TemporaryDirectory(prefix=".pending-", dir=shared_digests_dir) as directory:
        staged = Path(directory) / "record.json"
        staged.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.link(staged, record)
        except FileExistsError:
            pass
        else:
            return "unique", None
    try:
        owner = json.loads(record.read_text(encoding="utf-8")).get("owner_worker_id")
    except (OSError, ValueError, AttributeError):
        owner = None
    status = "duplicate_same_worker" if owner == worker_id else "duplicate_cross_worker"
    return status, owner
