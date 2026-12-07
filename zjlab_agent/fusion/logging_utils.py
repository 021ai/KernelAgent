# Copyright (c) Meta Platforms, Inc. and affiliates.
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
import logging
import os
import re
from pathlib import Path

from ..artifacts.run_logging import run_logger

_CREDENTIAL_FIELDS = ("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
_KEY_LABELS = re.compile(r"AZURE_OPENAI_API_KEY|OPENAI_API_KEY")
_REDACTED = "<REDACTED_KEY>"


def redact(s: str) -> str:
    """Mask active provider credentials and the existing key labels."""
    values = (os.environ.get(name, "").strip() for name in _CREDENTIAL_FIELDS)
    secrets = {value for value in values if value and value != "your-api-key-here"}
    for secret in sorted(secrets, key=len, reverse=True):
        s = s.replace(secret, _REDACTED)
    return _KEY_LABELS.sub(_REDACTED, s)


def setup_file_logger(log_file: Path, name: str = "fuse") -> logging.Logger:
    return run_logger(
        name, log_file, file_format="%(asctime)s %(levelname)s %(message)s",
        rotation=(2_000_000, 3),
    )
