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

"""Bounded test output and classification for candidate refinement."""

from dataclasses import dataclass


_ERROR_CLIP_CHARS = 16000


def _clip_error_text(text: str, max_chars: int = _ERROR_CLIP_CHARS) -> str:
    if not text or len(text) <= max_chars:
        return text or ""
    head = max_chars // 2
    tail = max_chars - head
    return (
        f"{text[:head]}\n\n... [{len(text) - max_chars} chars elided] ...\n\n"
        f"{text[-tail:]}"
    )


@dataclass(frozen=True)
class RefinementFeedback:
    stdout: str
    stderr: str

    def primary_output(self) -> str:
        return self.stderr if self.stderr.strip() else self.stdout

    def bounded_output(self) -> dict[str, str]:
        return {
            "stdout": _clip_error_text(self.stdout),
            "stderr": _clip_error_text(self.stderr),
        }

    def optimization_error(self) -> dict[str, str]:
        output = self.primary_output()
        compilation = any(marker in output for marker in ("CompilationError", "SyntaxError"))
        return {**self.bounded_output(), "error_type": "compilation" if compilation else "runtime"}
