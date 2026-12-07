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

"""Read and fingerprint the fenced Python returned by composition models."""

import ast
import hashlib
import re
from dataclasses import dataclass

_CODE_FENCE = re.compile(
    r"^```[ \t]*(\w+)?[ \t]*\n([\s\S]*?)^```[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
_LINE_BREAKS = re.compile(r"\r\n?")


def canonicalize_code(source: str) -> str:
    """Normalize line endings, trailing horizontal whitespace and outer blank lines."""
    joined = "\n".join(
        line.rstrip(" \t") for line in _LINE_BREAKS.sub("\n", source).split("\n")
    ).strip("\n")
    return f"{joined}\n" if joined else ""


@dataclass(frozen=True)
class ExtractedCode:
    code: str
    lang_tag: str


def extract_single_python_file(output_text: str) -> ExtractedCode:
    """Parse the last Python fence, falling back to the last complete fence."""
    last_fence = last_python = None
    for fence in _CODE_FENCE.finditer(_LINE_BREAKS.sub("\n", output_text)):
        last_fence = fence
        if fence.group(1) and fence.group(1).lower() == "python":
            last_python = fence

    selected = last_python or last_fence
    if selected is None:
        raise ValueError("no fenced code block found in output")
    tag, body = selected.groups()
    code = canonicalize_code(body)
    try:
        ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"extracted code has syntax error: {exc}")
    return ExtractedCode(code=code, lang_tag=(tag or "python").lower())


def sha256_of_code(code: str) -> str:
    return hashlib.sha256(canonicalize_code(code).encode("utf-8")).hexdigest()
