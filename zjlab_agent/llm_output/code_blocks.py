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

"""Select code from text responses produced by a model."""

import re
from logging import Logger


_CODE_LINE_PREFIXES = ("import ", "from ", "def ", "class ", "@", '"""', "'''")


def select_code_block(
    response_text: str,
    language: str,
    *,
    prefer_kernel_function: bool = False,
    logger: Logger | None = None,
) -> str | None:
    """Extract the same code for initial candidates and verification repairs."""
    if not response_text:
        return None
    language_pattern = rf"```{language}\s*\n(.*?)```"
    blocks = re.findall(language_pattern, response_text, re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", response_text, re.DOTALL)

    if not blocks:
        plain_text = response_text.strip()
        if any(
            line.strip().startswith(_CODE_LINE_PREFIXES)
            for line in plain_text.split("\n")
        ):
            return plain_text
        if logger is not None:
            logger.warning("No code block found in LLM response")
        return None

    if not prefer_kernel_function or len(blocks) == 1:
        return blocks[0].strip()

    entrypoint = next(
        (block for block in blocks if re.search(r"\bdef\s+kernel_function\b", block)),
        None,
    )
    if entrypoint is not None:
        return entrypoint.strip()
    return max(blocks, key=len).strip()
