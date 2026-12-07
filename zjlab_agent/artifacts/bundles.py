# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0

"""Normalize and parse generated kernel source bundles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from zjlab_agent.targets.backends import KernelBackendConfig


_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n|(?<=[.!?]))[ \t]*(?:#{1,6}[ \t]+)?(?:\*{1,2})?"
    r"FILE[ \t]*:[ \t]*([^\r\n]+?)(?:\*{1,2})?[ \t]*\r?\n"
    r"[ \t]*```[^\r\n]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n)```FILE\s*:?[ \t]*([^\r\n]+)\s*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_MARKDOWN_HEADING_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*#{1,6}[ \t]+[`*_'\"]*"
    r"([A-Za-z0-9_.-]+\.(?:py|cpp|mu))[`*_'\"]*[ \t]*\r?\n"
    r"[ \t]*```[^\r\n]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_FENCE_FILENAME_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*```[^\r\n]*?"
    r"(?:filename|file)[ \t]*[:=][ \t]*[`'\"]?"
    r"([A-Za-z0-9_.-]+\.(?:py|cpp|mu))[`'\"]?[^\r\n]*\r?\n"
    r"(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_COMMENT_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*```[^\r\n]*\r?\n[ \t]*"
    r"(?:\#|//)[ \t]*FILE[ \t]*:[ \t]*([^\r\n]+)\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
# Some models open the fence first and put a bare `FILE: name` marker on the
# first line inside it, instead of the documented `FILE: name` + fence order.
# Accept that ordering too; the comment prefix is optional here.
#
# The negative lookahead is essential: without it this pattern also matches the
# *closing* fence of the previous file followed by the next `FILE: name` line
# and that file's *opening* fence, yielding an empty body. Because
# extract_kernel_bundle merges matches into a dict, those empty matches would
# overwrite the correct bodies produced by _FILE_BLOCK_RE and silently reduce
# every non-first file to a blank placeholder.
_FENCE_THEN_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*```[^\r\n]*\r?\n[ \t]*"
    r"(?:\#|//)?[ \t]*FILE[ \t]*:[ \t]*([^\r\n]+?)[ \t]*\r?\n"
    r"(?![ \t]*```)(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

MUSA_SOURCE_FILES = ("kernel.py", "binding.cpp", "kernel.mu", "setup.py")
_CANONICAL_MUSA_FILENAMES = {name.lower(): name for name in MUSA_SOURCE_FILES}
_MUSA_FILENAME_IN_LABEL = re.compile(
    r"(?:^|[^A-Za-z0-9_.-])("
    + "|".join(re.escape(name) for name in MUSA_SOURCE_FILES)
    + r")(?:$|[^A-Za-z0-9_.-])",
    re.IGNORECASE,
)


def _normalize_generated_filename(raw_name: str) -> str:
    """Normalize harmless Markdown decoration around a generated filename."""

    name = raw_name.strip()
    name = re.sub(r"^(?:filename|file)[ \t]*[:=][ \t]*", "", name, flags=re.I)
    name = name.strip(" \t`*_'\"")
    name = name.removeprefix("./")
    # Never turn a path into a harmless canonical basename during normalization.
    if "/" in name or "\\" in name or name == "..":
        return name

    # Models sometimes append a short explanation after the filename. Prefer a
    # known MUSA bundle filename when one is present instead of treating the
    # explanation as part of the artifact path.
    known = _MUSA_FILENAME_IN_LABEL.search(name)
    if known:
        return _CANONICAL_MUSA_FILENAMES[known.group(1).lower()]
    return name


@dataclass(frozen=True)
class KernelBundle:
    """A validated collection of generated kernel source files."""

    files: Mapping[str, str]

    def __post_init__(self) -> None:
        normalized: dict[str, str] = {}
        for raw_name, content in self.files.items():
            name = raw_name.strip().replace("\\", "/")
            if not name or name.startswith("/") or ".." in name.split("/"):
                raise ValueError(f"Unsafe kernel artifact path: {raw_name!r}")
            if "/" in name:
                raise ValueError(
                    f"Kernel artifacts must be top-level files: {raw_name!r}"
                )
            normalized[name] = content.rstrip() + "\n"
        object.__setattr__(self, "files", normalized)

    def require(self, backend: KernelBackendConfig) -> None:
        missing = [name for name in backend.required_files if name not in self.files]
        if missing:
            raise ValueError(
                f"{backend.display_name} response is missing required files: "
                f"{', '.join(missing)}"
            )

    def render_for_prompt(self) -> str:
        return "\n".join(
            f"FILE: {name}\n```\n{content.rstrip()}\n```"
            for name, content in self.files.items()
        )


_FILE_LAYOUTS = (
    _FILE_BLOCK_RE,
    _FENCED_FILE_BLOCK_RE,
    _MARKDOWN_HEADING_FILE_BLOCK_RE,
    _FENCE_FILENAME_BLOCK_RE,
    _COMMENT_FILE_BLOCK_RE,
    _FENCE_THEN_FILE_BLOCK_RE,
)


def extract_kernel_bundle(response_text: str) -> KernelBundle | None:
    """Read supported file-block layouts in their established priority order."""
    files = {}
    for layout in _FILE_LAYOUTS:
        for match in layout.finditer(response_text or ""):
            name, body = match.groups()
            files[_normalize_generated_filename(name)] = body.strip()
    return KernelBundle(files) if files else None


def write_bundle_files(bundle: KernelBundle, directory: Path) -> dict[str, Path]:
    """Materialize the bundle's validated top-level filenames."""
    written = {}
    for name, contents in bundle.files.items():
        path = directory / name
        path.write_text(contents, encoding="utf-8")
        written[name] = path
    return written
