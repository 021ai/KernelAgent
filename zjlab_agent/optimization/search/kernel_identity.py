# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Preserve compiled kernel identities from benchmark cache to search ranking."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from zjlab_agent.optimization.search.archive.models import ProgramEntry, program_runtime

_BLOCK_COMMENTS = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENTS = re.compile(r"//[^\n]*")
_REGISTER = re.compile(r"%(rd|rs|fd|r|f|p)(\d+)\b")
_LABEL = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")
_HORIZONTAL_SPACE = re.compile(r"[ \t]+")
_DROP_DIRECTIVE_PREFIXES = (
    ".version",
    ".target",
    ".address_size",
    ".loc",
    ".file",
    ".section .debug",
)



def _canonical_names(body: str) -> str:
    groups: dict[str, dict[str, int]] = defaultdict(dict)

    def _intern(group: str, name: str) -> int:
        ids = groups[group]
        return ids.setdefault(name, len(ids))

    def _register(match: re.Match[str]) -> str:
        family, number = match.groups()
        return f"%{family}{_intern(family, number)}"

    def _label(match: re.Match[str]) -> str:
        return f"$L{_intern('label', match[0])}"

    return _LABEL.sub(_label, _REGISTER.sub(_register, body))


def normalize_ptx(ptx: str) -> str:
    """Canonicalize PTX text for the existing compiled-kernel digest."""
    source = _LINE_COMMENTS.sub("", _BLOCK_COMMENTS.sub("", ptx))
    lines = (line.strip() for line in source.splitlines())
    body = "\n".join(
        line for line in lines if line and not line.startswith(_DROP_DIRECTIVE_PREFIXES)
    )
    return _HORIZONTAL_SPACE.sub(" ", _canonical_names(body))


def ptx_hash_from_cache(cache_dir: Path) -> str | None:
    """Hash the compiled functions in cache-relative path order."""
    if not cache_dir.exists():
        return None
    paths = sorted(
        cache_dir.rglob("*.ptx"),
        key=lambda path: path.relative_to(cache_dir).as_posix(),
    )
    if not paths:
        return None

    digest = hashlib.sha256()
    for path in paths:
        try:
            normalized = normalize_ptx(path.read_text(errors="replace"))
        except OSError:
            continue
        # Cache bucket paths only determine order. The digest uses filenames.
        digest.update(f"{path.name}\0{normalized}\0".encode("utf-8"))
    return digest.hexdigest()


def fastest_by_ptx(entries: Iterable[ProgramEntry]) -> list[ProgramEntry]:
    """Keep the fastest known identities and retain every entry with an unknown identity."""
    known: dict[str, ProgramEntry] = {}
    unknown: list[ProgramEntry] = []
    for entry in entries:
        fingerprint = entry.ptx_hash
        if fingerprint is None:
            unknown.append(entry)
        else:
            previous = known.get(fingerprint)
            if previous is None or program_runtime(entry) < program_runtime(previous):
                known[fingerprint] = entry
    return [*known.values(), *unknown]
