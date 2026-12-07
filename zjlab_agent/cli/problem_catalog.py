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

"""Discover KernelBench inputs for the operator interfaces."""

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from zjlab_agent.artifacts.files import read_optional_source


def python_problems(level: Path) -> Iterator[Path]:
    if level.is_dir():
        yield from sorted(level.glob("*.py"))


def _kernelbench_entries(
    root: Path, levels: Iterable[str] | None = None,
) -> Iterator[tuple[str, Path]]:
    if levels is None:
        levels = (
            path.name for path in sorted(root.glob("level*")) if path.name.lower() != "level4"
        )
    for level in levels:
        for path in python_problems(root / level):
            yield level, path


def named_kernelbench_problems(
    root: Path, levels: Iterable[str], labels: Mapping[str, str],
) -> dict[str, Path]:
    choices: dict[str, Path] = {}
    for level, path in _kernelbench_entries(root, levels):
        label = f"{labels.get(level, level.title())} · {path.stem}"
        if label in choices:
            label = f"{label} ({path.name})"
        choices[label] = path
    return choices


def discover_kernelbench(roots: Iterable[Path]) -> list[tuple[str, str]]:
    """Keep the first label for each resolved path, in root and file order."""
    choices: dict[str, str] = {}
    for root in roots:
        for level, problem in _kernelbench_entries(root):
            path = str(problem.resolve())
            choices.setdefault(path, f"{level}/{problem.name}")
    return [(label, path) for path, label in choices.items()]


def working_directory_roots(cwd: Path) -> tuple[Path, ...]:
    location = Path("KernelBench") / "KernelBench"
    return cwd / "external" / location, cwd / location, cwd.parent / location


def optimization_examples(root: Path) -> list[tuple[str, Path]]:
    """Index the bundled optimization examples by their dropdown labels."""
    examples = []
    for directory in sorted(root.glob("optimize_*")):
        if directory.is_dir() and all((directory / name).exists() for name in ("input.py", "test.py")):
            title = directory.name.split("_", 2)[-1].replace("_", " ").title()
            examples.append((f"Example: {title}", directory))
    return examples


def example_sources(directory: Path | None) -> tuple[str, str]:
    if directory is None:
        return "", ""
    return read_optional_source(directory / "input.py"), read_optional_source(directory / "test.py")
