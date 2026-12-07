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

"""Stage candidates and correctness tests in the worker workspace."""

import re
from pathlib import Path

from ..artifacts.bundles import write_bundle_files
from ..artifacts.runtime_sources import stage_case_runtime
from zjlab_agent.targets.backends import KernelBundle, extract_kernel_bundle


# ``torch.musa`` is a backend attribute created by ``import torch_musa``; it is
# not an importable submodule, so ``import torch.musa`` / ``from torch.musa``
# raise ModuleNotFoundError in generated tests. Normalize those statements to the
# importable ``torch_musa`` package so the test also runs when executed directly.
_MUSA_IMPORT_PATTERNS = (
    (re.compile(r"^([ \t]*)import[ \t]+torch\.musa[ \t]*$", re.MULTILINE),
     r"\1import torch_musa"),
    (re.compile(r"^([ \t]*)import[ \t]+torch\.musa[ \t]+as[ \t]+([A-Za-z_]\w*)", re.MULTILINE),
     r"\1import torch_musa as \2"),
    (re.compile(r"^([ \t]*)from[ \t]+torch\.musa[ \t]+import[ \t]+", re.MULTILINE),
     r"\1from torch_musa import "),
)


def normalize_musa_imports(source: str) -> str:
    """Rewrite the invalid ``import torch.musa`` form to ``import torch_musa``."""
    for pattern, replacement in _MUSA_IMPORT_PATTERNS:
        source = pattern.sub(replacement, source)
    return source


def ensure_case_suite_import(source: str) -> str:
    """Guarantee ``kernel_case_suite`` is imported by every test file.

    The module installs the benchmark tolerance pin on import, which forces the
    comparison of a generated test onto the same standard as the explicit case
    suite and the bridge evaluation. MUSA runs already import it through
    ``run_guarded_test``; a directly launched test script needs the import so
    that a test hardcoding its own rtol/atol cannot judge the kernel by a
    different standard.
    """
    if "kernel_case_suite" in source:
        return source
    return "import kernel_case_suite  # install benchmark tolerance pin\n" + source


def write_candidate(
    kernel_file: Path, candidate: str | KernelBundle, *, native: bool
) -> None:
    if native and isinstance(candidate, str):
        bundle = extract_kernel_bundle(candidate)
        if bundle is not None:
            candidate = bundle

    if isinstance(candidate, KernelBundle):
        write_bundle_files(candidate, kernel_file.parent)
    else:
        kernel_file.write_text(candidate, encoding="utf-8")


def write_tests(workdir: Path, tests: list[str], *, native: bool) -> list[Path]:
    from .. import case_suite

    stage_case_runtime(
        workdir,
        include_example_check=any("from kernel_example_check import " in source for source in tests),
    )
    explicit_tests = []
    other_tests = []
    for index, source in enumerate(tests):
        name = f"test_extra_{index}_kernel.py" if index else "test_kernel.py"
        path = workdir / name
        if native:
            source = normalize_musa_imports(source)
        source = ensure_case_suite_import(source)
        path.write_text(source)
        paths = explicit_tests if case_suite.SUITE_MARKER in source else other_tests
        paths.append(path)
    return explicit_tests + other_tests
