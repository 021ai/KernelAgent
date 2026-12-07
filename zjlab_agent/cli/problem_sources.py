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
"""Prepare console problem sources from a file selection or a description."""

import time
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

from zjlab_agent.artifacts.files import read_source_preview
from zjlab_agent.llm_output.composition_code import extract_single_python_file


_PYTHON_MARKERS = ("class Model", "def get_inputs", "import torch")


def store_problem_source(code: str) -> Path:
    directory = Path.cwd() / ".fuse" / "custom_problems"
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"problem_{int(time.time() * 1000)}"
    try:
        handle = (directory / f"{stem}.py").open("x", encoding="utf-8")
    except FileExistsError:
        handle = NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=f"{stem}_",
            suffix=".py", delete=False,
        )
    path = Path(handle.name)
    try:
        with handle:
            handle.write(code)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _synthesize_python(description: str, model_name: str) -> str:
    from utils.providers.models import get_model_provider

    prompt = (
        "You are given a natural language description of a PyTorch problem.\n"
        "Produce ONE KernelBench-style problem file as a single ```python block that contains:\n"
        "- a Model(nn.Module) implementing the described computation in forward(x, ...),\n"
        "- get_inputs() returning a list of input tensors with concrete shapes,\n"
        "- get_init_inputs() returning constructor args for Model(...) if needed.\n"
        "Constraints:\n"
        "- Use only torch and torch.nn / torch.nn.functional.\n"
        "- Ensure shapes are consistent and moderate in size to run quickly on a single GPU.\n"
        "- Do not include training logic; inference path only.\n"
        "- No file I/O or network.\n\n"
        f"Problem description:\n{description}\n\n"
        "Return only the single Python file in a code fence."
    )
    reply = get_model_provider(model_name).get_response(
        model_name, [{"role": "user", "content": prompt}], max_tokens=6000,
    )
    return extract_single_python_file(reply.content or "").code


def prepare_pipeline_problem(description: str, model_name: str) -> Path:
    text = description.strip()
    if not text:
        raise ValueError("Empty problem description")

    if any(marker in text for marker in _PYTHON_MARKERS):
        try:
            code = extract_single_python_file(text).code
        except Exception:
            code = text
    else:
        code = _synthesize_python(text, model_name)
    return store_problem_source(code)


def read_problem_descriptor(
    paths: Mapping[str, Path], selection: str | None,
) -> str | None:
    if not selection:
        return None
    path = paths.get(selection)
    if path is None or not path.exists():
        return f"# Unable to load descriptor for {selection}\n\nMissing file: {path}"
    preview = read_source_preview(path)
    if isinstance(preview, OSError):
        return f"# Error loading {selection}\n\n{preview}"
    return preview
