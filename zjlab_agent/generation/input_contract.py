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

"""Reference inputs for generated correctness tests."""

import ast
import re


def _parse_reference_problem(problem_description: str):
    """Parse the final Describe2 produced for this request, if present."""
    headings = list(re.finditer(r"(?m)^## Describe2[^\n]*\n", problem_description))
    source = problem_description[headings[-1].end():] if headings else problem_description
    if headings:
        source = re.split(r"(?m)^##\s+", source, maxsplit=1)[0].strip()
        fenced = re.fullmatch(r"```(?:python)?\s*\n([\s\S]*?)\n```", source)
        if fenced:
            source = fenced.group(1)
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def _input_factory_contract(tree: ast.Module, name: str) -> dict[str, str]:

    """Capture a factory and its top-level helpers/constants, not just its body."""
    definitions: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for child in ast.walk(target):
                    if isinstance(child, ast.Name):
                        definitions[child.id] = node
    if name not in definitions:
        return {}
    selected = {name}
    pending = [name]
    while pending:
        for child in ast.walk(definitions[pending.pop()]):
            if (isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
                    and child.id in definitions and child.id not in selected):
                selected.add(child.id)
                pending.append(child.id)
    return {
        item: ast.dump(definitions[item], include_attributes=False)
        for item in selected
    }


def validate_generated_test_input_contract(
    problem_description: str, test_code: str
) -> None:
    """Ensure a standalone generated test reuses the exact input factories."""
    reference_tree = _parse_reference_problem(problem_description)
    if reference_tree is None:
        return
    reference_functions = {
        node.name: node
        for node in reference_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in ("get_inputs", "get_init_inputs")
    }
    if not reference_functions:
        return
    try:
        test_tree = ast.parse(test_code)
    except SyntaxError as exc:
        raise ValueError(
            f"Generated correctness test is not valid Python: {exc}"
        ) from exc
    test_functions = {
        node.name: node
        for node in test_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    calls = {
        node.func.id
        for node in ast.walk(test_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    errors = []
    for name, reference_node in reference_functions.items():
        test_node = test_functions.get(name)
        if test_node is None:
            errors.append(f"{name}() definition")
        elif (_input_factory_contract(test_tree, name)
              != _input_factory_contract(reference_tree, name)):
            errors.append(f"exact {name}() definition")
        if name not in calls:
            errors.append(f"{name}() call")
    if errors:
        raise ValueError(
            "Generated correctness test does not reuse the problem input contract; missing or changed "
            + ", ".join(errors)
        )
