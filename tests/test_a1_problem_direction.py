"""A1: the E1-6 problem files must declare their optimization direction.

The case-suite verifier derives ``contract.direction`` from the problem source
via ``declared_execution_direction``.  When the declaration is missing the
direction degrades to ``"unknown"``, which no longer matches the benchmark
contract's ``"forward"`` and makes the coverage gate reject every measured
suite score.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from triton_kernel_agent.experience.signature import declared_execution_direction

PROBLEMS = Path(__file__).resolve().parents[1] / "governance" / "e1_6_problems"


@pytest.mark.parametrize("name", ["matmul.py", "reduction.py", "elementwise.py"])
def test_e1_6_problem_declares_forward_direction(name):
    source = (PROBLEMS / name).read_text(encoding="utf-8")
    assert declared_execution_direction(source) == "forward"


def test_declaration_is_ignored_when_absent():
    assert declared_execution_direction("def forward(x):\n    return x\n") is None


def test_declaration_accepts_single_quotes():
    assert declared_execution_direction(
        "KERNELAGENT_OPTIMIZATION_TARGET = 'backward'\n"
    ) == "backward"


def test_declaration_must_be_a_whole_line():
    # A trailing comment or an indented assignment is not a declaration.
    assert declared_execution_direction(
        "    KERNELAGENT_OPTIMIZATION_TARGET = 'forward'\n"
    ) is None