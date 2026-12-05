"""E1-6 baseline problem, family ``topk`` (KernelBench-style contract).

Task
----
Per-row top-K selection along the last axis: for each of ``ROWS`` rows of
``COLS`` values, return the ``K`` largest values in descending order.

Scope
-----
Only the *values* are returned, not the indices.  Returning a tuple would
break the single-tensor contract the case-suite benchmark expects, and the
index tie-break order is implementation-defined, so comparing indices would
reject a correct kernel for an arbitrary reason.
"""

import torch

# Explicit optimization target: the case-suite verifier and the benchmark
# contract must agree on the direction, otherwise the coverage gate rejects
# every measured suite score.
KERNELAGENT_OPTIMIZATION_TARGET = "forward"

# Explicit operator family: the keyword scan in ``_semantic_type`` is a
# first-match over the reference body, so a family whose reference calls
# ``torch.matmul``/``softmax`` internally would be misclassified and the
# family-coverage gate would under-count distinct operators.
KERNELAGENT_OPERATOR_FAMILY = "topk"

ROWS = 1024
COLS = 4096
K = 64


def topk_values(x: torch.Tensor) -> torch.Tensor:
    """Reference: the ``K`` largest values per row, descending."""
    return torch.topk(x, K, dim=-1).values


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return topk_values(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(ROWS, COLS, dtype=torch.float32)]