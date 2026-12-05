"""E1-6 baseline problem, family ``index_select`` (KernelBench-style contract).

Task
----
Row gather: ``y[i] = x[idx[i]]`` for ``i`` in ``[0, NUM_INDICES)``.

Scope
-----
The index vector is a *permutation prefix*, so every index is unique.  A
duplicate index would make the output well defined but the memory traffic
pattern degenerate, and it would also make the reference and the candidate
read the same row twice, which hides a coalescing bug instead of exposing it.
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
KERNELAGENT_OPERATOR_FAMILY = "index_select"

ROWS = 1024
HIDDEN = 2048
NUM_INDICES = 512


def index_select_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Reference: gather rows of ``x`` by ``idx``."""
    return torch.index_select(x, 0, idx)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return index_select_rows(x, idx)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    x = torch.randn(ROWS, HIDDEN, dtype=torch.float32)
    idx = torch.randperm(ROWS)[:NUM_INDICES].to(torch.int64)
    return [x, idx]