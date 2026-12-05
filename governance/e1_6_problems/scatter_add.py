"""E1-6 baseline problem, family ``scatter_add`` (KernelBench-style contract).

Task
----
Row scatter-add into a zero-initialised buffer:
``out[idx[i]] += src[i]`` for ``i`` in ``[0, ROWS)``.

Scope
-----
The index vector is a permutation, so every destination row is written by
exactly one source row.  That keeps the result bit-stable: with duplicate
destinations the float addition order is implementation-defined and the
reference would disagree with a correct kernel for a reason that has nothing
to do with the kernel.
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
KERNELAGENT_OPERATOR_FAMILY = "scatter_add"

ROWS = 1024
HIDDEN = 2048


def scatter_add_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Reference: scatter-add rows of ``src`` into a zero buffer by ``idx``."""
    out = torch.zeros(ROWS, HIDDEN, dtype=src.dtype)
    out.scatter_add_(0, idx, src)
    return out


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return scatter_add_rows(src, idx)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    src = torch.randn(ROWS, HIDDEN, dtype=torch.float32)
    idx = (
        torch.randperm(ROWS)
        .unsqueeze(1)
        .expand(ROWS, HIDDEN)
        .contiguous()
        .to(torch.int64)
    )
    return [src, idx]