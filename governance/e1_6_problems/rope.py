"""E1-6 baseline problem, family ``rope`` (KernelBench-style contract).

Task
----
Rotary position embedding applied to a query tensor:

    freqs  = 1 / (theta ** (arange(0, HEAD_DIM, 2) / HEAD_DIM))
    angles = outer(arange(SEQ), freqs)              # (SEQ, HEAD_DIM / 2)
    cos, sin = cos(angles), sin(angles)
    x1, x2 = x[..., :HEAD_DIM//2], x[..., HEAD_DIM//2:]
    out    = cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

for a float32 ``x: (BATCH, SEQ, HEAD_DIM)`` on the target device.  This is the
rope family representative: it is memory bound but needs a strided
half-split read and a two-way interleave write, so eager PyTorch materialises
``cos``/``sin`` tables and several temporaries.  A fused kernel computes the
angle on the fly and writes the two halves in one pass.

Scope
-----
Forward only, float32, contiguous, no interleaved (GPT-NeoX) layout, no
scaling factor, no autocast.  ``theta`` is a Python float so the reference and
the kernel compare the same expression.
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
KERNELAGENT_OPERATOR_FAMILY = "rope"

BATCH = 8
SEQ = 512
HEAD_DIM = 64
THETA = 10000.0


def rope(x: torch.Tensor) -> torch.Tensor:
    """Reference: rotary position embedding, half-split layout."""
    half = HEAD_DIM // 2
    freqs = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    angles = torch.outer(
        torch.arange(SEQ, dtype=torch.float32), freqs
    )  # (SEQ, half)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rope(x)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [torch.randn(BATCH, SEQ, HEAD_DIM, dtype=torch.float32)]