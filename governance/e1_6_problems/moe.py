"""E1-6 baseline problem, family ``moe`` (KernelBench-style contract).

Task
----
A single mixture-of-experts feed-forward block with top-1 routing:

    logits  = x @ gate                       # (TOKENS, EXPERTS)
    route   = argmax(logits, dim=-1)         # (TOKENS,)
    hidden  = relu(x @ w1[route] + b1[route])
    out     = hidden @ w2[route] + b2[route]

for float32 ``x: (TOKENS, HIDDEN)`` on the target device.  This is the moe
family representative: it combines a routing decision, a gather of per-expert
weights and two GEMMs, so a kernel can fuse the gather into the GEMM and skip
the materialised per-token weight copy.

Scope
-----
Forward only, float32, contiguous, top-1 routing (no top-k, no capacity
factor, no token dropping, no auxiliary loss), no autocast.  Shapes are kept
small (``TOKENS=1024, HIDDEN=512, INTER=1024``) so one candidate fits the
verification timeout.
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
KERNELAGENT_OPERATOR_FAMILY = "moe"

TOKENS = 1024
HIDDEN = 512
INTER = 1024
EXPERTS = 4


def moe(
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    """Reference: top-1 routed two-layer expert MLP."""
    route = torch.argmax(x @ gate, dim=-1)
    # Gather the selected expert's weights per token, then run the MLP.
    w1_sel = w1[route]
    b1_sel = b1[route]
    w2_sel = w2[route]
    b2_sel = b2[route]
    hidden = torch.relu(torch.bmm(x.unsqueeze(1), w1_sel).squeeze(1) + b1_sel)
    return torch.bmm(hidden.unsqueeze(1), w2_sel).squeeze(1) + b2_sel


class Model(torch.nn.Module):
    """Reference implementation used by the case-suite benchmark contract."""

    def forward(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
    ) -> torch.Tensor:
        return moe(x, gate, w1, b1, w2, b2)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors: ``case_suite.move`` relocates them to the target device and
    # keeps values identical across the reference and the candidate.
    torch.manual_seed(0)
    return [
        torch.randn(TOKENS, HIDDEN, dtype=torch.float32),
        torch.randn(HIDDEN, EXPERTS, dtype=torch.float32),
        torch.randn(EXPERTS, HIDDEN, INTER, dtype=torch.float32),
        torch.randn(EXPERTS, INTER, dtype=torch.float32),
        torch.randn(EXPERTS, INTER, HIDDEN, dtype=torch.float32),
        torch.randn(EXPERTS, HIDDEN, dtype=torch.float32),
    ]