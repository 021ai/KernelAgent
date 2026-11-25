"""MUSA smoke problem: fused SwiGLU activation (M0-F3 真机冒烟用例).

Task
----
Given two contiguous float32 tensors ``gate`` and ``up`` of identical shape
``(ROWS, HIDDEN)`` living on the MUSA device, produce

    out = silu(gate) * up

where ``silu(x) = x * sigmoid(x) = x / (1 + exp(-x))``.

Fuse the whole expression into a single kernel launch. A naive PyTorch
implementation materialises ``sigmoid(gate)``, then ``gate * sigmoid(gate)``,
then the product with ``up`` -- three elementwise passes over global memory.
The fused form is the standard LLaMA / SwiGLU feed-forward epilogue and cuts
global-memory traffic by roughly 3x, so it is a meaningful (not toy) target
for both the paired benchmark and the later optimization lane.

Scope
-----
Forward only. No bias, no transpose, no dtype conversion, no autocast:
inputs are float32, row-major, contiguous. The kernel must accept the concrete
shape it is handed at launch time.

Why this replaces elementwise ``a + b``
---------------------------------------
``a + b`` is already a single memory-bound pass that PyTorch implements
optimally, so it offers no fusion headroom and its paired benchmark can only
report noise. SwiGLU has real fusion work to do, stays purely elementwise (no
reduction, so results are insensitive to accumulation order), and exercises
the same native four-file bundle path as the real kernels.
"""

import torch


ROWS = 1024
HIDDEN = 4096


def swiglu_activation(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Reference: ``out = silu(gate) * up``.

    Args:
        gate: 2-D float32 tensor on the MUSA device.
        up: 2-D float32 tensor, same shape as *gate*.

    Returns:
        out: a new 2-D float32 tensor, same shape/device.
    """
    return torch.nn.functional.silu(gate) * up


# The benchmark path (``kernel_case_suite.benchmark_cases`` →
# ``load_cases`` → ``prepare``) needs the KernelBench-style problem contract:
# a ``Model`` class plus ``get_inputs``/``get_init_inputs``. Without them the
# smoke lane generates and verifies fine but the paired benchmark dies with
# ``module 'musa_problem' has no attribute 'get_inputs'``.


class Model(torch.nn.Module):
    """Reference implementation used for the smoke benchmark contract."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return swiglu_activation(gate, up)


def get_init_inputs() -> list:
    return []


def get_inputs() -> list:
    # CPU tensors on purpose: ``case_suite.move`` relocates them to the target
    # device and keeps the seed/values identical across reference and kernel.
    # Standard normal values keep exp(-x) well inside float32 range, so the
    # comparison is about fusion correctness rather than overflow handling.
    torch.manual_seed(0)
    return [
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
        torch.randn(ROWS, HIDDEN, dtype=torch.float32),
    ]
