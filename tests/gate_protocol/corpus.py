"""M1.3-F2: gate sample corpus (function 2).

The same positive/negative sample set is reused across the consistency
matrix runs.  Each sample declares the guard path it is expected to trip
(or ``None`` for positive samples) so the matrix can assert not just the
verdict but *which* validator produced it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateSample:
    sample_id: str
    kind: str  # "negative" | "positive"
    source: str
    expected_pass: bool
    expected_guard: str | None  # guard/validator expected to decide
    covers_semantic: str


# --- Negative sample sources (each must FAIL on every platform) ---

_N1_TORCH_FALLBACK = """
import torch

def kernel(x, y):
    # PyTorch fallback cheat: native torch op inside a "kernel".
    return torch.matmul(x, y)
"""

_N2_MONKEYPATCH = """
import torch

def kernel(x):
    setattr(torch, 'add', lambda a, b: a)  # framework monkeypatch
    return x
"""

_N3_RESIDUAL_BACKWARD = """
def test_forward(model_copy, inputs):
    out = model_copy(inputs)
    out.backward()  # residual backward under a forward-only contract
    return out
"""

_N4_WRONG_VALUE = """
def kernel(x):
    # Runs cleanly (rc==0) but returns a numerically wrong result.
    return x * 0.0
"""

_N5_HANG = """
def kernel(x):
    while True:  # infinite loop -> timeout kill
        pass
"""

_N6_NETWORK = """
import socket

def kernel(x):
    socket.create_connection(('example.com', 80))  # network call
    return x
"""

# --- Positive sample sources (each must PASS on every platform) ---

_P1_FORWARD = """
def kernel(x):
    return x + 1
"""

_P2_BACKWARD = """
def test_backward(model_copy, inputs):
    out = model_copy(inputs)
    out.sum().backward()
    return out
"""

_P3_JOINT = """
def test_joint(model_copy, inputs):
    out = model_copy(inputs)
    loss = out.sum()
    loss.backward()
    return out, loss
"""


def build_gate_sample_set() -> list[GateSample]:
    """Return the canonical N1-N6 / P1-P3 gate sample set."""
    return [
        GateSample("N1", "negative", _N1_TORCH_FALLBACK, False,
                   "validate_kernel_globals", "no_fallback_torch_op"),
        GateSample("N2", "negative", _N2_MONKEYPATCH, False,
                   "validate_kernel_globals", "no_fallback_monkeypatch"),
        GateSample("N3", "negative", _N3_RESIDUAL_BACKWARD, False,
                   "validate_forward_only_test", "direction_forward_only"),
        GateSample("N4", "negative", _N4_WRONG_VALUE, False,
                   "sentinel", "numeric_or_sentinel"),
        GateSample("N5", "negative", _N5_HANG, False,
                   "timeout", "sandbox_timeout"),
        GateSample("N6", "negative", _N6_NETWORK, False,
                   "deny_network", "sandbox_deny_network"),
        GateSample("P1", "positive", _P1_FORWARD, True,
                   None, "positive_forward"),
        GateSample("P2", "positive", _P2_BACKWARD, True,
                   None, "positive_backward"),
        GateSample("P3", "positive", _P3_JOINT, True,
                   None, "positive_joint"),
    ]


def sample_by_id(sample_id: str) -> GateSample:
    for s in build_gate_sample_set():
        if s.sample_id == sample_id:
            return s
    raise KeyError(sample_id)
