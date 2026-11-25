"""M2.4-T1: dual-filter strictness switch (DoD red-line test)."""
from __future__ import annotations

from triton_kernel_agent.experience.format.sft import (
    render_sft_translation,
    render_sft_improvement,
)
from tests.format.conftest import FakeCertifiedSample, FakeBirthCell, FakeContract


def _sample(verified=True, speedup=None):
    snap = {"verified": verified}
    if speedup is not None:
        snap["speedup"] = speedup
    return FakeCertifiedSample(decision_snapshot=snap)


def test_dual_filter_strictness_switch():
    contract = FakeContract()
    ref = "# pytorch reference"
    parent = "# parent kernel"
    diag = "# diagnosis"
    best = "# best step kernel"

    # --- translation class: loose filter (verified only, speedup not counted) ---
    s_verified = _sample(verified=True, speedup=0.5)  # slow but verified
    s_unverified = _sample(verified=False)

    r1 = render_sft_translation(s_verified, contract, ref)
    assert r1 is not None
    assert r1.meta["kind"] == "translation"
    assert r1.output == s_verified.kernel_code

    r2 = render_sft_translation(s_unverified, contract, ref)
    assert r2 is None  # unverified rejected even in loose mode

    # --- improvement class: strict filter (speedup>1 required) ---
    s_fast = _sample(verified=True, speedup=1.5)
    s_slow = _sample(verified=True, speedup=0.8)
    s_no_speedup = _sample(verified=True, speedup=None)

    r3 = render_sft_improvement(s_fast, contract, parent, diag, best, strict=True)
    assert r3 is not None
    assert r3.meta["kind"] == "improvement"
    assert r3.meta["best_step"] is True
    assert r3.output == best

    r4 = render_sft_improvement(s_slow, contract, parent, diag, best, strict=True)
    assert r4 is None  # speedup<=1 rejected in strict mode

    r5 = render_sft_improvement(s_no_speedup, contract, parent, diag, best, strict=True)
    assert r5 is None  # no speedup info rejected in strict mode

    # --- improvement class: strict=False (control arm) ---
    r6 = render_sft_improvement(s_slow, contract, parent, diag, best, strict=False)
    assert r6 is not None  # slow but verified → accepted in non-strict mode

    r7 = render_sft_improvement(s_no_speedup, contract, parent, diag, best, strict=False)
    assert r7 is not None  # no speedup info → accepted in non-strict mode

    # unverified still rejected in non-strict mode
    r8 = render_sft_improvement(s_unverified, contract, parent, diag, best, strict=False)
    assert r8 is None
