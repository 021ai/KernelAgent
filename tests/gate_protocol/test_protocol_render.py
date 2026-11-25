"""M1.3-T5: render hashes stable with code constants.

render_gate_protocol_md is byte-identical across runs; changing a
measurement_policy constant changes the rendered text (guards against
hand-written drift); GATE_PROTOCOL_ACTIONS matches test_validation.py's
guard functions 1:1.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent import measurement_policy as mp  # noqa: E402
from triton_kernel_agent import test_validation  # noqa: E402
from triton_kernel_agent.gate_protocol import (  # noqa: E402
    GATE_PROTOCOL_ACTIONS,
    build_gate_protocol,
    render_gate_protocol_md,
)


class TestRenderHashesStableWithCodeConstants:
    def test_render_idempotent_byte_identical(self, tmp_path):
        p1 = render_gate_protocol_md(tmp_path / "a.md")
        first = p1.read_bytes()
        p2 = render_gate_protocol_md(tmp_path / "a.md")
        assert p2.read_bytes() == first
        # JSON sidecar written.
        assert (tmp_path / "a.md.json").exists()

    def test_protocol_sha256_stable(self):
        a = build_gate_protocol()
        b = build_gate_protocol()
        assert a.sha256() == b.sha256()

    def test_constant_change_changes_render(self, tmp_path, monkeypatch):
        before = render_gate_protocol_md(tmp_path / "before.md").read_text(encoding="utf-8")
        monkeypatch.setattr(mp, "MIN_GAIN_PCT", 3.5)
        after = render_gate_protocol_md(tmp_path / "after.md").read_text(encoding="utf-8")
        assert before != after
        assert "3.5" in after

    def test_actions_match_test_validation_guards(self):
        # GATE_PROTOCOL_ACTIONS must name test_validation.py's guard fns 1:1.
        for name in GATE_PROTOCOL_ACTIONS:
            assert hasattr(test_validation, name), f"missing guard {name}"
            assert callable(getattr(test_validation, name))
        # And the reverse: the five validate_* guards are all present.
        guards = {
            n for n in dir(test_validation)
            if n.startswith("validate_") and callable(getattr(test_validation, n))
        }
        assert set(GATE_PROTOCOL_ACTIONS) == guards
