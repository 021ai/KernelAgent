"""M1.3-T3: sentinel required, not crash-only.

A process that exits rc==0 but prints neither PASS nor the sentinel must
FAIL ("没崩≠通过").  Exercises the real runner constants and the bounded
scan / scan_truncated branch.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.gate_protocol import (  # noqa: E402
    PASS_REGEX,
    SENTINEL,
    VALIDATOR_KINDS,
)


def _judge(rc: int, out_text: str, scan_truncated: bool = False) -> tuple[bool, str, str]:
    """Mirror of runner.py's verdict priority (:295-316 / :389-398)."""
    pass_re = re.compile(PASS_REGEX)
    if rc == 0 and pass_re.search(out_text):
        return True, "run_tests", ""
    if rc == 0 and SENTINEL in out_text:
        return True, "sentinel", ""
    reason = "rc==0 but neither PASS nor sentinel found"
    if scan_truncated:
        reason += " (scan_truncated=true)"
    return False, "unknown", reason


class TestSentinelRequiredNotCrashOnly:
    def test_rc0_no_pass_no_sentinel_fails(self):
        # N0.5: clean exit, no positive evidence.
        passed, validator, reason = _judge(0, "some benign output\n")
        assert not passed
        assert validator == "unknown"
        assert "neither PASS nor sentinel" in reason

    def test_rc0_with_pass_succeeds(self):
        passed, validator, _ = _judge(0, "test_x PASS\n")
        assert passed
        assert validator == "run_tests"

    def test_rc0_with_sentinel_succeeds(self):
        passed, validator, _ = _judge(0, f"... {SENTINEL} ...")
        assert passed
        assert validator == "sentinel"

    def test_scan_truncated_branch_marked(self):
        passed, validator, reason = _judge(0, "truncated", scan_truncated=True)
        assert not passed
        assert "scan_truncated=true" in reason

    def test_validator_kinds_cover_unknown(self):
        assert "unknown" in VALIDATOR_KINDS
        assert "run_tests" in VALIDATOR_KINDS
        assert "sentinel" in VALIDATOR_KINDS
