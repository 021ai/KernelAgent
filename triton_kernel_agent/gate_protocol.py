"""M1.3-F1: platform-independent gate protocol, rendered from code constants.

The protocol document is *generated* from the same constants the gate uses
at runtime, so the doc can never drift from the code (a hand-written doc
would).  ``GATE_PROTOCOL_ACTIONS`` is the single source of truth for the
static-guard action names; the consistency tests compare it against
``test_validation.py``'s guard functions one by one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from triton_kernel_agent import measurement_policy as _mp
from triton_kernel_agent import verification_policy as _vp

SCHEMA_VERSION = "gate_protocol_v1"

# Static-guard action names, one per guard in test_validation.py.  The
# consistency test asserts this tuple matches the guard functions 1:1.
GATE_PROTOCOL_ACTIONS: tuple[str, ...] = (
    "validate_kernel_globals",
    "validate_test_layout",
    "validate_test_autograd",
    "validate_test_kernel_call_binding",
    "validate_forward_only_test",
)

# Sentinel / verdict constants mirrored from Fuser/runner.py (kept as data
# here so the renderer needs no import of the runner module).
SENTINEL = "ALL_TESTS_PASSED"
PASS_REGEX = r"\bPASS\b"
VALIDATOR_KINDS: tuple[str, ...] = ("run_tests", "sentinel", "unknown")


@dataclass(frozen=True)
class SandboxSection:
    fresh_attempt_dir: bool = True
    candidate_main_avoids_stdlib: bool = True
    reject_symlink: bool = True
    isolated_mode_dash_I: bool = True
    deny_network: bool = True
    env_allowlist: bool = True
    timeout_kill: bool = True
    bounded_scan_bytes: int = 512 * 1024


@dataclass(frozen=True)
class SentinelSection:
    sentinel: str = SENTINEL
    pass_regex: str = PASS_REGEX
    validator_kinds: tuple[str, ...] = VALIDATOR_KINDS
    rc0_without_sentinel_fails: bool = True


@dataclass(frozen=True)
class NoFallbackSection:
    guards: tuple[str, ...] = GATE_PROTOCOL_ACTIONS
    protected_namespaces: tuple[str, ...] = (
        "torch",
        "torch_musa",
        "builtins",
        "__builtins__",
        "sys",
    )


@dataclass(frozen=True)
class DirectionSection:
    verify_directions: tuple[str, ...] = tuple(_vp.VERIFY_DIRECTIONS)
    env_name: str = _vp._ENV_NAME
    forward_only_backward_attrs: tuple[str, ...] = ("backward",)


@dataclass(frozen=True)
class ToleranceSection:
    rtol_env: str = "KERNELAGENT_VERIFY_RTOL"
    atol_env: str = "KERNELAGENT_VERIFY_ATOL"
    policy_env: str = "KERNELAGENT_VERIFY_TOLERANCE_POLICY"
    default_rtol: float = 1e-3
    default_atol: float = 1e-3


@dataclass(frozen=True)
class NoiseSection:
    # Defaults are read from measurement_policy at construction time (not
    # class-definition time) so monkeypatching a constant is reflected in
    # the rendered protocol — the anti-drift test depends on this.
    rule: str = field(default_factory=lambda: _mp.RULE)
    blocks: int = field(default_factory=lambda: _mp.BLOCKS)
    windows: int = field(default_factory=lambda: _mp.WINDOWS)
    min_gain_pct: float = field(default_factory=lambda: _mp.MIN_GAIN_PCT)
    min_gain_ms: float = field(default_factory=lambda: _mp.MIN_GAIN_MS)
    ab_ba_alternation: bool = True
    mad_envelope: bool = True
    min_winning_blocks: int = 4


@dataclass(frozen=True)
class KnownLimitsSection:
    statement: str = (
        "Bounded static checks for a correctness test, never a correctness "
        "proof. The static guards are heuristics that intercept explicit "
        "cheating shapes; they are not a formal safety proof."
    )


@dataclass(frozen=True)
class GateProtocol:
    schema_version: str = SCHEMA_VERSION
    sandbox: SandboxSection = field(default_factory=SandboxSection)
    sentinel: SentinelSection = field(default_factory=SentinelSection)
    no_fallback: NoFallbackSection = field(default_factory=NoFallbackSection)
    direction: DirectionSection = field(default_factory=DirectionSection)
    tolerance: ToleranceSection = field(default_factory=ToleranceSection)
    noise: NoiseSection = field(default_factory=NoiseSection)
    known_limits: KnownLimitsSection = field(default_factory=KnownLimitsSection)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:24]


def build_gate_protocol() -> GateProtocol:
    """Assemble the protocol from live code constants."""
    return GateProtocol()


def render_gate_protocol_md(out_path: Path) -> Path:
    """Render the protocol to Markdown + a JSON sidecar.  Idempotent.

    The text is assembled from the same constants the gate enforces, so
    editing ``measurement_policy`` constants changes the rendered doc (the
    hash-stability test guards against silent drift).
    """
    p = build_gate_protocol()
    lines: list[str] = []
    lines.append(f"# 门禁协议 {p.schema_version}")
    lines.append("")
    lines.append(f"> 协议 sha256: `{p.sha256()}`（由代码常量生成式装配，非手写）")
    lines.append("")
    lines.append("## §1 沙箱执行")
    s = p.sandbox
    lines.append(
        "- 全新 attempt 目录：%s；candidate_main 避开 stdlib：%s；拒 symlink：%s"
        % (s.fresh_attempt_dir, s.candidate_main_avoids_stdlib, s.reject_symlink)
    )
    lines.append(
        "- `-I` 隔离模式：%s；断网：%s；环境白名单：%s；超时杀：%s"
        % (s.isolated_mode_dash_I, s.deny_network, s.env_allowlist, s.timeout_kill)
    )
    lines.append(f"- bounded scan 上限字节：{s.bounded_scan_bytes}")
    lines.append("")
    lines.append("## §2 哨兵判定")
    se = p.sentinel
    lines.append(f"- 哨兵常量：`{se.sentinel}`；PASS 正则：`{se.pass_regex}`")
    lines.append(f"- validator_used 枚举：{list(se.validator_kinds)}")
    lines.append(
        f"- rc==0 但无哨兵即 FAIL（没崩≠通过）：{se.rc0_without_sentinel_fails}"
    )
    lines.append("")
    lines.append("## §3 禁 fallback（静态守卫）")
    nf = p.no_fallback
    lines.append(f"- 守卫函数：{list(nf.guards)}")
    lines.append(f"- 保护命名空间：{list(nf.protected_namespaces)}")
    lines.append("")
    lines.append("## §4 方向契约")
    d = p.direction
    lines.append(f"- VERIFY_DIRECTIONS：{list(d.verify_directions)}")
    lines.append(f"- 环境变量：`{d.env_name}`")
    lines.append(f"- forward-only 禁残留 backward 属性：{list(d.forward_only_backward_attrs)}")
    lines.append("")
    lines.append("## §5 容差链")
    t = p.tolerance
    lines.append(f"- 环境变量：rtol=`{t.rtol_env}` atol=`{t.atol_env}` policy=`{t.policy_env}`")
    lines.append(f"- 默认：rtol={t.default_rtol} atol={t.default_atol}")
    lines.append("")
    lines.append("## §6 噪声感知采纳")
    n = p.noise
    lines.append(f"- RULE=`{n.rule}` BLOCKS={n.blocks} WINDOWS={n.windows}")
    lines.append(f"- MIN_GAIN_PCT={n.min_gain_pct} MIN_GAIN_MS={n.min_gain_ms}")
    lines.append(
        f"- AB/BA 交替：{n.ab_ba_alternation}；MAD 包络：{n.mad_envelope}；"
        f"最小胜块数={n.min_winning_blocks}"
    )
    lines.append("")
    lines.append("## §7 已知界限")
    lines.append(f"- {p.known_limits.statement}")
    lines.append("")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    sidecar = out_path.with_suffix(out_path.suffix + ".json")
    sidecar.write_text(
        json.dumps(p.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
        newline="\n",
    )
    return out_path
