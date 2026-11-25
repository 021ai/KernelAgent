"""M1.3-F3 (functions 4 & 5): per-platform gate noise-floor calibration.

``calibrate_noise_floor`` runs repeated ``interleaved_pair`` measurements of
the same kernel pair on an *exclusive* timing node and summarises the
observed noise (gain-% distribution and MAD envelope width).  The record is
refused unless ``exclusive_node=True`` — the timing node must be exclusively
held for paired timing (§6 resource requirement).

``render_calibration_appendix`` renders the per-platform records into the
protocol appendix that ships with ``gate_protocol_v1.md``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable

from triton_kernel_agent import measurement_policy as _mp

SCHEMA_VERSION = "gate_calibration_v1"

#: Threshold above which the recommended min-gain is flagged for upgrade.
UPGRADE_FLAG_PCT = 2.0


class CalibrationError(ValueError):
    """Raised when a calibration record is not admissible."""


@dataclass(frozen=True)
class CalibrationRecord:
    schema_version: str
    platform: str
    node: str
    observed_noise_pct: float
    observed_mad_width: float
    recommended_min_gain_pct: float
    windows_effective: int
    exclusive_node: bool
    n_pairs: int
    upgrade_flag: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _mad_width(values: list[float]) -> float:
    if not values:
        return 0.0
    center = median(values)
    return 2 * 1.4826 * median(abs(x - center) for x in values)


def calibrate_noise_floor(
    platform_id: str,
    node: str,
    gain_samples_pct: Iterable[float],
    *,
    exclusive_node: bool,
    n_pairs: int = 100,
    created_at: str = "",
    measure: Callable[..., Any] | None = None,
) -> CalibrationRecord:
    """Build a calibration record from observed paired-timing gain samples.

    ``gain_samples_pct`` is the per-pair observed gain-% distribution (the
    CPU/test path feeds a synthetic normal series; the real-hardware path
    feeds measured ``interleaved_pair`` gains).  ``measure`` is an injectable
    measurement hook kept for the real-hardware path; the summary statistics
    are computed from ``gain_samples_pct`` either way so the record shape is
    identical.

    Raises :class:`CalibrationError` when ``exclusive_node`` is False.
    """
    if not exclusive_node:
        raise CalibrationError(
            f"calibration for platform {platform_id!r} requires an exclusive "
            "timing node (exclusive_node=True); refusing to admit the record"
        )
    samples = [float(x) for x in gain_samples_pct]
    noise_pct = _mad_width(samples)
    # Recommended threshold: the platform's noise floor must not eat the
    # default 2.0% adoption threshold.  Recommend max(default, noise floor).
    recommended = max(_mp.MIN_GAIN_PCT, noise_pct)
    upgrade_flag = recommended > UPGRADE_FLAG_PCT
    return CalibrationRecord(
        schema_version=SCHEMA_VERSION,
        platform=platform_id,
        node=node,
        observed_noise_pct=noise_pct,
        observed_mad_width=noise_pct,
        recommended_min_gain_pct=recommended,
        windows_effective=_mp.WINDOWS,
        exclusive_node=exclusive_node,
        n_pairs=int(n_pairs),
        upgrade_flag=upgrade_flag,
        created_at=created_at or "1970-01-01T00:00:00Z",
    )


def render_calibration_appendix(
    records: list[CalibrationRecord], out_path: Path
) -> Path:
    """Render per-platform calibration records into the protocol appendix."""
    lines: list[str] = []
    lines.append("# 门禁噪声标定附录（gate_calibration）")
    lines.append("")
    lines.append("| 平台 | 节点 | 实测噪声% | MAD宽度 | 推荐阈值% | 窗口 | 独占 | 升级flag |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in records:
        lines.append(
            "| {p} | {n} | {noise:.4f} | {mad:.4f} | {rec:.2f} | {w} | {ex} | {flag} |".format(
                p=r.platform,
                n=r.node,
                noise=r.observed_noise_pct,
                mad=r.observed_mad_width,
                rec=r.recommended_min_gain_pct,
                w=r.windows_effective,
                ex=r.exclusive_node,
                flag=r.upgrade_flag,
            )
        )
    lines.append("")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
