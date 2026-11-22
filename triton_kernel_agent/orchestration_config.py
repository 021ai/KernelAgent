"""Parallel-orchestration config unification (M1.2-F1/F2/F8).

Single frozen carrier for the seven scattered orchestration knobs
("同一份配置进实验协议"):

- ``num_kernel_seeds``            ← agent.py:203  (NUM_KERNEL_SEEDS, default 4)
- ``max_refinement_rounds``       ← agent.py:204  (MAX_REFINEMENT_ROUNDS, default 10)
- ``dispatch_jobs``               ← dispatch_kernel_agent.py:512 (default 2, 'auto')
- ``extraction_signature_version``← subgraph_extractor.py:95 (shape-signature dedup)
- ``digest_registry_mode``        ← dedup.py:20-31 (atomic_dir)
- ``compose_subprocess_mode``     ← runner.py:274 (sys_executable)
- ``mp_method_by_platform``       ← platform/mp_context.py (cuda default / musa+xpu spawn)
- ``repair_budget``               ← generation vs optimization repair budgets
- ``fallback_policy``             ← fail → isolated retry N → per-item compose degrade

The config sha256 is written into the session ``environment`` (M1.1 hook).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "orchestration_cfg_v1"

#: Methods accepted by ``mp.get_context`` (mirrors platform/mp_context).
_ALLOWED_MP_METHODS = frozenset({"default", "spawn", "spawnserver", "fork"})
#: Platforms registered in platform_config.PLATFORMS (cuda/musa/xpu).
_REGISTERED_PLATFORMS = frozenset({"cuda", "musa", "xpu"})

_DEFAULT_MP_METHOD_BY_PLATFORM: dict[str, str] = {
    "cuda": "default",
    "musa": "spawn",
    "xpu": "spawn",
}
_DEFAULT_FALLBACK_POLICY: dict[str, Any] = {
    "on_worker_fail": "isolated_retry",
    "max_retries": 1,
    "then": "per_item_compose_degrade",
}
_DEFAULT_REPAIR_BUDGET: dict[str, str] = {
    "generation": "max_refinement_rounds",
    "optimization": "per_opt_loop",
}


@dataclass(frozen=True)
class OrchestrationConfig:
    """Frozen parallel-orchestration configuration (M1.2-F1)."""

    schema_version: str = SCHEMA_VERSION
    num_kernel_seeds: int = 4
    max_refinement_rounds: int = 10
    dispatch_jobs: Any = 2  # positive int or the string "auto"
    extraction_signature_version: str = "shape_signature_v1"
    digest_registry_mode: str = "atomic_dir"
    compose_subprocess_mode: str = "sys_executable"
    fallback_policy: dict[str, Any] = field(
        default_factory=lambda: dict(_DEFAULT_FALLBACK_POLICY)
    )
    mp_method_by_platform: dict[str, str] = field(
        default_factory=lambda: dict(_DEFAULT_MP_METHOD_BY_PLATFORM)
    )
    repair_budget: dict[str, str] = field(
        default_factory=lambda: dict(_DEFAULT_REPAIR_BUDGET)
    )

    def sha256(self) -> str:
        """Stable digest of the normalised config (M1.1 environment hook)."""
        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), default=str
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def validate_orchestration_config(cfg: OrchestrationConfig) -> list[str]:
    """Return a list of validation errors (empty == valid).  M1.2-F2."""
    errors: list[str] = []
    if cfg.schema_version != SCHEMA_VERSION:
        errors.append(
            f"schema_version {cfg.schema_version!r} != {SCHEMA_VERSION!r}"
        )
    if not isinstance(cfg.num_kernel_seeds, int) or cfg.num_kernel_seeds < 1:
        errors.append(f"num_kernel_seeds must be int >= 1, got {cfg.num_kernel_seeds!r}")
    if not isinstance(cfg.max_refinement_rounds, int) or cfg.max_refinement_rounds < 1:
        errors.append(
            f"max_refinement_rounds must be int >= 1, got {cfg.max_refinement_rounds!r}"
        )
    dj = cfg.dispatch_jobs
    if isinstance(dj, str):
        if dj != "auto":
            errors.append(f"dispatch_jobs string must be 'auto', got {dj!r}")
    elif not (isinstance(dj, int) and dj >= 1):
        errors.append(f"dispatch_jobs must be positive int or 'auto', got {dj!r}")
    for plat, method in cfg.mp_method_by_platform.items():
        if plat not in _REGISTERED_PLATFORMS:
            errors.append(f"mp_method_by_platform key {plat!r} not a registered platform")
        if method not in _ALLOWED_MP_METHODS:
            errors.append(
                f"mp_method_by_platform[{plat!r}]={method!r} not in "
                f"{sorted(_ALLOWED_MP_METHODS)}"
            )
    return errors


def load_orchestration_config(
    path: Path | None = None,
    *,
    cli_overrides: dict[str, Any] | None = None,
) -> OrchestrationConfig:
    """Load config from YAML, apply CLI overrides, validate.  M1.2-F1.

    Priority chain: CLI > config file > dataclass defaults.  Unknown keys
    in the file or overrides are rejected by name (fail-fast).
    """
    known = set(OrchestrationConfig.__dataclass_fields__)  # type: ignore[attr-defined]
    data: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"orchestration config {path} must be a mapping")
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"orchestration config {path} has unknown keys: {sorted(unknown)}"
            )
        data.update(raw)
    if cli_overrides:
        unknown = set(cli_overrides) - known
        if unknown:
            raise ValueError(
                f"cli_overrides have unknown keys: {sorted(unknown)}"
            )
        data.update(cli_overrides)
    cfg = OrchestrationConfig(**data)
    errors = validate_orchestration_config(cfg)
    if errors:
        raise ValueError("invalid orchestration config: " + "; ".join(errors))
    return cfg


def freeze_orchestration_config(cfg: OrchestrationConfig, out_path: Path) -> Path:
    """Serialise normalised YAML (sort_keys) + sidecar sha256.  M1.2-F8.

    Idempotent: repeated calls produce byte-identical output (governance
    retention).  Returns ``out_path``.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(asdict(cfg), sort_keys=True, allow_unicode=True)
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(
        f"{digest}  {out_path.name}\n", encoding="utf-8"
    )
    return out_path
