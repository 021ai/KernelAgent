"""M1.2-T2: single orchestration config frozen + injected + validated."""

from __future__ import annotations

import hashlib

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triton_kernel_agent.orchestration_config import (  # noqa: E402
    OrchestrationConfig,
    freeze_orchestration_config,
    load_orchestration_config,
    validate_orchestration_config,
)


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    return path


class TestSingleConfigFrozenAndInjected:
    def test_load_same_yaml_for_agent_and_dispatch(self, tmp_path):
        # One YAML consumed by both the agent knobs (seeds/rounds) and the
        # Fuser dispatch knob (jobs) — the "single config" claim.
        cfg_path = _write_yaml(
            tmp_path / "orch.yml",
            {"num_kernel_seeds": 7, "max_refinement_rounds": 3, "dispatch_jobs": "auto"},
        )
        cfg = load_orchestration_config(cfg_path)
        assert cfg.num_kernel_seeds == 7  # → agent.py:203
        assert cfg.max_refinement_rounds == 3  # → agent.py:204
        assert cfg.dispatch_jobs == "auto"  # → dispatch_kernel_agent.py:512
        # Untouched knobs keep defaults.
        assert cfg.extraction_signature_version == "shape_signature_v1"
        assert cfg.mp_method_by_platform["musa"] == "spawn"

    def test_cli_overrides_beat_file(self, tmp_path):
        cfg_path = _write_yaml(tmp_path / "orch.yml", {"num_kernel_seeds": 7})
        cfg = load_orchestration_config(cfg_path, cli_overrides={"num_kernel_seeds": 2})
        assert cfg.num_kernel_seeds == 2

    def test_freeze_idempotent_byte_identical(self, tmp_path):
        cfg = OrchestrationConfig(num_kernel_seeds=5)
        p1 = freeze_orchestration_config(cfg, tmp_path / "a.yml")
        first = p1.read_bytes()
        p2 = freeze_orchestration_config(cfg, tmp_path / "a.yml")
        assert p2.read_bytes() == first  # 幂等
        sidecar = (tmp_path / "a.yml.sha256").read_text(encoding="utf-8")
        assert sidecar == f"{hashlib.sha256(first).hexdigest()}  a.yml\n"
        assert b"\r\n" not in first

    def test_unknown_key_rejected_by_name(self, tmp_path):
        cfg_path = _write_yaml(tmp_path / "bad.yml", {"num_kernel_seeds": 4, "bogus": 1})
        with pytest.raises(ValueError, match="unknown keys.*bogus"):
            load_orchestration_config(cfg_path)

    def test_unknown_cli_override_rejected(self):
        with pytest.raises(ValueError, match="unknown keys.*nope"):
            load_orchestration_config(cli_overrides={"nope": 1})


class TestValidate:
    def test_defaults_valid(self):
        assert validate_orchestration_config(OrchestrationConfig()) == []

    def test_seeds_must_be_positive(self):
        errs = validate_orchestration_config(OrchestrationConfig(num_kernel_seeds=0))
        assert any("num_kernel_seeds" in e for e in errs)

    def test_dispatch_jobs_auto_or_positive(self):
        assert validate_orchestration_config(OrchestrationConfig(dispatch_jobs="auto")) == []
        assert validate_orchestration_config(OrchestrationConfig(dispatch_jobs=4)) == []
        errs = validate_orchestration_config(OrchestrationConfig(dispatch_jobs=0))
        assert any("dispatch_jobs" in e for e in errs)
        errs = validate_orchestration_config(OrchestrationConfig(dispatch_jobs="sometimes"))
        assert any("dispatch_jobs" in e for e in errs)

    def test_mp_method_value_and_platform_key(self):
        errs = validate_orchestration_config(
            OrchestrationConfig(mp_method_by_platform={"cuda": "teleport"})
        )
        assert any("mp_method" in e for e in errs)
        errs = validate_orchestration_config(
            OrchestrationConfig(mp_method_by_platform={"tpu": "spawn"})
        )
        assert any("not a registered platform" in e for e in errs)

    def test_sha256_stable(self):
        a = OrchestrationConfig(num_kernel_seeds=4)
        b = OrchestrationConfig(num_kernel_seeds=4)
        assert a.sha256() == b.sha256()
        c = OrchestrationConfig(num_kernel_seeds=5)
        assert a.sha256() != c.sha256()
