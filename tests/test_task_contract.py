"""Tests for the M1.1 task contract artifact (triton_kernel_agent/task_contract.py).

Covers the MUSA 摘录表单 subset:
- M1.1-T1 test_three_platform_digest_consistency (单元测试2): same
  artifact, three backends, one digest; the serialized contract text
  contains no platform strings ("平台差异只在适配层").
- M1.1-F2 attach_to_environment (单元测试3): the contract version
  block lands in the persisted experience environment (direct SQL).
Plus the roundtrip/digest-stability core (单元测试1) needed to make
those two meaningful.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triton_kernel_agent.task_contract import (  # noqa: E402
    SCHEMA_VERSION,
    TaskContract,
    attach_to_environment,
    build_task_contract,
    contract_version_id,
    platform_consumability_matrix,
    validate_task_contract,
)

PROBLEM = (
    "import torch\n"
    "class Model(torch.nn.Module):\n"
    "    def forward(self, a, b):\n"
    "        return torch.nn.functional.silu(a) + b\n"
    "\n"
    "def get_inputs():\n"
    "    return [torch.randn(256, 256), torch.randn(256, 256)]\n"
    "\n"
    "def get_init_inputs():\n"
    "    return []\n"
)

PLATFORM_NAMES = ("cuda", "musa", "xpu")


def _contract(**kwargs) -> TaskContract:
    defaults = dict(direction="forward")
    defaults.update(kwargs)
    return build_task_contract(PROBLEM, None, **defaults)


class TestContractRoundtripAndDigestStability:
    """单元测试1: build → to_dict → from_dict; key order; tolerance chain."""

    def test_roundtrip_preserves_all_fields(self):
        contract = _contract()
        restored = TaskContract.from_dict(json.loads(json.dumps(contract.to_dict())))
        assert restored == contract
        assert restored.digest() == contract.digest()

    def test_key_order_does_not_change_digest(self):
        contract = _contract()
        shuffled = dict(reversed(list(contract.to_dict().items())))
        assert TaskContract.from_dict(shuffled).digest() == contract.digest()

    def test_tolerance_change_changes_digest(self):
        base = _contract()
        explicit = _contract(case_overrides=[{"case_key": "t", "rtol": 1e-2, "atol": 1e-2}])
        assert explicit.tolerance.source == "explicit"
        assert explicit.tolerance.rtol == 1e-2
        assert explicit.digest() != base.digest()
        assert base.tolerance.source == "default"
        assert base.tolerance.rtol == 1e-3  # GENERATED_TEST_RTOL

    def test_tolerance_env_override_chain(self, monkeypatch):
        monkeypatch.setenv("KERNELAGENT_VERIFY_RTOL", "0.05")
        env_contract = _contract()
        assert env_contract.tolerance.source == "env"
        assert env_contract.tolerance.rtol == 0.05
        # Explicit case still wins over env.
        explicit = _contract(case_overrides=[{"case_key": "t", "rtol": 1e-4}])
        assert explicit.tolerance.source == "explicit"
        assert explicit.tolerance.rtol == 1e-4

    def test_invalid_schema_version_rejected(self):
        data = _contract().to_dict()
        data["schema_version"] = "task_contract_v0"
        errors = validate_task_contract(data)
        assert any("schema_version" in e for e in errors)
        with pytest.raises(ValueError, match="invalid task contract"):
            TaskContract.from_dict(data)

    def test_invalid_direction_rejected_at_build(self):
        with pytest.raises(ValueError, match="invalid verification direction"):
            _contract(direction="sideways")

    def test_validation_error_list_not_exception(self):
        errors = validate_task_contract({"schema_version": SCHEMA_VERSION})
        assert isinstance(errors, list) and errors


class TestThreePlatformDigestConsistency:
    """M1.1-T1 (单元测试2): artifact-level platform independence."""

    @pytest.mark.parametrize("direction", ["forward", "joint"])
    def test_digest_equal_and_rendered_ok_on_all_platforms(self, direction):
        contract = _contract(direction=direction)
        matrix = platform_consumability_matrix(contract, platforms=PLATFORM_NAMES)
        assert matrix.all_ok
        digests = {p.platform: p.digest_equal for p in matrix.platforms}
        assert digests == {"cuda": True, "musa": True, "xpu": True}

    def test_contract_text_contains_no_platform_strings(self):
        contract = _contract()
        text = json.dumps(contract.to_dict())
        for name in PLATFORM_NAMES:
            assert name not in text.lower(), (
                f"platform string {name!r} leaked into the contract artifact"
            )

    def test_unknown_platform_reported_not_raised(self):
        matrix = platform_consumability_matrix(_contract(), platforms=("cuda", "rocm"))
        by_name = {p.platform: p for p in matrix.platforms}
        assert by_name["rocm"].digest_equal is False
        assert by_name["rocm"].rendered_ok is False


class TestEnvironmentCarriesContractVersion:
    """M1.1-F2 (单元测试3): version block lands in the persisted environment."""

    def _store(self, tmp_path):
        from triton_kernel_agent.experience import SQLiteExperienceStore

        return SQLiteExperienceStore(tmp_path / "exp.db")

    def test_attach_block_keys(self):
        block = attach_to_environment(_contract())
        assert block["task_contract_version"] == contract_version_id()
        assert block["task_contract_digest"] == _contract().digest()
        assert block["suite_digest"]
        assert block["direction"] == "forward"
        assert block["tolerance_source"] == "default"

    def test_version_id_tracks_schema_hash(self, monkeypatch, tmp_path):
        base = contract_version_id()
        fake = tmp_path / "fake.schema.json"
        fake.write_text("{}")
        import triton_kernel_agent.task_contract as tc

        monkeypatch.setattr(tc, "SCHEMA_PATH", fake)
        assert tc.contract_version_id() != base
        assert tc.contract_version_id().startswith("task_contract_v1@")

    def test_environment_block_persisted_via_sql(self, tmp_path):
        from triton_kernel_agent.experience import ExperienceRecord
        from triton_kernel_agent.experience.signature import build_operator_signature

        store = self._store(tmp_path)
        signature = build_operator_signature(PROBLEM)
        contract = _contract()
        store.add_online(
            ExperienceRecord(
                signature=signature,
                platform="musa",
                kernel_backend="musa",
                outcome="generated",
                kernel_code="def kernel_function(): pass",
                verified=True,
                environment={"os": "linux", **attach_to_environment(contract)},
            ),
            session_id="sess-m11",
            test_suite_hash="hash",
        )
        conn = sqlite3.connect(tmp_path / "exp.db")
        rows = conn.execute(
            "SELECT environment_json FROM experiment_runs"
        ).fetchall()
        conn.close()
        assert rows, "experience record was not persisted"
        env = json.loads(rows[0][0])
        assert env["task_contract_version"] == contract_version_id()
        assert env["task_contract_digest"] == contract.digest()
        assert env["suite_digest"] == contract.case_suite.suite_digest

    def test_legacy_record_without_block_still_writes(self, tmp_path):
        from triton_kernel_agent.experience import ExperienceRecord
        from triton_kernel_agent.experience.signature import build_operator_signature

        store = self._store(tmp_path)
        store.add_online(
            ExperienceRecord(
                signature=build_operator_signature(PROBLEM),
                platform="cuda",
                kernel_backend="triton",
                outcome="generated",
                kernel_code="def kernel_function(): pass",
                verified=True,
                environment={"os": "linux"},  # no contract block: v9 legacy
            ),
            session_id="sess-legacy",
            test_suite_hash="hash",
        )
        conn = sqlite3.connect(tmp_path / "exp.db")
        rows = conn.execute("SELECT environment_json FROM experiment_runs").fetchall()
        conn.close()
        env = json.loads(rows[0][0])
        assert "task_contract_version" not in env  # normal absence, no error


class TestDigestLayerSemantics:
    """单元测试5 (core part): each digest layer responds only to its own input."""

    def test_whitespace_comment_change_keeps_contract_digest(self):
        a = build_task_contract(PROBLEM, None, direction="forward")
        b = build_task_contract(PROBLEM.replace(" + b", "  +  b"), None, direction="forward")
        assert a.problem.contract_digest == b.problem.contract_digest

    def test_dtype_change_changes_signature_digest_not_suite_digest(self):
        other = PROBLEM.replace("silu(a) + b", "silu(a).to(torch.float64) + b")
        a = build_task_contract(PROBLEM, None, direction="forward")
        b = build_task_contract(other, None, direction="forward")
        assert a.operator_signature["digest"] != b.operator_signature["digest"]
        assert a.case_suite.suite_digest == b.case_suite.suite_digest

    def test_case_change_changes_suite_digest_not_signature_digest(self):
        a = build_task_contract(PROBLEM, None, direction="forward")
        b = build_task_contract(
            PROBLEM, None, direction="forward",
            case_overrides=[{"case_key": "c1", "inputs": [], "rtol": 1e-2}],
        )
        assert a.case_suite.suite_digest != b.case_suite.suite_digest
        assert a.operator_signature["digest"] == b.operator_signature["digest"]
