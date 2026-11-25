"""E0 P-1: end-to-end pipeline driver (六条链 46 步).

Executable form of ``MUSA平台e2e实验记录和反馈.md`` §3.  Drives the six E0
chains against the real modules (nothing is re-implemented), records every
step as PASS / DEGRADED / FAIL, and writes artifacts under
``e2e_results/E0_<YYYYMMDD>/``.

Rules
-----
* Every step calls the production entry point.
* Hardware-dependent steps are injected with stubs (CPU-only container):
  ``generator`` / ``benchmarker_factory`` / ``collector`` / ``runner`` /
  ``measure`` / ``measure_fn`` / ``verify_fn`` / ``gate``.
* Negative controls assert the exception type or the penalty shape; they
  never assert on a fabricated success.
* A step that cannot be satisfied on CPU is recorded DEGRADED with the
  reason, never silently PASSed.

Run from the repo root::

    python -m scripts.e2e.run_e0_pipeline
    python -m scripts.e2e.run_e0_pipeline --only E0-3
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import traceback
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PASS = "PASS"
DEGRADED = "DEGRADED"
FAIL = "FAIL"

#: 24-hex object-level digests frozen by the planning doc (§3 E0-1 step 9 /
#: E0-2 step 7).  These are ``cfg.sha256()`` / ``protocol.sha256()`` values,
#: NOT file-byte hashes (the ``.sha256`` sidecars carry file hashes).
FROZEN_ORCH_SHA256 = "8f7074f814314f73217ff606"
FROZEN_PROTOCOL_SHA256 = "94f0617c6948a0871470eed0"


def _check(condition: Any, message: str) -> None:
    """Assert helper raising AssertionError with a driver-specific message."""
    if not condition:
        raise AssertionError(message)


@dataclass
class StepResult:
    """One recorded step."""

    chain: str
    step: int
    name: str
    status: str = PASS
    detail: str = ""
    error: str = ""
    trace: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain": self.chain,
            "step": self.step,
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "error": self.error,
        }


class Chain:
    """A chain of steps sharing one context dict."""

    def __init__(self, chain_id: str, title: str, out_dir: Path) -> None:
        self.chain_id = chain_id
        self.title = title
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[StepResult] = []
        self.ctx: dict[str, Any] = {}

    def run(self, step: int, name: str, fn: Callable[[dict[str, Any]], Any]) -> StepResult:
        """Run one step; capture PASS / DEGRADED / FAIL without aborting."""
        rec = StepResult(chain=self.chain_id, step=step, name=name)
        try:
            outcome = fn(self.ctx)
            if isinstance(outcome, tuple):
                rec.status, rec.detail = outcome[0], str(outcome[1])
            elif outcome is not None:
                rec.detail = str(outcome)
        except Exception as exc:  # noqa: BLE001 - driver must record, not crash
            rec.status = FAIL
            rec.error = f"{type(exc).__name__}: {exc}"
            rec.trace = traceback.format_exc()
        self.results.append(rec)
        return rec

    @property
    def failed(self) -> bool:
        return any(r.status == FAIL for r in self.results)

    def summary(self) -> dict[str, Any]:
        counts = {PASS: 0, DEGRADED: 0, FAIL: 0}
        for r in self.results:
            counts[r.status] = counts.get(r.status, 0) + 1
        return {
            "chain": self.chain_id,
            "title": self.title,
            "steps": len(self.results),
            "counts": counts,
            "status": FAIL if counts[FAIL] else (DEGRADED if counts[DEGRADED] else PASS),
        }


# ---------------------------------------------------------------------------
# E0-1 治理与契约链（10 步）
# ---------------------------------------------------------------------------


def _musa_entry() -> dict[str, Any]:
    """The stub MUSA registry entry used by E0-1 (CPU container)."""
    return {
        "platform": "musa",
        "host_id": "e2e-node-01",
        "device_name": "MTT S80 (e2e stub)",
        "driver_version": "2.1.0-e2e",
        "torch_version": "2.7.1+e2e",
        "toolkit": {"name": "torch_musa", "version": "2.1.0-e2e"},
        "triton_version": "3.2.0-e2e",
        "profiler_available": True,
        "exclusive_for_timing": True,
        "notes": "E0 driver stub entry (CPU container)",
    }


def _musa_collector(entry: dict[str, Any]) -> Callable[[], dict[str, Any]]:
    """A collector reporting exactly what the entry claims (clean match)."""

    def collect() -> dict[str, Any]:
        return {
            "platform": "musa",
            "available": True,
            "reason": "",
            "device_name": entry["device_name"],
            "driver_version": entry["driver_version"],
            "toolkit": dict(entry["toolkit"]),
            "torch_version": entry["torch_version"],
            "triton_version": entry["triton_version"],
        }

    return collect


def run_e0_1(out_dir: Path) -> Chain:
    """E0-1: registry -> smoke -> contract -> orchestration -> mp context."""
    ch = Chain("E0-1", "治理与契约链", out_dir)
    reg_path = out_dir / "registry.json"
    entry = _musa_entry()

    def s1(ctx: dict[str, Any]) -> str:
        from scripts.env_registry import load_registry, register_environment

        entry_id = register_environment(dict(entry), reg_path)
        _check(entry_id == "musa@e2e-node-01", f"unexpected entry id {entry_id!r}")
        first = load_registry(reg_path)["entries"][0]["registered_at"]
        register_environment(dict(entry), reg_path)  # idempotent upsert
        data = load_registry(reg_path)
        _check(len(data["entries"]) == 1, f"upsert duplicated entries: {len(data['entries'])}")
        _check(
            data["entries"][0]["registered_at"] == first,
            "registered_at was not preserved across upsert",
        )
        ctx["registry_path"] = reg_path
        return f"entry_id={entry_id}；幂等 upsert 通过（registered_at 保留）"

    def s2(ctx: dict[str, Any]) -> str:
        from scripts.env_registry import verify_environment

        result = verify_environment("musa", reg_path, collector=_musa_collector(entry))
        _check(result.ok, f"clean verify should be ok, mismatches={result.mismatches}")
        _check(not result.mismatches, "clean verify produced mismatches")
        _check(bool(result.collected_at), "collected_at is empty")
        return f"ok=True；checked={len(result.checked)} 字段；verified_at 已回写"

    def s3(ctx: dict[str, Any]) -> str:
        from scripts.env_registry import load_registry, verify_environment

        data = load_registry(reg_path)
        original = data["entries"][0]["toolkit"]["version"]
        data["entries"][0]["toolkit"]["version"] = "9.9.9-tampered"
        reg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            result = verify_environment("musa", reg_path, collector=_musa_collector(entry))
        finally:
            data["entries"][0]["toolkit"]["version"] = original
            reg_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        _check(not result.ok, "tampered registry should fail verification")
        fields = [m.field for m in result.mismatches]
        _check("toolkit.version" in fields, f"mismatch did not name toolkit.version: {fields}")
        return f"ok=False；mismatch 字段={fields}（负控通过）"

    def s4(ctx: dict[str, Any]) -> str:
        from scripts.run_platform_smoke import BENCHMARK_OK, run_smoke_suite

        problem = out_dir / "smoke_problems" / "musa.py"
        problem.parent.mkdir(parents=True, exist_ok=True)
        problem.write_text("# e2e stub smoke problem (musa)\n", encoding="utf-8")

        def generator(description: str) -> dict[str, Any]:
            return {
                "success": True,
                "kernel_code": "# e2e stub kernel\n",
                "session_dir": str(out_dir / "smoke_session"),
            }

        class _FakeBenchmarker:
            def benchmark_pair(self, parent: str, candidate: str, problem_path: Path):
                return (
                    {"time_ms": 2.0, "hardware": "e2e-stub"},
                    {"time_ms": 1.0, "hardware": "e2e-stub"},
                )

        report = run_smoke_suite(
            "musa",
            out_dir / "smoke",
            smoke_problem=problem,
            generator=generator,
            benchmarker_factory=lambda: _FakeBenchmarker(),
        )
        _check(report.generation_ok, f"generation failed: {report.error}")
        _check(report.verification_ok, "verification_ok is False")
        _check(report.benchmark_status == BENCHMARK_OK, f"benchmark_status={report.benchmark_status}")
        _check(report.passed, "smoke lane did not pass")
        ctx["smoke_report"] = report
        return f"passed=True；benchmark_status={report.benchmark_status}；duration={report.duration_s}s"

    def s5(ctx: dict[str, Any]) -> str:
        from scripts.run_platform_smoke import aggregate_smoke_reports

        out_md = out_dir / "smoke_matrix.md"
        aggregate_smoke_reports([ctx["smoke_report"]], out_md)
        text = out_md.read_text(encoding="utf-8")
        _check("musa" in text, "smoke matrix does not mention musa")
        return f"{out_md.name} 已生成（含 musa 行）"

    def s6(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.task_contract import build_task_contract, contract_version_id

        src = "def matmul(a, b):\n    return a @ b\n"
        ref = "import torch\n\ndef matmul(a, b):\n    return torch.matmul(a, b)\n"
        contract = build_task_contract(src, ref, direction="forward")
        again = build_task_contract(src, ref, direction="forward")
        _check(contract.digest() == again.digest(), "contract digest is not stable")
        ctx["contract"] = contract
        return f"digest={contract.digest()[:24]}；version_id={contract_version_id()}"

    def s7(ctx: dict[str, Any]) -> str:
        from dataclasses import asdict

        from triton_kernel_agent.task_contract import platform_consumability_matrix

        matrix = platform_consumability_matrix(ctx["contract"], platforms=("cuda", "musa", "xpu"))
        _check(
            matrix.all_ok,
            f"consumability matrix not all_ok: {[asdict(p) for p in matrix.platforms]}",
        )
        names = {p.platform for p in matrix.platforms}
        _check(names == {"cuda", "musa", "xpu"}, f"unexpected platforms: {sorted(names)}")
        return "三平台 digest_equal=True / rendered_ok=True"

    def s8(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.task_contract import attach_to_environment

        block = attach_to_environment(ctx["contract"])
        expected = {
            "task_contract_version",
            "task_contract_digest",
            "suite_digest",
            "direction",
            "tolerance_source",
        }
        _check(set(block) == expected, f"attach_to_environment keys={sorted(block)}")
        return f"五键块={sorted(block)}"

    def s9(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.orchestration_config import (
            freeze_orchestration_config,
            load_orchestration_config,
        )

        cfg = load_orchestration_config()
        _check(
            cfg.sha256() == FROZEN_ORCH_SHA256,
            f"orchestration cfg sha256={cfg.sha256()} != frozen {FROZEN_ORCH_SHA256}",
        )
        frozen = freeze_orchestration_config(cfg, out_dir / "parallel_orchestration.yml")
        governance = REPO_ROOT / "governance" / "parallel_orchestration.yml"
        _check(governance.exists(), f"governance freeze file missing: {governance}")
        _check(
            frozen.read_bytes() == governance.read_bytes(),
            "frozen yaml bytes differ from governance/parallel_orchestration.yml",
        )
        return f"cfg.sha256()={cfg.sha256()}；yaml 字节一致"

    def s10(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.platform.mp_context import MP_METHOD_ENV, primitives_for

        prims = primitives_for("musa")
        _check(prims.method == "spawn", f"musa mp method={prims.method!r}, expected 'spawn'")
        _check(prims.ctx is not None, "primitives ctx is None")
        previous = os.environ.get(MP_METHOD_ENV)
        os.environ[MP_METHOD_ENV] = "fork"
        try:
            raised = ""
            try:
                primitives_for("musa")
            except ValueError as exc:
                raised = str(exc)
            _check(raised, "env=fork on musa did not raise ValueError")
        finally:
            if previous is None:
                os.environ.pop(MP_METHOD_ENV, None)
            else:
                os.environ[MP_METHOD_ENV] = previous
        return f"method=spawn；env=fork 负控抛 ValueError（{raised[:40]}…）"

    ch.run(1, "register_environment（幂等 upsert）", s1)
    ch.run(2, "verify_environment（干净匹配）", s2)
    ch.run(3, "verify_environment（篡改负控）", s3)
    ch.run(4, "run_smoke_suite（musa 打桩）", s4)
    ch.run(5, "aggregate_smoke_reports", s5)
    ch.run(6, "build_task_contract（digest 稳定）", s6)
    ch.run(7, "platform_consumability_matrix", s7)
    ch.run(8, "attach_to_environment", s8)
    ch.run(9, "freeze_orchestration_config（sha256 冻结）", s9)
    ch.run(10, "mp_context_for / primitives_for（spawn 强制）", s10)
    return ch


# ---------------------------------------------------------------------------
# E0-2 门禁协议链（7 步）
# ---------------------------------------------------------------------------


def run_e0_2(out_dir: Path) -> Chain:
    """E0-2: gate corpus -> consistency matrix -> calibration -> protocol doc."""
    ch = Chain("E0-2", "门禁协议链", out_dir)
    platforms = ("cuda", "musa", "xpu")

    def s1(ctx: dict[str, Any]) -> str:
        from tests.gate_protocol.corpus import build_gate_sample_set

        samples = build_gate_sample_set()
        _check(len(samples) == 9, f"expected 9 gate samples, got {len(samples)}")
        ids = [s.sample_id for s in samples]
        _check(len(set(ids)) == 9, f"duplicate sample ids: {ids}")
        negatives = [s for s in samples if s.expected_guard]
        positives = [s for s in samples if not s.expected_guard]
        ctx["samples"] = samples
        return f"样本={len(samples)}；负例={len(negatives)}；正例={len(positives)}"

    def s2(ctx: dict[str, Any]) -> str:
        from tests.gate_protocol.test_corpus import _noop_seat
        from triton_kernel_agent.gate_consistency import run_consistency_matrix

        matrix = run_consistency_matrix(ctx["samples"], platforms, seat=_noop_seat)
        by_key = {(v.sample_id, v.platform): v for v in matrix.verdicts}
        _check(len(matrix.verdicts) == 9 * 3, f"verdicts={len(matrix.verdicts)}, expected 27")
        problems: list[str] = []
        for sample in ctx["samples"]:
            for platform in platforms:
                verdict = by_key[(sample.sample_id, platform)]
                if verdict.passed is not sample.expected_pass:
                    problems.append(
                        f"{sample.sample_id}@{platform} passed={verdict.passed} "
                        f"expected={sample.expected_pass}"
                    )
                elif sample.expected_guard and verdict.validator_used != sample.expected_guard:
                    problems.append(
                        f"{sample.sample_id}@{platform} guard={verdict.validator_used} "
                        f"expected={sample.expected_guard}"
                    )
        _check(not problems, f"seat verdict problems: {problems}")
        ctx["matrix"] = matrix
        return f"27 判决全部符合预期（N1-N6 守卫点名正确，P1-P3 通过）"

    def s3(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.gate_consistency import assert_consistent

        discrepancies = assert_consistent(ctx["matrix"])
        _check(not discrepancies, f"cross-platform inconsistencies: {discrepancies}")
        return "零 Discrepancy（三平台一致）"

    def s4(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.gate_consistency import (
            Verdict,
            assert_consistent,
            run_consistency_matrix,
        )
        from tests.gate_protocol.test_corpus import _noop_seat

        target_id = "N1"

        def flipping_seat(sample, platform):
            verdict = _noop_seat(sample, platform)
            if sample.sample_id == target_id and platform == "musa":
                return Verdict(
                    verdict.platform,
                    verdict.sample_id,
                    not verdict.passed,
                    "run_tests" if not verdict.passed else verdict.validator_used,
                    "e2e negative control",
                )
            return verdict

        matrix = run_consistency_matrix(ctx["samples"], platforms, seat=flipping_seat)
        discrepancies = assert_consistent(matrix)
        _check(len(discrepancies) == 1, f"expected exactly 1 discrepancy, got {len(discrepancies)}")
        dis = discrepancies[0]
        _check(dis.sample_id == target_id, f"discrepancy sample_id={dis.sample_id}")
        return f"精确报 1 条 Discrepancy（sample={dis.sample_id}，guard={dis.guard}）"

    def s5(ctx: dict[str, Any]) -> str:
        from scripts.calibrate_gate_noise import CalibrationError, calibrate_noise_floor

        raised = ""
        try:
            calibrate_noise_floor(
                "musa",
                "e2e-node-01",
                [0.5, 0.6, 0.4],
                exclusive_node=False,
            )
        except CalibrationError as exc:
            raised = str(exc)
        _check(raised, "exclusive_node=False did not raise CalibrationError")
        return f"负控抛 CalibrationError（{raised[:50]}…）"

    def s6(ctx: dict[str, Any]) -> str:
        from scripts.calibrate_gate_noise import (
            calibrate_noise_floor,
            render_calibration_appendix,
        )

        # Deterministic low-noise series (MAD width << 2.0%).
        gains = [0.10, -0.08, 0.12, 0.05, -0.03, 0.09, 0.02, -0.06, 0.11, 0.04]
        record = calibrate_noise_floor(
            "musa",
            "e2e-node-01",
            gains,
            exclusive_node=True,
            n_pairs=100,
            created_at="2026-11-24T00:00:00Z",
        )
        _check(
            record.recommended_min_gain_pct >= 2.0,
            f"recommended={record.recommended_min_gain_pct} < default 2.0",
        )
        _check(record.windows_effective == 3, f"windows={record.windows_effective}")
        out_md = out_dir / "gate_calibration_musa.md"
        render_calibration_appendix([record], out_md)
        text = out_md.read_text(encoding="utf-8")
        _check("musa" in text, "calibration appendix missing musa row")
        return (
            f"noise={record.observed_noise_pct:.4f}%；"
            f"recommended={record.recommended_min_gain_pct:.2f}%；{out_md.name} 已生成"
        )

    def s7(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.gate_protocol import (
            build_gate_protocol,
            render_gate_protocol_md,
        )

        protocol = build_gate_protocol()
        _check(
            protocol.sha256() == FROZEN_PROTOCOL_SHA256,
            f"protocol sha256={protocol.sha256()} != frozen {FROZEN_PROTOCOL_SHA256}",
        )
        rendered = render_gate_protocol_md(out_dir / "gate_protocol_v1.md")
        governance = REPO_ROOT / "governance" / "protocols" / "gate_protocol_v1.md"
        _check(governance.exists(), f"governance protocol missing: {governance}")
        _check(
            rendered.read_bytes() == governance.read_bytes(),
            "rendered protocol bytes differ from governance/protocols/gate_protocol_v1.md",
        )
        sidecar = rendered.with_suffix(rendered.suffix + ".json")
        _check(sidecar.exists(), "protocol json sidecar not written")
        return f"sha256={protocol.sha256()}；md+json 字节一致"

    ch.run(1, "build_gate_sample_set", s1)
    ch.run(2, "run_consistency_matrix（27 判决）", s2)
    ch.run(3, "assert_consistent（零差异）", s3)
    ch.run(4, "翻转单点负控（精确报差异）", s4)
    ch.run(5, "calibrate_noise_floor（非独占负控）", s5)
    ch.run(6, "calibrate_noise_floor + 标定附录", s6)
    ch.run(7, "render_gate_protocol_md（字节一致）", s7)
    return ch


# ---------------------------------------------------------------------------
# E0-3 双闸门数据管线链（12 步）
# ---------------------------------------------------------------------------

_HWKB_EXAMPLE = '''import torch

# base:
# def swiglu(x, gate):
#     return torch.nn.functional.silu(gate) * x

def swiglu(x, gate):
    return torch.nn.functional.silu(gate) * x
'''


def _hwkb_entry(**overrides: Any) -> Any:
    from triton_kernel_agent.experience.hw_kb.entry import HWKBEntry

    payload: dict[str, Any] = {
        "entry_id": "musa_silu_fused",
        "mechanism": "fuse silu(gate) * x into one kernel to drop an intermediate write",
        "applicability": {"dtype": ["fp16", "bf16"], "op": "swiglu"},
        "trigger_symptoms": "two-pass swiglu kernel dominated by intermediate HBM traffic",
        "minimal_runnable_example": _HWKB_EXAMPLE,
        "known_limitations": "gate must be contiguous; fp32 fallback is slower",
        "target_platform": "musa",
        "sources": ({"class": "official_doc", "ref": "https://docs.example/musa/swiglu"},),
    }
    payload.update(overrides)
    return HWKBEntry(**payload)


def run_e0_3(out_dir: Path) -> Chain:
    """E0-3: hw_kb probe -> gate-2 certification -> dedup/transfer -> tiers."""
    ch = Chain("E0-3", "双闸门数据管线链", out_dir)
    db_path = out_dir / "ledger.db"

    def s1(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.hw_kb.entry import validate_entry

        entry = _hwkb_entry()
        errors = validate_entry(entry, for_stage="probe")
        _check(not errors, f"probe-stage validation failed: {errors}")
        broken = _hwkb_entry(known_limitations="", target_platform="musa2")
        broken_errors = validate_entry(broken, for_stage="probe")
        _check(bool(broken_errors), "negative control: broken entry passed validation")
        joined = " | ".join(broken_errors)
        _check("known_limitations" in joined, f"missing known_limitations error: {joined}")
        _check("target_platform" in joined, f"missing target_platform error: {joined}")
        ctx["entry"] = entry
        return f"五要素齐备；负控报 {len(broken_errors)} 条（含 known_limitations / target_platform）"

    def s2(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.hw_kb.probe import (
            ProbeBlocked,
            build_probe_harness,
        )

        harness = build_probe_harness(ctx["entry"])
        _check(harness.kernel_a.strip(), "kernel_a (mechanism ON) is empty")
        _check(harness.kernel_b.strip(), "kernel_b (mechanism OFF) is empty")
        _check("silu" in harness.kernel_b, f"kernel_b missing reuse of example: {harness.kernel_b}")
        _check(harness.kernel_a != harness.kernel_b, "A/B harness collapsed to identical kernels")
        no_base = _hwkb_entry(minimal_runnable_example="def f(x):\n    return x\n")
        blocked = ""
        try:
            build_probe_harness(no_base)
        except ProbeBlocked as exc:
            blocked = str(exc)
        _check(blocked, "negative control: missing '# base:' did not raise ProbeBlocked")
        return f"A/B 双核已分离；无 base 块被判 ProbeBlocked（拒绝伪造基线）"

    def s3(ctx: dict[str, Any]) -> str:
        from scripts.e2e.seed_ledger import initialize as _init  # noqa: F401
        from triton_kernel_agent.experience.hw_kb.probe import run_probe

        probe_db = out_dir / "probe_events.db"

        def fake_runner(harness: Any, platform: str) -> dict[str, Any]:
            _check(platform == "musa", f"probe platform={platform}")
            return {"correctness_a": True, "correctness_b": True, "gain_pct": 3.5}

        report = run_probe(
            ctx["entry"],
            platform_config="musa",
            db_path=probe_db,
            out_dir=out_dir / "probe_artifacts",
            runner=fake_runner,
            created_at="2026-11-24T00:00:00Z",
        )
        _check(report.adopt, f"probe did not adopt: gain={report.gain_pct}")
        _check(report.gain_pct == 3.5, f"gain_pct={report.gain_pct}")
        _check(probe_db.exists(), "probe events db not written")
        import sqlite3

        conn = sqlite3.connect(str(probe_db))
        try:
            rows = conn.execute("SELECT entry_id, adopt FROM hw_kb_probe_events").fetchall()
        finally:
            conn.close()
        _check(len(rows) == 1 and rows[0][0] == "musa_silu_fused", f"probe rows={rows}")
        no_runner = run_probe(ctx["entry"], platform_config="musa")
        _check(not no_runner.adopt, "negative control: no runner still adopted")
        _check("no runner" in no_runner.error, f"no-runner error={no_runner.error}")
        return f"probe adopt=True（gain=3.5%）；无 runner 负控拒绝出结论（{no_runner.error[:32]}…）"

    def s4(ctx: dict[str, Any]) -> str:
        from scripts.e2e.seed_ledger import build_seed_ledger

        summary = build_seed_ledger(db_path)
        _check(db_path.exists(), "seed ledger db not created")
        import sqlite3

        conn = sqlite3.connect(str(db_path))
        try:
            runs = conn.execute("SELECT COUNT(*) FROM experiment_runs").fetchone()[0]
            attempts = conn.execute("SELECT COUNT(*) FROM experiment_attempts").fetchone()[0]
        finally:
            conn.close()
        _check(runs == 5, f"runs={runs}, expected 5")
        _check(attempts == 14, f"attempts={attempts}, expected 14")
        ctx["seed"] = summary
        return f"台账已建：runs={runs}；attempts={attempts}（5 类闸门样本 + 双平台对照）"

    def s5(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.export.certify import certify_samples

        certified, rejected = certify_samples(db_path)
        got_ids = sorted(s.attempt_id for s in certified)
        want_ids = sorted(ctx["seed"]["expected"]["certified_ids"])
        _check(got_ids == want_ids, f"certified={got_ids}, expected={want_ids}")
        got_reasons = {r.attempt_id: r.rejection_reason for r in rejected}
        want_reasons = ctx["seed"]["expected"]["rejection_reasons"]
        _check(
            got_reasons == dict(want_reasons),
            f"rejection reasons mismatch: {got_reasons} != {want_reasons}",
        )
        ctx["certified"] = certified
        ctx["rejected"] = rejected
        return (
            f"闸门二：{len(certified)} 通过 / {len(rejected)} 拒绝；"
            f"6 类拒绝原因与台账声明完全一致"
        )

    def s6(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.export.certify import certify_rate_report

        report = certify_rate_report(ctx["certified"], ctx["rejected"])
        total = report["total_attempts"]
        _check(total == 14, f"total_attempts={total}")
        _check(report["certified"] == 6, f"certified={report['certified']}")
        _check(report["rejected"] == 8, f"rejected={report['rejected']}")
        expected_rate = 6 / 14
        _check(
            abs(report["pass_rate"] - expected_rate) < 1e-9,
            f"pass_rate={report['pass_rate']} != {expected_rate}",
        )
        _check(report["rejection_reasons"], "rejection reason distribution is empty")
        ctx["certify_report"] = report
        return (
            f"通过率={report['pass_rate']:.4f}（6/14）；"
            f"拒绝分布 {len(report['rejection_reasons'])} 类"
        )

    def s7(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.export.audit import (
            KEY_FAMILY_ONLY,
            KEY_SIGNATURE_DIGEST,
            HeldoutSpec,
            check_leakage,
        )

        heldout = HeldoutSpec(
            digests=("sig-holdout-musa-999",),
            families=("holdout_family",),
            label="musa_holdout_e2e",
        )
        leaks = check_leakage(ctx["certified"], heldout)
        kinds = {leak.key_kind for leak in leaks}
        _check(
            KEY_SIGNATURE_DIGEST in kinds,
            f"no digest-level leak detected: {[l.to_dict() for l in leaks]}",
        )
        digest_leak = next(l for l in leaks if l.key_kind == KEY_SIGNATURE_DIGEST)
        _check(digest_leak.sample_id == "leak_src", f"leak sample={digest_leak.sample_id}")
        synthetic = check_leakage(ctx["certified"], heldout, inject_synthetic_leak=True)
        _check(
            any(l.sample_id == "__synthetic_leak__" for l in synthetic),
            "inject_synthetic_leak did not fire",
        )
        _check(
            len(synthetic) == len(leaks) + 1,
            f"synthetic leak count={len(synthetic)}, plain={len(leaks)}",
        )
        family_leaks = check_leakage(
            [s for s in ctx["certified"] if s.attempt_id == "leak_src"],
            HeldoutSpec(families=("matmul",), digests=()),
        )
        _check(
            family_leaks and family_leaks[0].key_kind == KEY_FAMILY_ONLY,
            f"family-level leak not flagged as family_only: {family_leaks}",
        )
        _check(
            family_leaks[0].heldout_ref == "matmul",
            f"family leak ref={family_leaks[0].heldout_ref}",
        )
        ctx["leaks"] = leaks
        return (
            f"digest 级泄漏 {len(leaks)} 条（leak_src）；"
            f"family 级标 family_only；注入式自检 +1 条"
        )

    def s8(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.export.audit import purity

        clean = [s for s in ctx["certified"] if s.attempt_id != "leak_src"]
        exported = len(ctx["certified"])
        excluded = purity(len(clean), exported)
        _check(
            abs(excluded - 5 / 6) < 1e-9,
            f"purity after excluding leak={excluded}, expected 5/6",
        )
        _check(purity(3, 0) == 0.0, "purity with zero exports must be 0.0")
        ctx["purity"] = excluded
        return f"剔除泄漏样本后纯度={excluded:.4f}（5/6）；零导出保护=0.0"

    def s9(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.dedup_layering.keys import (
            LEVEL_DISTINCT,
            LEVEL_EXACT,
            LEVEL_NEAR_TEXT,
            classify_dup_relation,
            compute_dedup_keys,
            resolve_duplicates,
        )

        text = "fuse silu(gate) * x in a single triton kernel to remove one HBM round trip"
        graph = {"graph_digest": "gd-e2e-0001", "graph_nodes": []}
        a = compute_dedup_keys({"graph": graph, "kernel_code": text})
        b = compute_dedup_keys({"graph": dict(graph), "kernel_code": text + " // variant"})
        c = compute_dedup_keys({"kernel_code": text})
        d = compute_dedup_keys({"kernel_code": "totally unrelated softmax over axis -1 row"})

        exact = classify_dup_relation(a, b)
        _check(exact.level == LEVEL_EXACT, f"graph-equal pair classified {exact.level}")
        _check(exact.method == "same_graph", f"exact method={exact.method}")
        near = classify_dup_relation(a, c)
        _check(
            near.level in (LEVEL_NEAR_TEXT, LEVEL_DISTINCT),
            f"unexpected level for graph-vs-text: {near.level}",
        )
        _check(
            "no_graph" in c.flags,
            f"text-only sample should flag no_graph, flags={sorted(c.flags)}",
        )
        distinct = classify_dup_relation(c, d)
        _check(distinct.level == LEVEL_DISTINCT, f"unrelated pair classified {distinct.level}")

        duplicates = resolve_duplicates(
            [
                ("s_early", a, {"created_at": "2026-01-01"}),
                ("s_late", b, {"created_at": "2026-01-02"}),
                ("s_later", compute_dedup_keys({"graph": dict(graph)}), {"created_at": "2026-01-03"}),
                ("s_alone", d, {"created_at": "2026-01-04"}),
            ]
        )
        _check(
            duplicates == {"s_late": "s_early", "s_later": "s_early"},
            f"duplicate map={duplicates}",
        )
        ctx["dedup"] = duplicates
        return (
            f"exact(same_graph)/distinct 判定正确；重复组保留最早出生 "
            f"{sorted(duplicates.values())[0]}，标记 {len(duplicates)} 条"
        )

    def s10(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.dedup_layering.self_reuse import is_self_reuse

        source = {"family": "matmul", "operator_signature_digest": "sig-matmul-musa-001"}
        same = {"family": "matmul", "operator_signature_digest": "sig-matmul-musa-001"}
        cross_sig = {"family": "matmul", "operator_signature_digest": "sig-matmul-musa-002"}
        cross_family = {"family": "reduction", "operator_signature_digest": "sig-matmul-musa-001"}
        unknown = {"family": "", "operator_signature_digest": ""}

        s1 = is_self_reuse(source, same)
        _check(s1.is_self_reuse and s1.excluded, f"same-operator verdict={s1.to_dict()}")
        off = is_self_reuse(source, same, exclude_self_reuse=False)
        _check(
            off.is_self_reuse and not off.excluded and off.suppressed_by_flag,
            f"switch-off verdict={off.to_dict()}",
        )
        s2 = is_self_reuse(source, cross_sig)
        _check(not s2.is_self_reuse, f"cross-signature verdict={s2.to_dict()}")
        s3 = is_self_reuse(source, cross_family)
        _check(not s3.is_self_reuse, f"cross-family verdict={s3.to_dict()}")
        s4 = is_self_reuse(source, unknown)
        _check(
            not s4.is_self_reuse and s4.reason == "family_unknown",
            f"unknown-family verdict={s4.to_dict()}",
        )
        return (
            "同算子同摘要→self_reuse(excluded)；开关关闭→suppressed_by_flag；"
            "跨摘要/跨族/无族→计入分母"
        )

    def s11(ctx: dict[str, Any]) -> str:
        import sqlite3

        from triton_kernel_agent.experience.dedup_layering.birth_cell import (
            birth_cell_for_attempt,
        )
        from triton_kernel_agent.experience.dedup_layering.transfer_metrics import (
            compute_transfer_metrics,
        )

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            cell = birth_cell_for_attempt(conn, "a_ref")
            _check(cell is not None, "birth cell for a_ref is None")
            _check(cell.family == "matmul", f"birth cell family={cell.family}")
            _check(
                cell.operator_signature_digest == "sig-matmul-musa-001",
                f"birth cell digest={cell.operator_signature_digest}",
            )
            excluded_arm = compute_transfer_metrics(conn, exclude_self_reuse=True)
            control_arm = compute_transfer_metrics(conn, exclude_self_reuse=False)
        finally:
            conn.close()

        _check(excluded_arm.certified_entries == 7, f"certified_entries={excluded_arm.certified_entries}")
        _check(excluded_arm.adopted_entries == 5, f"adopted_entries={excluded_arm.adopted_entries}")
        _check(
            excluded_arm.self_reuse_adoptions == 5,
            f"self_reuse_adoptions={excluded_arm.self_reuse_adoptions}",
        )
        _check(
            excluded_arm.cross_operator_adoptions == 0,
            f"cross_operator_adoptions={excluded_arm.cross_operator_adoptions}",
        )
        _check(
            abs(excluded_arm.tg_platform - 1.0) < 1e-9,
            f"tg_platform={excluded_arm.tg_platform}, expected 1.0 "
            "(seed families all span cuda+musa)",
        )
        _check(control_arm.cohort.disclaimer, "cohort disclaimer missing")
        if excluded_arm.tg_op == 0.0 and control_arm.tg_op == 0.0:
            return (
                DEGRADED,
                "TG_op=0.0：种子台账的 5 条采纳全部是同一算子自复用（无跨算子采纳），"
                "两种开关下都无跨算子分子——这是种子构造的必然结果，非缺陷；"
                f"TG_platform={excluded_arm.tg_platform:.4f}（全族跨双平台）正常",
            )
        return (
            f"TG_op(exclude)={excluded_arm.tg_op:.4f} / TG_op(control)={control_arm.tg_op:.4f}；"
            f"TG_platform={excluded_arm.tg_platform:.4f}；自复用 {excluded_arm.self_reuse_adoptions} 条"
        )

    def s12(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.dedup_layering.layers import (
            TIER_ARCHIVE,
            TIER_CERTIFIED,
            TIER_EXPORTED,
            TIER_RAW,
            assign_tier,
        )

        exported = assign_tier({"delivery_evidence": "best_kernel"})
        _check(exported.tier == TIER_EXPORTED, f"delivery sample tier={exported.tier}")
        _check(exported.retrievable, "exported sample must stay retrievable")
        certified = assign_tier({"certification_state": "certified"})
        _check(certified.tier == TIER_CERTIFIED, f"certified tier={certified.tier}")
        raw = assign_tier({})
        _check(raw.tier == TIER_RAW, f"bare attempt tier={raw.tier}")
        archived = assign_tier({"archived": True, "delivery_evidence": "best_kernel"})
        _check(archived.tier == TIER_ARCHIVE, f"archived tier={archived.tier}")
        _check(not archived.retrievable, "archive must not be directly retrievable")
        quarantined = assign_tier({"certification_state": "certified", "quarantined": True})
        _check(
            quarantined.tier == TIER_CERTIFIED and not quarantined.retrievable,
            f"quarantine orthogonality broken: {quarantined.to_dict()}",
        )
        real = assign_tier(ctx["certified"][0])
        _check(real.tier == TIER_EXPORTED, f"certified sample tier={real.tier}")
        return (
            "raw/certified/exported/archive 四层映射正确；"
            "quarantine 与分层正交（不改 tier、只改可检索性）"
        )

    ch.run(1, "HWKBEntry + validate_entry（五要素）", s1)
    ch.run(2, "build_probe_harness（A/B 分离）", s2)
    ch.run(3, "run_probe（打桩 adopt + 无 runner 负控）", s3)
    ch.run(4, "build_seed_ledger（种子台账）", s4)
    ch.run(5, "certify_samples（闸门二三条件）", s5)
    ch.run(6, "certify_rate_report（通过率/拒绝分布）", s6)
    ch.run(7, "check_leakage（泄漏告警 + 注入自检）", s7)
    ch.run(8, "purity（导出纯度）", s8)
    ch.run(9, "compute_dedup_keys + resolve_duplicates", s9)
    ch.run(10, "is_self_reuse（三场景）", s10)
    ch.run(11, "compute_transfer_metrics（TG_op/TG_platform）", s11)
    ch.run(12, "assign_tier（四层命名空间）", s12)
    return ch


# ---------------------------------------------------------------------------
# E0-4 格式化与产物校验链（6 步）
# ---------------------------------------------------------------------------


def run_e0_4(out_dir: Path) -> Chain:
    """E0-4: SFT/RL rendering -> JSONL on disk -> validate -> stats page."""
    ch = Chain("E0-4", "格式化与产物校验链", out_dir)

    def s1(ctx: dict[str, Any]) -> str:
        from scripts.e2e.seed_ledger import build_seed_ledger
        from triton_kernel_agent.experience.export.certify import certify_samples
        from triton_kernel_agent.experience.format.sft import render_sft_translation

        db_path = out_dir / "ledger.db"
        build_seed_ledger(db_path)
        certified, rejected = certify_samples(db_path)
        _check(len(certified) == 6, f"certified={len(certified)}")
        sample = next(s for s in certified if s.attempt_id == "a_ref")
        contract = {"operator_signature": {"digest": "sig-matmul-musa-001"}, "op": "matmul"}
        row = render_sft_translation(sample, contract, "def matmul(a, b):\n    return a @ b\n")
        _check(row is not None, "translation render returned None for a verified sample")
        _check(row.output == sample.kernel_code, "translation output != sample kernel_code")
        for key in ("family", "signature_digest", "platform", "birth_cell", "kind"):
            _check(key in row.meta, f"translation meta missing {key}")
        _check(row.meta["kind"] == "translation", f"kind={row.meta['kind']}")
        _check(
            row.meta["signature_digest"] == "sig-matmul-musa-001",
            f"meta digest={row.meta['signature_digest']}",
        )
        ctx.update(certified=certified, rejected=rejected, contract=contract,
                   translation=row, sample=sample)
        return f"translation 行已渲染；meta 五键齐备（digest={row.meta['signature_digest']}）"

    def s2(ctx: dict[str, Any]) -> str:
        from dataclasses import replace

        from triton_kernel_agent.experience.format.sft import render_sft_improvement

        sample = ctx["sample"]
        contract = ctx["contract"]
        strict_row = render_sft_improvement(
            sample,
            contract,
            parent_kernel="# parent matmul",
            diagnosis_summary="uncoalesced loads",
            best_step_kernel="# best matmul",
        )
        _check(strict_row is not None, "strict improvement dropped a speedup=1.25 sample")
        _check(strict_row.meta["kind"] == "improvement", f"kind={strict_row.meta['kind']}")

        weak = replace(sample, decision_snapshot={"verified": True, "speedup": 1.0})
        dropped = render_sft_improvement(
            weak, contract, parent_kernel="# p", diagnosis_summary="d", best_step_kernel="# b"
        )
        _check(dropped is None, "strict filter kept a speedup=1.0 sample")
        kept = render_sft_improvement(
            weak,
            contract,
            parent_kernel="# p",
            diagnosis_summary="d",
            best_step_kernel="# b",
            strict=False,
        )
        _check(kept is not None, "loose arm (strict=False) dropped a verified sample")
        ctx["improvement"] = strict_row
        return "严格臂放行 speedup=1.25、拦下 speedup=1.0；宽松臂放行（双滤网开关生效）"

    def s3(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.format.rl import DEFAULT_GROUP_SIZE, render_rl_prompt

        record = render_rl_prompt(
            ctx["sample"], ctx["contract"], "# parent matmul", group_size=DEFAULT_GROUP_SIZE
        )
        _check(record.gen_params["n"] == 8, f"gen_params.n={record.gen_params['n']}")
        _check("contract" in record.prompt, "rl prompt missing contract")
        _check("parent_kernel" in record.prompt, "rl prompt missing parent_kernel")
        spec = record.reward_spec
        _check("endpoint" in spec, "reward_spec missing endpoint")
        _check(
            spec["metric"] == "speedup_ratio_vs_parent",
            f"reward metric={spec['metric']}",
        )
        leaked = {"speedup", "speedup_ratio", "reward", "score"} & set(spec)
        _check(not leaked, f"reward_spec must not cache evaluation results: {sorted(leaked)}")
        _check(
            spec["contract_digest"] == "sig-matmul-musa-001",
            f"contract_digest={spec['contract_digest']}",
        )
        ctx["rl"] = record
        return f"RL 记录 n=8；reward_spec 只带端点/metric（无缓存结果）；digest 已绑定"

    def s4(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.format.validate import validate_output_files

        sft_path = out_dir / "sft_samples.jsonl"
        rl_path = out_dir / "rl_prompts.jsonl"
        rows = [ctx["translation"], ctx["improvement"]]
        sft_path.write_text(
            "\n".join(r.to_jsonl() for r in rows) + "\n", encoding="utf-8"
        )
        rl_path.write_text(ctx["rl"].to_jsonl() + "\n", encoding="utf-8")
        _check(sft_path.read_text(encoding="utf-8").count("\n") == 2, "sft jsonl line count != 2")
        errors = validate_output_files(sft_path, rl_path, strict=True)
        _check(not errors, f"validate_output_files errors: {errors}")
        ctx.update(sft_path=sft_path, rl_path=rl_path)
        return f"落盘 {sft_path.name}（2 行）+ {rl_path.name}（1 行）；校验 0 错误"

    def s5(ctx: dict[str, Any]) -> str:
        import json

        from triton_kernel_agent.experience.format.validate import validate_output_files

        bad_sft = out_dir / "sft_broken.jsonl"
        bad_rl = out_dir / "rl_broken.jsonl"
        bad_sft.write_text(
            json.dumps({"instruction": "i", "input": "x", "output": "y",
                        "meta": {"kind": "unknown_kind"}}) + "\n"
            "{not json at all\n",
            encoding="utf-8",
        )
        bad_rl.write_text(json.dumps({"prompt": {}, "gen_params": {}}) + "\n", encoding="utf-8")
        errors = validate_output_files(bad_sft, bad_rl, strict=True)
        _check(len(errors) >= 3, f"expected >=3 validation errors, got {len(errors)}: {errors}")
        joined = " | ".join(errors)
        _check("JSON parse error" in joined, f"missing parse error: {joined}")
        _check("meta.kind" in joined, f"missing kind error: {joined}")
        _check("rl:1" in joined, f"missing rl schema error: {joined}")
        missing = validate_output_files(out_dir / "nope.jsonl", None)
        _check("file not found" in " ".join(missing), f"missing-file error: {missing}")
        return f"负控报 {len(errors)} 条（解析错误/kind 非法/rl 缺键/文件缺失均能命中）"

    def s6(ctx: dict[str, Any]) -> str:
        from triton_kernel_agent.experience.export.audit import HeldoutSpec, check_leakage
        from triton_kernel_agent.experience.format.stats_page import render_stats_page

        heldout = HeldoutSpec(digests=("sig-holdout-musa-999",), families=())
        leaks = check_leakage(ctx["certified"], heldout)
        page = render_stats_page(
            ctx["certified"], {"leaks": [l.to_dict() for l in leaks]}, out_dir / "stats"
        )
        _check(page.exists(), f"stats page not written: {page}")
        text = page.read_text(encoding="utf-8")
        _check("Format Stats v1" in text, "stats page missing title")
        _check("Total exported samples: 6" in text, "stats page total mismatch")
        _check("matmul" in text and "reduction" in text, "stats page missing family rows")
        _check("Leakage check" in text, "stats page missing leakage section")
        _check("leak_src" in text, "stats page leakage section missing leak_src")
        sidecar = page.with_suffix(".json")
        _check(sidecar.exists(), "stats json sidecar not written")
        return f"{page.name} 已生成；含 family 切分 + 泄漏章节（{len(leaks)} 条）"

    ch.run(1, "render_sft_translation（宽松滤网）", s1)
    ch.run(2, "render_sft_improvement（严格/宽松双臂）", s2)
    ch.run(3, "render_rl_prompt（GRPO n=8）", s3)
    ch.run(4, "JSONL 落盘 + validate_output_files", s4)
    ch.run(5, "坏产物负控（校验必报错）", s5)
    ch.run(6, "render_stats_page（规模+泄漏）", s6)
    return ch


# ---------------------------------------------------------------------------
# E0-5 训练通路与判决链（5 步）
# ---------------------------------------------------------------------------


def run_e0_5(out_dir: Path) -> Chain:
    """E0-5: holdout split mutex -> holdout eval -> verdict -> SFT dry-run."""
    ch = Chain("E0-5", "训练通路与判决链", out_dir)

    def s1(ctx: dict[str, Any]) -> str:
        from scripts.pilot.split_holdout import PilotCorpus, PilotSample, split_train_holdout

        samples = tuple(
            PilotSample(f"p{i:02d}", fam, digest, True, f"# kernel {i}")
            for i, (fam, digest) in enumerate(
                [
                    ("matmul", "sig-matmul-musa-001"),
                    ("matmul", "sig-matmul-musa-002"),
                    ("matmul", "sig-matmul-musa-003"),
                    ("reduction", "sig-reduction-musa-001"),
                    ("reduction", "sig-reduction-musa-002"),
                    ("holdout_family", "sig-holdout-family-777"),
                    ("matmul", "sig-holdout-musa-999"),
                    ("reduction", "sig-reduction-musa-003"),
                ]
            )
        )
        corpus = PilotCorpus(samples)
        manifest = split_train_holdout(
            corpus,
            holdout_families=["holdout_family"],
            holdout_digests=["sig-holdout-musa-999"],
        )
        _check(manifest.mutex_ok, f"mutex violated: {manifest.violations}")
        _check(not manifest.violations, f"unexpected violations: {manifest.violations}")
        want_holdout = {"p05", "p06"}
        _check(
            set(manifest.holdout_ids) == want_holdout,
            f"holdout={manifest.holdout_ids}, expected {sorted(want_holdout)}",
        )
        _check(
            set(manifest.train_ids) == {f"p{i:02d}" for i in range(8)} - want_holdout,
            f"train={manifest.train_ids}",
        )
        _check(
            abs(manifest.holdout_ratio - 2 / 8) < 1e-9,
            f"holdout_ratio={manifest.holdout_ratio}",
        )
        _check(len(manifest.train_ids) + len(manifest.holdout_ids) == 8, "split lost samples")
        ctx.update(corpus=corpus, manifest=manifest)
        return (
            f"二级互斥成立：holdout={sorted(manifest.holdout_ids)}"
            f"（family+digest 命中）；比例={manifest.holdout_ratio:.2f}"
        )

    def s2(ctx: dict[str, Any]) -> str:
        from scripts.pilot.split_holdout import split_train_holdout

        # Negative control: digest-only holdout declaration must NOT drag a
        # same-family (different-digest) sample into the holdout, and must not
        # raise a false-positive violation.
        digest_only = split_train_holdout(
            ctx["corpus"], holdout_digests=["sig-holdout-musa-999"]
        )
        _check(digest_only.mutex_ok, f"false-positive violation: {digest_only.violations}")
        _check(
            set(digest_only.holdout_ids) == {"p06"},
            f"digest-only holdout={digest_only.holdout_ids}, expected ['p06']",
        )
        _check(
            "p05" in digest_only.train_ids,
            "same-family different-digest sample wrongly excluded from train",
        )
        train_samples = [s for s in ctx["corpus"].samples if s.sample_id in digest_only.train_ids]
        digests = {s.signature_digest for s in train_samples}
        _check(
            "sig-holdout-musa-999" not in digests,
            "train set still carries the holdout digest (mutex broken)",
        )
        ctx["digest_only"] = digest_only
        return (
            "负控：仅按 digest 声明时 family 同名样本留在 train（无假阳性）；"
            "train 侧不含任何 holdout 键"
        )

    def s3(ctx: dict[str, Any]) -> str:
        from scripts.pilot.eval_heldout import HoldoutCase, eval_heldout

        calls: list[tuple[str, str]] = []

        class SpyGate:
            """Gate stub: verifies every case exactly once, records the calls."""

            def verify(self, kernel_code, problem_file, test_code):
                calls.append((str(kernel_code), str(problem_file)))
                return "# ok" in str(kernel_code)

        cases = [
            HoldoutCase("h1", "matmul", "# ok matmul", "p1.py", ("t1",), 1.3),
            HoldoutCase("h2", "matmul", "# bad matmul", "p2.py", ("t2",), 1.1),
            HoldoutCase("h3", "reduction", "# ok reduction", "p3.py", ("t3",), 1.2),
            HoldoutCase("h4", "reduction", "# ok reduction 2", "", (), 1.4),
        ]
        gate = SpyGate()
        report = eval_heldout("/models/base", cases, gate=gate, label="after")
        _check(report.n_samples == 4, f"n_samples={report.n_samples}")
        _check(abs(report.corr - 0.75) < 1e-9, f"corr={report.corr}, expected 0.75")
        _check(len(calls) == 4, f"gate.verify called {len(calls)} times, expected 4")
        _check(
            len({c[0] for c in calls}) == 4,
            f"verify not one-per-case: {calls}",
        )
        _check("SpyGate" in report.gate_name, f"gate_name={report.gate_name}")
        _check(report.label == "after", f"label={report.label}")
        _check("matmul" in report.per_family, "per_family missing matmul")
        _check(
            report.per_family["matmul"]["corr"] == 0.5,
            f"matmul corr={report.per_family['matmul']['corr']}",
        )
        _check(
            report.speedup_distribution.get("count") == 4.0,
            f"speedup count={report.speedup_distribution}",
        )
        ctx["eval_after"] = report
        return "每样本 verify 恰一次；corr=0.75；gate_name 绑定真实类名；per_family 切分正确"

    def s4(ctx: dict[str, Any]) -> str:
        from scripts.pilot.eval_heldout import EvalReport
        from scripts.pilot.verdict import VERDICT_MARGINAL, VERDICT_NO_GO, VERDICT_PASS, render_verdict

        def make(label: str, corr: float, n: int) -> Any:
            return EvalReport(
                n_samples=n,
                corr=corr,
                gate_name="stub.gate",
                label=label,
                per_family={"matmul": {"n": float(n), "corr": corr}},
            )

        strong = render_verdict(make("before", 0.30, 200), make("after", 0.55, 200))
        _check(strong.verdict == VERDICT_PASS, f"strong signal verdict={strong.verdict} p={strong.p_value}")
        _check(strong.p_value < 0.05, f"p_value={strong.p_value}")
        _check(strong.consistent_families, "family consistency not detected")
        _check(abs(strong.delta_corr - 0.25) < 1e-9, f"delta={strong.delta_corr}")

        weak = render_verdict(make("before", 0.30, 30), make("after", 0.45, 30))
        _check(weak.verdict == VERDICT_MARGINAL, f"weak signal verdict={weak.verdict}")

        worse = render_verdict(make("before", 0.50, 200), make("after", 0.45, 200))
        _check(worse.verdict == VERDICT_NO_GO, f"regression verdict={worse.verdict}")

        below = render_verdict(
            make("before", 0.30, 200), make("after", 0.55, 200), signal_threshold=0.5
        )
        _check(below.verdict == VERDICT_NO_GO, f"sub-threshold verdict={below.verdict}")

        md = out_dir / "pilot_verdict.json"
        import json

        md.write_text(json.dumps(strong.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        ctx["verdict"] = strong
        return (
            f"PASS(Δ=0.25,p={strong.p_value:.2e}) / MARGINAL(样本不足) / "
            "NO-GO(负增益) / NO-GO(低于阈值) 四态判定正确"
        )

    def s5(ctx: dict[str, Any]) -> str:
        from scripts.pilot.run_sft_7b import DEFAULT_BASE_MODEL, DEFAULT_LORA_RANK, run_sft_7b

        job = run_sft_7b(
            ctx["corpus"], out_dir=str(out_dir / "sft_job"), dry_run=True
        )
        _check(job.dry_run, "dry_run flag not set")
        _check(job.status == "dry_run", f"status={job.status}")
        _check(job.n_samples == 8, f"n_samples={job.n_samples}")
        _check(job.base_model == DEFAULT_BASE_MODEL, f"base_model={job.base_model}")
        _check(job.lora_rank == DEFAULT_LORA_RANK, f"lora_rank={job.lora_rank}")
        from pathlib import Path as _P

        config_path = _P(job.config_path)
        _check(config_path.exists(), f"lora config not written: {config_path}")
        import json

        config = json.loads(config_path.read_text(encoding="utf-8"))
        _check(config["finetuning_type"] == "lora", f"finetuning_type={config['finetuning_type']}")
        _check(config["dataset_size"] == 8, f"dataset_size={config['dataset_size']}")
        _check(config["lora_target"] == "all", f"lora_target={config['lora_target']}")
        return (
            f"dry-run 作业 {job.job_id}：Base={job.base_model} / rank={job.lora_rank} / "
            f"n={job.n_samples}；配置已归档（未占用 GPU）"
        )

    ch.run(1, "split_train_holdout（二级互斥）", s1)
    ch.run(2, "互斥负控（无假阳性 / train 无 holdout 键）", s2)
    ch.run(3, "eval_heldout（每样本恰一次 verify）", s3)
    ch.run(4, "render_verdict（PASS/MARGINAL/NO-GO）", s4)
    ch.run(5, "run_sft_7b（dry-run 归档）", s5)
    return ch


# ---------------------------------------------------------------------------
# E0-6 Reward 服务与基线统计链（6 步）
# ---------------------------------------------------------------------------

_REWARD_CASES = [{"case_key": "c1", "inputs": {"n": 256}}]


def _fake_measure(kernel_spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic A/B timer: candidate is exactly 2x faster than parent."""
    fast = "candidate" in str(kernel_spec.get("kernel", ""))
    base = 5.0 if fast else 10.0
    vals = [base, base * 1.01, base * 0.99]
    return {
        "samples_ms": list(vals),
        "case_measurements": [
            {
                "case_key": case["case_key"],
                "inputs": case["inputs"],
                "samples_ms": list(vals),
                "time_ms": base,
            }
            for case in kernel_spec.get("cases", [])
        ],
    }


def _reward_request() -> Any:
    from reward_service.server import RewardRequest

    return RewardRequest(
        candidate_kernel="# candidate: fused swiglu",
        parent_kernel="# parent: eager swiglu",
        case_suite=[dict(c) for c in _REWARD_CASES],
        contract_digest="d2c4776217affdafe0c9122f",
    )


def run_e0_6(out_dir: Path) -> Chain:
    """E0-6: reward microservice, client, baseline suite, productivity."""
    ch = Chain("E0-6", "Reward 服务与基线统计链", out_dir)

    def s1(ctx: dict[str, Any]) -> str:
        from reward_service.server import PENALTY_SPEEDUP_RATIO, handle_reward_request

        request = _reward_request()
        log: list[dict[str, Any]] = []
        result = handle_reward_request(
            request,
            measure_fn=_fake_measure,
            verify_fn=lambda code, cases: {"verified": True, "validator_used": "static_guard"},
            audit_log=log,
        )
        _check(not result.penalty, f"unexpected penalty: {result.error}")
        _check(result.verified, "verified flag not set")
        _check(result.adopt, f"adopt={result.adopt}（2x 加速应采纳）")
        _check(
            abs(result.speedup_ratio - 1.5) < 1e-6,
            f"speedup_ratio={result.speedup_ratio}, expected 1.5",
        )
        _check(
            result.timing_method == "interleaved_mad_v1",
            f"timing_method={result.timing_method}",
        )
        _check(result.validator_used == "static_guard", f"validator={result.validator_used}")
        _check(len(result.audit_id) == 16, f"audit_id={result.audit_id}")
        _check(len(log) == 1, f"audit log rows={len(log)}")
        _check(
            log[0]["contract_digest"] == request.contract_digest,
            "audit row lost contract digest binding",
        )
        ctx.update(request=request, result=result, log=log)
        return (
            f"speedup_ratio=1.50（复用 interleaved_mad_v1，2×10 块测量）"
            f"；audit_id={result.audit_id}；罚分值常量={PENALTY_SPEEDUP_RATIO}"
        )

    def s2(ctx: dict[str, Any]) -> str:
        from reward_service.server import PENALTY_SPEEDUP_RATIO, handle_reward_request

        def boom(code, cases):
            raise RuntimeError("sandbox exploded")

        cases = [
            ("verify 抛异常", dict(verify_fn=boom, measure_fn=_fake_measure), "verify_error"),
            (
                "verify 判不通过",
                dict(verify_fn=lambda c, s: {"verified": False, "validator_used": "guard"},
                     measure_fn=_fake_measure),
                "verification_failed",
            ),
            ("缺 measure_fn", dict(verify_fn=None, measure_fn=None), "no_measure_fn"),
        ]
        seen = []
        for label, kwargs, token in cases:
            log: list[dict[str, Any]] = []
            result = handle_reward_request(_reward_request(), audit_log=log, **kwargs)
            _check(result.penalty, f"{label}: penalty flag not set")
            _check(
                result.speedup_ratio == PENALTY_SPEEDUP_RATIO,
                f"{label}: speedup_ratio={result.speedup_ratio}",
            )
            _check(not result.adopt, f"{label}: adopt must be False")
            _check(token in result.error, f"{label}: error={result.error!r} 缺 {token}")
            _check(len(log) == 1, f"{label}: penalty not audited")
            seen.append(f"{label}→{result.timing_method}")
        return "三条失败路径均返回结构化罚分（不抛异常）：" + " / ".join(seen)

    def s3(ctx: dict[str, Any]) -> str:
        from reward_service.server import handle_reward_request

        log: list[dict[str, Any]] = []
        kwargs = dict(
            measure_fn=_fake_measure,
            verify_fn=lambda c, s: {"verified": True, "validator_used": "static_guard"},
        )
        first = handle_reward_request(_reward_request(), audit_log=log, **kwargs)
        second = handle_reward_request(_reward_request(), audit_log=log, **kwargs)
        _check(len(log) == 1, f"duplicate audit rows={len(log)}")
        _check(first.audit_id == second.audit_id, "audit_id not deterministic")
        _check(
            abs(second.speedup_ratio - first.speedup_ratio) < 1e-12,
            f"cached replay differs: {first.speedup_ratio} vs {second.speedup_ratio}",
        )
        return f"同请求重放命中缓存（audit_id={first.audit_id}，台账仍 1 行）"

    def s4(ctx: dict[str, Any]) -> str:
        import json
        import socket
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from reward_service.client import RewardServiceClient

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - stdlib naming
                length = int(self.headers.get("Content-Length", 0))
                json.loads(self.rfile.read(length).decode() or "{}")
                body = json.dumps(
                    {
                        "schema_version": "reward_service_v1",
                        "speedup_ratio": 1.42,
                        "verified": True,
                        "adopt": True,
                        "timing_method": "interleaved_mad_v1",
                        "validator_used": "static_guard",
                        "audit_id": "e2e-http-stub",
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        try:
            server = HTTPServer(("127.0.0.1", 0), _Handler)
        except OSError as exc:
            return (DEGRADED, f"本地 socket 不可用，跳过 HTTP 通路实测：{exc}")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RewardServiceClient(server_url=f"http://127.0.0.1:{port}", timeout_s=10.0)
            result = client.compute_reward(_reward_request())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        _check(not result.penalty, f"http penalty: {result.error}")
        _check(abs(result.speedup_ratio - 1.42) < 1e-9, f"ratio={result.speedup_ratio}")
        _check(result.audit_id == "e2e-http-stub", f"audit_id={result.audit_id}")
        _check(result.adopt, "adopt lost over the wire")

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
        sock.close()
        dead = RewardServiceClient(
            server_url=f"http://127.0.0.1:{dead_port}", timeout_s=2.0
        ).compute_reward(_reward_request())
        _check(dead.penalty, "connection failure must degrade to penalty")
        _check(dead.speedup_ratio == 0.0, f"penalty ratio={dead.speedup_ratio}")
        _check("connection" in dead.error, f"error={dead.error!r}")
        return (
            "HTTP/JSON 端到端（127.0.0.1 临时端口）返回 ratio=1.42；"
            "连不上时降级为罚分而非抛错"
        )

    def s5(ctx: dict[str, Any]) -> str:
        import json

        from scripts.run_baseline_suite import aggregate_baseline, make_cell, run_baseline_suite

        problems = [
            {"id": "p_matmul", "family": "matmul", "source": "matmul_ref"},
            {"id": "p_reduction", "family": "reduction", "source": "reduction_ref"},
        ]

        def runner(problem, platform, seeds, rounds):
            speedups = [1.25, 1.10, 0.95, 1.30] if platform == "musa" else [1.05, 0.90, 1.02]
            return make_cell(
                problem,
                platform,
                candidates=seeds * rounds,
                verified=len(speedups),
                speedups=speedups,
                wall_seconds=12.5,
                contract_digest=ctx_get_digest(),
                error_counts={"generation_error": 1},
            )

        report = run_baseline_suite(
            problems,
            ("cuda", "musa"),
            seeds=2,
            rounds=2,
            created_at="2026-11-24T00:00:00Z",
            environment_snapshot={"platform": "cpu-e2e"},
            runner=runner,
        )
        _check(len(report.cells) == 4, f"cells={len(report.cells)}")
        _check(report.candidates_per_run == 4, f"candidates_per_run={report.candidates_per_run}")
        for cell in report.cells:
            _check(
                cell.binding_kind == "contract_digest",
                f"{cell.problem_id}/{cell.platform} binding={cell.binding_kind}",
            )
            _check(cell.binding_value, "empty binding value")
            _check(0.0 <= cell.corr <= 1.0, f"corr out of range: {cell.corr}")
        musa = [c for c in report.cells if c.platform == "musa"]
        _check(all(c.fast_p == 0.75 for c in musa), f"musa fast_p={[c.fast_p for c in musa]}")
        md = aggregate_baseline(report, out_dir / "baseline_M-A.md")
        _check(md.exists(), f"baseline md missing: {md}")
        text = md.read_text(encoding="utf-8")
        _check("基线报告" in text, "baseline md missing title")
        _check("matmul" in text and "reduction" in text, "baseline md missing families")
        replay = run_baseline_suite(
            problems,
            ("cuda", "musa"),
            seeds=2,
            rounds=2,
            created_at="2026-11-24T00:00:00Z",
            environment_snapshot={"platform": "cpu-e2e"},
            runner=runner,
        )
        _check(report.sha256() == replay.sha256(), "baseline sha256 not deterministic")
        json.dump(
            report.to_dict(),
            (out_dir / "baseline_M-A.json").open("w", encoding="utf-8"),
            indent=2,
            sort_keys=True,
        )
        return (
            f"4 个 (算子×平台) 单元：corr 连续可算、fast_p 对齐、绑定 contract_digest；"
            f"sha256={report.sha256()} 可重放"
        )

    def s6(ctx: dict[str, Any]) -> str:
        import sqlite3

        from scripts.e2e.seed_ledger import build_seed_ledger
        from scripts.productivity import (
            MIN_GAIN_PCT,
            PLAN_EXPORTABLE_PER_RUN_HIGH,
            PLAN_EXPORTABLE_PER_RUN_LOW,
            PLAN_TARGET_SAMPLES,
            cmd_productivity,
            render_productivity_md,
        )

        db_path = out_dir / "ledger.db"
        build_seed_ledger(db_path)
        conn = sqlite3.connect(str(db_path))
        try:
            report = cmd_productivity(conn, created_at="2026-11-24T00:00:00Z")
            manual = conn.execute(
                f"""
                SELECT COUNT(DISTINCT r.id), COUNT(a.id),
                       SUM(CASE WHEN m.kernel_ms IS NOT NULL AND m.baseline_ms IS NOT NULL
                                AND (m.baseline_ms - m.kernel_ms) / m.baseline_ms * 100.0
                                    >= {MIN_GAIN_PCT}
                           THEN 1 ELSE 0 END)
                FROM experiment_runs r
                JOIN experiment_workloads w ON r.workload_id = w.id
                LEFT JOIN experiment_attempts a ON a.run_id = r.id
                LEFT JOIN experiment_measurements m ON m.attempt_id = a.id
                """
            ).fetchone()
        finally:
            conn.close()

        _check(report.runs == manual[0], f"runs={report.runs} vs sql {manual[0]}")
        _check(report.attempts == manual[1], f"attempts={report.attempts} vs sql {manual[1]}")
        _check(
            report.exportable == (manual[2] or 0),
            f"exportable={report.exportable} vs sql {manual[2] or 0}",
        )
        _check(report.exportable >= 1, "seed ledger produced no exportable attempt")
        _check(
            abs(report.pass_rate - report.verified / report.attempts) < 1e-12,
            f"pass_rate={report.pass_rate}",
        )
        _check(
            report.plan_estimate_runs
            == f"{int(PLAN_TARGET_SAMPLES / PLAN_EXPORTABLE_PER_RUN_HIGH)}-"
               f"{int(PLAN_TARGET_SAMPLES / PLAN_EXPORTABLE_PER_RUN_LOW)}",
            f"plan_estimate_runs={report.plan_estimate_runs}",
        )
        if report.exportable_per_run:
            _check(
                abs(report.supply_runs_for_20k - PLAN_TARGET_SAMPLES / report.exportable_per_run)
                < 1e-9,
                f"supply_runs_for_20k={report.supply_runs_for_20k}",
            )
        _check(report.cross_check_status in ("ok", "unavailable"), report.cross_check_status)
        md = render_productivity_md(report, out_dir / "productivity_M-A.md")
        _check(Path(md).exists(), f"productivity md missing: {md}")
        text = Path(md).read_text(encoding="utf-8")
        _check("计划估算" in text, "productivity md missing plan row")
        _check(report.by_platform and report.by_family, "bucket breakdown empty")
        return (
            f"runs={report.runs}/attempts={report.attempts}/verified={report.verified}"
            f"/exportable={report.exportable}（阈值 ≥{MIN_GAIN_PCT}%）；"
            f"跨校验={report.cross_check_status}；shá={report.sha256()}"
        )

    def ctx_get_digest() -> str:
        from triton_kernel_agent.task_contract import build_task_contract

        return build_task_contract(
            "def matmul(a, b):\n    return a @ b\n",
            "import torch\n\ndef matmul(a, b):\n    return torch.matmul(a, b)\n",
            direction="forward",
        ).digest()

    ch.run(1, "handle_reward_request（复用 interleaved_pair）", s1)
    ch.run(2, "罚分负控（三条失败路径不抛错）", s2)
    ch.run(3, "audit_log 幂等（同请求只记一次）", s3)
    ch.run(4, "RewardServiceClient（HTTP 通路 + 断连罚分）", s4)
    ch.run(5, "run_baseline_suite + aggregate_baseline", s5)
    ch.run(6, "cmd_productivity + render_productivity_md", s6)
    return ch


# ---------------------------------------------------------------------------
# main：六链汇总 + 产物落盘
# ---------------------------------------------------------------------------

_CHAINS = [
    ("E0-1", run_e0_1),
    ("E0-2", run_e0_2),
    ("E0-3", run_e0_3),
    ("E0-4", run_e0_4),
    ("E0-5", run_e0_5),
    ("E0-6", run_e0_6),
]


def _render_summary_md(summaries: list[dict[str, Any]], out_md: Path) -> Path:
    lines = [
        "# E0 六链 e2e 汇总",
        "",
        f"> 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        "",
        "| 链 | 标题 | 步骤 | PASS | DEGRADED | FAIL | 结论 |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        c = s["counts"]
        lines.append(
            f"| {s['chain']} | {s['title']} | {s['steps']} | "
            f"{c.get('PASS', 0)} | {c.get('DEGRADED', 0)} | {c.get('FAIL', 0)} | {s['status']} |"
        )
    lines += ["", "## 逐步明细", ""]
    for s in summaries:
        lines.append(f"### {s['chain']} {s['title']}（{s['status']}）")
        lines.append("")
        for r in s["results"]:
            mark = {"PASS": "✅", "DEGRADED": "⚠️", "FAIL": "❌"}.get(r["status"], "?")
            note = r.get("detail") or r.get("error") or ""
            lines.append(f"- {mark} step {r['step']} {r['name']}：{note}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="E0 六链 e2e driver")
    ap.add_argument("--only", default="", help="只跑某条链，如 E0-3")
    ap.add_argument(
        "--out",
        default="",
        help="产物根目录（默认 e2e_results/E0_<YYYYMMDD>）",
    )
    args = ap.parse_args(argv)

    base = (
        Path(args.out)
        if args.out
        else REPO_ROOT / "e2e_results" / f"E0_{date.today():%Y%m%d}"
    )
    base.mkdir(parents=True, exist_ok=True)

    selected = [c for c in _CHAINS if not args.only or c[0] == args.only]
    if not selected:
        print(f"未知链：{args.only}（可选：{[c[0] for c in _CHAINS]}）")
        return 2

    summaries: list[dict[str, Any]] = []
    for chain_id, fn in selected:
        print(f"== {chain_id} ==")
        ch = fn(base / chain_id)
        summary = ch.summary()
        summary["results"] = [r.to_dict() for r in ch.results]
        summaries.append(summary)
        counts = summary["counts"]
        print(
            f"   结论={summary['status']}（PASS={counts.get('PASS', 0)} "
            f"DEGRADED={counts.get('DEGRADED', 0)} FAIL={counts.get('FAIL', 0)}）"
        )

    md = _render_summary_md(summaries, base / "summary.md")
    js = base / "summary.json"
    js.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"汇总：{md}")
    print(f"JSON：{js}")

    overall_fail = any(s["status"] == "FAIL" for s in summaries)
    return 1 if overall_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
