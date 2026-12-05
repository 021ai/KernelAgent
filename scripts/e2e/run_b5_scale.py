"""B5: one-click MUSA data-generation harness (10 families / >=100 entries).

Why this script exists
----------------------
The memo ``阶段1_回顾复盘_四问备忘.md`` §4.2 lists the last open item as
**scale**: ``>=2 platforms / >=10 families / >=100 entries``.  Every other
gap (A1-A14) is closed and committed, but the real chain
``generate -> verify -> benchmark -> optimize -> certify -> export`` has only
ever been driven by hand, three families at a time, with the results landing
in throwaway directories.  This script is the single entry point that drives
the whole chain on real MUSA hardware and then *proves* the acceptance
criteria from the store, not from the model's self-report.

Pipeline
--------
1. **discover**  - enumerate operator families from
   ``governance/e1_6_problems/*.py``.  The family is read from the explicit
   ``KERNELAGENT_OPERATOR_FAMILY`` declaration (falling back to the keyword
   scan), because a reference body that legitimately calls ``torch.matmul``
   inside an attention/convolution/moe implementation would otherwise be
   classified as ``matmul`` and collapse distinct families onto one
   ``semantic_type``.
2. **migrate**   - open the main store through ``SQLiteExperienceStore`` so
   ``_migrate()`` retrofits ``reference_source`` and ``initialize()`` creates
   the gate-1 tables (``hw_kb_entries`` / ``hw_kb_probe_events``).  A store
   that predates A11/A12 would otherwise fail every insert.
3. **gate 1**    - run real A/B mechanism probes (``run_probe``) so the store
   holds ``certification_state='certified'`` entries.  This must happen
   *before* gate 2: ``certify_samples()`` activates gate 1 as soon as
   ``hw_kb_entries`` has any row, and then rejects every attempt whose
   platform has no certified entry.
4. **generate**  - per family: seed kernel via ``TritonKernelAgent``, then the
   real optimization loop via ``OptimizationManager``.  Attempts land in the
   main store, so ``direction`` (A1), real ``parent_ref`` (A7),
   ``reference_source`` (A11) and ``config_changes`` (A14) are all populated.
5. **export**    - ``run_export()`` turns the ledger into
   ``sft_samples.jsonl`` / ``rl_prompts.jsonl`` / ``certify_report.json``.
6. **accept**    - re-read the store and the export artifacts and print every
   acceptance metric with a PASS/FAIL verdict.

Resumability
------------
One attempt costs ~10 minutes on MUSA (measured: E1-6-opt3 matmul, 2 rounds,
1925.9s), so a 100-attempt run is a multi-hour job.  ``progress.json`` in the
output directory records per-family completion, and ``--resume`` skips a
family that already reached its attempt target.  ``--smoke`` runs one family
for one round to validate the harness before committing to the full run.

Run from the KernelAgent root:

    export PYTHONPATH=$PWD
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0

    # 1. validate the harness without spending LLM budget
    python -m scripts.e2e.run_b5_scale --dry-run

    # 2. one family, one round, one worker (~10 min)
    python -m scripts.e2e.run_b5_scale --smoke

    # 3. the real run: 12 families x 5 rounds x 2 workers = 120 attempts
    python -m scripts.e2e.run_b5_scale --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Load .env BEFORE argparse reads OPENAI_MODEL.
#
# ``--openai-model``'s default is ``os.getenv("OPENAI_MODEL", "claude-opus-4.5")``
# and argparse evaluates that default at parse time.  ``TritonKernelAgent``
# calls ``load_dotenv()`` itself, so the *seed* stage always picked up the real
# model -- but the optimization stage is handed ``args.openai_model``, which
# without this call had already fallen back to the hardcoded
# "claude-opus-4.5".  The 2026-12-04 run lost all 100 optimization attempts to
# ``No available provider for model 'claude-opus-4.5'`` for exactly this
# reason: every family reported ``ok`` while producing only its seed baseline.
#
# ``run_musa_opt_experience.py`` has carried this fix since E1-6; this script
# was written later and missed it.
try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except Exception:  # noqa: BLE001 - .env is optional
    pass

PROBLEMS_DIR = _ROOT / "governance" / "e1_6_problems"
DEFAULT_OUT_DIR = _ROOT / "e2e_results" / "B5_20261203"
PROGRESS_FILENAME = "progress.json"
REPORT_FILENAME = "b5_scale_report.md"
SUMMARY_FILENAME = "b5_scale_summary.json"

# ---------------------------------------------------------------------------
# Acceptance thresholds (memo §4.2 + realization_task_table.md §4)
# ---------------------------------------------------------------------------
MIN_FAMILIES = 10
MIN_ATTEMPTS = 100
MIN_PASS_RATE = 0.60
MIN_PURITY = 0.90
MIN_GATE1_CERTIFIED = 3
MIN_PARENT_REF_RATE = 0.50
MIN_CLAIM_CLASSIFIED_RATE = 0.80
MIN_CONFIG_CHANGES_RATE = 0.50

# Families whose reference accumulates over a long reduction need a looser
# tolerance than the dtype default: on MUSA the fp32 matmul reference is
# itself only accurate to ~8.5e-2 absolute (measured in E1-6).  Families that
# are pure elementwise/reduction keep the dtype default so a wrong kernel
# cannot slip through a widened gate.
TOLERANCE_BY_FAMILY: dict[str, dict[str, float]] = {
    "matmul": {"rtol": 1e-2, "atol": 1e-1},
    "group_gemm": {"rtol": 1e-2, "atol": 1e-1},
    "convolution": {"rtol": 1e-2, "atol": 1e-1},
    "attention": {"rtol": 1e-2, "atol": 1e-1},
    "moe": {"rtol": 1e-2, "atol": 1e-1},
    # --- expansion families (2026-12-05) -------------------------------------
    # Same reasoning as above: these references accumulate over a long
    # reduction or chain transcendental functions, so the fp32 result on MUSA
    # is itself only accurate to ~1e-2 relative.  A pure elementwise family
    # (``gelu`` is the only borderline case) stays out of this table so a
    # wrong kernel cannot slip through a widened gate.
    "bmm": {"rtol": 1e-2, "atol": 1e-1},
    "causal_attention": {"rtol": 1e-2, "atol": 1e-1},
    "conv_transpose": {"rtol": 1e-2, "atol": 1e-1},
    "cross_entropy": {"rtol": 1e-2, "atol": 1e-1},
    "log_softmax": {"rtol": 1e-2, "atol": 1e-1},
    "softmax_backward": {"rtol": 1e-2, "atol": 1e-1},
    "layernorm_backward": {"rtol": 1e-2, "atol": 1e-1},
    "rmsnorm_backward": {"rtol": 1e-2, "atol": 1e-1},
    "rope": {"rtol": 1e-2, "atol": 1e-1},
    "cumsum": {"rtol": 1e-2, "atol": 1e-1},
    # --- second expansion wave (2026-12-05) ----------------------------------
    # ``conv1d`` accumulates over CHANNELS * KERNEL terms, ``gelu_backward``
    # chains erf/exp, and ``topk`` compares values that a kernel may produce in
    # a different but equally valid order.  ``silu``/``sigmoid``/``tanh`` are
    # pointwise and stay at the dtype default, as does ``max_pool`` (max is
    # order-independent) and ``index_select``/``scatter_add`` (pure copies).
    "conv1d": {"rtol": 1e-2, "atol": 1e-1},
    "gelu_backward": {"rtol": 1e-2, "atol": 1e-1},
    "topk": {"rtol": 1e-2, "atol": 1e-1},
}

LOG = logging.getLogger("data-pipeline-transform")


# ---------------------------------------------------------------------------
# Store helpers
# ---------------------------------------------------------------------------
def _db_path() -> Path:
    """Same default the agent / OptimizationManager use."""
    return Path(
        os.getenv(
            "KERNEL_AGENT_EXPERIENCE_DB",
            str(_ROOT / ".kernelagent" / "experiences.sqlite3"),
        )
    )


def _ensure_schema(db_path: Path) -> None:
    """Open the store once so migrations and gate-1 DDL are applied.

    ``SQLiteExperienceStore.__init__`` runs ``initialize_experiments`` which
    executes the schema, the gate-1 DDL and ``_migrate()``.  Without this a
    store created before A11/A12 keeps the 6-column ``experiment_workloads``
    and every insert fails with "table has 6 columns but 7 values".
    """
    from triton_kernel_agent.experience.store import SQLiteExperienceStore

    SQLiteExperienceStore(db_path)
    LOG.info("store: schema + gate-1 DDL applied -> %s", db_path)


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _attempt_stats(db_path: Path, platform: str, since: str = "") -> dict[str, Any]:
    """Attempt counts overall and per family, straight from the ledger.

    ``since`` scopes every count to attempts created at or after that ISO-8601
    timestamp.  Without it the acceptance metrics are polluted by every earlier
    run in the same store: a two-family run then reports the families and
    attempts of all history, so ``pass_rate`` is computed over the wrong
    denominator and families that were never run this time still show up.
    """
    stats: dict[str, Any] = {"total": 0, "by_family": {}, "parent_ref_real": 0,
                             "direction_known": 0, "config_changes": 0,
                             "claims_classified": 0, "claims_total": 0}
    if not db_path.is_file():
        return stats
    conn = _connect(db_path)
    try:
        if not _table_exists(conn, "experiment_attempts"):
            return stats
        base = (
            " FROM experiment_attempts a"
            " JOIN experiment_runs r ON r.id = a.run_id"
            " JOIN experiment_workloads w ON w.id = r.workload_id"
        )
        where = " WHERE w.platform = ?"
        params: list[Any] = [platform]
        if since:
            where += " AND a.created_at >= ?"
            params.append(since)
        stats["total"] = int(conn.execute(
            "SELECT COUNT(*)" + base + where, tuple(params)
        ).fetchone()[0])
        for row in conn.execute(
            "SELECT w.semantic_type AS family, COUNT(*) AS n" + base
            + where + " GROUP BY w.semantic_type ORDER BY w.semantic_type",
            tuple(params),
        ):
            stats["by_family"][str(row["family"])] = int(row["n"])
        # A7: parent_ref must be a real ledger attempt id, not a round label.
        stats["parent_ref_real"] = int(conn.execute(
            "SELECT COUNT(*)" + base
            + where + " AND a.parent_ref IN"
            " (SELECT id FROM experiment_attempts) AND a.parent_ref <> ''",
            tuple(params),
        ).fetchone()[0])
        # A1: the declared direction must reach the ledger.  It lives inside
        # the workload contract, not in an attempts column, so it has to be
        # read out of the JSON rather than filtered in SQL.
        for row in conn.execute(
            "SELECT w.contract_json AS contract" + base + where,
            tuple(params),
        ):
            try:
                contract = json.loads(row["contract"] or "{}")
            except ValueError:
                continue
            if contract.get("direction") in {"forward", "backward", "joint"}:
                stats["direction_known"] += 1
        # A14: config_changes must be a non-empty object.
        stats["config_changes"] = int(conn.execute(
            "SELECT COUNT(*)" + base
            + where + " AND a.config_changes_json IS NOT NULL"
            " AND TRIM(a.config_changes_json) NOT IN ('', '{}', '[]', 'null')",
            tuple(params),
        ).fetchone()[0])
        # A10: claims must carry a real type, not the 'unclassified' fallback.
        # Claims are not joined to attempts, so they are scoped by their own
        # ``created_at`` column.
        if _table_exists(conn, "experiment_claims"):
            claim_where = ""
            claim_params: list[Any] = []
            if since:
                claim_where = " WHERE created_at >= ?"
                claim_params.append(since)
            stats["claims_total"] = int(conn.execute(
                "SELECT COUNT(*) FROM experiment_claims" + claim_where,
                tuple(claim_params),
            ).fetchone()[0])
            stats["claims_classified"] = int(conn.execute(
                "SELECT COUNT(*) FROM experiment_claims"
                + (claim_where + " AND" if claim_where else " WHERE")
                + " claim_type IS NOT NULL AND claim_type <> 'unclassified'",
                tuple(claim_params),
            ).fetchone()[0])
    finally:
        conn.close()
    return stats


def _gate1_states(db_path: Path) -> dict[str, str]:
    """``entry_id -> certification_state`` for the gate-1 knowledge base."""
    if not db_path.is_file():
        return {}
    conn = _connect(db_path)
    try:
        if not _table_exists(conn, "hw_kb_entries"):
            return {}
        return {
            str(row["entry_id"]): str(row["certification_state"])
            for row in conn.execute(
                "SELECT entry_id, certification_state FROM hw_kb_entries"
            )
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Family discovery
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Family:
    """One operator family to drive through the real loop."""

    name: str
    problem_id: str
    path: Path
    source: str


def _discover_families(selected: list[str] | None = None) -> list[Family]:
    """Enumerate problem files and resolve each one's declared family."""
    from triton_kernel_agent.experience.signature import (
        _semantic_type,
        declared_operator_family,
    )

    families: list[Family] = []
    seen: dict[str, str] = {}
    for path in sorted(PROBLEMS_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        source = path.read_text(encoding="utf-8")
        name = declared_operator_family(source) or _semantic_type(source)
        if name in {"unknown", ""}:
            LOG.warning("discover: %s has no resolvable family, skipped", path.name)
            continue
        if name in seen:
            # Two files claiming one family would silently halve the family
            # count the acceptance gate is measured on.
            raise ValueError(
                f"duplicate family {name!r}: {seen[name]} and {path.name}"
            )
        seen[name] = path.name
        families.append(Family(name, f"b5_{path.stem}", path, source))
    if selected:
        wanted = {s.strip() for s in selected if s.strip()}
        unknown = wanted - {f.name for f in families}
        if unknown:
            raise ValueError(
                f"unknown families {sorted(unknown)}; available: "
                f"{sorted(f.name for f in families)}"
            )
        families = [f for f in families if f.name in wanted]
    if not families:
        raise ValueError(f"no problem files found under {PROBLEMS_DIR}")
    return families


# ---------------------------------------------------------------------------
# Gate 1: real A/B mechanism probes
# ---------------------------------------------------------------------------
# Every timing sample is taken by a spawned subprocess, never in the driver's
# own interpreter, so the probe stays process-independent.  The tolerance is
# an argv so a bf16 probe can widen it without editing the script.
_PROBE_MEASURE_SCRIPT = r'''
import importlib.util
import json
import sys
from statistics import median

import torch
import torch_musa  # noqa: F401

REPEAT = int(sys.argv[2])
RTOL = float(sys.argv[3])
ATOL = float(sys.argv[4])
torch.musa.set_device(0)

spec = importlib.util.spec_from_file_location("probe_src", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for _ in range(3):
    mod.run()
torch.musa.synchronize()

samples = []
for _ in range(3):
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(REPEAT):
        mod.run()
    end.record()
    torch.musa.synchronize()
    samples.append(start.elapsed_time(end) / REPEAT)

out = mod.run()
ref = mod.reference()
correct = bool(torch.allclose(out, ref, rtol=RTOL, atol=ATOL))
print(json.dumps({"samples_ms": samples, "time_ms": median(samples),
                  "correct": correct, "device": torch.musa.get_device_name(0)}))
'''

# Mechanism ON: reduced-precision GEMM on the tensor-core path.
_PROBE_GEMM_ON = '''\
import torch

SHAPE = {shape}
DTYPE = torch.{dtype}


def _inputs():
    gen = torch.Generator().manual_seed(20261203)
    x = torch.randn(SHAPE, SHAPE, generator=gen)
    y = torch.randn(SHAPE, SHAPE, generator=gen)
    return x.to(DTYPE).to("musa"), y.to(DTYPE).to("musa")


_LHS, _RHS = _inputs()


def run():
    return torch.mm(_LHS, _RHS).float()


def reference():
    return torch.mm(_LHS.float(), _RHS.float())
'''

# Mechanism OFF: the same product on the fp32 pipeline.
_PROBE_GEMM_OFF = '''\
import torch

SHAPE = {shape}


def _inputs():
    gen = torch.Generator().manual_seed(20261203)
    x = torch.randn(SHAPE, SHAPE, generator=gen)
    y = torch.randn(SHAPE, SHAPE, generator=gen)
    return x.to("musa"), y.to("musa")


_LHS, _RHS = _inputs()


def run():
    return torch.mm(_LHS, _RHS)


def reference():
    return torch.mm(_LHS, _RHS)
'''


def _as_base_comment(source: str) -> str:
    return "\n".join(
        "#" if not line.strip() else "# " + line
        for line in source.strip("\n").splitlines()
    )


def _with_base(a_source: str, b_source: str) -> str:
    return a_source.rstrip("\n") + "\n\n# base:\n" + _as_base_comment(b_source) + "\n"


@dataclass(frozen=True)
class ProbeSpec:
    """One gate-1 mechanism entry plus the tolerance its A/B probe needs."""

    entry_id: str
    mechanism: str
    example: str
    dtype: str
    shape: int
    rtol: float
    atol: float


def _probe_entries() -> list[ProbeSpec]:
    """The gate-1 probes: distinct measured instances of one mechanism.

    Each entry is a genuinely different measured mechanism instance: the
    reduced-precision tensor-core path at two dtypes and two shape regimes.
    ``mechanism_dedup_key`` folds in ``applicability``, so the shape variants
    are distinct knowledge units rather than duplicates.
    """
    specs = [
        ("b5_fp16_gemm_2048", "float16", 2048, 1e-2, 1e-1),
        ("b5_bf16_gemm_2048", "bfloat16", 2048, 2e-2, 2e-1),
        ("b5_fp16_gemm_1024", "float16", 1024, 1e-2, 1e-1),
        ("b5_bf16_gemm_1024", "bfloat16", 1024, 2e-2, 2e-1),
    ]
    entries: list[ProbeSpec] = []
    for entry_id, dtype, shape, rtol, atol in specs:
        mechanism = (
            f"On MUSA, a square GEMM dominated by the fp32 pipeline can be moved "
            f"to the {dtype} tensor-core path for a large, measured win."
        )
        example = _with_base(
            _PROBE_GEMM_ON.format(shape=shape, dtype=dtype),
            _PROBE_GEMM_OFF.format(shape=shape),
        )
        entries.append(ProbeSpec(entry_id, mechanism, example, dtype, shape,
                                 rtol, atol))
    return entries


def _make_probe_runner(workdir: Path, script: Path, repeat: int, rtol: float, atol: float):
    """Build the ``runner(harness, platform)`` the probe injects."""
    from triton_kernel_agent.measurement_policy import interleaved_pair

    correctness: dict[str, bool] = {}
    devices: set[str] = set()

    def measure(path: Path) -> dict:
        try:
            result = subprocess_run(
                [sys.executable, str(script), str(path), str(repeat),
                 repr(rtol), repr(atol)],
                timeout=600,
            )
        except Exception as exc:  # noqa: BLE001 - a probe must never crash the run
            return {"time_ms": float("inf"), "samples_ms": [],
                    "error": f"probe measurement failed: {exc}"}
        if result.returncode != 0:
            return {"time_ms": float("inf"), "samples_ms": [],
                    "error": f"probe exited {result.returncode}: "
                             f"{(result.stderr or result.stdout)[-400:]}"}
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            return {"time_ms": float("inf"), "samples_ms": [],
                    "error": f"unparseable probe output: {exc}"}
        correctness[str(path)] = bool(payload["correct"])
        devices.add(payload.get("device", ""))
        return {"time_ms": float(payload["time_ms"]),
                "samples_ms": [float(v) for v in payload["samples_ms"]]}

    def runner(harness, platform: str) -> dict:
        a_path = workdir / f"{harness.entry_id}_a.py"
        b_path = workdir / f"{harness.entry_id}_b.py"
        a_path.write_text(harness.kernel_a, encoding="utf-8")
        b_path.write_text(harness.kernel_b, encoding="utf-8")
        before, after = interleaved_pair(measure, b_path, a_path)
        if before.get("error") or after.get("error"):
            return {"correctness_a": False, "correctness_b": False,
                    "gain_pct": 0.0,
                    "error": before.get("error") or after.get("error")}
        comparison = after["comparison"]
        (workdir / f"{harness.entry_id}_comparison.json").write_text(
            json.dumps({"parent_B_ms": before["time_ms"],
                        "candidate_A_ms": after["time_ms"],
                        "comparison": comparison,
                        "samples_b_ms": before["samples_ms"],
                        "samples_a_ms": after["samples_ms"]}, indent=2),
            encoding="utf-8",
        )
        return {
            "correctness_a": correctness.get(str(a_path), False),
            "correctness_b": correctness.get(str(b_path), False),
            "gain_pct": float(comparison.get("gain_pct") or 0.0),
            "error": "" if comparison.get("adopt") else (
                f"probe status={comparison.get('status')} "
                f"reason={comparison.get('reason')}"
            ),
            "comparison": comparison,
            "device": sorted(devices),
        }

    return runner


def subprocess_run(cmd: list[str], *, timeout: int):
    """Thin wrapper so the runner stays importable without ``subprocess`` at top."""
    import subprocess

    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _run_gate1(db_path: Path, out_dir: Path, repeat: int) -> list[dict[str, Any]]:
    """Probe every gate-1 entry and return the per-entry reports."""
    from triton_kernel_agent.experience.hw_kb.entry import HWKBEntry
    from triton_kernel_agent.experience.hw_kb.probe import run_probe

    workdir = out_dir / "gate1_work"
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "measure_source.py"
    script.write_text(_PROBE_MEASURE_SCRIPT, encoding="utf-8")
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")

    reports: list[dict[str, Any]] = []
    for spec in _probe_entries():
        entry = HWKBEntry(
            entry_id=spec.entry_id,
            mechanism=spec.mechanism,
            applicability={
                "platform": "musa",
                "dtype": [spec.dtype, "float32"],
                "shape": f"square GEMM {spec.shape}x{spec.shape}",
            },
            trigger_symptoms=(
                "A square GEMM dominates the MUSA profile and the pipeline is fp32."
            ),
            minimal_runnable_example=spec.example,
            known_limitations=(
                "Reduced-precision accumulation trades accuracy; only valid when "
                "the caller's tolerance is >= 1e-2 and the operands fit the "
                "reduced-precision range."
            ),
            target_platform="musa",
            sources=(
                {"class": "public_api", "ref": "torch.mm / torch.Tensor.to"},
                {"class": "repo_probe", "ref": "scripts/e2e/run_b5_scale.py"},
            ),
        )
        runner = _make_probe_runner(workdir, script, repeat, spec.rtol, spec.atol)
        try:
            # ``platform_config`` must be the plain string: ``run_probe`` reads
            # ``platform_id``/``platform`` off the object and falls back to
            # ``str(obj)``, which for a PlatformConfig dataclass is a repr and
            # would never match the ledger's ``platform='musa'``.
            report = run_probe(
                entry,
                platform_config="musa",
                db_path=db_path,
                out_dir=out_dir / "gate1" / spec.entry_id,
                runner=runner,
                created_at=f"{created}-{spec.entry_id}",
            )
        except Exception as exc:  # noqa: BLE001 - one entry must not kill gate 1
            LOG.exception(
                "gate 1 (verify): probe %s raised, entry recorded as not adopted",
                spec.entry_id,
            )
            reports.append({"entry_id": spec.entry_id, "adopt": False,
                            "gain_pct": 0.0,
                            "error": f"{type(exc).__name__}: {exc}"})
            continue
        payload = report.to_dict()
        reports.append(payload)
        LOG.info(
            "gate 1 (verify): %s adopt=%s gain=%.2f%% correct_a=%s correct_b=%s",
            spec.entry_id, report.adopt, report.gain_pct,
            report.correctness_a, report.correctness_b,
        )
    return reports


# ---------------------------------------------------------------------------
# Generation + optimization
# ---------------------------------------------------------------------------
def _apply_tolerance(family: str) -> dict[str, float]:
    """Install the family tolerance into the case-suite override env vars.

    The authoritative correctness gate is the ``suite_test`` companion that
    ``run_optimization`` appends, and it reads ``KERNELAGENT_VERIFY_RTOL`` /
    ``KERNELAGENT_VERIFY_ATOL`` via ``case_suite.default_tolerance()``.
    """
    tolerance = TOLERANCE_BY_FAMILY.get(family, {})
    for key, name in (("rtol", "KERNELAGENT_VERIFY_RTOL"),
                      ("atol", "KERNELAGENT_VERIFY_ATOL")):
        if key in tolerance:
            os.environ[name] = repr(float(tolerance[key]))
        else:
            os.environ.pop(name, None)
    return tolerance


def _run_family(
    family: Family,
    workdir: Path,
    *,
    rounds: int,
    workers: int,
    gpu_id: int,
    openai_model: str,
    db_path: Path,
) -> dict[str, Any]:
    """Seed + optimize one family; attempts land in the main store."""
    from triton_kernel_agent.opt_manager import OptimizationManager

    from scripts.e2e.run_musa_opt_experience import (
        _build_test_code,
        _generate_seed,
        _render_initial_kernel,
        _write_problem_file,
    )

    started = time.perf_counter()
    problem = {"id": family.problem_id, "family": family.name,
               "source": family.source}
    workdir.mkdir(parents=True, exist_ok=True)
    problem_file = _write_problem_file(workdir, problem)
    tolerance = _apply_tolerance(family.name)
    test_code = _build_test_code(problem)

    record: dict[str, Any] = {
        "family": family.name,
        "problem_id": family.problem_id,
        "status": "pending",
        "seed_generated": False,
        "rounds": rounds,
        "workers": workers,
        "tolerance": tolerance or {"policy": "torch_dtype_default"},
        "error": "",
    }

    initial_kernel = _generate_seed(problem, workdir, LOG)
    if not initial_kernel:
        record["status"] = "seed_failed"
        record["error"] = "seed kernel generation failed"
        record["wall_seconds"] = round(time.perf_counter() - started, 3)
        return record
    record["seed_generated"] = True
    (workdir / "seed_kernel.txt").write_text(initial_kernel, encoding="utf-8")

    # beam_search worker count must equal
    #   num_expanding_parents x num_bottlenecks x len(models) x samples_per_prompt
    # One top kernel means one parent, so the worker fan-out comes from
    # ``num_bottlenecks``: each worker explores a different bottleneck
    # hypothesis, which is what produces distinct attempts per round.
    strategy_config = {
        "num_top_kernels": 1,
        "num_expanding_parents": 1,
        "num_bottlenecks": workers,
        "samples_per_prompt": 1,
    }
    manager = OptimizationManager(
        strategy="beam_search",
        num_workers=workers,
        max_rounds=rounds,
        log_dir=workdir / "opt",
        strategy_config=strategy_config,
        openai_model=openai_model,
        platform="musa",
        gpu_ids=[gpu_id],
        experience_db_path=db_path,
        enable_experience_memory=True,
        # The manager picks its mp primitives from this kwarg BEFORE platform
        # resolution; without it cuda/fork primitives are used and
        # MusaWorkerRunner asserts (MUSA must use spawn).
        target_platform="musa",
        kernel_backend="musa",
        # A cold MUSA extension build alone takes ~30s, so the 30s default
        # times out every verification attempt.
        test_timeout_s=int(os.getenv("KERNELAGENT_TEST_TIMEOUT", "300")),
    )
    try:
        result = manager.run_optimization(
            initial_kernel=initial_kernel,
            problem_file=problem_file,
            test_code=test_code,
            max_rounds=rounds,
        )
        record["optimization"] = {
            "success": bool(result.get("success")),
            "best_time_ms": result.get("best_time_ms"),
            "total_rounds": result.get("total_rounds"),
            "top_kernels": len(result.get("top_kernels") or []),
            "worker_successes": result.get("worker_successes"),
            "worker_failures": result.get("worker_failures"),
        }
        # ``result["success"]`` is True whenever the seed baseline has a finite
        # time, so it stays True even when every optimization worker failed.
        # Treat "no worker ever succeeded" as a failure, otherwise a broken LLM
        # configuration is reported as ``ok`` and the run looks healthy while
        # producing nothing but seed baselines.
        worker_successes = result.get("worker_successes")
        if not result.get("success"):
            record["status"] = "optimization_failed"
        elif isinstance(worker_successes, int) and worker_successes == 0:
            record["status"] = "optimization_failed"
            record["error"] = (
                "no optimization worker succeeded; only the seed baseline was "
                "recorded (check the LLM model name and provider credentials)"
            )
        else:
            record["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - one family must not kill the run
        LOG.exception(
            "generate: %s optimization raised, family recorded as error",
            family.name,
        )
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["wall_seconds"] = round(time.perf_counter() - started, 3)
    return record


# ---------------------------------------------------------------------------
# Progress bookkeeping
# ---------------------------------------------------------------------------
def _load_progress(out_dir: Path) -> dict[str, Any]:
    path = out_dir / PROGRESS_FILENAME
    if not path.is_file():
        return {"families": {}, "gate1": [], "started_at": ""}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {"families": {}, "gate1": [], "started_at": ""}


def _save_progress(out_dir: Path, progress: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / PROGRESS_FILENAME).write_text(
        json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Acceptance
# ---------------------------------------------------------------------------
def _acceptance(
    db_path: Path,
    export_result: Any,
    platform: str,
    since: str = "",
) -> dict[str, Any]:
    """Re-read the store and the export artifacts; never trust the run's own log.

    ``since`` scopes the attempt statistics to this run.  Gate-1 certification
    is deliberately *not* scoped: it is a cumulative asset that stays valid
    across runs.
    """
    stats = _attempt_stats(db_path, platform, since=since)
    gate1 = _gate1_states(db_path)
    certified_gate1 = sum(1 for s in gate1.values() if s == "certified")

    report = export_result.certify_report if export_result is not None else {}
    total = int(report.get("total_attempts") or 0)
    certified = int(report.get("certified") or 0)
    pass_rate = float(report.get("pass_rate") or 0.0)
    purity = float(getattr(export_result, "purity", 0.0) or 0.0)
    validate_errors = list(getattr(export_result, "validate_errors", []) or [])
    leaks = list(getattr(export_result, "leaks", []) or [])

    families = len(stats["by_family"])
    attempts = int(stats["total"])
    parent_ref_rate = (stats["parent_ref_real"] / attempts) if attempts else 0.0
    claim_rate = (
        stats["claims_classified"] / stats["claims_total"]
        if stats["claims_total"] else 0.0
    )
    config_rate = (stats["config_changes"] / attempts) if attempts else 0.0

    checks = [
        ("families >= 10", families >= MIN_FAMILIES, f"{families}"),
        ("attempts >= 100", attempts >= MIN_ATTEMPTS, f"{attempts}"),
        ("gate-1 certified >= 3", certified_gate1 >= MIN_GATE1_CERTIFIED,
         f"{certified_gate1}"),
        ("gate-2 pass_rate >= 0.60", pass_rate >= MIN_PASS_RATE,
         f"{pass_rate:.3f} ({certified}/{total})"),
        ("export purity >= 0.90", purity >= MIN_PURITY, f"{purity:.3f}"),
        ("validate_errors == 0", not validate_errors, f"{len(validate_errors)}"),
        ("leaks == 0", not leaks, f"{len(leaks)}"),
        ("parent_ref real-id rate >= 0.50", parent_ref_rate >= MIN_PARENT_REF_RATE,
         f"{parent_ref_rate:.3f}"),
        ("claim classified rate >= 0.80",
         claim_rate >= MIN_CLAIM_CLASSIFIED_RATE, f"{claim_rate:.3f}"),
        ("config_changes non-empty rate >= 0.50",
         config_rate >= MIN_CONFIG_CHANGES_RATE, f"{config_rate:.3f}"),
    ]
    return {
        "checks": [{"name": n, "passed": bool(p), "value": v} for n, p, v in checks],
        "passed": all(p for _, p, _ in checks),
        "families": families,
        "attempts": attempts,
        "by_family": stats["by_family"],
        "gate1": gate1,
        "gate1_certified": certified_gate1,
        "certified": certified,
        "pass_rate": pass_rate,
        "purity": purity,
        "sft_rows": int(getattr(export_result, "sft_rows", 0) or 0),
        "rl_rows": int(getattr(export_result, "rl_rows", 0) or 0),
        "rejection_reasons": report.get("rejection_reasons", {}),
        "certified_by_family": report.get("certified_by_family", {}),
    }


def _write_report(out_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# B5 规模达标：MUSA 真机 10 族 / ≥100 条有效数据条目",
        "",
        f"- 生成时间: {summary['generated_at']}",
        f"- 经验库: `{summary['db_path']}`",
        f"- 平台: `{summary['platform']}`",
        f"- 统计口径: 仅统计 `created_at >= {summary.get('since') or '<全部>'}` 的 attempt",
        f"- 结论: **{'PASS' if summary['acceptance']['passed'] else 'FAIL'}**",
        "",
        "## 验收指标",
        "",
        "| 指标 | 阈值 | 实测 | 结论 |",
        "| --- | --- | --- | --- |",
    ]
    for check in summary["acceptance"]["checks"]:
        lines.append(
            f"| {check['name']} | — | {check['value']} | "
            f"{'✅' if check['passed'] else '❌'} |"
        )
    acc = summary["acceptance"]
    lines += [
        "",
        "## 族分布（attempt 数）",
        "",
        "| 族 | attempts |",
        "| --- | ---: |",
    ]
    for family, count in sorted(acc["by_family"].items()):
        lines.append(f"| `{family}` | {count} |")
    lines += [
        "",
        "## Gate-1 认证状态",
        "",
        "| 条目 | 状态 |",
        "| --- | --- |",
    ]
    if acc["gate1"]:
        for entry_id, state in sorted(acc["gate1"].items()):
            lines.append(f"| `{entry_id}` | {state} |")
    else:
        lines.append("| （空） | — |")
    lines += [
        "",
        "## Gate-2 拒绝原因分布",
        "",
        "| 原因 | 条数 |",
        "| --- | ---: |",
    ]
    reasons = acc["rejection_reasons"] or {}
    if reasons:
        for reason, count in sorted(reasons.items()):
            lines.append(f"| `{reason}` | {count} |")
    else:
        lines.append("| （无） | 0 |")
    lines += [
        "",
        "## 导出产物",
        "",
        f"- SFT 行: {acc['sft_rows']}",
        f"- RL 行: {acc['rl_rows']}",
        f"- purity: {acc['purity']:.3f}",
        "",
        "## 每族运行记录",
        "",
        "| 族 | 状态 | seed | rounds | workers | best_ms | wall_s |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rec in summary["families"]:
        opt = rec.get("optimization") or {}
        best = opt.get("best_time_ms")
        lines.append(
            f"| `{rec['family']}` | {rec['status']} | "
            f"{'✅' if rec.get('seed_generated') else '❌'} | "
            f"{rec.get('rounds', 0)} | {rec.get('workers', 0)} | "
            f"{best if best is not None else '—'} | {rec.get('wall_seconds', 0)} |"
        )
    (out_dir / REPORT_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
#: Fallback used only when neither ``--openai-model`` nor ``$OPENAI_MODEL`` is
#: available.  It must be a model the configured provider actually serves --
#: the previous hardcoded ``"claude-opus-4.5"`` was not, and every optimization
#: worker died with ``No available provider for model 'claude-opus-4.5'``.
FALLBACK_OPENAI_MODEL = "DeepSeek-V4.1-Flash"


def _default_openai_model() -> str:
    """Resolve the model name at argparse time, after ``.env`` is loaded."""
    return os.getenv("OPENAI_MODEL") or FALLBACK_OPENAI_MODEL


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="B5: one-click MUSA data generation (10 families / >=100 entries)"
    )
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                    help="absolute output directory (default: e2e_results/B5_20261203)")
    ap.add_argument("--work-dir", default="",
                    help="per-family work root (default: <out-dir>/work)")
    ap.add_argument("--families", default="",
                    help="comma-separated family subset (default: all discovered)")
    ap.add_argument("--rounds", type=int, default=5,
                    help="optimization rounds per family (default: 5)")
    ap.add_argument("--workers", type=int, default=2,
                    help="parallel workers per round (default: 2)")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--openai-model", default=_default_openai_model(),
                    help="LLM model name (default: $OPENAI_MODEL from .env)")
    ap.add_argument("--platform", default="musa")
    ap.add_argument("--probe-repeat", type=int, default=20,
                    help="inner repeat count for each gate-1 timing sample")
    ap.add_argument("--resume", action="store_true",
                    help="skip families already recorded as done in progress.json")
    ap.add_argument("--smoke", action="store_true",
                    help="1 family x 1 round x 1 worker, to validate the harness")
    ap.add_argument("--dry-run", action="store_true",
                    help="materialise problems/tests only; no LLM calls, no probes")
    ap.add_argument("--skip-gate1", action="store_true")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(args.work_dir).resolve() if args.work_dir else out_dir / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    db_path = _db_path()

    selected = [s for s in args.families.split(",") if s.strip()] or None
    families = _discover_families(selected)
    rounds = 1 if args.smoke else args.rounds
    workers = 1 if args.smoke else args.workers
    if args.smoke:
        families = families[:1]

    LOG.info("discover: %d families -> %s", len(families),
             [f.name for f in families])
    LOG.info("plan: %d families x %d rounds x %d workers -> %d attempts",
             len(families), rounds, workers, len(families) * rounds * workers)
    LOG.info("store: %s", db_path)

    progress = _load_progress(out_dir)
    if not progress.get("started_at"):
        progress["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # --- dry run: materialise everything, spend nothing ---------------------
    if args.dry_run:
        from scripts.e2e.run_musa_opt_experience import (
            _build_test_code,
            _write_problem_file,
        )

        for family in families:
            workdir = work_root / family.name
            problem = {"id": family.problem_id, "family": family.name,
                       "source": family.source}
            problem_file = _write_problem_file(workdir, problem)
            (workdir / "test_kernel.py").write_text(
                _build_test_code(problem), encoding="utf-8"
            )
            LOG.info("dry-run: materialised %s -> %s", family.name, problem_file)
        LOG.info("dry-run: %d families materialised under %s",
                 len(families), work_root)
        return 0

    _ensure_schema(db_path)

    # --- gate 1 -------------------------------------------------------------
    if not args.skip_gate1:
        LOG.info("gate 1 (verify): probing %d mechanism entries",
                 len(_probe_entries()))
        progress["gate1"] = _run_gate1(db_path, out_dir, args.probe_repeat)
        _save_progress(out_dir, progress)
        certified = sum(
            1 for s in _gate1_states(db_path).values() if s == "certified"
        )
        LOG.info("gate 1 (verify): %d entries certified in store", certified)
        if certified < MIN_GATE1_CERTIFIED:
            LOG.warning(
                "gate 1 (verify): only %d certified (< %d); gate 2 will reject "
                "every attempt as entry_not_certified",
                certified, MIN_GATE1_CERTIFIED,
            )

    # --- generate + optimize ------------------------------------------------
    records: list[dict[str, Any]] = []
    if not args.skip_generate:
        for index, family in enumerate(families, start=1):
            done = progress["families"].get(family.name, {})
            if args.resume and done.get("status") in {"ok", "optimization_failed"}:
                LOG.info("generate [%d/%d] %s: already %s, skipped",
                         index, len(families), family.name, done.get("status"))
                records.append(done)
                continue
            LOG.info("generate [%d/%d] %s: seed + %d rounds x %d workers",
                     index, len(families), family.name, rounds, workers)
            record = _run_family(
                family,
                work_root / family.name,
                rounds=rounds,
                workers=workers,
                gpu_id=args.gpu_id,
                openai_model=args.openai_model,
                db_path=db_path,
            )
            records.append(record)
            progress["families"][family.name] = record
            _save_progress(out_dir, progress)
            LOG.info("generate [%d/%d] %s: %s in %.1fs",
                     index, len(families), family.name, record["status"],
                     record.get("wall_seconds", 0.0))
    else:
        records = list(progress["families"].values())

    # --- export -------------------------------------------------------------
    # ``since`` is what keeps the acceptance honest: without it gate 2 and the
    # attempt statistics below would count every earlier run in the same store.
    since = progress.get("started_at", "")
    export_result = None
    if not args.skip_export:
        from triton_kernel_agent.experience.export import run_export

        LOG.info("export (filter): gate 2 certification + SFT/RL rendering")
        LOG.info("export (filter): scoped to attempts created since %s",
                 since or "<all>")
        export_result = run_export(
            db_path,
            out_dir / "export",
            platform=args.platform,
            since=since,
            require_gate1=not args.skip_gate1,
        )
        LOG.info(
            "export (filter): sft=%d rl=%d certified=%d/%d purity=%.3f ok=%s",
            export_result.sft_rows, export_result.rl_rows,
            export_result.certify_report.get("certified", 0),
            export_result.certify_report.get("total_attempts", 0),
            export_result.purity, export_result.ok,
        )

    # --- acceptance ---------------------------------------------------------
    acceptance = _acceptance(db_path, export_result, args.platform, since=since)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "platform": args.platform,
        "out_dir": str(out_dir),
        "since": since,
        "plan": {"families": len(families), "rounds": rounds, "workers": workers},
        "families": records,
        "gate1": progress.get("gate1", []),
        "acceptance": acceptance,
        "export": export_result.to_dict() if export_result is not None else None,
    }
    (out_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(out_dir, summary)

    print()
    print("=" * 78)
    print("B5 acceptance")
    print("=" * 78)
    for check in acceptance["checks"]:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] "
              f"{check['name']:<42s} {check['value']}")
    print("-" * 78)
    print(f"  verdict: {'PASS' if acceptance['passed'] else 'FAIL'}")
    print(f"  report : {out_dir / REPORT_FILENAME}")
    print(f"  summary: {out_dir / SUMMARY_FILENAME}")
    return 0 if acceptance["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())