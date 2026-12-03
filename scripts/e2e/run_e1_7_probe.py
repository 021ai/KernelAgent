"""E1-7: hardware-knowledge probe on a real MUSA node.

Three entries are probed:

1. ``e1_7_half_gemm``      - real mechanism (half-precision GEMM on the
   tensor-core path vs fp32 GEMM).  Has a ``# base:`` OFF baseline and is
   expected to be adopted.
2. ``e1_7_no_base``        - negative control: no ``# base:`` block, so the
   probe must refuse to fabricate a baseline (``ProbeBlocked``).
3. ``e1_7_no_gain``        - negative control: A and B are the same fp32 GEMM,
   so the measured delta sits inside the noise envelope and must not be
   adopted even though both sides are correct.

Process independence comes from the runner: every timing sample is taken by a
spawned subprocess, never in the driver's own interpreter.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from triton_kernel_agent.experience.hw_kb.entry import HWKBEntry  # noqa: E402
from triton_kernel_agent.experience.hw_kb.probe import run_probe  # noqa: E402
from triton_kernel_agent.measurement_policy import interleaved_pair  # noqa: E402

MEASURE_SCRIPT = r'''
import importlib.util
import json
import sys
from statistics import median

import torch
import torch_musa  # noqa: F401

REPEAT = int(sys.argv[2])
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
correct = bool(torch.allclose(out, ref, rtol=1e-2, atol=1e-2))
print(json.dumps({"samples_ms": samples, "time_ms": median(samples),
                  "correct": correct, "device": torch.musa.get_device_name(0)}))
'''

_A_HALF_GEMM = '''\
import torch

SHAPE = 2048


def _inputs():
    gen = torch.Generator().manual_seed(20261125)
    x = torch.randn(SHAPE, SHAPE, generator=gen)
    y = torch.randn(SHAPE, SHAPE, generator=gen)
    return x.half().to("musa"), y.half().to("musa")


_LHS, _RHS = _inputs()


def run():
    # mechanism ON: half-precision GEMM, tensor-core path
    return torch.mm(_LHS, _RHS).float()


def reference():
    # mathematically the same product on the fp32 pipeline
    return torch.mm(_LHS.float(), _RHS.float())
'''

_B_FP32_GEMM = '''\
import torch

SHAPE = 2048


def _inputs():
    gen = torch.Generator().manual_seed(20261125)
    x = torch.randn(SHAPE, SHAPE, generator=gen)
    y = torch.randn(SHAPE, SHAPE, generator=gen)
    return x.to("musa"), y.to("musa")


_LHS, _RHS = _inputs()


def run():
    # mechanism OFF: fp32 GEMM on the fp32 pipeline
    return torch.mm(_LHS, _RHS)


def reference():
    return torch.mm(_LHS, _RHS)
'''


def _as_base_comment(source: str) -> str:
    lines = []
    for line in source.strip("\n").splitlines():
        lines.append("#" if not line.strip() else "# " + line)
    return "\n".join(lines)


def _with_base(a_source: str, b_source: str) -> str:
    return a_source.rstrip("\n") + "\n\n# base:\n" + _as_base_comment(b_source) + "\n"


def _entry(entry_id: str, mechanism: str, example: str) -> HWKBEntry:
    return HWKBEntry(
        entry_id=entry_id,
        mechanism=mechanism,
        applicability={"platform": "musa", "dtype": ["float16", "float32"],
                       "shape": "square GEMM 2048x2048"},
        trigger_symptoms="Square GEMM dominates a MUSA profile and the pipeline is fp32.",
        minimal_runnable_example=example,
        known_limitations=(
            "fp16 accumulation trades accuracy; only valid when the caller's "
            "tolerance is >= 1e-2 and the operands fit in half range."
        ),
        target_platform="musa",
        sources=({"class": "public_api", "ref": "torch.mm / torch.Tensor.half"},
                 {"class": "repo_probe", "ref": "e2e_results/E1_20261125/E1-7"}),
    )


def _make_runner(workdir: Path, script: Path, repeat: int):
    correctness: dict[str, bool] = {}
    devices: set[str] = set()

    def measure(path: Path) -> dict:
        try:
            result = subprocess.run(
                [sys.executable, str(script), str(path), str(repeat)],
                capture_output=True, text=True, timeout=300,
            )
        except subprocess.TimeoutExpired:
            return {"time_ms": float("inf"), "samples_ms": [],
                    "error": "probe measurement timed out"}
        if result.returncode != 0:
            return {"time_ms": float("inf"), "samples_ms": [],
                    "error": f"probe measurement exited {result.returncode}: "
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
            return {"correctness_a": False, "correctness_b": False, "gain_pct": 0.0,
                    "error": before.get("error") or after.get("error")}
        comparison = after["comparison"]
        details = workdir / f"{harness.entry_id}_comparison.json"
        details.write_text(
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
            "error": "" if comparison.get("adopt") else f"probe status={comparison.get('status')} "
                                                         f"reason={comparison.get('reason')}",
            "comparison": comparison,
            "device": sorted(devices),
        }

    return runner


def _certified_entries(db_path: Path) -> list[tuple[str, str]]:
    """Read gate-1 states back from the store the probe wrote into."""
    import sqlite3

    if not db_path.exists():
        return []
    connection = sqlite3.connect(str(db_path))
    try:
        rows = connection.execute(
            "SELECT entry_id, certification_state FROM hw_kb_entries "
            "ORDER BY entry_id"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        connection.close()
    return [(str(r[0]), str(r[1])) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description="E1-7 hw_kb probe on real MUSA")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument(
        "--db-path", default="",
        help="experience store to write gate-1 evidence into "
             "(default: ./.kernelagent/experiences.sqlite3)",
    )
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "probe_work"
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "measure_source.py"
    script.write_text(MEASURE_SCRIPT, encoding="utf-8")
    # Gate 1 must land in the main experience store, otherwise
    # ``certify_samples()`` can never see a certified entry.  ``--db-path``
    # keeps a throwaway run hermetic when that is what is wanted.
    db_path = (
        Path(args.db_path).resolve() if args.db_path
        else Path.cwd() / ".kernelagent" / "experiences.sqlite3"
    )

    runner = _make_runner(workdir, script, args.repeat)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")

    entries = [
        _entry(
            "e1_7_half_gemm",
            "On MUSA, a square GEMM dominated by the fp32 pipeline can be moved "
            "to the half-precision tensor-core path for a large, measured win.",
            _with_base(_A_HALF_GEMM, _B_FP32_GEMM),
        ),
        _entry(
            "e1_7_no_base",
            "Negative control: an entry without an OFF baseline must not be probed.",
            _A_HALF_GEMM,
        ),
        _entry(
            "e1_7_no_gain",
            "Negative control: a mechanism whose A and B are identical must not be adopted.",
            _with_base(_B_FP32_GEMM, _B_FP32_GEMM),
        ),
    ]

    results = []
    for entry in entries:
        report = run_probe(
            entry,
            platform_config="musa",
            db_path=db_path,
            out_dir=out / entry.entry_id,
            runner=runner,
            created_at=f"{created}-{entry.entry_id}",
        )
        payload = report.to_dict()
        results.append(payload)
        (out / f"{entry.entry_id}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(f"[{entry.entry_id}] adopt={report.adopt} gain={report.gain_pct:.2f}% "
              f"a={report.correctness_a} b={report.correctness_b} err={report.error[:120]}")

    expectations = {
        "e1_7_half_gemm": {"adopt": True},
        "e1_7_no_base": {"adopt": False},
        "e1_7_no_gain": {"adopt": False},
    }
    failures = [
        f"{r['entry_id']}: adopt={r['adopt']} expected={expectations[r['entry_id']]['adopt']}"
        for r in results
        if r["adopt"] != expectations[r["entry_id"]]["adopt"]
    ]
    passed = not failures

    lines = [
        "# E1-7 真机探针（hw_kb probe，MUSA 真机）",
        "",
        f"- 结论: **{'PASS' if passed else 'FAIL'}**",
        f"- 事件库: `{db_path}`",
        "",
        "| 条目 | adopt | gain% | correctness A | correctness B | 说明 |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        note = r["error"].replace("|", "/")[:110] if r["error"] else "—"
        lines.append(
            f"| {r['entry_id']} | {r['adopt']} | {r['gain_pct']:.2f} | "
            f"{r['correctness_a']} | {r['correctness_b']} | {note} |"
        )
    lines += ["", "## env_snapshot", ""]
    for r in results:
        lines.append(f"- **{r['entry_id']}**: `{json.dumps(r['env_snapshot'], sort_keys=True)}`")
    # Gate 1 acceptance: the certified entries must be readable from the store
    # that ``certify_samples()`` opens, not from a throwaway probe database.
    certified = _certified_entries(db_path)
    lines += ["", "## gate-1 认证状态（主库）", ""]
    if certified:
        lines += [f"- `{entry_id}` → {state}" for entry_id, state in certified]
    else:
        lines.append("- （空）")
    if len([1 for _, state in certified if state == "certified"]) < 1:
        failures.append("gate-1: no certified entry landed in the main store")
        passed = False
    if failures:
        lines += ["", "## 断言失败", ""] + [f"- {f}" for f in failures]
    (out / "probe_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "probe_report.json").write_text(
        json.dumps({"pass": passed, "failures": failures, "reports": results}, indent=2),
        encoding="utf-8",
    )
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
