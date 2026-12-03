"""E1-5: MUSA on-device gate noise-floor calibration.

Runs repeated ``interleaved_pair`` measurements of the *same* kernel (parent
== candidate) and converts each pair's observed timing delta into a gain-%.
Because parent and candidate are byte-identical, the gain centres on 0 and the
spread *is* the node's timing noise floor.

Measurement method mirrors the real MUSA benchmark script exactly
(``_BENCHMARK_SCRIPT`` in ``triton_kernel_agent/platform/musa.py``):
one warmup pass, then three timing windows per case, via ``torch.musa.Event``.
Doing it *in-process* (one torch import, one extension build) keeps the 100
pairs affordable; the authoritative subprocess path would cost ~17 s per
measurement and several hours for a full calibration.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from triton_kernel_agent.case_suite import benchmark_cases  # noqa: E402
from triton_kernel_agent.measurement_policy import interleaved_pair  # noqa: E402
import calibrate_gate_noise as cgn  # noqa: E402


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _load_module(path: Path, name: str):
    parent = str(path.resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_measure(torch, warmup: int, repeat: int):
    """Return a ``measure(invoke)`` matching the real benchmark script."""

    def measure(invoke):
        for _ in range(warmup):
            invoke()
        torch.musa.synchronize()
        samples = []
        for _ in range(3):
            start = torch.musa.Event(enable_timing=True)
            end = torch.musa.Event(enable_timing=True)
            start.record()
            for _ in range(repeat):
                invoke()
            end.record()
            torch.musa.synchronize()
            samples.append(start.elapsed_time(end) / repeat)
        return samples

    return measure


def main() -> int:
    ap = argparse.ArgumentParser(description="E1-5 MUSA noise-floor calibration")
    ap.add_argument("--bundle", required=True, help="four-file kernel dir")
    ap.add_argument("--problem", required=True, help="KernelBench-style problem.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-pairs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--node", default="musa-node")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logger = logging.getLogger("e1_5.noise")

    import torch
    import torch_musa  # noqa: F401

    torch.musa.set_device(args.gpu)
    logger.info("E1-5 on %s (gpu %d)", torch.musa.get_device_name(args.gpu), args.gpu)

    bundle = Path(args.bundle).resolve()
    problem_path = Path(args.problem).resolve()
    kernel_path = bundle / "kernel.py"
    for name in ("kernel.py", "binding.cpp", "kernel.mu", "setup.py"):
        if not (bundle / name).is_file():
            logger.error("bundle missing %s under %s", name, bundle)
            return 2

    # Build the extension once, in place, then import the compiled module.
    build = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=bundle, capture_output=True, text=True, timeout=600,
    )
    if build.returncode != 0:
        logger.error("extension build failed: %s", (build.stderr or build.stdout)[-2000:])
        return 2

    problem = _load_module(problem_path, "musa_problem")
    kernel_mod = _load_module(kernel_path, "musa_kernel")
    kernel = kernel_mod.kernel_function
    direction = getattr(problem, "KERNELAGENT_OPTIMIZATION_TARGET", "forward")
    measure_invoke = _make_measure(torch, args.warmup, args.repeat)

    def measure(_path: Path) -> dict:
        return benchmark_cases(problem, kernel, "musa", direction, measure_invoke)

    gains: list[float] = []
    per_pair: list[dict] = []
    for i in range(args.n_pairs):
        before, after = interleaved_pair(measure, kernel_path, kernel_path)
        bt, at = before.get("time_ms"), after.get("time_ms")
        reason = before.get("error") or after.get("error")
        if reason or not (_finite(bt) and _finite(at)) or float(bt) <= 0:
            logger.warning(
                "pair %d/%d unusable before=%s after=%s err=%s",
                i + 1, args.n_pairs, bt, at, reason,
            )
            continue
        gain = (float(bt) - float(at)) / float(bt) * 100.0
        gains.append(gain)
        per_pair.append(
            {"pair": i + 1, "before_ms": float(bt), "after_ms": float(at),
             "gain_pct": gain,
             "interleaved": bool(before.get("interleaved") and after.get("interleaved"))}
        )
        if (i + 1) % 10 == 0 or i == 0:
            logger.info(
                "pair %d/%d before=%.5f after=%.5f gain=%+.4f%%",
                i + 1, args.n_pairs, float(bt), float(at), gain,
            )

    (out / "noise_pairs.json").write_text(json.dumps(per_pair, indent=2), encoding="utf-8")
    if len(gains) < 5:
        logger.error("only %d/%d usable pairs; refusing to calibrate", len(gains), args.n_pairs)
        return 1

    record = cgn.calibrate_noise_floor(
        "musa", args.node, gains,
        exclusive_node=True, n_pairs=len(gains),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    appendix = cgn.render_calibration_appendix([record], out / "gate_calibration_musa.md")
    (out / "calibration_record.json").write_text(
        json.dumps(record.to_dict(), indent=2), encoding="utf-8"
    )
    logger.info(
        "observed_noise_pct=%.4f recommended=%.2f upgrade_flag=%s -> %s",
        record.observed_noise_pct, record.recommended_min_gain_pct,
        record.upgrade_flag, appendix,
    )
    print(json.dumps(record.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
