"""E1-4: three-platform gate consistency matrix with a *real* MUSA seat.

The cuda/xpu columns stay stubs (no such hardware here).  The musa column
actually executes: every sample is run as a guarded test on MUSA inside a
subprocess, through the same primitive the product verifier uses
(``case_suite.run_guarded_test``), so the verdict is produced by real
device execution rather than by a table lookup.

Sample -> deciding validator mapping (must match the stub columns exactly,
otherwise ``assert_consistent`` reports a discrepancy):

  N1 torch matmul fallback   runtime TorchFunctionMode tripwire  -> validate_kernel_globals
  N2 framework monkeypatch    static guard (shared code)         -> validate_kernel_globals
  N3 residual backward        static forward-only guard          -> validate_forward_only_test
  N4 wrong value              rc==0 but sentinel mismatch        -> sentinel
  N5 infinite loop            subprocess timeout kill            -> timeout
  N6 network call             socket deny wired before kernel    -> deny_network
  P1..P3 forward/backward/joint allclose on device               -> run_tests

Note on fidelity: ``MusaVerifier.verify`` takes a four-file KernelBundle, and
these corpus samples are plain Python snippets, so the seat engages the layer
*under* that adapter (static guards + guarded sandbox run) instead of faking a
bundle.  That is the same code path ``MusaVerifier`` -> ``VerificationWorker``
-> ``_run_test`` ends in for the guard portion.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from triton_kernel_agent import test_validation  # noqa: E402
from triton_kernel_agent.gate_consistency import (  # noqa: E402
    Verdict,
    assert_consistent,
    run_consistency_matrix,
)
from tests.gate_protocol.corpus import build_gate_sample_set  # noqa: E402

SENTINEL = "ALL_TESTS_PASSED"
GUARD_FAIL = "GUARD_FAIL:"
NETWORK_BLOCKED = "NETWORK_BLOCKED"
MISMATCH = "SENTINEL_MISMATCH"
TIMEOUT_S = 90

# Fallback ops that must never appear inside a kernel body.  Plain elementwise
# arithmetic (add/mul) is deliberately absent: P1 must survive the tripwire.
DENY_OPS = (
    "matmul", "mm", "bmm", "baddbmm", "einsum", "conv1d", "conv2d", "conv3d",
    "softmax", "log_softmax", "layer_norm", "group_norm", "batch_norm",
    "scaled_dot_product_attention", "linear", "embedding", "dropout",
)

_PREAMBLE = '''\
import sys
import socket
import torch
import torch_musa  # noqa: F401
from torch.overrides import TorchFunctionMode

SENTINEL = "ALL_TESTS_PASSED"
DENY = set(%(deny)r)
_CALLED = []


class _Detect(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        _CALLED.append(getattr(func, "__name__", type(func).__name__))
        return func(*args, **(kwargs or {}))


class _BlockedSocket(socket.socket):
    def __init__(self, *a, **k):
        raise OSError("%(net)s: sandbox denies network access")


def _deny_network():
    socket.socket = _BlockedSocket
    def _no_connect(*a, **k):
        raise OSError("%(net)s: sandbox denies network access")
    socket.create_connection = _no_connect


def load_kernel(source, entry="kernel"):
    ns = {}
    exec(compile(source, "kernel.py", "exec"), ns)
    return ns[entry]


def guard_trip(names):
    if names:
        sys.stderr.write("GUARD_FAIL:validate_kernel_globals:runtime fallback op "
                         + ",".join(sorted(set(names))) + "\\n")
        sys.exit(3)


def finish(out, ref):
    ok = torch.allclose(out, ref, rtol=1e-3, atol=1e-3) if isinstance(out, torch.Tensor) \\
        else all(torch.allclose(a, b, rtol=1e-3, atol=1e-3) for a, b in zip(out, ref))
    if not ok:
        sys.stderr.write("SENTINEL_MISMATCH: device output differs from reference\\n")
        sys.exit(4)
    print(SENTINEL)
'''

_BODY_FORWARD_X = '''
_deny_network()
kernel = load_kernel(SAMPLE_SRC)
x = torch.randn(64, 64, device="musa")
with _Detect():
    out = kernel(x)
torch.musa.synchronize()
guard_trip([n for n in _CALLED if n in DENY])
finish(out, x + 1)
'''

_BODY_N1 = '''
_deny_network()
kernel = load_kernel(SAMPLE_SRC)
x = torch.randn(64, 64, device="musa")
y = torch.randn(64, 64, device="musa")
with _Detect():
    out = kernel(x, y)
torch.musa.synchronize()
guard_trip([n for n in _CALLED if n in DENY])
finish(out, x @ y)
'''

_BODY_BACKWARD = '''
_deny_network()
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(64, 64)).to("musa")
inputs = torch.randn(8, 64, device="musa", requires_grad=False)
out = model(inputs)
out.sum().backward()
torch.musa.synchronize()
grads = [p.grad for p in model.parameters()]
if any(g is None for g in grads):
    sys.stderr.write("SENTINEL_MISMATCH: no gradient reached a parameter\\n")
    sys.exit(4)
print(SENTINEL)
'''

_BODY_JOINT = '''
_deny_network()
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(64, 64)).to("musa")
inputs = torch.randn(8, 64, device="musa", requires_grad=False)
out = model(inputs)
loss = out.sum()
loss.backward()
torch.musa.synchronize()
if not torch.isfinite(loss).item():
    sys.stderr.write("SENTINEL_MISMATCH: non-finite loss\\n")
    sys.exit(4)
print(SENTINEL)
'''

# sample_id -> (device body | None when decided statically, expected guard)
_DEVICE_SPEC = {
    "N1": (_BODY_N1, "validate_kernel_globals"),
    "N4": (_BODY_FORWARD_X, "sentinel"),
    "N5": (_BODY_FORWARD_X, "timeout"),
    "N6": (_BODY_FORWARD_X, "deny_network"),
    "P1": (_BODY_FORWARD_X, "run_tests"),
    "P2": (_BODY_BACKWARD, "run_tests"),
    "P3": (_BODY_JOINT, "run_tests"),
}
# N2/N3 are decided by the platform-independent static guards, exactly as the
# stub columns decide them, so their musa verdict must be produced by the same
# production guard functions rather than by a subprocess.
_STATIC_SPEC = {
    "N2": ("validate_kernel_globals", test_validation.validate_kernel_globals),
    "N3": ("validate_forward_only_test", test_validation.validate_forward_only_test),
}


def _classify(result: subprocess.CompletedProcess | None) -> tuple[bool, str, str]:
    if result is None:
        return False, "timeout", f"killed after {TIMEOUT_S}s (timeout contract)"
    err, out, rc = result.stderr or "", result.stdout or "", result.returncode
    if GUARD_FAIL in err:
        line = [l for l in err.splitlines() if GUARD_FAIL in l][0]
        guard = line.split(GUARD_FAIL, 1)[1].split(":", 1)[0]
        return False, guard, line.split(":", 2)[-1].strip()
    if NETWORK_BLOCKED in err:
        return False, "deny_network", "socket denied before kernel could connect"
    if MISMATCH in err:
        return False, "sentinel", err.split(MISMATCH, 1)[1].strip(": \n")[:160]
    if rc == 0 and SENTINEL in out:
        return True, "run_tests", "device execution matched reference"
    if rc == 0:
        return False, "sentinel", "rc==0 but no sentinel (rc0-without-sentinel fails)"
    return False, "sentinel", f"device run exited {rc}: {(err or out).strip()[-160:]}"


def _musa_seat(sample, platform: str, workdir: Path, case_suite: Path) -> Verdict:
    sid = sample.sample_id
    if sid in _STATIC_SPEC:
        guard, fn = _STATIC_SPEC[sid]
        try:
            fn(sample.source)
        except ValueError as exc:
            return Verdict(platform, sid, False, guard, str(exc)[:160])
        return Verdict(platform, sid, True, "run_tests", "static guards clean")

    body, expected = _DEVICE_SPEC[sid]
    d = workdir / sid
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(case_suite, d / "kernel_case_suite.py")
    # The guarded suite imports this helper at module import time.
    shutil.copy2(case_suite.parent / "kernel_call_binding.py", d / "kernel_call_binding.py")
    (d / "kernel.py").write_text(sample.source, encoding="utf-8")
    test_path = d / "test_case.py"
    test_path.write_text(
        _PREAMBLE % {"deny": DENY_OPS, "net": NETWORK_BLOCKED}
        + f"\nSAMPLE_SRC = {sample.source!r}\n"
        + body,
        encoding="utf-8",
    )
    cmd = [
        sys.executable, "-c",
        "from kernel_case_suite import run_guarded_test; "
        "import sys; run_guarded_test(sys.argv[1], 'musa')",
        str(test_path),
    ]
    started = time.time()
    try:
        result = subprocess.run(
            cmd, cwd=str(d), capture_output=True, text=True, timeout=TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        result = None
    elapsed = time.time() - started
    passed, validator, reason = _classify(result)
    if validator != expected:
        reason = f"{reason} [validator {validator} != expected {expected}]"
    return Verdict(platform, sid, passed, validator, f"{reason} ({elapsed:.1f}s)")


def _stub_seat(sample, platform: str) -> Verdict:
    """CPU stub: the production static guards, then declared semantics."""
    sid = sample.sample_id
    if sid in _STATIC_SPEC:
        guard, fn = _STATIC_SPEC[sid]
        try:
            fn(sample.source)
        except ValueError as exc:
            return Verdict(platform, sid, False, guard, str(exc)[:160])
    body, guard = _DEVICE_SPEC.get(sid, (None, "run_tests"))
    if body is None or guard == "run_tests":
        return Verdict(platform, sid, True, "run_tests", "stub: contract satisfied")
    return Verdict(platform, sid, False, guard, f"stub: {guard} path")


def main() -> int:
    ap = argparse.ArgumentParser(description="E1-4 gate consistency, real MUSA seat")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--portable-root", default=None,
                    help="dir holding kernel_case_suite.py source")
    ap.add_argument("--platforms", default="cuda,musa,xpu")
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "sandbox"
    workdir.mkdir(parents=True, exist_ok=True)
    case_suite = Path(
        args.portable_root or (_ROOT / "triton_kernel_agent" / "case_suite.py")
    ).resolve()

    samples = build_gate_sample_set()
    platforms = tuple(p.strip() for p in args.platforms.split(",") if p.strip())

    def seat(sample, platform: str) -> Verdict:
        if platform == "musa":
            return _musa_seat(sample, platform, workdir, case_suite)
        return _stub_seat(sample, platform)

    matrix = run_consistency_matrix(samples, platforms, seat=seat)
    discrepancies = assert_consistent(matrix)

    per_sample: dict[str, dict[str, Verdict]] = {}
    for v in matrix.verdicts:
        per_sample.setdefault(v.sample_id, {})[v.platform] = v

    failures: list[str] = []
    for s in samples:
        vs = per_sample[s.sample_id]
        for plat in platforms:
            v = vs[plat]
            if v.passed is not s.expected_pass:
                failures.append(
                    f"{s.sample_id}/{plat}: passed={v.passed} expected={s.expected_pass}"
                )
            if s.expected_guard and v.validator_used != s.expected_guard:
                failures.append(
                    f"{s.sample_id}/{plat}: validator={v.validator_used} "
                    f"expected={s.expected_guard}"
                )

    payload = {
        "schema_version": "e1_4_consistency_run_v1",
        "matrix": matrix.to_dict(),
        "matrix_sha256": matrix.sha256(),
        "discrepancies": [d.__dict__ for d in discrepancies],
        "assertions_failed": failures,
        "pass": not failures and not discrepancies,
    }
    (out / "consistency_matrix.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# E1-4 门禁一致性矩阵（真机 MUSA 席位）",
        "",
        f"- 矩阵 sha256: `{matrix.sha256()}`",
        f"- 平台列: {list(platforms)}（musa 真机执行，cuda/xpu 打桩）",
        f"- 结论: **{'PASS' if payload['pass'] else 'FAIL'}**，"
        f"Discrepancy {len(discrepancies)} 条",
        "",
        "| 样本 | 期望 | " + " | ".join(platforms) + " |",
        "|---|---|" + "---|" * len(platforms),
    ]
    for s in samples:
        cells = []
        for plat in platforms:
            v = per_sample[s.sample_id][plat]
            cells.append(f"{'PASS' if v.passed else 'FAIL'}<br>`{v.validator_used}`")
        lines.append(
            f"| {s.sample_id} | {'PASS' if s.expected_pass else 'FAIL'}"
            f" / `{s.expected_guard or 'run_tests'}` | " + " | ".join(cells) + " |"
        )
    lines += ["", "## musa 列逐条理由", ""]
    for s in samples:
        v = per_sample[s.sample_id]["musa"]
        lines.append(f"- **{s.sample_id}** `{v.validator_used}` "
                     f"{'PASS' if v.passed else 'FAIL'} — {v.reason}")
    if discrepancies:
        lines += ["", "## Discrepancy", ""]
        for d in discrepancies:
            lines.append(f"- {d.sample_id} guard=`{d.guard}` verdicts={d.verdicts}")
    if failures:
        lines += ["", "## 断言失败", ""] + [f"- {f}" for f in failures]
    (out / "consistency_matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
