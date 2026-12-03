"""Pre-development gap audit for the A1-A14 patch design (module 11).

Each check answers one question: *is the defect described in the design
document still present in the current code?*  A check prints ``PRESENT`` when
the defect is still there (so the fix is still needed) and ``FIXED`` when the
current code already handles it.

Run with::

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python scripts/e2e/verify_a1_a14_gaps.py
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RESULTS: list[tuple[str, str, str]] = []


def record(item: str, state: str, detail: str) -> None:
    RESULTS.append((item, state, detail))
    print(f"[{state:7s}] {item}: {detail}")


# ---------------------------------------------------------------- A1
def check_a1() -> None:
    from triton_kernel_agent.experience.signature import declared_execution_direction

    problems = sorted((ROOT / "governance" / "e1_6_problems").glob("*.py"))
    missing = []
    for path in problems:
        direction = declared_execution_direction(path.read_text(encoding="utf-8"))
        if direction != "forward":
            missing.append(f"{path.name}={direction!r}")
    if missing:
        record("A1 direction declaration", "PRESENT", f"missing in {missing}")
    else:
        record("A1 direction declaration", "FIXED", f"all {len(problems)} problems declare forward")


# ---------------------------------------------------------------- A2
def check_a2() -> None:
    from triton_kernel_agent.case_suite import contract, same_contract

    class _Model:
        training = False

        def named_parameters(self):
            return []

        def named_buffers(self):
            return []

    payload = contract(_Model(), [], [], direction="forward")
    has_sig = "operator_signature" in payload
    ignored = same_contract(
        {**payload, "operator_signature": {"digest": "a"}},
        {**payload, "operator_signature": {"digest": "b"}},
    )
    if not has_sig:
        record("A2 operator_signature", "PRESENT", "contract() has no operator_signature key")
    elif not ignored:
        record("A2 operator_signature", "PRESENT",
               "operator_signature present but same_contract() still compares it")
    else:
        record("A2 operator_signature", "FIXED",
               f"digest={payload['operator_signature'].get('digest')!r}, ignored by same_contract")


# ---------------------------------------------------------------- A3
def check_a3() -> None:
    source = (ROOT / "triton_kernel_agent" / "opt_worker_component" / "orchestrator"
              / "optimization_orchestrator.py").read_text(encoding="utf-8")
    body = source.split("def _generate_reflexion", 1)[-1].split("\n    def ", 1)[0]
    hardcoded = re.search(r"max_tokens\s*=\s*2048", body)
    uses_cap = "output_cap" in body
    if hardcoded:
        record("A3 reflexion max_tokens", "PRESENT", "hardcoded max_tokens=2048 in _generate_reflexion")
    elif uses_cap:
        record("A3 reflexion max_tokens", "FIXED", "uses worker output_cap")
    else:
        record("A3 reflexion max_tokens", "PRESENT", "no output_cap usage found")


# ---------------------------------------------------------------- A4
def check_a4() -> None:
    source = (ROOT / "triton_kernel_agent" / "opt_worker_component" / "orchestrator"
              / "optimization_orchestrator.py").read_text(encoding="utf-8")
    body = source.split("def _benchmark_paired_candidate", 1)[-1].split("\n    def ", 1)[0]
    overwrites_time = 'float("inf")' in body
    overwrites_status = '"adopt": False, "reason": "verification_coverage_mismatch"' in body
    has_gate = "coverage_gate" in body
    if overwrites_time and not has_gate:
        record("A4 coverage gate", "PRESENT",
               "coverage failure still sets time_ms=inf and overwrites comparison")
    elif has_gate:
        record("A4 coverage gate", "FIXED", "coverage_gate recorded separately")
    else:
        record("A4 coverage gate", "PARTIAL",
               f"time_ms overwrite={overwrites_time}, adopt overwrite={overwrites_status}")


# ---------------------------------------------------------------- A5
def check_a5() -> None:
    from triton_kernel_agent.experience.evidence import observe_attempt
    from triton_kernel_agent.experience.models import ExperienceRecord
    from triton_kernel_agent.experience.signature import build_operator_signature

    record_obj = ExperienceRecord(
        signature=build_operator_signature("def forward(x):\n    return x + 1\n"),
        direction="forward", platform="musa", kernel_backend="triton",
        outcome="improved", kernel_code="k", verified=True,
        baseline_time_ms=10.0, kernel_time_ms=5.0,
        baseline_samples_ms=(10.0, 10.0, 10.0), kernel_samples_ms=(5.0, 5.0, 5.0),
    )
    observation = observe_attempt(record_obj)
    if "speedup" not in observation:
        record("A5 speedup field", "PRESENT",
               f"observe_attempt() returns {len(observation)} keys, no speedup")
    else:
        record("A5 speedup field", "FIXED", f"speedup={observation['speedup']}")


# ---------------------------------------------------------------- A6
def check_a6() -> None:
    source = (ROOT / "triton_kernel_agent" / "experience" / "store.py").read_text(encoding="utf-8")
    view = source.split("_CASE_VIEW", 1)[-1].split('"""', 2)[1]
    # The defect is a *join predicate* that only accepts the aggregate key.
    hardcoded = re.search(r"m\.case_key\s*=\s*'aggregate-unspecified'", view) is not None
    accepts_default = re.search(
        r"m\.case_key\s+IN\s*\(\s*'aggregate-unspecified'\s*,\s*'default'", view
    ) is not None
    if hardcoded and not accepts_default:
        record("A6 case_key dual track", "PRESENT",
               "experience_cases view joins only on aggregate-unspecified")
    else:
        record("A6 case_key dual track", "FIXED", "view accepts default/aggregate keys")


# ---------------------------------------------------------------- A7
def check_a7() -> None:
    store_src = (ROOT / "triton_kernel_agent" / "experience" / "store.py").read_text(encoding="utf-8")
    manager_src = (ROOT / "triton_kernel_agent" / "opt_manager.py").read_text(encoding="utf-8")
    has_new_api = "def add_online_with_id" in store_src
    uses_parent_id = 'parent_ref=str(result.get("parent_id") or "")' in manager_src
    if has_new_api:
        record("A7 parent_ref real id", "FIXED", "add_online_with_id() exists")
    elif uses_parent_id:
        record("A7 parent_ref real id", "PRESENT",
               "parent_ref still stores the round label from result['parent_id']")
    else:
        record("A7 parent_ref real id", "PARTIAL", "no add_online_with_id and no parent_id usage")


# ---------------------------------------------------------------- A8
def check_a8() -> None:
    manager_src = (ROOT / "triton_kernel_agent" / "opt_manager.py").read_text(encoding="utf-8")
    has_best = '"best_time_ms": best.metrics.time_ms' in manager_src
    record("A8 optimization event", "FIXED" if has_best else "PRESENT",
           "optimization retrieval outcome carries best_time_ms" if has_best
           else "optimization event lacks best_time_ms")


# ---------------------------------------------------------------- A9
def check_a9() -> None:
    manager_src = (ROOT / "triton_kernel_agent" / "opt_manager.py").read_text(encoding="utf-8")
    seed_block = manager_src.split('stage="optimization_seed"', 1)[-1][:4000]
    writes_outcome = "set_retrieval_outcome(event_id" in seed_block
    record("A9 seed adopted event", "FIXED" if writes_outcome else "PRESENT",
           "seed event receives set_retrieval_outcome" if writes_outcome
           else "seed event never receives an outcome")


# ---------------------------------------------------------------- A10
def check_a10() -> None:
    manager_src = (ROOT / "triton_kernel_agent" / "opt_manager.py").read_text(encoding="utf-8")
    body = manager_src.split("def _record_experiences", 1)[-1].split("\n    def ", 1)[0]
    # The fallback lives in a module-level helper (``_claims_from_comparison``)
    # so that the record path stays readable; look for the call, not the
    # literal claim types.
    has_fallback = (
        "_claims_from_comparison" in body
        or "performance_recommendation" in body
        or "performance_warning" in body
    )
    record("A10 claim classification", "FIXED" if has_fallback else "PRESENT",
           "claims fall back to comparison status" if has_fallback
           else "claims stay unclassified when reflexion is empty")


# ---------------------------------------------------------------- A11
def check_a11() -> None:
    manager_src = (ROOT / "triton_kernel_agent" / "opt_manager.py").read_text(encoding="utf-8")
    db_src = (ROOT / "triton_kernel_agent" / "experience" / "experiment_db.py").read_text(encoding="utf-8")
    nulled = "self._active_reference_source = None" in manager_src
    has_column = "reference_source" in db_src
    if nulled and not has_column:
        record("A11 pytorch_reference", "PRESENT",
               "_active_reference_source is None and no reference_source column")
    elif has_column:
        record("A11 pytorch_reference", "FIXED", "reference_source column exists")
    else:
        record("A11 pytorch_reference", "PARTIAL",
               f"nulled={nulled}, column={has_column}")


# ---------------------------------------------------------------- A12
def check_a12() -> None:
    entry_src = (ROOT / "triton_kernel_agent" / "experience" / "hw_kb" / "entry.py").read_text(encoding="utf-8")
    probe_src = (ROOT / "triton_kernel_agent" / "experience" / "hw_kb" / "probe.py").read_text(encoding="utf-8")
    has_ddl = "CREATE TABLE" in entry_src and "hw_kb_entries" in entry_src
    probe_has_entries = "hw_kb_entries" in probe_src
    if has_ddl or probe_has_entries:
        record("A12 hw_kb_entries table", "FIXED", "hw_kb_entries DDL present")
    else:
        record("A12 hw_kb_entries table", "PRESENT",
               "no hw_kb_entries DDL in entry.py or probe.py")


# ---------------------------------------------------------------- A13
def check_a13() -> None:
    candidates = [
        ROOT / "scripts" / "e2e" / "export_training_data.py",
        ROOT / "triton_kernel_agent" / "experience" / "export" / "pipeline.py",
    ]
    found = [path for path in candidates if path.exists()]
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    has_entry = "kernelagent-export" in pyproject
    if found or has_entry:
        record("A13 export pipeline", "FIXED",
               f"found {[p.name for p in found]}, cli={has_entry}")
    else:
        record("A13 export pipeline", "PRESENT",
               "no production export CLI wiring certify -> render -> validate")


# ---------------------------------------------------------------- A14
def check_a14() -> None:
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
        extract_triton_config,
    )

    plain = extract_triton_config(
        "def k(x):\n    return x\n\nk[grid](x, num_warps=8, num_stages=3)\n"
    )
    autotune = extract_triton_config(
        "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, num_warps=4)], key=['M'])\n"
    )
    if not plain:
        record("A14 config_changes", "PRESENT",
               f"num_warps/num_stages ignored (autotune={autotune})")
    else:
        record("A14 config_changes", "FIXED", f"plain={plain}, autotune={autotune}")


def main() -> int:
    for check in (check_a1, check_a2, check_a3, check_a4, check_a5, check_a6,
                  check_a7, check_a8, check_a9, check_a10, check_a11, check_a12,
                  check_a13, check_a14):
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - audit must not abort
            record(check.__name__, "ERROR", f"{type(exc).__name__}: {exc}")
    present = [item for item, state, _ in RESULTS if state == "PRESENT"]
    fixed = [item for item, state, _ in RESULTS if state == "FIXED"]
    print("\n" + "=" * 70)
    print(f"PRESENT (fix still needed): {len(present)} -> {present}")
    print(f"FIXED   (already handled):  {len(fixed)} -> {fixed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())