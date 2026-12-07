"""MUSA offline-optimisation fallback path (M1.2-F5).

When ``KERNELAGENT_MUSA_OPT_MODE=offline`` the main session does **not**
fork optimisation workers.  Instead it serialises the candidate set to a
manifest; a standalone run of this file (a fresh main process) reads the
manifest, drives the *same* ``OptimizationWorker`` inner loop, and writes
a results manifest that the main session re-imports.

Gate-semantics parity (门禁语义一致): the offline inner loop calls the
same verifier / benchmarker / ``interleaved_pair`` components resolved
from the same registry config, and the manifest carries the orchestration
config sha256 + component snapshot so re-imported results are auditable
against the online path.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: Env var selecting the MUSA optimisation mode.
MUSA_OPT_MODE_ENV = "KERNELAGENT_MUSA_OPT_MODE"
#: Mode value that routes optimisation through the offline manifest loop.
OFFLINE_MODE = "offline"

MANIFEST_SCHEMA_VERSION = "musa_offline_manifest_v1"
RESULTS_SCHEMA_VERSION = "musa_offline_results_v1"


def musa_opt_mode() -> str:
    """Return the current MUSA optimisation mode (default ``"online"``)."""
    return os.environ.get(MUSA_OPT_MODE_ENV, "online").strip().lower() or "online"


@dataclass(frozen=True)
class OptCandidate:
    """One optimisation candidate serialised into the manifest."""

    worker_id: int
    kernel_code: str
    known_time: float
    parent_id: str
    bottleneck_id: int
    openai_model: str
    baseline_metrics: dict[str, Any] | None = None
    gpu_id: int = 0


@dataclass(frozen=True)
class OptManifest:
    """Manifest consumed by the offline loop (fresh main process)."""

    schema_version: str
    problem_file: str
    test_code: list[str]
    pytorch_baseline: float
    high_reasoning_effort: bool
    bottleneck_override: str | None
    worker_kwargs: dict[str, Any]
    candidates: list[OptCandidate]
    orchestration_sha256: str = ""
    component_snapshot: dict[str, Any] = field(default_factory=dict)

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class OfflineResult:
    """One worker result in the results manifest."""

    worker_id: int
    success: bool
    kernel_code: str | None
    time_ms: float
    parent_id: str
    openai_model: str
    error: str | None = None
    attempt: dict[str, Any] | None = None
    reflexion: dict[str, Any] | None = None


@dataclass(frozen=True)
class OfflineResults:
    """Results manifest re-imported by the main session."""

    schema_version: str
    manifest_sha256: str
    results: list[OfflineResult]


def export_opt_manifest(
    candidates: list[dict[str, Any]],
    problem_file: Path,
    test_code: list[str],
    out_path: Path,
    *,
    pytorch_baseline: float,
    high_reasoning_effort: bool,
    bottleneck_override: str | None,
    worker_kwargs: dict[str, Any],
    orchestration_sha256: str = "",
    component_snapshot: dict[str, Any] | None = None,
) -> Path:
    """Serialise the candidate set to a manifest.  Returns ``out_path``."""
    oc = [
        OptCandidate(
            worker_id=i,
            kernel_code=c["kernel_code"],
            known_time=float(c.get("known_time", float("inf"))),
            parent_id=str(c.get("parent_id", "")),
            bottleneck_id=int(c.get("bottleneck_id", 0)),
            openai_model=str(c.get("openai_model", "gpt-5")),
            baseline_metrics=c.get("baseline_metrics"),
            gpu_id=int(c.get("gpu_id", 0)),
        )
        for i, c in enumerate(candidates)
    ]
    manifest = OptManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        problem_file=str(problem_file),
        test_code=list(test_code),
        pytorch_baseline=float(pytorch_baseline),
        high_reasoning_effort=bool(high_reasoning_effort),
        bottleneck_override=bottleneck_override,
        worker_kwargs=dict(worker_kwargs),
        candidates=oc,
        orchestration_sha256=orchestration_sha256,
        component_snapshot=dict(component_snapshot or {}),
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    return out_path


def _load_manifest(manifest_path: Path) -> OptManifest:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw["candidates"] = [OptCandidate(**c) for c in raw.get("candidates", [])]
    return OptManifest(**raw)


def run_offline_loop(manifest_path: Path, out_dir: Path) -> OfflineResults:
    """Drive the same ``OptimizationWorker`` inner loop in *this* process.

    No ``mp.Process`` is created here — the whole point of the offline
    fallback is that this script *is* a fresh main process, so MUSA
    initialises cleanly.  Gate components (verifier/benchmarker/
    ``interleaved_pair``) are the same registry-resolved instances the
    online worker would use, because we call the same
    ``OptimizationWorker.optimize_kernel``.
    """
    manifest = _load_manifest(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zjlab_agent.optimization.candidate_evaluation import OptimizationWorker

    results: list[OfflineResult] = []
    for cand in manifest.candidates:
        workdir = out_dir / "workers" / f"w{cand.worker_id}"
        log_dir = workdir / "logs"
        workdir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            worker = OptimizationWorker(
                worker_id=cand.worker_id,
                workdir=workdir,
                log_dir=log_dir,
                openai_model=cand.openai_model,
                high_reasoning_effort=manifest.high_reasoning_effort,
                bottleneck_id=cand.bottleneck_id,
                benchmark_lock=None,
                profiling_semaphore=None,
                pytorch_baseline_time=manifest.pytorch_baseline,
                bottleneck_override=manifest.bottleneck_override,
                prior_history=[],
                prior_reflexions=[],
                **manifest.worker_kwargs,
            )
            success, best_kernel, metrics = worker.optimize_kernel(
                kernel_code=cand.kernel_code,
                problem_file=Path(manifest.problem_file),
                test_code=manifest.test_code,
                known_kernel_time=cand.known_time,
                max_opt_rounds=1,
                baseline_metrics=cand.baseline_metrics,
            )
            results.append(
                OfflineResult(
                    worker_id=cand.worker_id,
                    success=bool(success),
                    kernel_code=best_kernel,
                    time_ms=float(metrics.get("best_time_ms", float("inf"))),
                    parent_id=cand.parent_id,
                    openai_model=cand.openai_model,
                    attempt=metrics.get("last_attempt"),
                    reflexion=metrics.get("last_reflexion"),
                )
            )
        except Exception as e:  # noqa: BLE001 - record and continue
            results.append(
                OfflineResult(
                    worker_id=cand.worker_id,
                    success=False,
                    kernel_code=None,
                    time_ms=float("inf"),
                    parent_id=cand.parent_id,
                    openai_model=cand.openai_model,
                    error=str(e),
                )
            )

    out = OfflineResults(
        schema_version=RESULTS_SCHEMA_VERSION,
        manifest_sha256=manifest.sha256(),
        results=results,
    )
    (out_dir / "offline_results.json").write_text(
        json.dumps(asdict(out), indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    return out


def reimport_offline_results(results: OfflineResults | Path) -> list[dict[str, Any]]:
    """Convert a results manifest into the online worker-result shape.

    The returned dicts mirror what ``NvidiaWorkerRunner.run_workers``
    yields, so the main session merges them through the identical path.
    """
    if isinstance(results, (str, Path)):
        raw = json.loads(Path(results).read_text(encoding="utf-8"))
        raw["results"] = [OfflineResult(**r) for r in raw.get("results", [])]
        results = OfflineResults(**raw)
    return [
        {
            "success": r.success,
            "worker_id": r.worker_id,
            "kernel_code": r.kernel_code,
            "time_ms": r.time_ms,
            "parent_id": r.parent_id,
            "openai_model": r.openai_model,
            "error": r.error,
            "attempt": r.attempt,
            "reflexion": r.reflexion,
        }
        for r in results.results
    ]


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="MUSA offline optimisation loop")
    parser.add_argument("manifest", type=Path, help="Path to opt manifest JSON")
    parser.add_argument("out_dir", type=Path, help="Output directory for results")
    args = parser.parse_args(argv)
    out = run_offline_loop(args.manifest, args.out_dir)
    ok = sum(1 for r in out.results if r.success)
    print(f"offline loop: {ok}/{len(out.results)} candidates succeeded")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
