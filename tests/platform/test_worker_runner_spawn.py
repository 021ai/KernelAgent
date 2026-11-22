"""M1.2-T3: NvidiaWorkerRunner spawn args picklable + ctx selection.

Fork-pit regression guardian: replace Process with a spy, call
``run_workers``, assert the full args tuple ``pickle.dumps`` succeeds, and
assert musa resolves to a spawn ctx while cuda keeps the global default.
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.platform.mp_context import primitives_for  # noqa: E402
from triton_kernel_agent.platform.nvidia import NvidiaWorkerRunner  # noqa: E402


class _PicklableQueuePlaceholder:
    """Stand-in for the result queue inside the pickled args.

    A real ``mp.Queue`` cannot be pickled (it is passed to a spawned child
    by inheritance, not pickling), so the spy swaps in a placeholder to
    validate that every *other* arg is picklable.
    """

    def __reduce__(self):  # pragma: no cover - trivial
        return (_PicklableQueuePlaceholder, ())


class _SpyProcess:
    """Records (target, args); never starts a real process."""

    instances: list["_SpyProcess"] = []

    def __init__(self, target: Any, args: tuple) -> None:
        self.target = target
        self.args = args
        sanitised = tuple(
            _PicklableQueuePlaceholder() if isinstance(a, mp.queues.Queue) else a
            for a in args
        )
        # Locks are also unpicklable sync primitives; placeholder them too.
        sanitised = tuple(
            _PicklableQueuePlaceholder()
            if type(a).__name__ in {"Lock", "RLock", "Semaphore"}
            else a
            for a in sanitised
        )
        self._pickled = pickle.dumps(
            (getattr(target, "__name__", str(target)), sanitised)
        )
        _SpyProcess.instances.append(self)

    def start(self) -> None:  # pragma: no cover - spy
        pass

    def join(self, timeout: float | None = None) -> None:  # pragma: no cover
        pass

    def is_alive(self) -> bool:  # pragma: no cover
        return False

    def close(self) -> None:  # pragma: no cover
        pass


class _SpyPrimitives:
    """primitives_for stand-in that injects the Process spy."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self.method = real.method
        self.ctx = real.ctx

    def Queue(self) -> Any:
        return self._real.Queue()

    def Process(self, target: Any, args: tuple) -> _SpyProcess:
        return _SpyProcess(target=target, args=args)


def _make_runner(platform: str) -> NvidiaWorkerRunner:
    worker_kwargs = {"target_platform": platform, "kernel_backend": "triton"}
    runner = NvidiaWorkerRunner(
        log_dir=Path("/tmp/m12_t3"),
        logger=__import__("logging").getLogger("t3"),
        benchmark_lock=None,
        profiling_semaphore=None,
        openai_model="gpt-5",
        high_reasoning_effort=False,
        bottleneck_override=None,
        worker_kwargs=worker_kwargs,
        gpu_ids=[0],
        gpu_locks={0: None},
    )
    return runner


def _candidate() -> dict[str, Any]:
    parent = SimpleNamespace(
        kernel_code="print('k')", metrics=SimpleNamespace(time_ms=1.0), program_id="p0"
    )
    return {"parent": parent, "bottleneck_id": 0, "openai_model": "gpt-5"}


class TestRunWorkersSpawnArgsPicklable:
    def setup_method(self) -> None:
        _SpyProcess.instances = []

    def _run_with_spy(self, platform: str, tmp_path: Path) -> NvidiaWorkerRunner:
        runner = _make_runner(platform)
        runner.log_dir = tmp_path
        real = runner._mp_primitives
        spy = _SpyPrimitives(real)
        runner._mp_primitives = spy
        runner.run_workers(
            candidates=[_candidate()],
            round_num=0,
            problem_file=tmp_path / "problem.py",
            test_code=["assert True"],
            pytorch_baseline=1.0,
            shared_history=[],
            shared_reflexions=[],
        )
        return runner

    def test_args_pickle_and_target_module_level(self, tmp_path):
        (tmp_path / "problem.py").write_text("# problem", encoding="utf-8")
        self._run_with_spy("cuda", tmp_path)
        assert len(_SpyProcess.instances) == 1
        proc = _SpyProcess.instances[0]
        # Full args tuple pickled in the spy ctor (spawn-safety contract).
        assert proc._pickled  # non-empty pickle bytes
        # Target is the module-level worker function (picklable by name).
        assert proc.target.__name__ == "_nvidia_worker_process"

    def test_musa_runner_resolves_spawn(self):
        runner = _make_runner("musa")
        assert runner._mp_primitives.method == "spawn"
        assert runner._mp_primitives.ctx == mp.get_context("spawn")

    def test_cuda_runner_resolves_default(self):
        # Regression anchor: cuda keeps the global default context.
        runner = _make_runner("cuda")
        assert runner._mp_primitives.method == "default"
        assert runner._mp_primitives.ctx == mp.get_context()

    def test_primitives_for_musa_spawn(self):
        assert primitives_for("musa").method == "spawn"
        assert primitives_for("cuda").method == "default"
