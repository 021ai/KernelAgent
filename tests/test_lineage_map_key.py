"""D1 阶段三（方案 C）：血缘表键空间塌缩的回归测试。

缺陷回顾
--------
``_lineage_map()`` 是 ``program_label -> attempt_id`` 的映射表。写入侧原先用
``attempt["round_num"]``（**worker 进程内部**轮次）作键，而 worker 以
``max_opt_rounds=1`` 运行，该值**恒为 1**；``attempt["worker_id"]`` 同样恒为 0
（``optimization_orchestrator.py`` 硬编码）。于是每轮都写同一个键 ``"r1_w0"``
（互相覆盖），而查询侧 ``result["parent_id"]`` 用的是 **manager 侧**轮次
（``greedy.py`` / ``beam_search.py`` 的 ``f"r{round_num}_w{worker_id}"``）。
第 3 轮起查询 ``"r2_w0"`` / ``"r3_w0"`` 全部 miss → ``parent_ref = ""``。

修复
----
1. 写入侧键改用 ``result["manager_round"]``（缺失时回退 ``attempt["round_num"]``）；
2. ``_run_workers`` 在**主进程侧**给每个 result 补 ``manager_round``。

本文件锁定这两点，并验证"零平台层改动"的注入路径。
"""

from types import SimpleNamespace

from triton_kernel_agent.experience import (
    SQLiteExperienceStore,
    build_operator_signature,
)
from triton_kernel_agent.opt_manager import OptimizationManager


# --------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------

SIGNATURE_SOURCE = "def forward(x): return torch.sigmoid(x)"


def _attempt(**overrides):
    """A minimal worker-internal attempt dict.

    ``round_num`` / ``worker_id`` are the *worker-internal* values, which in
    production are always ``1`` / ``0`` because workers run with
    ``max_opt_rounds=1`` and the orchestrator hardcodes ``worker_id=0``.
    """
    attempt = {
        "passed_verification": True,
        "is_improvement": True,
        "time_before_ms": 2.0,
        "time_after_ms": 1.0,
        "kernel_samples_ms": [0.9, 1.0, 1.1],
        "baseline_samples_ms": [1.9, 2.0, 2.1],
        "evidence_baseline_ms": 2.0,
        "improvement_pct": 50.0,
        "round_num": 1,
        "worker_id": 0,
    }
    attempt.update(overrides)
    return attempt


def _manager(tmp_path):
    """A manager wired just enough for ``_record_experiences``."""
    manager = OptimizationManager.__new__(OptimizationManager)
    manager.experience_store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    manager._active_experience_signature = build_operator_signature(SIGNATURE_SOURCE)
    manager.worker_kwargs = {"target_platform": "musa", "kernel_backend": "musa"}
    manager.logger = SimpleNamespace(
        warning=lambda *_a: None,
        error=lambda *_a: None,
        debug=lambda *_a: None,
        info=lambda *_a: None,
    )
    manager.openai_model = "test-model"
    return manager


def _result(*, kernel_code, parent_id="", manager_round=None, worker_id=0, **attempt):
    """A worker result dict as ``_run_workers`` would return it."""
    result = {
        "kernel_code": kernel_code,
        "attempt_kernel_code": kernel_code,
        "parent_id": parent_id,
        "worker_id": worker_id,
        "attempt": _attempt(**attempt),
    }
    if manager_round is not None:
        result["manager_round"] = manager_round
    return result


def _rows(manager):
    """All ledger attempts, oldest first, as ``(id, parent_ref)`` pairs."""
    with manager.experience_store._connect() as connection:
        return [
            (row["id"], row["parent_ref"])
            for row in connection.execute(
                "SELECT id, parent_ref FROM experiment_attempts "
                "ORDER BY created_at, rowid"
            )
        ]


# --------------------------------------------------------------------------
# 改动点 1：写入侧键构造
# --------------------------------------------------------------------------


def test_lineage_key_uses_manager_round(tmp_path):
    """manager 第 3 轮 → 键必须是 ``r3_w0``，而不是塌缩的 ``r1_w0``。"""
    manager = _manager(tmp_path)
    manager._record_experiences([
        _result(kernel_code="kernel-r3", manager_round=3, worker_id=0),
    ])

    lineage = manager._lineage_map()
    assert "r3_w0" in lineage, f"expected r3_w0 in {sorted(lineage)}"
    assert "r1_w0" not in lineage, (
        "worker-internal round leaked into the key: "
        f"{sorted(lineage)}"
    )
    # The key must point at the row that was actually written.
    (attempt_id, _parent_ref), = _rows(manager)
    assert lineage["r3_w0"] == attempt_id


def test_lineage_key_uses_manager_worker_id(tmp_path):
    """worker 编号同样取 manager 侧（``result["worker_id"]``）。"""
    manager = _manager(tmp_path)
    manager._record_experiences([
        _result(kernel_code="kernel-w1", manager_round=2, worker_id=1),
    ])

    lineage = manager._lineage_map()
    assert "r2_w1" in lineage, f"expected r2_w1 in {sorted(lineage)}"
    assert "r2_w0" not in lineage


def test_lineage_key_falls_back_to_attempt_round(tmp_path):
    """``manager_round`` 缺失时回退旧行为（``attempt["round_num"]``）。

    这是"可灰度、可回滚"的保证：注释掉 ``_run_workers`` 的注入后，
    键构造不会崩，只是退回改动前的语义。
    """
    manager = _manager(tmp_path)
    manager._record_experiences([
        _result(kernel_code="kernel-legacy", round_num=2),
    ])

    lineage = manager._lineage_map()
    assert "r2_w0" in lineage, f"expected fallback r2_w0 in {sorted(lineage)}"


def test_lineage_key_falls_back_to_attempt_worker_id(tmp_path):
    """``result["worker_id"]`` 缺失时回退 ``attempt["worker_id"]``。"""
    manager = _manager(tmp_path)
    result = _result(kernel_code="kernel-legacy-w", manager_round=4)
    result.pop("worker_id")
    result["attempt"]["worker_id"] = 2
    manager._record_experiences([result])

    assert "r4_w2" in manager._lineage_map()


# --------------------------------------------------------------------------
# 改动点 1 的端到端效果：第 3 轮起 parent_ref 可解析
# --------------------------------------------------------------------------


def test_parent_ref_resolves_from_round_3(tmp_path):
    """三轮链式跑测：第 3 轮的 ``parent_ref`` 必须指向第 2 轮的 attempt。

    改动前：写入侧三轮都写 ``"r1_w0"``，第 3 轮查 ``"r2_w0"`` → miss → 空串。
    改动后：写入侧写 ``"r1_w0"`` / ``"r2_w0"`` / ``"r3_w0"``，逐轮命中。
    """
    manager = _manager(tmp_path)

    # 第 1 轮：父是初始 kernel（未登记 → 空 parent_ref，符合预期）
    manager._record_experiences([
        _result(kernel_code="kernel-r1", parent_id="initial", manager_round=1),
    ])
    # 第 2 轮：父是第 1 轮的程序
    manager._record_experiences([
        _result(kernel_code="kernel-r2", parent_id="r1_w0", manager_round=2),
    ])
    # 第 3 轮：父是第 2 轮的程序
    manager._record_experiences([
        _result(kernel_code="kernel-r3", parent_id="r2_w0", manager_round=3),
    ])

    rows = _rows(manager)
    assert len(rows) == 3
    (id_r1, ref_r1), (id_r2, ref_r2), (id_r3, ref_r3) = rows

    # 第 1 轮：父标签 "initial" 未登记 → 空（这是设计预期，不是缺陷）
    assert ref_r1 == ""
    # 第 2 轮：命中第 1 轮
    assert ref_r2 == id_r1
    # 第 3 轮：命中第 2 轮 —— 改动前这里是空串
    assert ref_r3 == id_r2, (
        "round 3 parent_ref did not resolve; the lineage key space is still "
        f"collapsed (got {ref_r3!r}, expected {id_r2!r})"
    )


def test_parent_ref_stays_empty_when_label_never_registered(tmp_path):
    """未登记的父标签仍然返回空串（不伪造血缘）。"""
    manager = _manager(tmp_path)
    manager._record_experiences([
        _result(kernel_code="kernel-x", parent_id="r9_w7", manager_round=1),
    ])

    (_attempt_id, parent_ref), = _rows(manager)
    assert parent_ref == ""


def test_two_workers_in_one_round_get_distinct_keys(tmp_path):
    """同一轮的两个 worker 必须落在两个不同的键上（不互相覆盖）。"""
    manager = _manager(tmp_path)
    manager._record_experiences([
        _result(kernel_code="kernel-w0", manager_round=2, worker_id=0),
        _result(kernel_code="kernel-w1", manager_round=2, worker_id=1),
    ])

    lineage = manager._lineage_map()
    assert set(lineage) == {"r2_w0", "r2_w1"}
    assert lineage["r2_w0"] != lineage["r2_w1"]


# --------------------------------------------------------------------------
# 改动点 2：``_run_workers`` 在主进程侧注入 manager_round
# --------------------------------------------------------------------------


def _runner_manager(tmp_path, results):
    """A manager wired just enough for ``_run_workers``."""
    manager = OptimizationManager.__new__(OptimizationManager)
    manager._mgr_profiler = None
    manager._mgr_roofline = None
    manager._baseline_profile_cache = {}
    manager.shared_history = []
    manager.shared_reflexions = []
    manager.history_size = 4
    manager.logger = SimpleNamespace(
        warning=lambda *_a: None,
        error=lambda *_a: None,
        debug=lambda *_a: None,
        info=lambda *_a: None,
    )
    manager.worker_runner = SimpleNamespace(
        run_workers=lambda **_kwargs: results,
    )
    return manager


def _candidate(program_id="initial"):
    return {
        "parent": SimpleNamespace(program_id=program_id, kernel_code="def k(): pass"),
        "bottleneck_id": "memory",
    }


def test_manager_round_injected_in_main_process(tmp_path):
    """``_run_workers`` 必须给每个 result 补上 manager 侧轮次。"""
    results = [{"success": True, "worker_id": 0}, {"success": True, "worker_id": 1}]
    manager = _runner_manager(tmp_path, results)

    returned = manager._run_workers(
        [_candidate()], 3, tmp_path / "problem.py", ["test"], 12.0,
    )

    assert returned is results
    assert [r["manager_round"] for r in returned] == [3, 3]


def test_manager_round_does_not_override_worker_value(tmp_path):
    """``setdefault`` 语义：runner 自己回传的 ``manager_round`` 不被覆盖。"""
    results = [{"success": True, "worker_id": 0, "manager_round": 7}]
    manager = _runner_manager(tmp_path, results)

    manager._run_workers(
        [_candidate()], 3, tmp_path / "problem.py", ["test"], 12.0,
    )

    assert results[0]["manager_round"] == 7


def test_manager_round_injected_even_for_failed_workers(tmp_path):
    """失败的 worker 也要补字段——否则它的血缘同样会塌缩。"""
    results = [{"success": False, "worker_id": 0, "error": "boom"}]
    manager = _runner_manager(tmp_path, results)

    manager._run_workers(
        [_candidate()], 5, tmp_path / "problem.py", ["test"], 12.0,
    )

    assert results[0]["manager_round"] == 5


def test_run_workers_does_not_mutate_candidates(tmp_path):
    """注入只发生在 result 上，候选 dict 不被污染。"""
    results = [{"success": True, "worker_id": 0}]
    manager = _runner_manager(tmp_path, results)
    candidates = [_candidate()]

    manager._run_workers(candidates, 2, tmp_path / "problem.py", ["test"], 12.0)

    assert "manager_round" not in candidates[0]


# --------------------------------------------------------------------------
# 组合验证：注入 + 键构造 = 第 3 轮血缘可解析
# --------------------------------------------------------------------------


def test_injection_and_key_construction_work_together(tmp_path):
    """把 ``_run_workers`` 的注入结果直接喂给 ``_record_experiences``。

    这是生产路径的等价复现：worker 返回的 dict 只带 worker 内部轮次（恒 1），
    主进程补 ``manager_round``，写入侧据此构造键。
    """
    manager = _manager(tmp_path)
    manager._mgr_profiler = None
    manager._mgr_roofline = None
    manager._baseline_profile_cache = {}
    manager.shared_history = []
    manager.shared_reflexions = []
    manager.history_size = 4

    worker_payload = [{
        "success": True,
        "worker_id": 0,
        "kernel_code": "kernel-r3",
        "attempt_kernel_code": "kernel-r3",
        "parent_id": "r2_w0",
        # worker 内部轮次恒为 1 —— 这正是缺陷的来源
        "attempt": _attempt(round_num=1, worker_id=0),
    }]
    manager.worker_runner = SimpleNamespace(
        run_workers=lambda **_kwargs: worker_payload,
    )

    results = manager._run_workers(
        [_candidate()], 3, tmp_path / "problem.py", ["test"], 12.0,
    )
    assert results[0]["manager_round"] == 3

    manager._record_experiences(results)

    lineage = manager._lineage_map()
    assert "r3_w0" in lineage, f"expected r3_w0 in {sorted(lineage)}"
    assert "r1_w0" not in lineage


# --------------------------------------------------------------------------
# 集成验证：走完整 ``run_optimization`` + 真实 BeamSearchStrategy
# --------------------------------------------------------------------------


def _integration_manager(tmp_path, *, max_rounds=3, workers=2):
    """A manager wired for a full ``run_optimization`` with a fake runner.

    The strategy is the **real** ``BeamSearchStrategy`` so that the
    ``parent_id`` labels (``r{round}_w{worker}``) are produced by production
    code, not by the test.  Only the GPU-touching pieces are stubbed.
    """
    from triton_kernel_agent.opt_worker_component.searching.strategy.beam_search import (
        BeamSearchStrategy,
    )

    manager = OptimizationManager.__new__(OptimizationManager)
    manager.max_rounds = max_rounds
    manager.experience_store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    manager.worker_kwargs = {"target_platform": "musa", "kernel_backend": "musa"}
    manager.logger = SimpleNamespace(
        info=lambda *_a: None,
        warning=lambda *_a: None,
        error=lambda *_a: None,
        debug=lambda *_a: None,
    )
    manager.openai_model = "test-model"
    manager.database = SimpleNamespace(
        add_program=lambda _e: None,
        save=lambda: None,
        get_top_k=lambda _n: [],
    )
    manager.strategy = BeamSearchStrategy(
        num_top_kernels=1,
        num_bottlenecks=1,
        database=manager.database,
        logger=manager.logger,
        samples_per_prompt=1,
        num_expanding_parents=1,
    )
    manager._mgr_profiler = None
    manager._mgr_roofline = None
    manager._baseline_profile_cache = {}
    manager.shared_history = []
    manager.shared_reflexions = []
    manager.history_size = 4
    manager.benchmarker = SimpleNamespace(
        benchmark_kernel_samples=lambda _src, _prob: [10.0, 10.0, 10.0],
        last_hardware="MTT S5000",
    )
    manager.verifier = SimpleNamespace(last_case_results=[])
    manager._verify_initial_kernel = lambda *_a: True
    manager._benchmark_pytorch_baseline = lambda *_a: 12.0
    manager._benchmark_pytorch_compile = lambda *_a: 11.0
    manager._benchmark_initial_kernel = lambda *_a: 10.0
    manager._benchmark_initial_kernel_samples = lambda *_a: [10.0, 10.0, 10.0]

    # Fake runner: emits one result per candidate, naming the parent exactly
    # as ``platform/nvidia.py`` does (``candidate["parent"].program_id``) and
    # carrying only the *worker-internal* round (always 1).
    times = iter([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0])

    def run_workers(*, candidates, round_num, **_kwargs):
        out = []
        for idx, cand in enumerate(candidates):
            t = next(times, 1.0)
            out.append({
                "success": True,
                "worker_id": idx,
                "kernel_code": f"kernel-r{round_num}-w{idx}",
                "attempt_kernel_code": f"kernel-r{round_num}-w{idx}",
                "parent_id": cand["parent"].program_id,
                "time_ms": t,
                "attempt": _attempt(
                    round_num=1,          # worker-internal, always 1
                    worker_id=0,          # orchestrator hardcodes 0
                    time_before_ms=10.0,
                    time_after_ms=t,
                ),
            })
        return out

    manager.worker_runner = SimpleNamespace(
        run_workers=run_workers,
        worker_kwargs={"target_platform": "musa", "kernel_backend": "musa"},
    )
    return manager


def test_full_run_optimization_resolves_round_3_lineage(tmp_path):
    """端到端：真实 ``run_optimization`` 跑 3 轮，第 3 轮血缘必须可解析。

    这是 D1 缺陷的**生产路径复现**：策略用 manager 轮次命名程序
    （``r1_w0`` / ``r2_w0`` / ``r3_w0``），worker 只回传内部轮次（恒 1）。
    改动前写入侧三轮都写 ``"r1_w0"``，第 3 轮查 ``"r2_w0"`` → miss → 空串。
    """
    manager = _integration_manager(tmp_path, max_rounds=3)
    problem = tmp_path / "problem.py"
    problem.write_text("class Model: pass\n")

    result = manager.run_optimization(
        initial_kernel="def kernel(): pass",
        problem_file=problem,
        test_code="def test(): pass",
        max_rounds=3,
    )

    assert result["total_rounds"] == 3, result

    rows = _rows(manager)
    # 1 条 seed 行（``_record_measured_start`` 以 ``program_id="initial"`` 登记）
    # + 3 轮 × 1 worker（num_top_kernels=1, num_bottlenecks=1）
    assert len(rows) == 4, rows
    (id_seed, ref_seed), (id_r1, ref_r1), (id_r2, ref_r2), (id_r3, ref_r3) = rows

    # seed 行无父 → 空（设计预期）
    assert ref_seed == ""
    # 第 1 轮父标签是 "initial"，已被 seed 行登记 → 命中
    assert ref_r1 == id_seed, f"round 1 parent_ref={ref_r1!r}, expected {id_seed!r}"
    # 第 2 轮命中第 1 轮
    assert ref_r2 == id_r1, f"round 2 parent_ref={ref_r2!r}, expected {id_r1!r}"
    # 第 3 轮命中第 2 轮 —— 改动前这里是空串
    assert ref_r3 == id_r2, (
        "round 3 parent_ref did not resolve through the production path "
        f"(got {ref_r3!r}, expected {id_r2!r})"
    )

    # 血缘表里必须是四个不同的键，而不是塌缩成一个
    lineage = manager._lineage_map()
    assert set(lineage) == {"initial", "r1_w0", "r2_w0", "r3_w0"}, sorted(lineage)
    # 无悬空引用
    all_ids = {row[0] for row in rows}
    for _attempt_id, parent_ref in rows:
        assert parent_ref == "" or parent_ref in all_ids, parent_ref


def test_full_run_optimization_two_workers_per_round(tmp_path):
    """每轮 2 个 worker：同轮两键互不覆盖，跨轮链式可解析。"""
    manager = _integration_manager(tmp_path, max_rounds=2)
    manager.strategy.num_bottlenecks = 2
    problem = tmp_path / "problem.py"
    problem.write_text("class Model: pass\n")

    manager.run_optimization(
        initial_kernel="def kernel(): pass",
        problem_file=problem,
        test_code="def test(): pass",
        max_rounds=2,
    )

    lineage = manager._lineage_map()
    assert set(lineage) == {
        "initial", "r1_w0", "r1_w1", "r2_w0", "r2_w1",
    }, sorted(lineage)
    # 同轮两个 worker 指向不同的 attempt 行
    assert lineage["r1_w0"] != lineage["r1_w1"]
    assert lineage["r2_w0"] != lineage["r2_w1"]

    rows = _rows(manager)
    # 1 条 seed 行 + 2 轮 × 2 worker
    assert len(rows) == 5, rows
    # 第 2 轮的两个 attempt 都必须解析到第 1 轮的真实行
    round1_ids = {lineage["r1_w0"], lineage["r1_w1"]}
    assert rows[3][1] in round1_ids, rows
    assert rows[4][1] in round1_ids, rows
    # 无悬空引用
    all_ids = {row[0] for row in rows}
    for _attempt_id, parent_ref in rows:
        assert parent_ref == "" or parent_ref in all_ids, parent_ref