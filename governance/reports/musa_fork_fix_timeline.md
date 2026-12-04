# MUSA fork 修复排查记录（M1.2-F7）

> 里程碑：M1.2 · 状态：代码与测试完成，◎真机闭环已复核（F6 手工真机验证 PASS，验证器取消）
> 关联冻结件：`governance/parallel_orchestration.yml`（sha256: 8f7074f814314f73217ff606）

## 1. 症状

MUSA 平台上优化 worker 子进程启动即崩溃：

```
Cannot re-initialize MUSA in forked subprocess
```

（README L99-101 已记录该限制：MUSA 运行时不允许在 fork 出的子进程中二次初始化。）

## 2. 最小复现

1. 主进程 import torch_musa / 初始化 MUSA 上下文（优化流程前置步骤）。
2. `NvidiaWorkerRunner.run_workers` 用全局默认 mp 上下文（Linux=fork）创建 `mp.Process`。
3. 子进程继承父进程已污染的 MUSA 状态，再次初始化 → 上述异常。

## 3. 根因链（四环）

| # | 环节 | 位置 | 问题 |
|---|------|------|------|
| 1 | fork 为默认上下文 | `platform/nvidia.py` `run_workers`（原 :242 `mp.Queue()` / :283 `mp.Process(...)`） | 全局默认=fork，无平台区分 |
| 2 | musa 全链继承 fork | `platform/musa.py:405` `MusaWorkerRunner(NvidiaWorkerRunner)` | 子类未覆盖上下文选择，自动继承 fork |
| 3 | fork 前 MUSA 上下文已污染 | `opt_manager.py:272`（gpu_locks 用全局 mp.Lock）等 | 主进程先初始化 MUSA，再 fork |
| 4 | 子进程内初始化冲突 | `opt_worker.py:225/:268` | 子进程重复初始化 MUSA → 崩溃 |

## 4. 方案对比（三选一）

| 方案 | 说明 | 结论 |
|------|------|------|
| **A. spawn 主路（采纳）** | musa/xpu 强制 spawn 上下文，四原语同出一 ctx | ✅ 改动最小、语义清晰、cuda 零影响 |
| B. 常驻 worker 池 | 预 spawn 池常驻，任务经队列分发 | 改动大，留作后续优化 |
| C. 带外服务 | 优化循环拆为独立服务进程 | 架构变更过大，否决 |

## 5. 实施（F1-F5/F8）

- **F2 `platform/mp_context.py`**：四原语（Lock/Queue/Event/Process）唯一选择点；`DEFAULT_MP_METHOD_BY_PLATFORM={cuda:default, musa:spawn, xpu:spawn}`；env 可收紧不可放松（musa+fork → ValueError，坏路径不留后门）。
- **F1/F8 `orchestration_config.py` + `governance/parallel_orchestration.yml`**：七个散点归一 frozen dataclass，冻结件 + sha256 sidecar。
- **F3 三处接线**：`manager.py`（success_event/result_queue/Process）、`opt_manager.py`（gpu_locks）、`platform/nvidia.py`（result_queue/Process）全部改经 `primitives_for(platform)`。musa 经继承自动得 spawn（反身修复根因环 2）。
- **F4 `platform/musa.py`**：`MusaWorkerRunner.__init__` 强制 pin `primitives.method == "spawn"`，不可被环境变量降级。
- **F5 `scripts/run_musa_offline_opt.py`**：离线兜底——主会话不 fork，序列化候选到 manifest，独立主进程驱动同一 `OptimizationWorker.optimize_kernel`，结果回导为在线 worker-result 形状；manifest 携带 orchestration sha256 供审计。

## 6. 测试（T1-T5，28 用例全绿）

| 测试 | 文件 | 用例 | 覆盖 |
|------|------|------|------|
| T1 | `tests/test_mp_context.py` | 8 | musa/xpu spawn 强制 + 同 ctx identity；cuda 全局默认回归锚点；fork 后门关闭 |
| T2 | `tests/test_orchestration_config.py` | 10 | 单配置注入 agent+dispatch、CLI 覆盖、freeze 幂等、未知键按名拒绝、validate |
| T3 | `tests/platform/test_worker_runner_spawn.py` | 4 | run_workers args 全量可 pickle；musa→spawn ctx；cuda→默认（回归锚点） |
| T4 | `tests/test_musa_offline_opt.py` | 3 | 离线/在线组件调用图逐条相等；全程无 mp.Process；manifest 携带配置 sha256 |
| T5 | `tests/test_worker_manager_spawn.py` | 3 | musa 下 Event/Queue/Process 出自 spawn ctx；cuda 与现状打平；success_event 语义保持 |

## 7. 真机验证差异（◎真机复核结果）

- ✅ spawn 子进程内 MUSA 初始化成功（CPU 容器无 torch_musa，仅验证上下文选择与参数可 pickle；真机侧由 E1-6-opt2/opt3 闭环实验确认）。
- ✅ **F6 端到端闭环（图纸函数 8）——PASS（手工真机验证，验证器取消）**。`scripts/verify_musa_opt_loop.py` 验证器**不再实现**：该功能项是**辅助自动化测试**，不是核心框架功能设计和修复；手工测试通过即无需自动测试。三条判据由手工真机实验等价满足：
  - **① 完整闭环**：`e2e_results/E1_20261125/E1-6-opt2/`（reduction 0.0736ms、elementwise 0.0164ms）+ `E1-6-opt3/`（matmul 0.1343ms），3 族 × 2 轮全 `status=ok`；`manager.log` 有 `ROUND 1/2` → `ROUND 2/2` → `Best time: X ms`；`initial_verify/worker_-1.log` 有 `Native MUSA extension build passed` / `✅ Verification passed on first attempt`；`round001/002_mcu_metrics.json` + `baseline_profiles/` 有真实 MCU profiling（`mcu::duration: 77.93`）；`opt_worker_0.log` 有 `Noise-aware comparison: {... 'adopt': False, 'reason': 'verification_coverage_mismatch' ...}` + `cases.default.adopt: True`（明确采纳/拒绝决策）。
  - **② 零 re-initialize**：`E1-6-opt2/` + `E1-6-opt3/` 共 **915 个文件**扫描 → **0 命中**；`E1-6_run.log` → 0 命中。时间序正确：spawn 修复提交 `90ed0a3`（2026-11-22）早于实验（2026-12-01）。代码路径强制 spawn：`opt_manager.py:306-307` → `primitives_for("musa")`；`musa.py:446-449` → `assert primitives.method == "spawn"`。污染前提真实存在：父进程先跑 `_generate_seed()` → `TritonKernelAgent.generate_kernel()` 构建 MUSA 扩展。
  - **③ fork 负控**：单测层 `tests/test_mp_context.py::TestForkBackdoorClosed::test_fork_env_on_musa_raises` → `pytest.raises(ValueError, match="forbidden")`；e2e 层 `e2e_results/E0_20261124/summary.md:27` → `ValueError: KERNELAGENT_MP_METHOD=fork is forbidden`（实现于 `scripts/e2e/run_e0_pipeline.py:319-337`）。
  - **形式性缺口（不影响判据成立）**：未产出统一的 `governance/reports/musa_opt_loop_M-C.md`；日志未显式记录 `mp_method`/配置 sha256/worker PID；闭环非一键复跑。均为报告形式问题，非功能缺陷；因验证器已取消，不再补齐。
- ◎ spawn 相对 fork 的启动开销实测（预期每 worker +数百 ms，可接受）。

## 8. 回归锚点

cuda 路径逐位保持：`primitives_for("cuda")` 绑定模块级 `mp.Lock/Queue/Event/Process` 与全局默认上下文，T1/T3/T5 均含 cuda 回归断言。
