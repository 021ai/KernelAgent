# 门禁协议 gate_protocol_v1

> 协议 sha256: `94f0617c6948a0871470eed0`（由代码常量生成式装配，非手写）

## §1 沙箱执行
- 全新 attempt 目录：True；candidate_main 避开 stdlib：True；拒 symlink：True
- `-I` 隔离模式：True；断网：True；环境白名单：True；超时杀：True
- bounded scan 上限字节：524288

## §2 哨兵判定
- 哨兵常量：`ALL_TESTS_PASSED`；PASS 正则：`\bPASS\b`
- validator_used 枚举：['run_tests', 'sentinel', 'unknown']
- rc==0 但无哨兵即 FAIL（没崩≠通过）：True

## §3 禁 fallback（静态守卫）
- 守卫函数：['validate_kernel_globals', 'validate_test_layout', 'validate_test_autograd', 'validate_test_kernel_call_binding', 'validate_forward_only_test']
- 保护命名空间：['torch', 'torch_musa', 'builtins', '__builtins__', 'sys']

## §4 方向契约
- VERIFY_DIRECTIONS：['forward', 'backward', 'joint']
- 环境变量：`KERNELAGENT_VERIFY_DIRECTION`
- forward-only 禁残留 backward 属性：['backward']

## §5 容差链
- 环境变量：rtol=`KERNELAGENT_VERIFY_RTOL` atol=`KERNELAGENT_VERIFY_ATOL` policy=`KERNELAGENT_VERIFY_TOLERANCE_POLICY`
- 默认：rtol=0.001 atol=0.001

## §6 噪声感知采纳
- RULE=`interleaved_mad_v1` BLOCKS=5 WINDOWS=3
- MIN_GAIN_PCT=2.0 MIN_GAIN_MS=0.0001
- AB/BA 交替：True；MAD 包络：True；最小胜块数=4

## §7 已知界限
- Bounded static checks for a correctness test, never a correctness proof. The static guards are heuristics that intercept explicit cheating shapes; they are not a formal safety proof.
