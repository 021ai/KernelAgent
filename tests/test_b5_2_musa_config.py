"""B5-2: ``config_changes_json`` must not stay empty on MUSA.

``extract_triton_config()`` only understands Triton syntax
(``@triton.autotune`` / ``kernel[grid](num_warps=...)``).  A MUSA kernel is a
C++ extension bundle, so its tunable parameters live in preprocessor macros
(``#define BM 64``), launch constants (``const int threads = 256;``) and
literal thread-block shapes (``dim3 block(16, 16);``).  None of those matched,
so every MUSA attempt recorded ``config_changes_json = '{}'`` — 0/24 in the
2026-12-03 run, against an acceptance threshold of 0.50.

``extract_kernel_config()`` dispatches on the backend name; the Triton parser
is kept verbatim behind ``extract_triton_config()`` so A14's ten cases and
``scripts/e2e/verify_a1_a14_gaps.py`` are untouched.
"""
from __future__ import annotations

from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    extract_kernel_config,
    extract_triton_config,
)

# The real ``matmul`` seed kernel produced on 2026-12-03 (archived under
# ``e2e_results/_archive/B5_20261203_card0_evidence/work_matmul/seed_kernel.txt``).
# Trimmed to the declarations that matter, keeping the exact syntax.
MATMUL_SEED = """\
FILE: kernel.mu
```
#include <musa_runtime.h>

#define BM 64
#define BN 64
#define BK 32
#define TM 4
#define TN 4
#define THREADS 256

__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    int tid = threadIdx.y * 16 + threadIdx.x;
    float acc[TM][TN];
}

void launch_matmul_float(const float* A, const float* B, float* C,
                         int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    matmul_kernel<<<grid, block>>>(A, B, C, M, N, K);
}
```
"""

# The real ``reduction`` seed kernel: no ``#define`` at all, the launch
# constant is a plain ``const int``.
REDUCTION_SEED = """\
FILE: kernel.mu
```
#include <musa_runtime.h>

__global__ void rownorm_kernel(const float* x, float* out, int rows,
                               int hidden, float eps) {
    int row = blockIdx.x;
}

void launch_rownorm(const float* x, float* out, int rows, int hidden, float eps) {
    const int threads = 256;
    size_t smem = (size_t)(hidden + 2 * threads) * sizeof(float);
    rownorm_kernel<<<rows, threads, smem>>>(x, out, rows, hidden, eps);
}
```
"""


def _diff(parent: str, candidate: str, backend: str = "musa") -> dict[str, str]:
    """The exact diff the orchestrator applies before recording an attempt."""
    old = extract_kernel_config(parent, kernel_backend=backend)
    new = extract_kernel_config(candidate, kernel_backend=backend)
    changes: dict[str, str] = {}
    for key in set(old) | set(new):
        if old.get(key) != new.get(key):
            changes[key] = f"{old.get(key)}→{new.get(key)}"
    return changes


class TestMusaMacros:
    def test_define_macro_is_parsed(self) -> None:
        assert extract_kernel_config(
            "#define BM 64\n", kernel_backend="musa"
        ) == {"BM": 64}

    def test_define_with_extra_whitespace_is_parsed(self) -> None:
        assert extract_kernel_config(
            "  #  define   BLOCK_N   128  \n", kernel_backend="musa"
        ) == {"BLOCK_N": 128}

    def test_shape_constant_is_excluded(self) -> None:
        """``M``/``N``/``K`` describe the workload, not a tuning decision."""
        code = "#define M 512\n#define N 512\n#define K 512\n"
        assert extract_kernel_config(code, kernel_backend="musa") == {}

    def test_non_integer_macro_is_excluded(self) -> None:
        assert extract_kernel_config(
            "#define EPS 1e-5\n", kernel_backend="musa"
        ) == {}

    def test_macro_inside_a_comment_is_not_matched(self) -> None:
        """``#define`` must start the line, so prose cannot inject a config."""
        code = "// #define BM 64\n"
        assert extract_kernel_config(code, kernel_backend="musa") == {}


class TestMusaLaunchConstants:
    def test_const_int_is_parsed(self) -> None:
        assert extract_kernel_config(
            "const int threads = 256;\n", kernel_backend="musa"
        ) == {"threads": 256}

    def test_constexpr_int_is_parsed(self) -> None:
        assert extract_kernel_config(
            "constexpr int BLOCK = 128;\n", kernel_backend="musa"
        ) == {"BLOCK": 128}

    def test_unsigned_const_int_is_parsed(self) -> None:
        assert extract_kernel_config(
            "const unsigned int WARPS = 8;\n", kernel_backend="musa"
        ) == {"WARPS": 8}

    def test_shape_constant_const_int_is_excluded(self) -> None:
        assert extract_kernel_config(
            "const int HIDDEN = 1024;\n", kernel_backend="musa"
        ) == {}


class TestMusaDim3:
    def test_two_dimensional_block_is_parsed(self) -> None:
        assert extract_kernel_config(
            "dim3 block(16, 16);\n", kernel_backend="musa"
        ) == {"block_x": 16, "block_y": 16}

    def test_three_dimensional_block_is_parsed(self) -> None:
        assert extract_kernel_config(
            "dim3 block(16, 16, 1);\n", kernel_backend="musa"
        ) == {"block_x": 16, "block_y": 16, "block_z": 1}

    def test_expression_grid_is_not_matched(self) -> None:
        """``dim3 grid((N + BN - 1) / BN, ...)`` is derived, not tunable."""
        code = "dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);\n"
        assert extract_kernel_config(code, kernel_backend="musa") == {}


class TestRealSeedKernels:
    def test_matmul_seed_yields_every_tunable(self) -> None:
        assert extract_kernel_config(MATMUL_SEED, kernel_backend="musa") == {
            "BM": 64,
            "BN": 64,
            "BK": 32,
            "TM": 4,
            "TN": 4,
            "THREADS": 256,
            "block_x": 16,
            "block_y": 16,
        }

    def test_reduction_seed_yields_its_launch_constant(self) -> None:
        """The only family that produced valid data has no ``#define`` at all."""
        assert extract_kernel_config(REDUCTION_SEED, kernel_backend="musa") == {
            "threads": 256
        }

    def test_matmul_seed_diff_is_non_empty(self) -> None:
        candidate = MATMUL_SEED.replace("#define BM 64", "#define BM 128")
        assert _diff(MATMUL_SEED, candidate) == {"BM": "64→128"}

    def test_reduction_seed_diff_is_non_empty(self) -> None:
        candidate = REDUCTION_SEED.replace(
            "const int threads = 256;", "const int threads = 512;"
        )
        assert _diff(REDUCTION_SEED, candidate) == {"threads": "256→512"}

    def test_identical_seeds_produce_no_diff(self) -> None:
        assert _diff(MATMUL_SEED, MATMUL_SEED) == {}


class TestBackendDispatch:
    def test_musa_backend_uses_the_musa_parser(self) -> None:
        code = "#define BM 64\n"
        assert extract_kernel_config(code, kernel_backend="musa") == {"BM": 64}

    def test_triton_backend_uses_the_triton_parser(self) -> None:
        code = "k[grid](x, num_warps=8)\n"
        assert extract_kernel_config(code, kernel_backend="triton") == {
            "num_warps": 8
        }

    def test_unknown_backend_falls_back_to_triton(self) -> None:
        code = "k[grid](x, num_warps=8)\n"
        assert extract_kernel_config(code, kernel_backend="cuda") == {
            "num_warps": 8
        }

    def test_empty_backend_falls_back_to_triton(self) -> None:
        code = "k[grid](x, num_warps=8)\n"
        assert extract_kernel_config(code) == {"num_warps": 8}

    def test_musa_parser_ignores_triton_syntax(self) -> None:
        """A MUSA bundle never contains Triton syntax; the parsers stay apart."""
        code = "k[grid](x, num_warps=8)\n"
        assert extract_kernel_config(code, kernel_backend="musa") == {}


class TestTritonPathIsUnchanged:
    """A14's ten cases must keep passing through the compatibility alias."""

    def test_alias_matches_the_dispatched_triton_parser(self) -> None:
        code = (
            "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, "
            "num_warps=4, num_stages=2)], key=['M'])\n"
        )
        assert extract_triton_config(code) == extract_kernel_config(
            code, kernel_backend="triton"
        )

    def test_alias_ignores_musa_macros(self) -> None:
        assert extract_triton_config("#define BM 64\n") == {}


class TestBackendNameResolution:
    """``_kernel_backend_name()`` must never raise on a partial instance."""

    def test_reads_the_backend_name_from_the_verification_worker(self) -> None:
        from triton_kernel_agent.kernel_backend import get_kernel_backend
        from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
            OptimizationOrchestrator,
        )

        class _Worker:
            _kernel_backend = get_kernel_backend("musa")

        orchestrator = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        orchestrator.verification_worker = _Worker()
        assert orchestrator._kernel_backend_name() == "musa"

    def test_missing_verification_worker_falls_back_to_empty(self) -> None:
        from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
            OptimizationOrchestrator,
        )

        orchestrator = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        assert orchestrator._kernel_backend_name() == ""

    def test_none_backend_falls_back_to_empty(self) -> None:
        from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
            OptimizationOrchestrator,
        )

        class _Worker:
            _kernel_backend = None

        orchestrator = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        orchestrator.verification_worker = _Worker()
        assert orchestrator._kernel_backend_name() == ""