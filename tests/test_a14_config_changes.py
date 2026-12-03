"""A14: ``config_changes_json`` must not stay empty for every attempt.

``extract_triton_config()`` only parsed ``@triton.autotune(configs=[...])``,
so a generated kernel that passes ``num_warps=`` / ``num_stages=`` directly at
the launch site produced ``{}``.  The orchestrator diffs the parent config
against the candidate config, so an empty extraction made every
``config_changes_json`` empty as well (18/18 attempts in the e2e run).

These tests pin both forms and the diff that consumes them.
"""
from __future__ import annotations

from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    extract_triton_config,
)


def _diff(parent: str, candidate: str) -> dict[str, str]:
    """The exact diff the orchestrator applies before recording an attempt."""
    old = extract_triton_config(parent)
    new = extract_triton_config(candidate)
    changes: dict[str, str] = {}
    for key in set(old) | set(new):
        if old.get(key) != new.get(key):
            changes[key] = f"{old.get(key)}→{new.get(key)}"
    return changes


class TestAutotuneFormStillWorks:
    def test_block_params_and_extra_kwargs(self) -> None:
        code = (
            "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, "
            "num_warps=4, num_stages=2)], key=['M'])\n"
        )
        assert extract_triton_config(code) == {
            "BLOCK_M": 64, "num_warps": 4, "num_stages": 2,
        }

    def test_positional_extra_args(self) -> None:
        code = "@triton.autotune(configs=[triton.Config({'BLOCK_N': 128}, 8, 3)])\n"
        assert extract_triton_config(code) == {
            "BLOCK_N": 128, "num_warps": 8, "num_stages": 3,
        }


class TestLaunchSiteForm:
    def test_num_warps_and_num_stages_are_parsed(self) -> None:
        code = "def k(x):\n    return x\n\nk[grid](x, num_warps=8, num_stages=3)\n"
        assert extract_triton_config(code) == {"num_warps": 8, "num_stages": 3}

    def test_num_ctas_and_maxnreg_are_parsed(self) -> None:
        code = "k[grid](x, num_ctas=2, maxnreg=128)\n"
        assert extract_triton_config(code) == {"num_ctas": 2, "maxnreg": 128}

    def test_kernel_without_config_returns_empty(self) -> None:
        assert extract_triton_config("def k(x):\n    return x\n") == {}

    def test_autotune_wins_over_the_launch_site(self) -> None:
        """The decorator is what actually runs, so it must not be overwritten."""
        code = (
            "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, num_warps=4)])\n"
            "def k(x):\n    return x\n\n"
            "k[grid](x, num_warps=8)\n"
        )
        assert extract_triton_config(code)["num_warps"] == 4


class TestConfigDiffIsNonEmpty:
    def test_launch_site_change_produces_a_diff(self) -> None:
        parent = "k[grid](x, num_warps=4, num_stages=2)\n"
        candidate = "k[grid](x, num_warps=8, num_stages=3)\n"
        assert _diff(parent, candidate) == {
            "num_warps": "4→8", "num_stages": "2→3",
        }

    def test_autotune_block_change_produces_a_diff(self) -> None:
        parent = "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64})])\n"
        candidate = "@triton.autotune(configs=[triton.Config({'BLOCK_M': 128})])\n"
        assert _diff(parent, candidate) == {"BLOCK_M": "64→128"}

    def test_identical_configs_produce_no_diff(self) -> None:
        code = "k[grid](x, num_warps=4)\n"
        assert _diff(code, code) == {}

    def test_adding_a_config_where_there_was_none_is_recorded(self) -> None:
        parent = "def k(x):\n    return x\n"
        candidate = "k[grid](x, num_warps=8)\n"
        assert _diff(parent, candidate) == {"num_warps": "None→8"}