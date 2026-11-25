"""M2.4-T3: RL record contract + parent group."""
from __future__ import annotations

from triton_kernel_agent.experience.format.rl import render_rl_prompt, DEFAULT_GROUP_SIZE
from tests.format.conftest import FakeCertifiedSample, FakeContract


def test_rl_record_contract_and_parent_group():
    contract = FakeContract()
    sample = FakeCertifiedSample()
    parent = "# parent kernel code"

    record = render_rl_prompt(sample, contract, parent)

    # prompt contains contract + parent_kernel
    assert "contract" in record.prompt
    assert "parent_kernel" in record.prompt
    assert record.prompt["parent_kernel"] == parent
    assert record.prompt["contract"]["operator"] == "matmul"

    # group_size=8 (KS: GRPO 8 candidates)
    assert record.gen_params["n"] == DEFAULT_GROUP_SIZE == 8

    # reward_spec has endpoint, metric, no cached results
    rs = record.reward_spec
    assert "endpoint" in rs
    assert rs["endpoint"].startswith("http")
    assert rs["metric"] == "speedup_ratio_vs_parent"
    assert "speedup_ratio" not in rs  # runtime evaluation, not cached

    # meta carries birth_cell + kind
    assert record.meta["kind"] == "rl"
    assert record.meta["birth_cell"]["family"] == "matmul"
    assert record.meta["signature_digest"] == "abc123"

    # JSONL roundtrip
    import json
    row = json.loads(record.to_jsonl())
    assert row["gen_params"]["n"] == 8
    assert row["reward_spec"]["endpoint"] == rs["endpoint"]
