"""M2.4-T2: output schema and birth cell validation."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from triton_kernel_agent.experience.format.sft import render_sft_translation
from triton_kernel_agent.experience.format.rl import render_rl_prompt
from triton_kernel_agent.experience.format.validate import validate_output_files
from tests.format.conftest import FakeCertifiedSample, FakeContract


def test_output_schema_and_birth_cell():
    contract = FakeContract()
    sample = FakeCertifiedSample()
    ref = "# pytorch ref"
    parent = "# parent kernel"

    sft = render_sft_translation(sample, contract, ref)
    rl = render_rl_prompt(sample, contract, parent)

    with tempfile.TemporaryDirectory() as td:
        sft_path = Path(td) / "sft.jsonl"
        rl_path = Path(td) / "rl.jsonl"
        sft_path.write_text(sft.to_jsonl() + "\n")
        rl_path.write_text(rl.to_jsonl() + "\n")

        # Valid files → zero errors
        errors = validate_output_files(sft_path, rl_path)
        assert errors == [], f"unexpected errors: {errors}"

        # Break JSONL → precise error
        bad_path = Path(td) / "bad.jsonl"
        bad_path.write_text("not json\n")
        errors = validate_output_files(bad_path, None)
        assert any("JSON parse error" in e for e in errors)

        # Remove birth_cell → precise error
        row = json.loads(sft.to_jsonl())
        del row["meta"]["birth_cell"]
        no_bc_path = Path(td) / "no_bc.jsonl"
        no_bc_path.write_text(json.dumps(row) + "\n")
        errors = validate_output_files(no_bc_path, None)
        assert any("birth_cell" in e for e in errors)

        # Missing meta key → precise error
        row2 = json.loads(sft.to_jsonl())
        del row2["meta"]["family"]
        no_fam_path = Path(td) / "no_fam.jsonl"
        no_fam_path.write_text(json.dumps(row2) + "\n")
        errors = validate_output_files(no_fam_path, None)
        assert any("family" in e for e in errors)

        # RL missing reward_spec endpoint → precise error
        row3 = json.loads(rl.to_jsonl())
        del row3["reward_spec"]["endpoint"]
        no_ep_path = Path(td) / "no_ep.jsonl"
        no_ep_path.write_text(json.dumps(row3) + "\n")
        errors = validate_output_files(None, no_ep_path)
        assert any("endpoint" in e for e in errors)

        # Nonexistent file → error
        errors = validate_output_files(Path(td) / "ghost.jsonl", None)
        assert any("not found" in e for e in errors)
