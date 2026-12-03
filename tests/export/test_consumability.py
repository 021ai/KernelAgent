"""Consumability: the exported JSONL must be usable by a downstream trainer.

The design doc removed "real training" (the old A15) from scope: KernelAgent
delivers *data*, and a separate project trains on it.  What still has to be
proven here is that the delivered files can be read and used without any
project-specific glue — otherwise the export is only nominally valid.

Four assertions, all CPU-only, no GPU and no external training framework:

1. every SFT row can be assembled into a chat sample and pushed through one
   mock training step (embedding + cross entropy, forward and backward);
2. every RL row can be expanded into ``group_size`` candidates and scored by a
   mock reward function;
3. the metadata carries the keys ``validate_output_files`` requires;
4. the RL prompt carries no answer field (speedup / reward / score), which is
   what ``check_leakage`` protects at the dataset level.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from triton_kernel_agent.experience.export.pipeline import run_export  # noqa: E402
from triton_kernel_agent.experience.format.validate import (  # noqa: E402
    REQUIRED_BIRTH_CELL_KEYS,
    REQUIRED_META_KEYS,
)

from .test_pipeline import _read_jsonl, _seed  # noqa: E402

# Answer fields that must never appear inside an RL prompt: the model would
# learn to read the reward instead of producing the kernel.
ANSWER_KEYS = {"speedup", "speedup_ratio", "reward", "score", "improvement_pct"}

VOCAB = 256


def _export(tmp_path: Path) -> tuple[Path, Path]:
    db = tmp_path / "exp.sqlite3"
    _seed(db)
    result = run_export(db, tmp_path / "out")
    assert result.ok is True, result.validate_errors
    return result.sft_path, result.rl_path


def _token_ids(text: str) -> list[int]:
    """A deterministic stand-in tokenizer: one id per byte."""
    return [byte % VOCAB for byte in text.encode("utf-8")] or [0]


def _keys(value: Any) -> set[str]:
    """Every dict key reachable from ``value``."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key))
            found |= _keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found |= _keys(item)
    return found


class TestSftRowsAreTrainable:
    def test_every_row_survives_one_mock_training_step(self, tmp_path: Path) -> None:
        sft_path, _ = _export(tmp_path)
        rows = _read_jsonl(sft_path)
        assert rows, "the export produced no SFT row to consume"

        embedding = torch.nn.Embedding(VOCAB, 8)
        head = torch.nn.Linear(8, VOCAB)
        loss_fn = torch.nn.CrossEntropyLoss()

        for row in rows:
            # The three fields a chat trainer reads, in the documented order.
            prompt = f"{row['instruction']}\n{row['input']}"
            completion = row["output"]
            # One sequence, next-token prediction: the prompt is context and
            # the completion is what the loss is computed on.
            tokens = torch.tensor(
                [_token_ids(prompt) + _token_ids(completion)], dtype=torch.long
            )
            assert tokens.shape[1] >= 2, "a training sample needs at least two tokens"

            hidden = head(embedding(tokens))
            loss = loss_fn(
                hidden[:, :-1].reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)
            )
            assert torch.isfinite(loss), "the mock training step produced a non-finite loss"
            loss.backward()

            grads = [p.grad for p in embedding.parameters() if p.grad is not None]
            assert grads, "backward() left no gradient on the embedding"
            assert any(bool(grad.abs().sum() > 0) for grad in grads), (
                "every embedding gradient is zero, so the sample carries no signal"
            )


class TestRlRowsAreScorable:
    def test_every_row_expands_to_group_size_candidates(self, tmp_path: Path) -> None:
        _, rl_path = _export(tmp_path)
        rows = _read_jsonl(rl_path)
        assert rows, "the export produced no RL row to consume"

        for row in rows:
            group_size = row["gen_params"]["n"]
            assert group_size > 0
            # A rollout group: ``group_size`` candidates for the same prompt.
            group = [f"{row['prompt']['contract']['semantic_type']}#{index}"
                     for index in range(group_size)]
            assert len(group) == group_size

            rewards = [_mock_reward(candidate) for candidate in group]
            assert len(rewards) == group_size
            assert all(isinstance(value, float) for value in rewards), (
                "the mock reward must return a scalar per candidate"
            )

    def test_reward_spec_names_an_endpoint_and_a_metric(self, tmp_path: Path) -> None:
        _, rl_path = _export(tmp_path)
        for row in _read_jsonl(rl_path):
            spec = row["reward_spec"]
            assert spec["endpoint"], "a reward endpoint is required to score rollouts"
            assert spec["metric"], "a reward metric is required to score rollouts"
            assert spec["contract_digest"], (
                "the reward service keys its cache on the contract digest"
            )


def _mock_reward(candidate: str) -> float:
    """A stand-in reward service: deterministic, scalar, no external call."""
    return float(len(candidate) % 7) / 7.0


class TestMetadataIsComplete:
    def test_sft_meta_matches_the_validator(self, tmp_path: Path) -> None:
        sft_path, _ = _export(tmp_path)
        for row in _read_jsonl(sft_path):
            meta = row["meta"]
            assert REQUIRED_META_KEYS <= set(meta), (
                f"missing meta keys: {REQUIRED_META_KEYS - set(meta)}"
            )
            assert REQUIRED_BIRTH_CELL_KEYS <= set(meta["birth_cell"]), (
                f"missing birth-cell keys: "
                f"{REQUIRED_BIRTH_CELL_KEYS - set(meta['birth_cell'])}"
            )

    def test_rl_meta_matches_the_validator(self, tmp_path: Path) -> None:
        _, rl_path = _export(tmp_path)
        for row in _read_jsonl(rl_path):
            meta = row["meta"]
            assert REQUIRED_META_KEYS <= set(meta)
            assert REQUIRED_BIRTH_CELL_KEYS <= set(meta["birth_cell"])


class TestNoAnswerLeakage:
    def test_rl_prompt_carries_no_answer_field(self, tmp_path: Path) -> None:
        _, rl_path = _export(tmp_path)
        for row in _read_jsonl(rl_path):
            leaked = _keys(row["prompt"]) & ANSWER_KEYS
            assert not leaked, f"the RL prompt leaks answer fields: {sorted(leaked)}"

    def test_rl_prompt_text_does_not_contain_the_measured_speedup(
        self, tmp_path: Path,
    ) -> None:
        _, rl_path = _export(tmp_path)
        for row in _read_jsonl(rl_path):
            rendered = json.dumps(row["prompt"], ensure_ascii=False)
            for token in ("speedup", "improvement_pct", "reward"):
                assert token not in rendered, (
                    f"the rendered RL prompt mentions {token!r}"
                )