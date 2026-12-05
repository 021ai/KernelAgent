"""B5: merging per-card export directories into one consolidated asset.

A run split across cards (or resumed family by family) leaves the training
data in several ``export/`` folders.  ``merge_export`` must fold them into one
file set without duplicating a certified attempt: a resumed run re-certifies
history, so the same ``attempt_id`` legitimately appears in two exports.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.e2e import merge_export as me


def _row(attempt_id: str, *, kind: str = "translation", family: str = "matmul",
         task: str = "sft") -> dict:
    """One export row shaped like ``pipeline.render_*`` output."""
    if task == "sft":
        row = {"instruction": "i", "input": "x", "output": "y"}
    else:
        row = {"prompt": "p", "gen_params": {"n": 8}, "reward_spec": {}}
    row["meta"] = {
        "family": family,
        "platform": "musa",
        "kind": kind,
        "birth_cell": {"attempt_id": attempt_id},
    }
    return row


def _write_export(directory: Path, sft: list[dict], rl: list[dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in ((me.SFT_FILENAME, sft), (me.RL_FILENAME, rl)):
        with (directory / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return directory


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestMerge:
    def test_two_cards_are_concatenated(self, tmp_path: Path) -> None:
        card0 = _write_export(
            tmp_path / "card0",
            [_row("r1:a1", family="matmul"), _row("r1:a2", family="matmul")],
            [_row("r1:a1", kind="rl", family="matmul", task="rl")],
        )
        card1 = _write_export(
            tmp_path / "card1",
            [_row("r2:b1", family="moe")],
            [_row("r2:b1", kind="rl", family="moe", task="rl")],
        )

        manifest = me.merge([card0, card1], tmp_path / "merged")

        assert manifest["sft_rows"] == 3
        assert manifest["rl_rows"] == 2
        assert manifest["all_rows"] == 5
        assert manifest["duplicates_dropped"] == 0
        assert manifest["by_family"] == {"matmul": 3, "moe": 2}

    def test_same_attempt_in_two_exports_is_deduplicated(self, tmp_path: Path) -> None:
        """A resumed run re-certifies history, so the same row appears twice."""
        row = _row("r1:a1")
        card0 = _write_export(tmp_path / "card0", [row], [])
        card1 = _write_export(tmp_path / "card1", [row], [])

        manifest = me.merge([card0, card1], tmp_path / "merged")

        assert manifest["sft_rows"] == 1
        assert manifest["duplicates_dropped"] == 1

    def test_translation_and_improvement_of_one_attempt_both_survive(
        self, tmp_path: Path
    ) -> None:
        """The two SFT classes are different training rows, not duplicates."""
        card0 = _write_export(
            tmp_path / "card0",
            [_row("r1:a1", kind="translation"), _row("r1:a1", kind="improvement")],
            [],
        )

        manifest = me.merge([card0], tmp_path / "merged")

        assert manifest["sft_rows"] == 2
        assert manifest["duplicates_dropped"] == 0
        assert manifest["by_kind"] == {"improvement": 1, "translation": 1}

    def test_all_samples_tags_every_row_with_its_task(self, tmp_path: Path) -> None:
        card0 = _write_export(
            tmp_path / "card0",
            [_row("r1:a1")],
            [_row("r1:a1", kind="rl", task="rl")],
        )

        me.merge([card0], tmp_path / "merged")

        rows = _read(tmp_path / "merged" / me.ALL_FILENAME)
        assert [row["task"] for row in rows] == ["sft", "rl"]
        # The original payload must survive the tagging.
        assert rows[0]["instruction"] == "i"
        assert rows[1]["prompt"] == "p"

    def test_missing_rl_file_is_tolerated(self, tmp_path: Path) -> None:
        card0 = tmp_path / "card0"
        card0.mkdir()
        (card0 / me.SFT_FILENAME).write_text(json.dumps(_row("r1:a1")) + "\n")

        manifest = me.merge([card0], tmp_path / "merged")

        assert manifest["sft_rows"] == 1
        assert manifest["rl_rows"] == 0
        assert (tmp_path / "merged" / me.RL_FILENAME).is_file()

    def test_malformed_line_is_skipped_not_fatal(self, tmp_path: Path) -> None:
        card0 = tmp_path / "card0"
        card0.mkdir()
        (card0 / me.SFT_FILENAME).write_text(
            json.dumps(_row("r1:a1")) + "\n{not json\n"
        )

        manifest = me.merge([card0], tmp_path / "merged")

        assert manifest["sft_rows"] == 1

    def test_row_without_attempt_id_is_kept(self, tmp_path: Path) -> None:
        """Dropping an unkeyed row would silently lose training data."""
        row = _row("r1:a1")
        row["meta"].pop("birth_cell")
        card0 = _write_export(tmp_path / "card0", [row], [])

        manifest = me.merge([card0], tmp_path / "merged")

        assert manifest["sft_rows"] == 1

    def test_manifest_records_per_input_counts(self, tmp_path: Path) -> None:
        card0 = _write_export(tmp_path / "card0", [_row("r1:a1")], [])
        card1 = _write_export(tmp_path / "card1", [_row("r2:b1")], [])

        manifest = me.merge([card0, card1], tmp_path / "merged")

        assert [entry["sft_rows"] for entry in manifest["inputs"]] == [1, 1]
        on_disk = json.loads(
            (tmp_path / "merged" / me.MANIFEST_FILENAME).read_text()
        )
        assert on_disk["sft_rows"] == 2


class TestDiscover:
    def test_finds_every_export_dir_under_root(self, tmp_path: Path) -> None:
        _write_export(tmp_path / "card0" / "export", [_row("r1:a1")], [])
        _write_export(tmp_path / "card1" / "export", [_row("r2:b1")], [])
        (tmp_path / "card0" / "work").mkdir(parents=True)

        found = me._discover(tmp_path)

        assert [path.name for path in found] == ["export", "export"]
        assert len(found) == 2

    def test_root_without_exports_yields_nothing(self, tmp_path: Path) -> None:
        assert me._discover(tmp_path) == []


class TestCli:
    def test_main_merges_and_reports(self, tmp_path: Path, capsys) -> None:
        card0 = _write_export(tmp_path / "card0", [_row("r1:a1")], [])

        code = me.main(["--inputs", str(card0), "--out", str(tmp_path / "merged")])

        assert code == 0
        out = capsys.readouterr().out
        assert "sft_rows=1" in out
        assert (tmp_path / "merged" / me.SFT_FILENAME).is_file()

    def test_main_without_inputs_fails(self, tmp_path: Path) -> None:
        assert me.main(["--out", str(tmp_path / "merged")]) == 2

    def test_duplicate_input_dir_is_counted_once(self, tmp_path: Path) -> None:
        card0 = _write_export(tmp_path / "card0", [_row("r1:a1")], [])

        manifest = me.merge([card0, card0], tmp_path / "merged")

        assert manifest["sft_rows"] == 1
        assert manifest["duplicates_dropped"] == 1