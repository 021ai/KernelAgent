"""B5: the one-click scale harness must be correct before it burns GPU hours.

Two things are worth testing without hardware:

* ``declared_operator_family`` - the family declaration is what keeps the
  family-coverage gate honest.  ``_semantic_type`` is a first-match keyword
  scan, so an attention reference that calls ``torch.matmul`` is classified as
  ``matmul``; without the declaration the 12 problem files collapse onto 8
  families and the ``>= 10 families`` acceptance check can never pass.
* ``_discover_families`` - a duplicate family silently halves the family count,
  so it must raise rather than pick one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from triton_kernel_agent.experience.signature import (
    _semantic_type,
    build_operator_signature,
    declared_operator_family,
)

from scripts.e2e import run_b5_scale as b5

# A reference body that legitimately calls ``torch.matmul`` and ``softmax``
# while implementing attention: the keyword scan sees ``matmul`` first.
ATTENTION_REFERENCE = '''
import torch


def attention(q, k, v):
    scores = torch.matmul(q, k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    return torch.matmul(torch.softmax(scores, dim=-1), v)
'''


class TestDeclaredOperatorFamily:
    def test_reads_the_declaration(self):
        source = 'KERNELAGENT_OPERATOR_FAMILY = "attention"\n' + ATTENTION_REFERENCE
        assert declared_operator_family(source) == "attention"

    def test_accepts_single_quotes(self):
        source = "KERNELAGENT_OPERATOR_FAMILY = 'moe'\n"
        assert declared_operator_family(source) == "moe"

    def test_absent_declaration_returns_none(self):
        assert declared_operator_family(ATTENTION_REFERENCE) is None

    def test_unknown_name_returns_none(self):
        # A typo must not invent a new family: the coverage gate would then
        # count a family that no other part of the system knows about.
        source = 'KERNELAGENT_OPERATOR_FAMILY = "not_a_real_family"\n'
        assert declared_operator_family(source) is None

    @pytest.mark.parametrize(
        ("declared", "expected"),
        [
            ("gemm", "matmul"),
            ("grouped_gemm", "group_gemm"),
            ("reduce", "reduction"),
            ("conv", "convolution"),
            ("pool", "pooling"),
        ],
    )
    def test_aliases_are_normalised(self, declared, expected):
        source = f'KERNELAGENT_OPERATOR_FAMILY = "{declared}"\n'
        assert declared_operator_family(source) == expected

    def test_declaration_wins_over_the_keyword_scan(self):
        source = 'KERNELAGENT_OPERATOR_FAMILY = "attention"\n' + ATTENTION_REFERENCE
        # The scan alone misclassifies this body: ``softmax`` precedes
        # ``matmul`` in ``_OPERATOR_KEYWORDS``, so the first match wins and the
        # family is reported as ``softmax``.
        assert _semantic_type(source) == "softmax"
        signature = build_operator_signature(source)
        assert signature.semantic_type == "attention"

    def test_keyword_scan_still_used_without_a_declaration(self):
        signature = build_operator_signature(ATTENTION_REFERENCE)
        assert signature.semantic_type == "softmax"
        assert signature.semantic_type != "attention"

    def test_expansion_families_are_declarable(self):
        # The problem set grew past the keyword tuple on purpose: a declaration
        # is an explicit statement of intent, so it must not be limited to the
        # names ``_semantic_type`` happens to scan for.  Without this the new
        # files fall back to the scan and every one of them collapses onto
        # ``softmax`` (their docstrings mention it), which makes
        # ``_discover_families`` raise on a duplicate.
        for family in ("gelu", "rope", "bmm", "cumsum", "argmax", "avg_pool",
                       "embedding", "cross_entropy", "log_softmax",
                       "causal_attention", "conv_transpose",
                       "softmax_backward", "layernorm_backward",
                       "rmsnorm_backward"):
            source = f'KERNELAGENT_OPERATOR_FAMILY = "{family}"\n'
            assert declared_operator_family(source) == family

    def test_declarable_set_is_a_superset_of_the_keyword_scan(self):
        # Every name the scan can produce must stay declarable, otherwise a
        # problem file could not pin the family the scan already infers.
        from triton_kernel_agent.experience.signature import (
            _DECLARABLE_FAMILIES,
            _OPERATOR_KEYWORDS,
        )

        assert set(_OPERATOR_KEYWORDS) <= _DECLARABLE_FAMILIES

    def test_unknown_name_still_rejected_after_the_expansion(self):
        # Widening the declarable set must not turn it into "accept anything":
        # a typo would invent a family no other component knows about.
        source = 'KERNELAGENT_OPERATOR_FAMILY = "definitely_not_a_family"\n'
        assert declared_operator_family(source) is None

    def test_declared_name_may_contain_digits(self):
        # ``conv1d``/``conv2d`` are real family names, but a letters-only
        # character class silently fails to match them.  The declaration is
        # then dropped and the caller falls back to the keyword scan, which
        # classifies the file as whatever its docstring happens to mention --
        # the exact misclassification the declaration exists to prevent.
        for family in ("conv1d", "conv2d", "conv3d"):
            source = f'KERNELAGENT_OPERATOR_FAMILY = "{family}"\n'
            assert declared_operator_family(source) == family

    def test_digit_bearing_name_still_validated_against_the_set(self):
        # Allowing digits must not weaken the whitelist: a digit-bearing typo
        # is still rejected.
        source = 'KERNELAGENT_OPERATOR_FAMILY = "conv9d"\n'
        assert declared_operator_family(source) is None


class TestDiscoverFamilies:
    def test_discovers_every_problem_file(self):
        families = b5._discover_families()
        names = [f.name for f in families]
        assert len(names) == len(set(names)), "families must be unique"
        assert len(names) >= b5.MIN_FAMILIES, (
            f"only {len(names)} families discovered, acceptance needs "
            f">= {b5.MIN_FAMILIES}"
        )

    def test_every_family_has_a_readable_problem_file(self):
        for family in b5._discover_families():
            assert family.path.is_file()
            assert family.source.strip()
            assert family.problem_id.startswith("b5_")

    def test_subset_selection(self):
        families = b5._discover_families(["matmul", "softmax"])
        assert sorted(f.name for f in families) == ["matmul", "softmax"]

    def test_unknown_family_raises(self):
        with pytest.raises(ValueError, match="unknown families"):
            b5._discover_families(["matmul", "definitely_not_a_family"])

    def test_duplicate_family_raises(self, tmp_path, monkeypatch):
        # Two files claiming one family would silently halve the family count.
        (tmp_path / "a.py").write_text(
            'KERNELAGENT_OPERATOR_FAMILY = "matmul"\n', encoding="utf-8"
        )
        (tmp_path / "b.py").write_text(
            'KERNELAGENT_OPERATOR_FAMILY = "matmul"\n', encoding="utf-8"
        )
        monkeypatch.setattr(b5, "PROBLEMS_DIR", tmp_path)
        with pytest.raises(ValueError, match="duplicate family"):
            b5._discover_families()

    def test_empty_directory_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(b5, "PROBLEMS_DIR", tmp_path)
        with pytest.raises(ValueError, match="no problem files"):
            b5._discover_families()


class TestProbeSpecs:
    def test_entries_are_distinct(self):
        specs = b5._probe_entries()
        assert len(specs) >= b5.MIN_GATE1_CERTIFIED
        assert len({s.entry_id for s in specs}) == len(specs)

    def test_applicability_carries_the_real_dtype(self):
        # A dead expression here once hardcoded "float16" for every entry,
        # which would make the bf16 probes claim the wrong dtype.
        for spec in b5._probe_entries():
            assert spec.dtype in spec.mechanism
            assert spec.dtype in {"float16", "bfloat16"}

    def test_example_contains_both_sides(self):
        for spec in b5._probe_entries():
            assert "def run()" in spec.example
            assert "def reference()" in spec.example
            assert "# base:" in spec.example

    def test_tolerance_widens_with_precision_loss(self):
        by_dtype = {s.dtype: s for s in b5._probe_entries()}
        assert by_dtype["bfloat16"].atol > by_dtype["float16"].atol


class TestTolerancePolicy:
    def test_accumulating_families_are_widened(self):
        for family in ("matmul", "group_gemm", "convolution", "attention", "moe"):
            assert family in b5.TOLERANCE_BY_FAMILY

    def test_elementwise_families_keep_the_dtype_default(self):
        for family in ("elementwise", "softmax", "layernorm", "rmsnorm",
                       "reduction", "pooling", "transpose"):
            assert family not in b5.TOLERANCE_BY_FAMILY

    def test_expansion_families_that_accumulate_are_widened(self):
        # These references chain exp/log/erf/cos or reduce over a long axis, so
        # the fp32 result on MUSA is itself only accurate to ~1e-2 relative and
        # the 1e-3 dtype default would reject a correct kernel.
        for family in ("bmm", "causal_attention", "conv_transpose",
                       "cross_entropy", "log_softmax", "softmax_backward",
                       "layernorm_backward", "rmsnorm_backward", "rope",
                       "cumsum"):
            assert family in b5.TOLERANCE_BY_FAMILY

    def test_pure_elementwise_expansion_families_keep_the_default(self):
        # ``gelu``/``argmax``/``avg_pool``/``embedding`` are pointwise, an index
        # reduction, a short window mean and a pure gather: none of them
        # accumulates, so widening their gate would only hide a wrong kernel.
        for family in ("gelu", "argmax", "avg_pool", "embedding"):
            assert family not in b5.TOLERANCE_BY_FAMILY

    def test_second_wave_tolerance_split(self):
        # ``conv1d``/``gelu_backward``/``topk`` accumulate or compare values a
        # kernel may legitimately produce in a different order, so they need
        # the widened gate.  The pointwise and pure-copy families must not get
        # it, otherwise a wrong kernel could pass.
        for family in ("conv1d", "gelu_backward", "topk"):
            assert family in b5.TOLERANCE_BY_FAMILY
        for family in ("silu", "sigmoid", "tanh", "max_pool",
                       "index_select", "scatter_add"):
            assert family not in b5.TOLERANCE_BY_FAMILY

    def test_apply_tolerance_sets_and_clears(self, monkeypatch):
        monkeypatch.delenv("KERNELAGENT_VERIFY_RTOL", raising=False)
        monkeypatch.delenv("KERNELAGENT_VERIFY_ATOL", raising=False)
        b5._apply_tolerance("matmul")
        import os

        assert float(os.environ["KERNELAGENT_VERIFY_RTOL"]) == pytest.approx(1e-2)
        assert float(os.environ["KERNELAGENT_VERIFY_ATOL"]) == pytest.approx(1e-1)
        # A family without an override must clear the previous one, otherwise
        # the widened matmul tolerance leaks into the next family.
        b5._apply_tolerance("softmax")
        assert "KERNELAGENT_VERIFY_RTOL" not in os.environ
        assert "KERNELAGENT_VERIFY_ATOL" not in os.environ


class TestAcceptanceThresholds:
    def _acceptance(self, tmp_path, **overrides):
        from types import SimpleNamespace

        stats = {
            "total": 120,
            "by_family": {f"f{i}": 10 for i in range(12)},
            "parent_ref_real": 100,
            "direction_known": 120,
            "config_changes": 100,
            "claims_classified": 90,
            "claims_total": 100,
        }
        stats.update(overrides.pop("stats", {}))
        gate1 = overrides.pop("gate1", {f"e{i}": "certified" for i in range(4)})
        report = overrides.pop("report", {
            "total_attempts": 120,
            "certified": 90,
            "pass_rate": 0.75,
            "rejection_reasons": {},
            "certified_by_family": {},
        })
        export = SimpleNamespace(
            certify_report=report,
            purity=overrides.pop("purity", 0.95),
            validate_errors=overrides.pop("validate_errors", []),
            leaks=overrides.pop("leaks", []),
            sft_rows=90,
            rl_rows=90,
        )
        import scripts.e2e.run_b5_scale as module

        original_stats, original_gate1 = module._attempt_stats, module._gate1_states
        module._attempt_stats = lambda *a, **k: stats
        module._gate1_states = lambda *a, **k: gate1
        try:
            return module._acceptance(tmp_path / "x.sqlite3", export, "musa")
        finally:
            module._attempt_stats, module._gate1_states = original_stats, original_gate1

    def test_all_thresholds_met_passes(self, tmp_path):
        result = self._acceptance(tmp_path)
        assert result["passed"], [c for c in result["checks"] if not c["passed"]]

    def test_too_few_families_fails(self, tmp_path):
        result = self._acceptance(
            tmp_path, stats={"by_family": {f"f{i}": 20 for i in range(5)}}
        )
        assert not result["passed"]
        assert not next(c for c in result["checks"] if "families" in c["name"])["passed"]

    def test_too_few_attempts_fails(self, tmp_path):
        result = self._acceptance(tmp_path, stats={"total": 40})
        assert not next(c for c in result["checks"] if "attempts" in c["name"])["passed"]

    def test_uncertified_gate1_fails(self, tmp_path):
        result = self._acceptance(tmp_path, gate1={"e0": "probed", "e1": "candidate"})
        assert not next(
            c for c in result["checks"] if "gate-1" in c["name"]
        )["passed"]

    def test_low_pass_rate_fails(self, tmp_path):
        result = self._acceptance(
            tmp_path, report={"total_attempts": 120, "certified": 30,
                              "pass_rate": 0.25, "rejection_reasons": {},
                              "certified_by_family": {}}
        )
        assert not next(
            c for c in result["checks"] if "pass_rate" in c["name"]
        )["passed"]

    def test_low_purity_fails(self, tmp_path):
        result = self._acceptance(tmp_path, purity=0.5)
        assert not next(c for c in result["checks"] if "purity" in c["name"])["passed"]

    def test_validate_errors_fail(self, tmp_path):
        result = self._acceptance(tmp_path, validate_errors=["bad row"])
        assert not next(
            c for c in result["checks"] if "validate_errors" in c["name"]
        )["passed"]

    def test_leaks_fail(self, tmp_path):
        result = self._acceptance(tmp_path, leaks=["answer in prompt"])
        assert not next(c for c in result["checks"] if "leaks" in c["name"])["passed"]

    def test_round_label_parent_ref_fails(self, tmp_path):
        # A7: 'initial' / 'r1_w0' are round labels, not ledger ids.
        result = self._acceptance(tmp_path, stats={"parent_ref_real": 0})
        assert not next(
            c for c in result["checks"] if "parent_ref" in c["name"]
        )["passed"]

    def test_unclassified_claims_fail(self, tmp_path):
        result = self._acceptance(
            tmp_path, stats={"claims_classified": 10, "claims_total": 100}
        )
        assert not next(
            c for c in result["checks"] if "claim classified" in c["name"]
        )["passed"]

    def test_empty_config_changes_fail(self, tmp_path):
        result = self._acceptance(tmp_path, stats={"config_changes": 0})
        assert not next(
            c for c in result["checks"] if "config_changes" in c["name"]
        )["passed"]


def _seed_ledger(db_path, rows):
    """Write ``(family, created_at, config_changes_json)`` rows into a store.

    The store is created through ``SQLiteExperienceStore`` so the schema and
    migrations are the real ones; the rows are then inserted with named
    columns, because a positional insert breaks every time a column is added.
    """
    import json as _json
    import sqlite3

    from triton_kernel_agent.experience.store import SQLiteExperienceStore

    SQLiteExperienceStore(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        for index, (family, created_at, config) in enumerate(rows):
            workload_id = f"w{index}"
            run_id = f"r{index}"
            conn.execute(
                "INSERT INTO experiment_workloads"
                " (id, semantic_type, platform, kernel_backend, contract_json,"
                "  created_at, reference_source)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (workload_id, family, "musa", "musa",
                 _json.dumps({"direction": "forward"}), created_at, ""),
            )
            conn.execute(
                "INSERT INTO experiment_runs"
                " (id, workload_id, model, hardware, environment_json,"
                "  provenance, session_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, workload_id, "m", "h", "{}", "p", "", created_at),
            )
            conn.execute(
                "INSERT INTO experiment_attempts"
                " (id, run_id, parent_id, parent_ref, source_hash, kernel_code,"
                "  action, config_changes_json, outcome, verified,"
                "  error_message, created_at, decision_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"a{index}", run_id, None, "", f"h{index}", "code", "act",
                 config, "success", 1, "", created_at, "{}"),
            )
        conn.commit()
    finally:
        conn.close()


class TestSinceScoping:
    """B5-1: acceptance must only count the attempts this run produced.

    Without ``since`` a two-family run reports the families and attempts of
    every earlier run in the same store, so ``pass_rate`` is computed over the
    wrong denominator and families that were never run still appear.
    """

    ROWS = [
        ("matmul", "2026-11-25T10:00:00+00:00", "{}"),
        ("sigmoid", "2026-11-25T10:00:01+00:00", "{}"),
        ("reduction", "2026-12-01T10:00:00+00:00", "{}"),
        ("matmul", "2026-12-03T11:35:25+00:00", '{"BM": "64→128"}'),
        ("reduction", "2026-12-03T11:58:38+00:00", '{"THREADS": "256→512"}'),
    ]

    def _db(self, tmp_path):
        db_path = tmp_path / "ledger.sqlite3"
        _seed_ledger(db_path, self.ROWS)
        return db_path

    def test_no_since_counts_everything(self, tmp_path):
        stats = b5._attempt_stats(self._db(tmp_path), "musa")
        assert stats["total"] == 5
        assert stats["by_family"] == {"matmul": 2, "reduction": 2, "sigmoid": 1}

    def test_since_excludes_history(self, tmp_path):
        stats = b5._attempt_stats(
            self._db(tmp_path), "musa", since="2026-12-03T09:19:34+00:00"
        )
        assert stats["total"] == 2
        # ``sigmoid`` was never run on 12-03 and must not be counted.
        assert stats["by_family"] == {"matmul": 1, "reduction": 1}

    def test_since_in_the_future_counts_nothing(self, tmp_path):
        stats = b5._attempt_stats(
            self._db(tmp_path), "musa", since="2099-01-01T00:00:00+00:00"
        )
        assert stats["total"] == 0
        assert stats["by_family"] == {}
        assert stats["config_changes"] == 0

    def test_since_scopes_config_changes(self, tmp_path):
        db_path = self._db(tmp_path)
        assert b5._attempt_stats(db_path, "musa")["config_changes"] == 2
        assert b5._attempt_stats(
            db_path, "musa", since="2026-12-03T09:19:34+00:00"
        )["config_changes"] == 2
        assert b5._attempt_stats(
            db_path, "musa", since="2026-12-03T11:50:00+00:00"
        )["config_changes"] == 1

    def test_since_scopes_claims(self, tmp_path):
        import sqlite3

        db_path = self._db(tmp_path)
        conn = sqlite3.connect(str(db_path))
        try:
            for index, (created_at, claim_type) in enumerate([
                ("2026-11-25T10:00:00+00:00", "unclassified"),
                ("2026-12-03T11:40:00+00:00", "tiling"),
                ("2026-12-03T11:50:00+00:00", "unclassified"),
            ]):
                conn.execute(
                    "INSERT INTO experiment_claims"
                    " (id, text, claim_type, predicate, conditions_json, scope,"
                    "  semantic_type, platform, kernel_backend,"
                    "  applicable_directions_json, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (f"c{index}", f"t{index}", claim_type, "p", "{}", "family",
                     "matmul", "musa", "musa", "[]", created_at),
                )
            conn.commit()
        finally:
            conn.close()

        assert b5._attempt_stats(db_path, "musa")["claims_total"] == 3
        scoped = b5._attempt_stats(
            db_path, "musa", since="2026-12-03T09:19:34+00:00"
        )
        assert scoped["claims_total"] == 2
        assert scoped["claims_classified"] == 1

    def test_acceptance_with_future_since_is_empty_not_an_error(self, tmp_path):
        result = b5._acceptance(
            self._db(tmp_path), None, "musa", since="2099-01-01T00:00:00+00:00"
        )
        assert result["families"] == 0
        assert result["attempts"] == 0
        assert result["pass_rate"] == 0.0
        assert not result["passed"]

    def test_acceptance_without_since_keeps_old_behaviour(self, tmp_path):
        result = b5._acceptance(self._db(tmp_path), None, "musa")
        assert result["families"] == 3
        assert result["attempts"] == 5


class TestProgressRoundTrip:
    def test_missing_progress_is_empty(self, tmp_path):
        progress = b5._load_progress(tmp_path)
        assert progress["families"] == {}
        assert progress["gate1"] == []

    def test_save_then_load(self, tmp_path):
        b5._save_progress(tmp_path, {"families": {"matmul": {"status": "ok"}},
                                     "gate1": [{"entry_id": "e"}],
                                     "started_at": "2026-12-03T00:00:00+00:00"})
        progress = b5._load_progress(tmp_path)
        assert progress["families"]["matmul"]["status"] == "ok"
        assert progress["gate1"][0]["entry_id"] == "e"

    def test_corrupt_progress_degrades_to_empty(self, tmp_path):
        (tmp_path / b5.PROGRESS_FILENAME).write_text("{not json", encoding="utf-8")
        assert b5._load_progress(tmp_path)["families"] == {}


class TestCliSurface:
    def test_defaults(self):
        args = b5._parse_args([])
        assert args.rounds == 5
        assert args.workers == 2
        assert args.platform == "musa"
        assert not args.smoke and not args.dry_run

    def test_smoke_and_dry_run_are_flags(self):
        args = b5._parse_args(["--smoke", "--dry-run", "--resume"])
        assert args.smoke and args.dry_run and args.resume

    def test_skip_flags(self):
        args = b5._parse_args(["--skip-gate1", "--skip-export", "--skip-generate"])
        assert args.skip_gate1 and args.skip_export and args.skip_generate


class TestModelNameResolution:
    """The 2026-12-04 run lost all 100 optimization attempts to a bad default.

    ``--openai-model``'s default was ``os.getenv("OPENAI_MODEL",
    "claude-opus-4.5")``, evaluated at argparse time.  ``run_b5_scale`` never
    called ``load_dotenv()``, so the default silently became the hardcoded
    ``claude-opus-4.5`` while the seed stage (which goes through
    ``TritonKernelAgent``, and therefore loads ``.env`` itself) used the real
    model.  Every worker then failed with
    ``No available provider for model 'claude-opus-4.5'``.
    """

    def test_env_var_wins(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "some-served-model")
        assert b5._default_openai_model() == "some-served-model"

    def test_fallback_is_not_the_unserved_model(self, monkeypatch):
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        resolved = b5._default_openai_model()
        assert resolved == b5.FALLBACK_OPENAI_MODEL
        assert resolved != "claude-opus-4.5"

    def test_empty_env_var_falls_back(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "")
        assert b5._default_openai_model() == b5.FALLBACK_OPENAI_MODEL

    def test_argparse_default_uses_the_helper(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "some-served-model")
        assert b5._parse_args([]).openai_model == "some-served-model"

    def test_explicit_flag_still_wins(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "some-served-model")
        args = b5._parse_args(["--openai-model", "explicit-model"])
        assert args.openai_model == "explicit-model"

    def test_module_loads_dotenv_before_argparse(self):
        """``load_dotenv`` must run at import time, not inside ``main``."""
        source = Path(b5.__file__).read_text(encoding="utf-8")
        load_at = source.find("load_dotenv(_ROOT")
        parse_at = source.find("def _parse_args")
        assert load_at != -1, "run_b5_scale must load .env"
        assert parse_at != -1
        assert load_at < parse_at, ".env must be loaded before argparse runs"


class TestFamilyStatusHonesty:
    """``status: ok`` must not hide a run where every worker failed.

    ``OptimizationManager.run_optimization`` returns ``success=True`` whenever
    the best program has a finite time, and the seed baseline always does.  On
    2026-12-04 all 10 families reported ``ok`` while producing only their seed
    baseline, so the harness looked healthy and the failure was invisible until
    the acceptance table ran.
    """

    @staticmethod
    def _record_for(result):
        """Replay the status decision from ``_run_family``."""
        record = {"status": "pending", "error": ""}
        worker_successes = result.get("worker_successes")
        if not result.get("success"):
            record["status"] = "optimization_failed"
        elif isinstance(worker_successes, int) and worker_successes == 0:
            record["status"] = "optimization_failed"
            record["error"] = (
                "no optimization worker succeeded; only the seed baseline was "
                "recorded (check the LLM model name and provider credentials)"
            )
        else:
            record["status"] = "ok"
        return record

    def test_all_workers_failed_is_not_ok(self):
        record = self._record_for(
            {"success": True, "worker_successes": 0, "worker_failures": 10}
        )
        assert record["status"] == "optimization_failed"
        assert "no optimization worker succeeded" in record["error"]

    def test_some_workers_succeeded_is_ok(self):
        record = self._record_for(
            {"success": True, "worker_successes": 3, "worker_failures": 7}
        )
        assert record["status"] == "ok"
        assert record["error"] == ""

    def test_manager_failure_is_not_ok(self):
        record = self._record_for(
            {"success": False, "worker_successes": 0, "worker_failures": 10}
        )
        assert record["status"] == "optimization_failed"

    def test_missing_counters_keep_the_old_behaviour(self):
        """Older managers do not report the counters; do not regress them."""
        record = self._record_for({"success": True})
        assert record["status"] == "ok"

    def test_run_family_reads_the_counters(self):
        source = Path(b5.__file__).read_text(encoding="utf-8")
        assert 'result.get("worker_successes")' in source
        assert "no optimization worker succeeded" in source