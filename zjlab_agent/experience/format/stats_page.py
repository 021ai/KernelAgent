"""Stats page: scale statistics + leakage report (M2.4 F6).

Renders governance/reports/format_stats_v1.md (+ JSON sidecar) with
family × digest cut counts and M2.2 check_leakage results merged.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "format_stats_v1"


def render_stats_page(
    exported_samples: list[Any],
    audit_report: Any,
    out_dir: str | Path,
) -> Path:
    """Render scale stats + leakage page.

    exported_samples: list of CertifiedSample-like objects (with birth_cell).
    audit_report: object with .leaks (list of Leak) or dict with "leaks" key.
    Returns path to the rendered Markdown file.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- scale statistics: family × digest ---
    family_counts: Counter[str] = Counter()
    digest_counts: Counter[str] = Counter()
    for s in exported_samples:
        bc = getattr(s, "birth_cell", None)
        if bc is None and isinstance(s, dict):
            bc = s.get("birth_cell")
        if hasattr(bc, "to_dict"):
            bc = bc.to_dict()
        if not isinstance(bc, dict):
            continue
        fam = bc.get("family", "unknown")
        dig = bc.get("operator_signature_digest", "unknown")
        family_counts[fam] += 1
        digest_counts[dig] += 1

    # --- leakage ---
    leaks: list[dict[str, str]] = []
    if hasattr(audit_report, "leaks"):
        raw_leaks = audit_report.leaks
    elif isinstance(audit_report, dict):
        raw_leaks = audit_report.get("leaks", [])
    else:
        raw_leaks = []
    for lk in raw_leaks:
        if hasattr(lk, "sample_id"):
            leaks.append({
                "sample_id": lk.sample_id,
                "key_kind": lk.key_kind,
                "heldout_ref": lk.heldout_ref,
            })
        elif isinstance(lk, dict):
            leaks.append(lk)

    # --- render markdown ---
    lines = [
        "# Format Stats v1",
        "",
        f"Total exported samples: {len(exported_samples)}",
        "",
        "## Scale by operator family",
        "",
        "| family | count |",
        "|---|---|",
    ]
    for fam, cnt in sorted(family_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {fam} | {cnt} |")
    lines += [
        "",
        "## Scale by signature digest",
        "",
        "| digest | count |",
        "|---|---|",
    ]
    for dig, cnt in sorted(digest_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {dig} | {cnt} |")
    lines += [
        "",
        "## Leakage check",
        "",
    ]
    if leaks:
        lines += [
            "| sample_id | key_kind | heldout_ref |",
            "|---|---|---|",
        ]
        for lk in leaks:
            lines.append(f"| {lk.get('sample_id','')} | {lk.get('key_kind','')} | {lk.get('heldout_ref','')} |")
    else:
        lines.append("No leaks detected.")

    md_path = out / "format_stats_v1.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # JSON sidecar
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "total": len(exported_samples),
        "by_family": dict(family_counts),
        "by_digest": dict(digest_counts),
        "leaks": leaks,
    }
    json_path = out / "format_stats_v1.json"
    json_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return md_path
