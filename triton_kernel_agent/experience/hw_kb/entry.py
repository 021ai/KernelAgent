"""Five-element hw_kb entry schema and completeness validator.

An entry certifies one mechanism knowledge unit.  The five elements are
mechanism / applicability / trigger_symptoms / minimal_runnable_example /
known_limitations, plus ``target_platform`` (single-value enum, D1) and
``sources``.  ``validate_entry`` is the mechanical gate: an entry missing
any element is refused before the probe stage.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "hw_kb_entry_v1"

# D1: single-value enum; cross-platform grouping goes through
# mechanism_dedup_key, never a "cross" value.
TARGET_PLATFORMS = ("cuda", "musa", "xpu")

CERTIFICATION_STATES = ("candidate", "probed", "certified", "quarantined")

# FK TEMPLATE.md six sections.
TEMPLATE_SECTIONS = (
    "Purpose",
    "When needed",
    "Preconditions",
    "Minimal runnable example",
    "Gotchas",
    "Sources",
)

# Legal source classes (design module6 §3.1): official docs, public API
# symbols, in-repo GPU probe pointers.
SOURCE_CLASSES = ("official_doc", "public_api", "repo_probe")

# Gate 1 (验真) reads this table.  It used to exist only as a dataclass, so the
# first gate never ran against the main store: ``certify_samples()`` had no
# certified entry to chain from.  Columns mirror ``HWKBEntry`` one-to-one.
ENTRIES_DDL = """
CREATE TABLE IF NOT EXISTS hw_kb_entries (
    entry_id TEXT PRIMARY KEY,
    mechanism TEXT NOT NULL,
    applicability_json TEXT NOT NULL DEFAULT '{}',
    trigger_symptoms TEXT NOT NULL DEFAULT '',
    minimal_runnable_example TEXT NOT NULL DEFAULT '',
    known_limitations TEXT NOT NULL DEFAULT '',
    target_platform TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    certification_state TEXT NOT NULL DEFAULT 'candidate',
    probe_evidence TEXT NOT NULL DEFAULT '',
    missing_sections_json TEXT NOT NULL DEFAULT '[]',
    mechanism_dedup_key TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_hw_kb_entry_state
ON hw_kb_entries(certification_state, target_platform);
"""


def initialize(connection: Any) -> None:
    """Create the gate-1 table; safe to call on every connection."""
    connection.executescript(ENTRIES_DDL)


def record_entry(connection: Any, entry: "HWKBEntry", *, created_at: str = "") -> str:
    """Upsert one entry so gate 1 can read it back from the main store."""
    connection.execute(
        """INSERT INTO hw_kb_entries (
            entry_id, mechanism, applicability_json, trigger_symptoms,
            minimal_runnable_example, known_limitations, target_platform,
            sources_json, certification_state, probe_evidence,
            missing_sections_json, mechanism_dedup_key, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(entry_id) DO UPDATE SET
            mechanism=excluded.mechanism,
            applicability_json=excluded.applicability_json,
            trigger_symptoms=excluded.trigger_symptoms,
            minimal_runnable_example=excluded.minimal_runnable_example,
            known_limitations=excluded.known_limitations,
            target_platform=excluded.target_platform,
            sources_json=excluded.sources_json,
            certification_state=excluded.certification_state,
            probe_evidence=excluded.probe_evidence,
            missing_sections_json=excluded.missing_sections_json,
            mechanism_dedup_key=excluded.mechanism_dedup_key""",
        (
            entry.entry_id, entry.mechanism,
            json.dumps(entry.applicability, sort_keys=True, default=str),
            entry.trigger_symptoms, entry.minimal_runnable_example,
            entry.known_limitations, entry.target_platform,
            json.dumps([dict(s) for s in entry.sources], sort_keys=True),
            entry.certification_state, entry.probe_evidence,
            json.dumps(list(entry.missing_sections)),
            entry.mechanism_dedup_key(), created_at,
        ),
    )
    return entry.entry_id


def certified_entry_ids(connection: Any, *, platform: str = "") -> set[str]:
    """Entry ids that passed gate 1 (``certification_state='certified'``)."""
    if not _table_exists(connection, "hw_kb_entries"):
        return set()
    query = ("SELECT entry_id FROM hw_kb_entries "
             "WHERE certification_state = 'certified'")
    params: list[Any] = []
    if platform:
        query += " AND target_platform = ?"
        params.append(platform)
    return {row[0] for row in connection.execute(query, params).fetchall()}


def _table_exists(connection: Any, name: str) -> bool:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass(frozen=True)
class HWKBEntry:
    """One mechanism knowledge unit under L1 certification."""

    entry_id: str
    mechanism: str
    applicability: dict[str, Any]
    trigger_symptoms: str
    minimal_runnable_example: str
    known_limitations: str
    target_platform: str
    sources: tuple[dict[str, str], ...] = ()
    certification_state: str = "candidate"
    probe_evidence: str = ""  # pointer to a non-quarantined probe event
    missing_sections: tuple[str, ...] = ()

    def mechanism_dedup_key(self) -> str:
        """Cross-platform dedup key: normalized mechanism digest (sha256[:24])."""
        blob = json.dumps(
            {"mechanism": _normalize(self.mechanism),
             "applicability": self.applicability},
            sort_keys=True, separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "entry_id": self.entry_id,
            "mechanism": self.mechanism,
            "applicability": self.applicability,
            "trigger_symptoms": self.trigger_symptoms,
            "minimal_runnable_example": self.minimal_runnable_example,
            "known_limitations": self.known_limitations,
            "target_platform": self.target_platform,
            "sources": [dict(s) for s in self.sources],
            "certification_state": self.certification_state,
            "probe_evidence": self.probe_evidence,
            "missing_sections": list(self.missing_sections),
            "mechanism_dedup_key": self.mechanism_dedup_key(),
        }


def _split_markdown_sections(text: str) -> dict[str, str]:
    """Split a Markdown entry by '## <section>' headings."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        match = re.match(r"^##\s+(.+?)\s*$", line)
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def _extract_example(section_text: str) -> str:
    """Pull the first fenced code block out of a section."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", section_text, re.DOTALL)
    return match.group(1).strip() if match else section_text.strip()


def parse_entry(source: "str | Path | dict[str, Any]", *, expect_format: str = "auto") -> HWKBEntry:
    """Parse an entry from Markdown (FK TEMPLATE.md six sections) or JSON.

    Missing sections never raise; they are recorded in
    ``missing_sections`` and left for ``validate_entry`` to adjudicate.
    """
    if isinstance(source, dict):
        data = source
        fmt = "json"
    else:
        text = Path(source).read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
        stripped = text.lstrip()
        fmt = expect_format
        if fmt == "auto":
            fmt = "json" if stripped.startswith("{") else "markdown"
        if fmt == "json":
            data = json.loads(text)
        else:
            data = {}

    if fmt == "json":
        sources = tuple(dict(s) for s in data.get("sources", ()))
        return HWKBEntry(
            entry_id=str(data.get("entry_id", "")),
            mechanism=str(data.get("mechanism", "")),
            applicability=dict(data.get("applicability", {})),
            trigger_symptoms=str(data.get("trigger_symptoms", "")),
            minimal_runnable_example=str(data.get("minimal_runnable_example", "")),
            known_limitations=str(data.get("known_limitations", "")),
            target_platform=str(data.get("target_platform", "")),
            sources=sources,
            certification_state=str(data.get("certification_state", "candidate")),
            probe_evidence=str(data.get("probe_evidence", "")),
            missing_sections=tuple(data.get("missing_sections", ())),
        )

    # Markdown path: map the six template sections onto the five elements.
    sections = _split_markdown_sections(text)
    missing = tuple(name for name in TEMPLATE_SECTIONS if not sections.get(name))
    example_section = sections.get("Minimal runnable example", "")
    sources: list[dict[str, str]] = []
    for line in sections.get("Sources", "").splitlines():
        line = line.strip().lstrip("-*").strip()
        if not line:
            continue
        kind = "official_doc" if line.startswith("http") else "public_api"
        sources.append({"class": kind, "ref": line})
    entry_id = ""
    id_match = re.search(r"^#\s+(.+?)\s*$", text, re.MULTILINE)
    if id_match:
        entry_id = re.sub(r"[^a-z0-9_]+", "_", id_match.group(1).lower()).strip("_")
    return HWKBEntry(
        entry_id=entry_id,
        mechanism=sections.get("Purpose", ""),
        applicability={},
        trigger_symptoms=sections.get("When needed", ""),
        minimal_runnable_example=_extract_example(example_section),
        known_limitations=sections.get("Gotchas", ""),
        target_platform="",
        sources=tuple(sources),
        missing_sections=missing,
    )


def _example_compiles(example: str) -> bool:
    try:
        compile(example, "<minimal_runnable_example>", "exec")
        return True
    except SyntaxError:
        return False


def validate_entry(entry: HWKBEntry, *, for_stage: str = "probe") -> list[str]:
    """Five-element completeness validator; returns an error list.

    Three progressive stages:
      probe    - all five elements non-empty, example compiles,
                 target_platform is a valid enum value, sources non-empty
                 with a legal class.
      certify  - probe stage plus a probe_evidence pointer.
      publish  - certify stage plus non-empty known_limitations.
    """
    if for_stage not in ("probe", "certify", "publish"):
        raise ValueError(f"unknown for_stage: {for_stage}")
    errors: list[str] = []

    if not entry.mechanism.strip():
        errors.append("missing element: mechanism")
    if not entry.applicability:
        errors.append("missing element: applicability")
    if not entry.trigger_symptoms.strip():
        errors.append("missing element: trigger_symptoms")
    if not entry.minimal_runnable_example.strip():
        errors.append("missing element: minimal_runnable_example")
    elif not _example_compiles(entry.minimal_runnable_example):
        errors.append("minimal_runnable_example is not compilable Python")
    if not entry.known_limitations.strip():
        errors.append("missing element: known_limitations")
    if entry.target_platform not in TARGET_PLATFORMS:
        errors.append(
            f"target_platform must be one of {TARGET_PLATFORMS}, "
            f"got {entry.target_platform!r}"
        )
    if not entry.sources:
        errors.append("missing element: sources")
    else:
        for source in entry.sources:
            if source.get("class") not in SOURCE_CLASSES:
                errors.append(
                    f"source class must be one of {SOURCE_CLASSES}, "
                    f"got {source.get('class')!r}"
                )
    if entry.certification_state not in CERTIFICATION_STATES:
        errors.append(
            f"certification_state must be one of {CERTIFICATION_STATES}, "
            f"got {entry.certification_state!r}"
        )

    if for_stage in ("certify", "publish") and not entry.probe_evidence.strip():
        errors.append("certify stage requires a probe_evidence pointer")
    return errors
