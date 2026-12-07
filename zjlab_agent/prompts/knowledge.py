"""Retrieve bounded MUSA guidance for the current operator family."""

from __future__ import annotations

from pathlib import Path

from . import _RESOURCE_ROOT

from .context import musa_operator_family


class MUSAKnowledgePack:
    _KNOWLEDGE_FAMILIES = {
        "reduce": "reduction",
        "unknown": "common",
    }

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = (
            Path(root)
            if root is not None
            else _RESOURCE_ROOT / "knowledge" / "musa"
        )

    def retrieve(self, operator_type: str, max_chars: int = 8000) -> str:
        family = self._KNOWLEDGE_FAMILIES.get(operator_type, musa_operator_family(operator_type))
        names = ("common",) if family == "common" else ("common", family)
        sections = ["## MUSA knowledge relevant to this operator"]
        length = len(sections[0])
        for name in names:
            path = self.root / f"{name}.md"
            if not path.exists():
                continue
            content = path.read_text(encoding="utf-8").strip()
            length += 2 + len(content)
            if length > max_chars:
                break
            sections.append(content)
        return "\n\n".join(sections) if len(sections) > 1 else ""
