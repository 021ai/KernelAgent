"""L4 data formatting: SFT dual-filter + RL data + stats page (M2.4)."""
from __future__ import annotations

from .sft import (
    SFTSample,
    render_sft_translation,
    render_sft_improvement,
    FILTER_TRANSLATION_LOOSE,
    FILTER_IMPROVEMENT_STRICT,
)
from .rl import RLRecord, render_rl_prompt
from .stats_page import render_stats_page
from .validate import validate_output_files

__all__ = [
    "SFTSample",
    "render_sft_translation",
    "render_sft_improvement",
    "FILTER_TRANSLATION_LOOSE",
    "FILTER_IMPROVEMENT_STRICT",
    "RLRecord",
    "render_rl_prompt",
    "render_stats_page",
    "validate_output_files",
]
