"""M2.5-F3 (train half): run_sft_7b — 7B LoRA SFT submission stub.

This module does NOT embed training.  It renders a LoRA training config and
"submits" the job, returning a TrainJob handle.  With ``dry_run=True`` (the CPU
default) no real job is launched — the config and manifest are still archived so
the pipeline shape can be rehearsed offline.

◎ Real-hardware item: actual SFT runs on a training GPU (LLaMA-Factory /
Axolotl, base Qwen3-Coder-7B).  The dry-run path is the CPU-testable surface.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "pilot_sft_v1"

DEFAULT_BASE_MODEL = "Qwen3-Coder-7B"
DEFAULT_LORA_RANK = 16


@dataclass(frozen=True)
class TrainJob:
    """Handle for a submitted (or dry-run) SFT job."""

    job_id: str
    status: str  # "submitted" | "dry_run"
    out_dir: str
    base_model: str
    lora_rank: int
    n_samples: int
    dry_run: bool
    config_path: str

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "job_id": self.job_id,
            "status": self.status,
            "out_dir": self.out_dir,
            "base_model": self.base_model,
            "lora_rank": self.lora_rank,
            "n_samples": self.n_samples,
            "dry_run": self.dry_run,
            "config_path": self.config_path,
        }


def render_lora_config(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    lora_rank: int = DEFAULT_LORA_RANK,
    n_samples: int,
    out_dir: str,
) -> dict:
    """Render the LoRA training config (LLaMA-Factory-flavoured keys)."""

    return {
        "schema_version": SCHEMA_VERSION,
        "base_model": base_model,
        "finetuning_type": "lora",
        "lora_rank": lora_rank,
        "lora_target": "all",
        "dataset_size": n_samples,
        "output_dir": out_dir,
        "template": "qwen",
    }


def run_sft_7b(
    corpus,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    lora_rank: int = DEFAULT_LORA_RANK,
    out_dir: str,
    dry_run: bool = True,
) -> TrainJob:
    """Submit the 7B LoRA SFT job (or archive a dry-run manifest).

    ``corpus`` is any object with a ``samples`` sequence (e.g. PilotCorpus) or a
    plain list — only its length is needed for the config.  On ``dry_run`` the
    config is written under ``out_dir`` and a ``dry_run`` TrainJob is returned;
    no GPU is touched.
    """

    samples = getattr(corpus, "samples", corpus)
    n_samples = len(samples)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    config = render_lora_config(
        base_model=base_model, lora_rank=lora_rank, n_samples=n_samples, out_dir=out_dir
    )
    config_path = out / "sft_lora_config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    job_id = f"sft7b-{'dry' if dry_run else 'gpu'}-{n_samples}"
    return TrainJob(
        job_id=job_id,
        status="dry_run" if dry_run else "submitted",
        out_dir=str(out),
        base_model=base_model,
        lora_rank=lora_rank,
        n_samples=n_samples,
        dry_run=dry_run,
        config_path=str(config_path),
    )
