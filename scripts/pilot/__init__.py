"""P0.5 pilot experiment (module M2.5): L5 minimal training path.

The pilot is the highest-value de-risk action of the research plan: before the
dual-gate pipeline is fully closed, draw verified samples from the existing
experience DB, run 7B LoRA SFT, and measure corr / generation-quality change on
the MUSA holdout set.  The verdict report is the M-B Go/No-Go hard gate.

This package lives under ``scripts/`` and does not touch ``triton_kernel_agent``.
"""
