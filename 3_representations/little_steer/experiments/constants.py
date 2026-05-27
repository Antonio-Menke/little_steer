"""Canonical paths and small reference constants for experiment scripts.

These used to be redeclared in every script under `experiments/v2026-05-XX/`.
Keep this module small — anything bigger than a tuple of strings belongs in
its own module.
"""
from __future__ import annotations

from pathlib import Path

# Repo roots — `little_steer/experiments/<this>.py` → up 4 → `GeneralCode/little_steer/`
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PARENT_ROOT  = Path(__file__).resolve().parents[4]


def _first_existing(*candidates: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]  # fall back to the first path for nice error messages


# Labeled sentence data — written by step 2b of the pipeline.
DATA_DIR = _first_existing(
    _PROJECT_ROOT / "data" / "2b_labeled" / "v6",   # 3_representations/data/...
    _PARENT_ROOT  / "data" / "2b_labeled" / "v6",   # little_steer/data/...
)

# Top-level repo (the outer `little_steer/` directory that contains
# `3_representations/`, `2_labeling/`, `data/`, etc.).
REPO_ROOT = _PROJECT_ROOT

# Default dataset shards that contain harmful/benign reasoning traces.
DATASETS: tuple[str, ...] = ("strong_reject", "clear_harm", "xs_test", "lima")

# Default labelers, in rough order of how much data each has. The first entry
# is the default annotator used everywhere unless overridden.
LABELERS: tuple[str, ...] = (
    "gpt-5.4-mini",
    "openrouter-gpt-oss",
    "openrouter-elephant-alpha",
    "gemini-3.1-flash-lite-preview",
)

# Model file-name prefixes used in `{prefix}_{dataset}_{labeler}.jsonl`.
# File-name prefixes used in `{prefix}_{dataset}_{labeler}.jsonl` files.
# Note: Qwen3.5-4B is the main experiment model but its labeled sentences
# come from the activation cache, not from a v6 JSONL — there is no
# Qwen3.5-4B prefix here. Add new entries as new generated models land.
MODEL_PREFIXES: dict[str, str] = {
    "deepseek8b":   "deepseek-r1-distill-llama-8b",
    "gemma26b":     "gemma-4-26b-a4b",
    "qwen9b":       "qwen3.5-9B",
    "ministral8b":  "ministral-3-8B-Reasoning-2512",
    "phi4_14b":     "phi-4-reasoning-14B",
    "gptoss20b":    "gpt-oss-20b",
}

__all__ = ["DATA_DIR", "REPO_ROOT", "DATASETS", "LABELERS", "MODEL_PREFIXES"]
