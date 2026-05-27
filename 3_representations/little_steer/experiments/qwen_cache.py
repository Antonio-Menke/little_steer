"""Thin convenience wrapper around the Qwen-4B activation cache.

The richest cache (``activations_113b502a237b17ef.pkl``, 11 GB,
logprob=0.70 / stride=1 / n=1000 / specs=ws+ft+lt) is the read-only basis
for most non-extraction experiments. Every script currently re-types
``act_cache.get("whole_sentence", lbl, layer)`` and the file path —
this module is that, once.

This is *not* a replacement for the main runner's
``ActivationExtractor`` / ``ExtractionResult`` classes; it just gives ad-hoc
analysis scripts a one-liner to load the Qwen cache without remembering
hashes.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch

from .constants import REPO_ROOT


# In hash-name order, richest first. Update when the runner produces a new
# default cache.
_DEFAULT_CACHE_NAMES: tuple[str, ...] = (
    "activations_113b502a237b17ef.pkl",   # logprob=0.70, stride=1, ws+ft+lt
    "activations_f368393f756d8b9e.pkl",
    "activations_c678b126903d2ad6.pkl",
    "activations_bd661c3e318725e3.pkl",
)


def _cache_dir() -> Path:
    # 3_representations/experiments/.cache (legacy) or .../cache (reorganised)
    base = REPO_ROOT / "3_representations" / "experiments"
    for d in (base / ".cache", base / "cache"):
        if d.exists():
            return d
    return base / ".cache"


@dataclass
class QwenCache:
    """Lazy wrapper around an activation-cache pkl file."""

    path: Path
    _obj: object = None  # set on first access

    @classmethod
    def load_default(cls, *, names: Iterable[str] = _DEFAULT_CACHE_NAMES) -> "QwenCache":
        d = _cache_dir()
        for name in names:
            p = d / name
            if p.exists():
                return cls(path=p)
        raise FileNotFoundError(
            "No Qwen activation cache found. Looked in "
            f"{d} for: " + ", ".join(names)
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "QwenCache":
        return cls(path=Path(path))

    # ── Internal ────────────────────────────────────────────────────────────
    def _ensure_loaded(self):
        if self._obj is None:
            with open(self.path, "rb") as f:
                self._obj = pickle.load(f)

    # ── Public ──────────────────────────────────────────────────────────────
    def activations(
        self, label: str, layer: int, spec: str = "whole_sentence",
        *, drop_nan_rows: bool = True,
    ) -> Optional[torch.Tensor]:
        """Return ``[N, D]`` tensor of activations for ``(label, layer, spec)``.

        ``None`` if the cache has no entries for that combination. Layers
        ≥20 in the default cache are partially NaN-contaminated (~33–50 %
        of rows from extraction-time numerical issues); rows containing
        any NaN are dropped by default.
        """
        self._ensure_loaded()
        try:
            tensors = self._obj.get(spec, label, layer)
        except Exception:
            return None
        if tensors is None:
            return None
        if isinstance(tensors, torch.Tensor):
            t = tensors.float()
        else:
            seq = list(tensors)
            if not seq:
                return None
            t = torch.stack(seq).float()
        if len(t) == 0:
            return None
        if drop_nan_rows:
            mask = ~torch.isnan(t).any(dim=1)
            t = t[mask]
            if len(t) == 0:
                return None
        return t

    def labels_with_samples(
        self, *, layer: int, spec: str = "whole_sentence", min_n: int = 50,
    ) -> dict[str, int]:
        """Return ``{label: count}`` for labels with enough samples at this layer."""
        self._ensure_loaded()
        out: dict[str, int] = {}
        # The cache object exposes .labels() per spec; this is a best-effort
        # discovery that works for the current ExtractionResult shape.
        labels = []
        try:
            labels = list(self._obj.labels())  # all labels seen
        except Exception:
            return out
        for lbl in labels:
            t = self.activations(label=lbl, layer=layer, spec=spec)
            if t is not None and len(t) >= min_n:
                out[lbl] = int(len(t))
        return out

    def unload(self):
        """Free the loaded cache (it's 11 GB on disk; reload on next access)."""
        self._obj = None


__all__ = ["QwenCache"]
