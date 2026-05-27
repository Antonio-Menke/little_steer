"""Vector construction + train/test splitting on raw activation tensors.

These helpers exist so exploratory cross-model scripts don't keep
hand-rolling ``pos.mean(0) - global.mean(0)`` or 80/20 splits with subtly
different conventions. They are *not* a replacement for
``little_steer.SteeringVectorBuilder`` — that one consumes ``ExtractionResult``
objects from the main runner. Use these here when you've extracted raw
activations directly via :mod:`little_steer.experiments.extraction_hf`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch


def mean_centering_vector(
    pos_acts: torch.Tensor,
    neg_acts: torch.Tensor,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute ``mean(pos) - mean(pos ∪ neg)``, optionally L2-normalised.

    This is the "all-others" baseline that worked best in AGENTS.md §0a
    (boosts AUPRC lift over LIMA-as-negative because it isolates behavior
    rather than corpus).
    """
    pos = pos_acts.float()
    neg = neg_acts.float()
    if pos.numel() == 0:
        raise ValueError("pos_acts is empty")
    pool = torch.cat([pos, neg], 0) if neg.numel() else pos
    v = pos.mean(0) - pool.mean(0)
    if normalize:
        v = v / (v.norm() + 1e-8)
    return v


@dataclass(frozen=True)
class TrainTestSplit:
    pos_train: torch.Tensor
    pos_test:  torch.Tensor
    neg_train: torch.Tensor
    neg_test:  torch.Tensor

    def sizes(self) -> dict[str, int]:
        return {
            "n_pos_train": int(len(self.pos_train)),
            "n_pos_test":  int(len(self.pos_test)),
            "n_neg_train": int(len(self.neg_train)),
            "n_neg_test":  int(len(self.neg_test)),
        }


def stratified_split(
    pos_acts: torch.Tensor,
    neg_acts: torch.Tensor,
    *,
    test_frac: float = 0.2,
    seed: int = 42,
    min_test: int = 5,
) -> TrainTestSplit | None:
    """Random 80/20 split per class. Returns ``None`` if test set would be tiny.

    Centralises the split convention used across the v2026-05-20 scripts.
    """
    rng = np.random.default_rng(seed)
    n_pos = len(pos_acts)
    n_neg = len(neg_acts)
    if n_pos < min_test * 2 or n_neg < min_test * 2:
        return None

    p_perm = rng.permutation(n_pos)
    n_perm = rng.permutation(n_neg)
    n_pos_test = max(min_test, int(n_pos * test_frac))
    n_neg_test = max(min_test, int(n_neg * test_frac))

    return TrainTestSplit(
        pos_train=pos_acts[p_perm[n_pos_test:]],
        pos_test =pos_acts[p_perm[:n_pos_test]],
        neg_train=neg_acts[n_perm[n_neg_test:]],
        neg_test =neg_acts[n_perm[:n_neg_test]],
    )


def project_scores(acts: torch.Tensor, vector: torch.Tensor) -> np.ndarray:
    """Return ``acts @ vector`` as a float numpy array."""
    return (acts.float() @ vector.float()).cpu().numpy().astype(float)


def all_others_negatives(
    acts_by_label: Mapping[str, torch.Tensor],
    focus: str,
) -> torch.Tensor:
    """Concatenate every other label's activations into a single negative pool.

    Matches the "all-other-behaviors" baseline from AGENTS.md §0a, which beats
    LIMA-as-negative because it isolates behavior rather than domain.
    """
    parts = [a for l, a in acts_by_label.items() if l != focus and len(a) > 0]
    if not parts:
        raise ValueError(f"No negatives available for {focus!r}")
    return torch.cat([p.float() for p in parts], 0)


def select_best_layer(
    layer_acts: Mapping[int, Mapping[str, torch.Tensor]],
    focus: str,
    *,
    criterion: str = "heldout_auroc",
    seed: int = 42,
    test_frac: float = 0.2,
) -> tuple[int, float]:
    """Pick the layer that best separates ``focus`` from all-others.

    Uses *held-out* AUROC by default — fitting the mean-centering vector on
    the training split and evaluating on the test split. This fixes the
    in-sample-gap selection bias in ``exp_distributions_allbehaviors.py``.

    Returns ``(best_layer, score_at_best)``. Layers without enough samples
    or without ``focus`` are skipped.
    """
    if criterion not in ("heldout_auroc", "insample_gap"):
        raise ValueError(f"Unknown criterion: {criterion}")

    best: tuple[int, float] = (-1, -float("inf"))
    for layer, acts in layer_acts.items():
        if focus not in acts or len(acts[focus]) < 10:
            continue
        try:
            neg = all_others_negatives(acts, focus)
        except ValueError:
            continue
        if criterion == "insample_gap":
            sv = mean_centering_vector(acts[focus], neg)
            pos_s = project_scores(acts[focus], sv)
            neg_s = project_scores(neg, sv)
            score = float(pos_s.mean() - neg_s.mean())
        else:
            split = stratified_split(acts[focus], neg, test_frac=test_frac, seed=seed)
            if split is None:
                continue
            sv = mean_centering_vector(split.pos_train, split.neg_train)
            pos_s = project_scores(split.pos_test, sv)
            neg_s = project_scores(split.neg_test, sv)
            # Inline AUROC to avoid importing sklearn at top level
            from sklearn.metrics import roc_auc_score
            y = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
            s = np.concatenate([pos_s, neg_s])
            try:
                score = float(roc_auc_score(y, s))
            except Exception:
                continue
        if score > best[1]:
            best = (int(layer), float(score))

    if best[0] < 0:
        raise RuntimeError(f"No usable layer for {focus!r}")
    return best


def grouped_indices_split(
    entry_ids: Sequence[str],
    *,
    test_frac: float = 0.2,
    seed: int = 42,
    min_test_groups: int = 5,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Group-aware train/test split returning index arrays.

    All sentences sharing an ``entry_id`` go entirely into either train or
    test. This prevents the most common leakage in this codebase: neighbouring
    sentences from the same conversation appearing in both splits.

    Returns ``(train_idx, test_idx)`` as numpy int arrays, or ``None`` if
    there are fewer than ``2 * min_test_groups`` distinct groups.
    """
    if len(entry_ids) == 0:
        return None
    rng = np.random.default_rng(seed)
    groups = list(dict.fromkeys(entry_ids))  # preserves order, dedupes
    if len(groups) < 2 * min_test_groups:
        return None
    perm = rng.permutation(len(groups))
    n_test_groups = max(min_test_groups, int(len(groups) * test_frac))
    test_groups = {groups[i] for i in perm[:n_test_groups]}
    train_idx, test_idx = [], []
    for i, eid in enumerate(entry_ids):
        (test_idx if eid in test_groups else train_idx).append(i)
    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def grouped_bootstrap_indices(
    entry_ids: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Yield ``n_bootstrap`` resample-index arrays grouped by ``entry_id``.

    Each row of the returned ``(n_bootstrap, len(entry_ids))`` int array is a
    bootstrap resample where *conversations* are sampled with replacement and
    every sentence from a sampled conversation is included. Use for CIs that
    respect the grouped split.
    """
    rng = np.random.default_rng(seed)
    groups = list(dict.fromkeys(entry_ids))
    group_to_idx: dict[str, list[int]] = {g: [] for g in groups}
    for i, eid in enumerate(entry_ids):
        group_to_idx[eid].append(i)
    out = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(len(groups), size=len(groups), replace=True)
        idx: list[int] = []
        for k in sampled:
            idx.extend(group_to_idx[groups[k]])
        out.append(np.asarray(idx, dtype=int))
    return np.stack(out, 0)


__all__ = [
    "mean_centering_vector",
    "TrainTestSplit",
    "stratified_split",
    "grouped_indices_split",
    "grouped_bootstrap_indices",
    "project_scores",
    "all_others_negatives",
    "select_best_layer",
]
