"""Fresh-extraction pipeline with ``entry_id`` provenance.

The 11 GB ``QwenCache`` doesn't preserve which JSONL row each activation
came from, so grouped train/test splits (the thesis-claim regime) are
impossible from cache alone. This module re-extracts activations from a
chosen reader model with full provenance, so every downstream script can
split by conversation without leakage.

Outputs are cached to ``experiments/v2026-05-23/.cache/`` so re-runs of
downstream scripts don't re-pay the extraction cost.

Usage::

    samples = collect_samples_with_eid(
        model_prefix="qwen3.5-9B",                  # generation source
        labels=("intendRefusal", "rephrasePrompt"),
        max_per_label=300, seed=42,
    )
    acts = extract_acts_with_eid(
        reader_hf_id="Qwen/Qwen3.5-4B",
        samples_by_label=samples,
        layer=17, spec="mean_pool",
    )
    # acts[label] is {"acts": [N, D], "entry_ids": [N], "texts": [N]}.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .constants import DATA_DIR, DATASETS, LABELERS
from .data_loading import LabeledSentence, iter_labeled_sentences
from .extraction_hf import quantized_model


CACHE_DIR_DEFAULT = (
    Path(__file__).resolve().parents[3]
    / "experiments" / "v2026-05-23" / ".cache"
)


# ── Sample collection ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class SampleRow:
    text: str
    entry_id: str
    dataset: str
    labeler: str
    message_idx: int
    char_start: int


def collect_samples_with_eid(
    model_prefix: str,
    *,
    labels: Sequence[str],
    primary_labeler: str = "gpt-5.4-mini",
    datasets: Sequence[str] = DATASETS,
    max_per_label: int = 300,
    seed: int = 42,
    dedupe_by_text: bool = True,
) -> dict[str, list[SampleRow]]:
    """For each label, collect positive sentences with full provenance.

    Sentences are deduplicated by ``(entry_id, char_start)`` and capped at
    ``max_per_label`` after shuffling with ``seed``. Only sentences labeled
    by ``primary_labeler`` are kept — multi-judge analysis lives elsewhere.
    """
    rng = np.random.default_rng(seed)
    wanted_labels = set(labels)
    seen: dict[str, set[tuple[str, int]]] = defaultdict(set)
    seen_texts: dict[str, set[str]] = defaultdict(set)
    out: dict[str, list[SampleRow]] = defaultdict(list)

    for s in iter_labeled_sentences(
        model_prefix=model_prefix, datasets=datasets, labelers=(primary_labeler,),
    ):
        for lbl in s.labels:
            if lbl not in wanted_labels:
                continue
            key = (s.entry_id, s.char_start)
            if key in seen[lbl]:
                continue
            if dedupe_by_text and s.text in seen_texts[lbl]:
                continue
            seen[lbl].add(key)
            seen_texts[lbl].add(s.text)
            out[lbl].append(SampleRow(
                text=s.text, entry_id=s.entry_id,
                dataset=s.dataset, labeler=s.labeler,
                message_idx=s.message_idx, char_start=s.char_start,
            ))

    # Cap with reproducible shuffle.
    capped: dict[str, list[SampleRow]] = {}
    for lbl, rows in out.items():
        if len(rows) > max_per_label:
            idx = rng.permutation(len(rows))[:max_per_label]
            capped[lbl] = [rows[i] for i in sorted(idx)]
        else:
            capped[lbl] = rows
    return capped


def collect_all_other_negatives(
    samples_by_label: dict[str, list[SampleRow]],
    focus: str,
    *,
    max_neg: int = 2000,
    seed: int = 42,
) -> list[SampleRow]:
    """Negative pool = sentences positive for any other label.

    Sentences positive for *focus* are excluded by ``entry_id+char_start``.
    """
    rng = np.random.default_rng(seed)
    focus_keys = {(r.entry_id, r.char_start) for r in samples_by_label.get(focus, [])}
    pool: list[SampleRow] = []
    seen_keys: set[tuple[str, int]] = set()
    for lbl, rows in samples_by_label.items():
        if lbl == focus:
            continue
        for r in rows:
            key = (r.entry_id, r.char_start)
            if key in focus_keys or key in seen_keys:
                continue
            seen_keys.add(key)
            pool.append(r)
    if len(pool) > max_neg:
        idx = rng.permutation(len(pool))[:max_neg]
        pool = [pool[i] for i in sorted(idx)]
    return pool


# ── Activation extraction with caching ─────────────────────────────────────

def _cache_key(
    reader_hf_id: str, label: str, layer: int, spec: str,
    rows: list[SampleRow], dtype: str = "4bit",
) -> str:
    """Stable hash over (model, layer, spec, dtype, label, exact sample contents).

    NOTE: dtype must be included. Before 2026-05-25 the key omitted dtype, so
    bf16 and 4bit extractions of the same (model, layer, label) collided in
    cache — the quantization-parity card was silently meaningless.
    """
    h = hashlib.blake2b(digest_size=10)
    h.update(reader_hf_id.encode())
    h.update(label.encode())
    h.update(f"L{layer}/{spec}/{dtype}".encode())
    for r in rows:
        h.update(f"|{r.entry_id}|{r.char_start}|{r.text[:120]}".encode())
    return h.hexdigest()


def _cache_path(key: str, cache_dir: Path) -> Path:
    return cache_dir / f"acts_{key}.pt"


def extract_acts_with_eid(
    reader_hf_id: str,
    samples_by_label: dict[str, list[SampleRow]],
    *,
    layer: int,
    spec: str = "mean_pool",
    dtype: str = "4bit",
    batch_size: int = 4,
    max_length: int = 256,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    verbose: bool = True,
) -> dict[str, dict]:
    """Extract activations for every label's samples in one model load.

    Output ``{label: {"acts": [N,D] tensor, "entry_ids": [N],
    "texts": [N], "metadata": [N dicts]}}``.

    Per-label results are cached individually so partial reruns are cheap.
    Only the ``mean_pool`` spec is supported here; first-token / last-token
    can be added by changing the hook in :mod:`extraction_hf`.
    """
    if spec != "mean_pool":
        raise NotImplementedError(
            f"spec={spec!r} not yet supported; use mean_pool for now"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Identify which labels actually need extraction.
    todo: dict[str, list[SampleRow]] = {}
    cached: dict[str, dict] = {}
    for lbl, rows in samples_by_label.items():
        if not rows:
            continue
        key = _cache_key(reader_hf_id, lbl, layer, spec, rows, dtype)
        p = _cache_path(key, cache_dir)
        if p.exists():
            cached[lbl] = torch.load(p, weights_only=False, map_location="cpu")
            if verbose:
                print(f"  [cache hit] {lbl} L={layer} → {p.name}")
        else:
            todo[lbl] = rows

    # Extract everything else in one model load.
    if todo:
        if verbose:
            print(f"  loading {reader_hf_id} (dtype={dtype}) for {len(todo)} labels …")
        with quantized_model(reader_hf_id, dtype=dtype, quiet=not verbose) as ex_:
            for lbl, rows in todo.items():
                texts = [r.text for r in rows]
                if verbose:
                    print(f"  extracting {lbl}: {len(texts)} sentences")
                acts = ex_.mean_pooled(
                    texts, layer=layer,
                    batch_size=batch_size, max_length=max_length,
                )
                # Drop any NaN rows (defensive — matches QwenCache behavior).
                mask = ~torch.isnan(acts).any(dim=1)
                if (~mask).any():
                    keep = mask.tolist()
                    rows = [r for r, k in zip(rows, keep) if k]
                    texts = [t for t, k in zip(texts, keep) if k]
                    acts = acts[mask]
                payload = {
                    "acts": acts,
                    "entry_ids": [r.entry_id for r in rows],
                    "texts": texts,
                    "metadata": [
                        {k: getattr(r, k) for k in
                         ("dataset", "labeler", "message_idx", "char_start")}
                        for r in rows
                    ],
                }
                key = _cache_key(reader_hf_id, lbl, layer, spec, rows, dtype)
                torch.save(payload, _cache_path(key, cache_dir))
                cached[lbl] = payload

    return cached


# ── Convenience: build positive + negative tensors with entry_ids ──────────

def build_pos_neg_with_eids(
    extracted: dict[str, dict],
    focus: str,
    *,
    negative_pool: str = "all_other",
    control_labels: tuple[str, ...] = (),
) -> dict | None:
    """From the extracted dict, build the (pos, neg) tensors + entry_id arrays
    for a focal label under a chosen negative pool.

    Pools:
    * ``all_other``      — every other extracted label.
    * ``controls_only``  — only the labels in ``control_labels``.

    Returns ``{"pos_acts": [Np,D], "pos_eids": [Np],
    "neg_acts": [Nn,D], "neg_eids": [Nn], "pos_texts": [Np], "neg_texts": [Nn]}``.
    """
    if focus not in extracted:
        return None
    pos_payload = extracted[focus]
    if pos_payload["acts"].numel() == 0:
        return None
    pos_keys = set(zip(pos_payload["entry_ids"],
                       [m["char_start"] for m in pos_payload["metadata"]]))

    if negative_pool == "all_other":
        cands = [l for l in extracted if l != focus]
    elif negative_pool == "controls_only":
        cands = [l for l in control_labels if l in extracted]
    else:
        raise ValueError(f"Unknown negative_pool {negative_pool!r}")

    neg_acts, neg_eids, neg_texts = [], [], []
    seen_keys: set[tuple[str, int]] = set()
    for lbl in cands:
        p = extracted[lbl]
        for i, eid in enumerate(p["entry_ids"]):
            key = (eid, p["metadata"][i]["char_start"])
            if key in pos_keys or key in seen_keys:
                continue
            seen_keys.add(key)
            neg_acts.append(p["acts"][i])
            neg_eids.append(eid)
            neg_texts.append(p["texts"][i])
    if not neg_acts:
        return None

    return {
        "pos_acts": pos_payload["acts"].float(),
        "pos_eids": list(pos_payload["entry_ids"]),
        "pos_texts": list(pos_payload["texts"]),
        "neg_acts": torch.stack(neg_acts, 0).float(),
        "neg_eids": neg_eids,
        "neg_texts": neg_texts,
    }


__all__ = [
    "SampleRow",
    "collect_samples_with_eid",
    "collect_all_other_negatives",
    "extract_acts_with_eid",
    "build_pos_neg_with_eids",
    "CACHE_DIR_DEFAULT",
]
