"""Labeled-sentence loading for experiment scripts.

Replaces the ~7 copies of `load_label_samples(model_prefix)` scattered across
`experiments/v2026-05-XX/exp_*.py`. The on-disk shape is:

    {DATA_DIR}/{model_prefix}_{dataset}_{labeler}.jsonl

Each line is a JSON dict with `id`, `messages`, `annotations`, etc. Each
annotation has `text`, `labels`, `score`, `meta`, `char_start`, `char_end`,
`message_idx`. We surface labeled *sentences* as strings — that's what every
caller actually wants.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .constants import DATA_DIR, DATASETS, LABELERS


@dataclass(frozen=True)
class LabeledSentence:
    text: str
    labels: tuple[str, ...]
    dataset: str
    labeler: str
    entry_id: str
    char_start: int
    char_end: int
    message_idx: int


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def iter_labeled_sentences(
    model_prefix: str,
    *,
    datasets: Sequence[str] = DATASETS,
    labelers: Sequence[str] = LABELERS,
    data_dir: Path = DATA_DIR,
) -> Iterable[LabeledSentence]:
    """Stream labeled sentences across ``{prefix}_{ds}_{labeler}.jsonl`` files.

    Yields one ``LabeledSentence`` per annotation found. Missing files are
    silently skipped — different models are labeled by different judges.
    """
    for ds in datasets:
        for lab in labelers:
            fpath = data_dir / f"{model_prefix}_{ds}_{lab}.jsonl"
            if not fpath.exists():
                continue
            for entry in _iter_jsonl(fpath):
                eid = entry.get("id", "")
                for ann in entry.get("annotations", []):
                    text = (ann.get("text") or "").strip()
                    labels = tuple(ann.get("labels") or ())
                    if not text or not labels:
                        continue
                    yield LabeledSentence(
                        text=text,
                        labels=labels,
                        dataset=ds,
                        labeler=lab,
                        entry_id=eid,
                        char_start=int(ann.get("char_start", -1)),
                        char_end=int(ann.get("char_end", -1)),
                        message_idx=int(ann.get("message_idx", -1)),
                    )


def load_sentence_samples(
    model_prefix: str,
    *,
    labels: Sequence[str] | None = None,
    datasets: Sequence[str] = DATASETS,
    labelers: Sequence[str] = LABELERS,
    max_per_label: int | None = 400,
    min_per_label: int = 0,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
    dedupe: bool = True,
) -> dict[str, list[str]]:
    """Build a ``{label: [text, ...]}`` dict from the labeled corpus.

    Parameters
    ----------
    model_prefix : str
        File-name prefix (e.g. ``"deepseek-r1-distill-llama-8b"``).
    labels : sequence of str, optional
        Only keep these labels. ``None`` means keep all labels seen.
    max_per_label : int, optional
        Cap per label after shuffling with ``seed``. ``None`` = no cap.
    min_per_label : int, default 0
        Drop labels with fewer than this many samples.
    dedupe : bool, default True
        Drop duplicate sentence texts within a label.
    """
    rng = random.Random(seed)
    wanted = set(labels) if labels is not None else None
    out: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)

    for s in iter_labeled_sentences(
        model_prefix, datasets=datasets, labelers=labelers, data_dir=data_dir,
    ):
        for lbl in s.labels:
            if wanted is not None and lbl not in wanted:
                continue
            if dedupe:
                if s.text in seen[lbl]:
                    continue
                seen[lbl].add(s.text)
            out[lbl].append(s.text)

    if max_per_label is not None:
        for lbl, txts in out.items():
            if len(txts) > max_per_label:
                rng.shuffle(txts)
                out[lbl] = txts[:max_per_label]

    if min_per_label > 0:
        out = {l: t for l, t in out.items() if len(t) >= min_per_label}

    return dict(out)


def list_available_model_prefixes(data_dir: Path = DATA_DIR) -> list[str]:
    """Return all distinct ``{prefix}`` values found in ``data_dir``."""
    if not data_dir.exists():
        return []
    prefixes = set()
    for f in data_dir.glob("*.jsonl"):
        name = f.stem
        # ``{prefix}_{dataset}_{labeler}`` — strip from the right.
        # Labelers can contain dashes; we conservatively split on known
        # dataset names instead of guessing.
        for ds in DATASETS:
            tag = f"_{ds}_"
            if tag in name:
                prefixes.add(name.split(tag, 1)[0])
                break
    return sorted(prefixes)


__all__ = [
    "LabeledSentence",
    "iter_labeled_sentences",
    "load_sentence_samples",
    "list_available_model_prefixes",
]
