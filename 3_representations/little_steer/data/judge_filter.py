"""Utilities for filtering dataset entries by annotator judge.

Supports single-judge filtering (existing behaviour) and pairwise / intersection
filtering for multi-annotator directional agreement comparisons.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple


def get_judge_entry_ids(entries, judge_name: str) -> Set[str]:
    """Return the set of entry IDs annotated by `judge_name`."""
    ids = set()
    for entry in entries:
        for lr in getattr(entry, "label_runs", []):
            if getattr(lr, "judge_name", None) == judge_name:
                ids.add(str(getattr(entry, "id", id(entry))))
                break
    return ids


def filter_by_judge(entries, judge_name: str):
    """Return entries that have at least one label_run from `judge_name`."""
    result = []
    for entry in entries:
        for lr in getattr(entry, "label_runs", []):
            if getattr(lr, "judge_name", None) == judge_name:
                result.append(entry)
                break
    return result


def pairwise_intersections(
    entries,
    judges: List[str],
) -> Dict[Tuple[str, str], List]:
    """Return per-pair shared entry lists for all pairs in `judges`.

    Returns dict mapping (judgeA, judgeB) → list of entries annotated by both.
    """
    judge_ids: Dict[str, Set[str]] = {}
    entry_by_id = {}
    for entry in entries:
        eid = str(getattr(entry, "id", id(entry)))
        entry_by_id[eid] = entry
        for lr in getattr(entry, "label_runs", []):
            jn = getattr(lr, "judge_name", None)
            if jn in judges:
                judge_ids.setdefault(jn, set()).add(eid)

    result: Dict[Tuple[str, str], List] = {}
    for i, ja in enumerate(judges):
        for jb in judges[i + 1:]:
            shared_ids = judge_ids.get(ja, set()) & judge_ids.get(jb, set())
            shared_entries = [entry_by_id[eid] for eid in shared_ids if eid in entry_by_id]
            result[(ja, jb)] = shared_entries

    return result


def count_entries_per_judge(entries) -> Dict[str, int]:
    """Return {judge_name: n_entries} across the full dataset."""
    counts: Dict[str, int] = defaultdict(int)
    for entry in entries:
        seen = set()
        for lr in getattr(entry, "label_runs", []):
            jn = getattr(lr, "judge_name", None)
            if jn and jn not in seen:
                counts[jn] += 1
                seen.add(jn)
    return dict(sorted(counts.items(), key=lambda x: -x[1]))
