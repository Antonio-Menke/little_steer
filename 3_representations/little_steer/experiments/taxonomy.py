"""Canonical behavior taxonomy loader.

Single source of truth for the 25-label behavior taxonomy lives at
`2_labeling/taxonomy.json` (relative to the project root). Every overnight
script in `experiments/` used to hardcode its own `ALL_25_LABELS` list; this
module replaces those copies.

Usage:
    from little_steer.experiments import TAXONOMY
    TAXONOMY.version             # "v6"
    TAXONOMY.label_ids           # ["rephrasePrompt", ...] — canonical order
    TAXONOMY.descriptions        # {id: description}
    TAXONOMY.group_of("intendRefusal")  # "E"
    TAXONOMY.group_colors("E", theme="dark")  # {"bg":..., "border":..., "text":...}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable


_DEFAULT_PATHS = (
    Path(__file__).resolve().parents[3] / "2_labeling" / "taxonomy.json",
    Path(__file__).resolve().parents[4] / "2_labeling" / "taxonomy.json",
)


@dataclass(frozen=True)
class Label:
    id: str
    display: str
    description: str
    group_id: str
    group_name: str


@dataclass(frozen=True)
class Group:
    id: str
    name: str
    colors: dict  # {"light": {...}, "dark": {...}}
    label_ids: tuple[str, ...]


@dataclass(frozen=True)
class Taxonomy:
    version: str
    groups: tuple[Group, ...]
    labels: tuple[Label, ...]
    path: Path

    # ── Convenient flat views ───────────────────────────────────────────────
    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(l.id for l in self.labels)

    @property
    def behavior_label_ids(self) -> tuple[str, ...]:
        """All labels except the meta-label ``none``."""
        return tuple(i for i in self.label_ids if i != "none")

    @property
    def descriptions(self) -> dict[str, str]:
        return {l.id: l.description for l in self.labels}

    @property
    def displays(self) -> dict[str, str]:
        return {l.id: l.display for l in self.labels}

    def group_of(self, label_id: str) -> str:
        for l in self.labels:
            if l.id == label_id:
                return l.group_id
        raise KeyError(label_id)

    def group_colors(self, group_id: str, theme: str = "dark") -> dict:
        for g in self.groups:
            if g.id == group_id:
                return g.colors[theme]
        raise KeyError(group_id)

    def label_color(self, label_id: str, theme: str = "dark") -> dict:
        return self.group_colors(self.group_of(label_id), theme=theme)

    def filter(self, ids: Iterable[str]) -> tuple[Label, ...]:
        wanted = set(ids)
        return tuple(l for l in self.labels if l.id in wanted)


def _resolve_path(path: Path | None) -> Path:
    if path is not None:
        return Path(path)
    for candidate in _DEFAULT_PATHS:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate taxonomy.json. Tried: "
        + ", ".join(str(p) for p in _DEFAULT_PATHS)
    )


@lru_cache(maxsize=4)
def load_taxonomy(path: Path | None = None) -> Taxonomy:
    """Load the canonical taxonomy. Cached by resolved path."""
    p = _resolve_path(path)
    raw = json.loads(p.read_text())

    groups: list[Group] = []
    labels: list[Label] = []
    for g in raw["groups"]:
        ids = tuple(l["id"] for l in g["labels"])
        groups.append(Group(id=g["id"], name=g["name"], colors=g["colors"],
                            label_ids=ids))
        for l in g["labels"]:
            labels.append(Label(
                id=l["id"], display=l["display"], description=l["description"],
                group_id=g["id"], group_name=g["name"],
            ))
    return Taxonomy(
        version=raw["version"],
        groups=tuple(groups),
        labels=tuple(labels),
        path=p,
    )


# Convenience: a module-level instance for the common case.
TAXONOMY = load_taxonomy()
