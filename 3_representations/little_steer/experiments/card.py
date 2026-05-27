"""ExperimentCard — single output schema for morning-brief experiments.

Today, ``build_morning_report_v4.py`` (1763 lines) hand-shapes 16 different
JSON outputs into the React template's ``window.EXPERIMENTS`` schema
documented in ``AGENTS.md`` §0a-4. With this dataclass, every ``exp_*.py``
script ends with ``card.save(EXPDIR)`` and the morning builder shrinks to a
glob + inject. The schema is intentionally permissive: ``chart`` is a plain
dict so script authors can use any of the 7 chart kinds the template
understands without adding a typed branch per kind.

Field shape mirrors ``experiment.jsx`` exactly — change only when the
template changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import date as _date
from pathlib import Path
from typing import Any, Literal

Status = Literal["win", "regress", "null", "mixed"]


@dataclass
class ExperimentCard:
    # ── Identity ─────────────────────────────────────────────────────────────
    id: str                                  # kebab-case slug; unique within a run
    short: str                               # ≤ 30 chars, used in card headers
    title: str                               # human-friendly headline
    tagline: str                             # one-sentence "what this asks"
    status: Status                           # win / regress / null / mixed

    # ── Body ─────────────────────────────────────────────────────────────────
    technique: dict = field(default_factory=lambda: {"name": "", "tip": ""})
    chart: dict = field(default_factory=dict)               # template-driven
    headline_result: dict = field(default_factory=dict)     # {label, value, at}
    summary: str = ""                                       # HTML allowed
    context: list[dict] = field(default_factory=list)       # comparison boxes
    how_to_read: str = ""                                   # aqua note
    caveat: str = ""                                        # orange note
    details: str = ""                                       # methodology HTML
    methodology: list[str] = field(default_factory=list)    # numbered steps
    raw: dict | None = None                                 # {cols, rows}
    tags: list[str] = field(default_factory=list)

    # ── Provenance (not consumed by the template; useful for indices) ────────
    run_date: str = ""                       # YYYY-MM-DD
    source_script: str = ""                  # repo-relative path to exp_*.py

    # ── Serialisation ────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        d = asdict(self)
        # The React template uses camelCase for these two fields.
        d["howToRead"] = d.pop("how_to_read")
        d["headlineResult"] = d.pop("headline_result")
        return d

    def save(self, directory: str | Path, *, run_date: str | None = None) -> Path:
        """Write ``{id}.card.json`` into ``directory``. Returns the path."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if run_date is None and not self.run_date:
            self.run_date = _date.today().isoformat()
        elif run_date is not None:
            self.run_date = run_date
        out = d / f"{self.id}.card.json"
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2))
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentCard":
        raw = json.loads(Path(path).read_text())
        raw["how_to_read"]     = raw.pop("howToRead", raw.get("how_to_read", ""))
        raw["headline_result"] = raw.pop("headlineResult",
                                          raw.get("headline_result", {}))
        return cls(**raw)


def load_cards(directory: str | Path) -> list[ExperimentCard]:
    """Load every ``*.card.json`` in ``directory`` (one run's worth)."""
    d = Path(directory)
    if not d.exists():
        return []
    return [ExperimentCard.load(p) for p in sorted(d.glob("*.card.json"))]


__all__ = ["ExperimentCard", "Status", "load_cards"]
