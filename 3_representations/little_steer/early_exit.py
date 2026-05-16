"""Early-exit analysis for activation-based behavior probes.

Measures how early in a token sequence a probe fires relative to the annotated
span start — the "lead time" in tokens before the text manifests the behavior.

Reference: Boppana et al., "Reasoning Theater: Disentangling Model Beliefs from
Chain-of-Thought," arXiv:2603.05488.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from .probing import ProbeDetectionResult
    from .mlp_probe import MLPProbe
    from .models.model import LittleSteerModel
    from thesis_schema import ConversationEntry


@dataclass
class EarlyExitEntry:
    """Per-entry early-exit measurements for one label."""

    entry_id: str
    label: str
    layer: int
    n_tokens: int
    annotation_start_tok: int           # first token of the annotated span
    annotation_start_frac: float        # annotation_start_tok / n_tokens
    first_fire_tok: Optional[int]       # first token exceeding threshold (raw)
    first_fire_frac: Optional[float]
    first_sustained_tok: Optional[int]  # first token of a sustained run of N
    first_sustained_frac: Optional[float]
    fires_before_onset: bool            # raw fire < annotation_start
    sustained_before_onset: bool
    lead_tokens: Optional[int]          # annotation_start - first_fire (positive = early)
    sustained_lead_tokens: Optional[int]


@dataclass
class EarlyExitLabel:
    """Aggregated early-exit stats for one label across all entries."""

    label: str
    layer: int
    n_entries: int                  # entries where label is present
    pct_fires_before_onset: float   # % where raw probe fires before annotation
    pct_sustained_before_onset: float
    pct_never_fires: float          # % where probe never crosses threshold at all
    median_lead_tokens: Optional[float]
    median_sustained_lead_tokens: Optional[float]
    mean_detection_frac: Optional[float]  # where detection happens (raw, among fires)
    mean_annotation_frac: float           # where annotation starts (mean across entries)


def _first_sustained(scores_1d: np.ndarray, threshold: float, n: int) -> Optional[int]:
    """Return index of first run of `n` consecutive values >= threshold, or None."""
    if n <= 1:
        above = scores_1d >= threshold
        idxs = np.where(above)[0]
        return int(idxs[0]) if len(idxs) > 0 else None
    run = 0
    for i, v in enumerate(scores_1d):
        if v >= threshold:
            run += 1
            if run >= n:
                return i - n + 1
        else:
            run = 0
    return None


def compute_early_exit_entries(
    model: "LittleSteerModel",
    entries: Sequence["ConversationEntry"],
    probes: Dict,                        # {(spec, layer): MLPProbe}
    layers: Optional[List[int]] = None,
    threshold: float = 0.5,
    sustained_n: int = 3,
    max_entries: int = 200,
) -> List[EarlyExitEntry]:
    """Run early-exit analysis on a list of entries.

    For each (entry, label, layer) triplet where the label is present,
    records: annotation start position, first-fire position, first-sustained-fire,
    whether detection precedes annotation onset, and lead token count.

    Args:
        probes: dict mapping (spec, layer) → MLPProbe, e.g. from mlp_probes cache.
        layers: subset of layers to analyse. None = all available.
        threshold: sigmoid threshold for "probe fires".
        sustained_n: consecutive tokens above threshold required for sustained fire.
        max_entries: cap to avoid OOM on large datasets.
    """
    from .session import Session

    available_layers = sorted({layer for (_, layer) in probes})
    if layers is not None:
        available_layers = [l for l in layers if l in available_layers]

    entries = list(entries)[:max_entries]
    results: List[EarlyExitEntry] = []

    for layer in available_layers:
        probe_key = next((k for k in probes if k[1] == layer), None)
        if probe_key is None:
            continue
        probe = probes[probe_key]
        label_names = probe.labels

        sess = Session(model, entries, cache_size=4)
        for entry in entries:
            det = sess.detect_with_probe(entry, probe, layer=layer)
            if det is None:
                continue

            n_tok = len(det.tokens)
            scores = det.scores          # (n_tokens, n_labels)
            token_spans = det.token_spans

            present_labels = set()
            for ts in token_spans:
                present_labels.update(ts.labels)

            for li, lbl in enumerate(label_names):
                if lbl not in present_labels:
                    continue

                # First annotated token for this label
                ann_toks = [ts.token_start for ts in token_spans if lbl in ts.labels]
                if not ann_toks:
                    continue
                first_ann = min(ann_toks)
                ann_frac = first_ann / n_tok if n_tok > 0 else 0.0

                col = scores[:, li]

                raw_fire = _first_sustained(col, threshold, 1)
                sus_fire = _first_sustained(col, threshold, sustained_n)

                raw_frac = raw_fire / n_tok if (raw_fire is not None and n_tok > 0) else None
                sus_frac = sus_fire / n_tok if (sus_fire is not None and n_tok > 0) else None

                fires_before = (raw_fire is not None) and (raw_fire < first_ann)
                sus_before = (sus_fire is not None) and (sus_fire < first_ann)

                lead = (first_ann - raw_fire) if raw_fire is not None else None
                sus_lead = (first_ann - sus_fire) if sus_fire is not None else None

                results.append(EarlyExitEntry(
                    entry_id=str(getattr(entry, "id", id(entry))),
                    label=lbl,
                    layer=layer,
                    n_tokens=n_tok,
                    annotation_start_tok=first_ann,
                    annotation_start_frac=ann_frac,
                    first_fire_tok=raw_fire,
                    first_fire_frac=raw_frac,
                    first_sustained_tok=sus_fire,
                    first_sustained_frac=sus_frac,
                    fires_before_onset=fires_before,
                    sustained_before_onset=sus_before,
                    lead_tokens=lead,
                    sustained_lead_tokens=sus_lead,
                ))

        sess.clear_cache()

    return results


def aggregate_early_exit(entries: List[EarlyExitEntry]) -> List[EarlyExitLabel]:
    """Aggregate per-entry records to per-(label, layer) summaries."""
    from collections import defaultdict
    groups: Dict[tuple, List[EarlyExitEntry]] = defaultdict(list)
    for e in entries:
        groups[(e.label, e.layer)].append(e)

    summaries = []
    for (lbl, layer), grp in sorted(groups.items()):
        n = len(grp)
        fires_before = sum(1 for e in grp if e.fires_before_onset)
        sus_before = sum(1 for e in grp if e.sustained_before_onset)
        never_fires = sum(1 for e in grp if e.first_fire_tok is None)

        leads = [e.lead_tokens for e in grp if e.lead_tokens is not None and e.fires_before_onset]
        sus_leads = [e.sustained_lead_tokens for e in grp
                     if e.sustained_lead_tokens is not None and e.sustained_before_onset]
        det_fracs = [e.first_fire_frac for e in grp if e.first_fire_frac is not None]
        ann_fracs = [e.annotation_start_frac for e in grp]

        summaries.append(EarlyExitLabel(
            label=lbl,
            layer=layer,
            n_entries=n,
            pct_fires_before_onset=100.0 * fires_before / n,
            pct_sustained_before_onset=100.0 * sus_before / n,
            pct_never_fires=100.0 * never_fires / n,
            median_lead_tokens=float(np.median(leads)) if leads else None,
            median_sustained_lead_tokens=float(np.median(sus_leads)) if sus_leads else None,
            mean_detection_frac=float(np.mean(det_fracs)) if det_fracs else None,
            mean_annotation_frac=float(np.mean(ann_fracs)),
        ))

    return summaries


def plot_multilayer_early_exit(
    summaries: List[EarlyExitLabel],
    layers: Optional[List[int]] = None,
    output_path: Optional[str] = None,
    figsize_per_label: float = 0.45,
) -> "matplotlib.figure.Figure":
    """Multi-layer dot plot: label rows, detection/annotation position as dots.

    Each label row shows colored dots for annotation_start (red) and
    detection position (green/yellow/blue/...) across the chosen layers.
    This replaces the single-layer bar chart from the showcase notebook.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    EVERFOREST_BG = "#2d353b"
    EVERFOREST_FG = "#d3c6aa"
    LAYER_COLORS = ["#a7c080", "#7fbbb3", "#e69875", "#d699b6", "#dbbc7f"]
    ANN_COLOR    = "#e67e80"

    avail_layers = sorted({s.layer for s in summaries})
    if layers is not None:
        avail_layers = [l for l in avail_layers if l in layers]

    labels_u = sorted({s.label for s in summaries})
    n_labels = len(labels_u)

    by_key = {(s.label, s.layer): s for s in summaries}

    fig_h = max(6.0, n_labels * figsize_per_label)
    fig, ax = plt.subplots(figsize=(10, fig_h), facecolor=EVERFOREST_BG)
    ax.set_facecolor(EVERFOREST_BG)

    y_pos = {lbl: i for i, lbl in enumerate(labels_u)}

    for layer_i, layer in enumerate(avail_layers):
        color = LAYER_COLORS[layer_i % len(LAYER_COLORS)]
        for lbl in labels_u:
            s = by_key.get((lbl, layer))
            if s is None:
                continue
            y = y_pos[lbl]
            # Annotation start (mean across entries)
            ax.scatter(s.mean_annotation_frac, y - 0.15 * layer_i,
                       color=ANN_COLOR, marker="|", s=80, linewidths=1.5,
                       zorder=3, alpha=0.6)
            # Mean detection position (among entries that fired)
            if s.mean_detection_frac is not None:
                ax.scatter(s.mean_detection_frac, y - 0.15 * layer_i,
                           color=color, marker="o", s=40, zorder=4, alpha=0.85,
                           label=f"Layer {layer}" if lbl == labels_u[0] else "")

    ax.set_yticks(range(n_labels))
    ax.set_yticklabels(labels_u, color=EVERFOREST_FG, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Position in trace (0 = start, 1 = end)", color=EVERFOREST_FG)
    ax.set_title("Probe Early-Exit: detection (dots) vs annotation start (bars) by layer",
                 color=EVERFOREST_FG, fontsize=10)

    handles, lab_names = [], []
    for i, l in enumerate(avail_layers):
        handles.append(plt.Line2D([0], [0], marker="o", color="w",
                                  markerfacecolor=LAYER_COLORS[i % len(LAYER_COLORS)], markersize=6))
        lab_names.append(f"Layer {l}")
    handles.append(plt.Line2D([0], [0], marker="|", color=ANN_COLOR,
                               markersize=8, linewidth=2))
    lab_names.append("Annotation start")
    ax.legend(handles, lab_names, loc="lower right",
              facecolor=EVERFOREST_BG, labelcolor=EVERFOREST_FG, fontsize=8)

    ax.tick_params(colors=EVERFOREST_FG)
    for spine in ax.spines.values():
        spine.set_edgecolor("#4f5b58")
    ax.grid(axis="x", color="#4f5b58", linewidth=0.4, alpha=0.5)

    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight", facecolor=EVERFOREST_BG)

    return fig
