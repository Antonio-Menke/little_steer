"""``little_steer.experiments`` — shared toolkit for overnight experiment scripts.

Why this exists: every script under ``experiments/v2026-05-XX/`` was
re-implementing the same 15 helpers (hook-based extraction, labeled-sentence
loading, mean-centering, metric block, partial-save pattern, ...). This
subpackage gives them a single import surface so new scripts stay small and
their numerics stay comparable across runs.

Typical use::

    from little_steer import experiments as exp

    samples = exp.load_sentence_samples("deepseek-r1-distill-llama-8b",
                                        labels=exp.TAXONOMY.behavior_label_ids,
                                        max_per_label=400)

    with exp.quantized_model("deepseek-ai/DeepSeek-R1-Distill-Llama-8B") as ex:
        acts = ex.mean_pooled(samples["intendRefusal"], layer=24)

    sv  = exp.mean_centering_vector(acts_pos, acts_neg)
    m   = exp.score_metrics(pos_scores, neg_scores)
    hist = exp.histogram_pair(pos_scores, neg_scores)

    exp.ExperimentCard(...).save(EXPDIR)
"""
from __future__ import annotations

from .taxonomy import TAXONOMY, Taxonomy, Label, Group, load_taxonomy
from .constants import DATA_DIR, REPO_ROOT, DATASETS, LABELERS, MODEL_PREFIXES
from .data_loading import (
    LabeledSentence,
    iter_labeled_sentences,
    load_sentence_samples,
    list_available_model_prefixes,
)
from .extraction_hf import HFExtractor, quantized_model
from .vectors import (
    mean_centering_vector,
    TrainTestSplit,
    stratified_split,
    grouped_indices_split,
    grouped_bootstrap_indices,
    project_scores,
    all_others_negatives,
    select_best_layer,
)
from .metrics import (
    ScoreMetrics,
    score_metrics,
    histogram_pair,
    is_degenerate,
    TransferResult,
    cross_model_transfer,
)
from .card import ExperimentCard, Status, load_cards
from .qwen_cache import QwenCache
from .fresh_extract import (
    SampleRow,
    collect_samples_with_eid,
    collect_all_other_negatives,
    extract_acts_with_eid,
    build_pos_neg_with_eids,
)

__all__ = [
    # Taxonomy
    "TAXONOMY", "Taxonomy", "Label", "Group", "load_taxonomy",
    # Constants
    "DATA_DIR", "REPO_ROOT", "DATASETS", "LABELERS", "MODEL_PREFIXES",
    # Data loading
    "LabeledSentence", "iter_labeled_sentences", "load_sentence_samples",
    "list_available_model_prefixes",
    # Extraction
    "HFExtractor", "quantized_model",
    # Vectors
    "mean_centering_vector", "TrainTestSplit", "stratified_split",
    "grouped_indices_split", "grouped_bootstrap_indices",
    "project_scores", "all_others_negatives", "select_best_layer",
    # Metrics
    "ScoreMetrics", "score_metrics", "histogram_pair", "is_degenerate",
    "TransferResult", "cross_model_transfer",
    # Card
    "ExperimentCard", "Status", "load_cards",
    # Cache (old & new)
    "QwenCache",
    "SampleRow", "collect_samples_with_eid", "collect_all_other_negatives",
    "extract_acts_with_eid", "build_pos_neg_with_eids",
]
