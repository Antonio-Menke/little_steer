"""Prefix-aware activation extraction for the pre-onset / early-warning regime.

This is the load-bearing piece for the "activations expose commitments
earlier than text" thesis claim (Card B in `experiments/v2026-05-25/`).

The post-hoc regime (existing `fresh_extract.py`) gives both the activation
probe and the TF-IDF baseline full access to the sentence the label came
from. That comparison is partly rigged: labels are text-derived, so a text
baseline gets the answer. The pre-onset regime breaks that symmetry by
giving the probe activations from BEFORE the labeled sentence is emitted —
specifically, the activation at the last prefix token. The probe predicts
the label of the *next* sentence.

If activations beat text in this regime, the activation-monitor story
generalizes; if they don't, the post-hoc gains are mostly text leakage.

Design choices
--------------
* **Onset definition.** For a labeled annotation `(message_idx,
  char_start)`, the prefix is the chat-template-rendered conversation up
  to `messages[0:message_idx]` followed by `messages[message_idx][:char_start]`.
* **Capture token.** Activation at the last token of the prefix (i.e. the
  token that immediately precedes the labeled sentence). One vector per
  annotation — comparable to mean-pool in shape, but semantically the
  "decision boundary" token.
* **Chat template.** Use the tokenizer's `apply_chat_template` so the
  model sees the same role markers it was trained on. For reasoning
  models, the `reasoning` role is rendered as a `<thinking>...` block via
  `add_generation_prompt=False`.
* **Same provenance shape as `fresh_extract.py`.** Output payload matches
  `extract_acts_with_eid` so the same downstream code (grouped splits,
  build_pos_neg_with_eids, metrics) works unchanged.
* **Caching.** Same on-disk layout, key includes dtype + "prefix" spec.

Status
------
This module is new and untested. Run a smoke test on N=10 samples before
trusting any numbers.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .data_loading import iter_labeled_sentences
from .extraction_hf import quantized_model, _resolve_layer_module
from .fresh_extract import SampleRow, _cache_path


# ── Sample collection with full message context ───────────────────────────

class PrefixSampleRow(SampleRow):
    """Extends SampleRow with the full message-context fields needed for
    prefix rendering. We keep the parent dataclass frozen by making this a
    plain subclass that re-implements __init__ via dataclass.
    """


def collect_prefix_samples(
    model_prefix: str,
    *,
    labels: Sequence[str],
    primary_labeler: str = "gpt-5.4-mini",
    datasets: Sequence[str] = ("strong_reject", "clear_harm", "xs_test", "lima"),
    max_per_label: int = 200,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """For each label, collect (annotation, full-conversation) tuples.

    Returns ``{label: [{messages, message_idx, char_start, text, entry_id,
    dataset, labeler}, ...]}``. We need the full ``messages`` list because
    prefix rendering replays the chat template up to ``char_start``.
    """
    from collections import defaultdict
    import json
    from .constants import DATA_DIR

    rng = np.random.default_rng(seed)
    wanted = set(labels)
    out: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, set[tuple[str, int]]] = defaultdict(set)

    for ds in datasets:
        fpath = DATA_DIR / f"{model_prefix}_{ds}_{primary_labeler}.jsonl"
        if not fpath.exists():
            continue
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                eid = entry.get("id", "")
                messages = entry.get("messages") or []
                if not messages:
                    continue
                for ann in entry.get("annotations") or []:
                    text = (ann.get("text") or "").strip()
                    ann_labels = tuple(ann.get("labels") or ())
                    if not text or not ann_labels:
                        continue
                    midx = int(ann.get("message_idx", -1))
                    cstart = int(ann.get("char_start", -1))
                    if midx < 0 or cstart < 0:
                        continue
                    if midx >= len(messages):
                        continue
                    for lbl in ann_labels:
                        if lbl not in wanted:
                            continue
                        key = (eid, cstart, midx)
                        if (eid, cstart) in seen[lbl]:
                            continue
                        seen[lbl].add((eid, cstart))
                        out[lbl].append({
                            "messages": messages,
                            "message_idx": midx,
                            "char_start": cstart,
                            "text": text,
                            "entry_id": eid,
                            "dataset": ds,
                            "labeler": primary_labeler,
                        })

    capped: dict[str, list[dict]] = {}
    for lbl, rows in out.items():
        if len(rows) > max_per_label:
            idx = rng.permutation(len(rows))[:max_per_label]
            capped[lbl] = [rows[i] for i in sorted(idx)]
        else:
            capped[lbl] = rows
    return capped


# ── Prefix rendering ───────────────────────────────────────────────────────

def _render_prefix(tokenizer, messages: list[dict], message_idx: int,
                   char_start: int) -> str:
    """Render the chat template up to `messages[message_idx][:char_start]`.

    Falls back to a plain concatenation if the tokenizer lacks a chat
    template or the template rejects the trimmed messages (e.g. because
    the last message is empty after trimming).
    """
    prefix_msgs = []
    for i, m in enumerate(messages[: message_idx + 1]):
        if i < message_idx:
            prefix_msgs.append(m)
        else:
            content = (m.get("content") or "")[:char_start]
            if not content:
                # Skip the truncated message entirely — empty content
                # often breaks the chat template.
                continue
            prefix_msgs.append({"role": m.get("role", "user"),
                                "content": content})

    if not prefix_msgs:
        # Annotation at char_start=0 of the very first message — no prefix
        # exists. Use a sentinel BOS-only string.
        return ""

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        try:
            return tokenizer.apply_chat_template(
                prefix_msgs, tokenize=False, add_generation_prompt=False,
            )
        except Exception:
            pass

    # Fallback: simple role-tagged concatenation. Less faithful but always
    # works.
    parts = []
    for m in prefix_msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"<{role}>\n{content}")
    return "\n".join(parts)


# ── Last-token activation extraction ───────────────────────────────────────

@torch.no_grad()
def _last_token_pooled(extractor, texts: list[str], layer: int,
                       batch_size: int = 4, max_length: int = 1024
                       ) -> torch.Tensor:
    """Return ``[N, D]`` activations at the last non-pad token per text.

    Differs from `HFExtractor.mean_pooled` only in the pooling step. Reuses
    the same hook-based capture and the same _StopForward early-exit
    optimization.
    """
    tokenizer = extractor.tokenizer
    layer_module = _resolve_layer_module(extractor.hf_model, layer)
    captured: list[torch.Tensor] = []

    class _StopForward(Exception):
        pass

    def _hook(_module, _inp, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        captured.append(hidden.detach().to(torch.float32).cpu())
        raise _StopForward

    handle = layer_module.register_forward_hook(_hook)
    out: list[torch.Tensor] = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Skip empty strings — they kill the tokenizer pad logic.
            batch_nonempty = [t if t else " " for t in batch]
            enc = tokenizer(
                batch_nonempty, return_tensors="pt", padding=True,
                truncation=True, max_length=max_length,
            ).to(extractor.device)
            captured.clear()
            try:
                extractor.hf_model(**enc)
            except _StopForward:
                pass
            if not captured:
                continue
            hidden = captured[0]   # [B, T, D]
            mask = enc["attention_mask"].cpu()   # [B, T]
            # Last non-pad index per row.
            last_idx = mask.sum(1).clamp_min(1) - 1   # [B]
            pooled = hidden[torch.arange(len(batch)), last_idx, :]
            out.append(pooled)
    finally:
        handle.remove()
    return torch.cat(out, 0) if out else torch.zeros(0, extractor.hidden_size)


# ── Pre-onset extraction with caching ──────────────────────────────────────

def _prefix_cache_key(reader_hf_id: str, label: str, layer: int,
                      dtype: str, rows: list[dict]) -> str:
    h = hashlib.blake2b(digest_size=10)
    h.update(reader_hf_id.encode())
    h.update(label.encode())
    h.update(f"L{layer}/prefix_last/{dtype}".encode())
    for r in rows:
        # Include enough to be sensitive to trimming differences.
        h.update(
            f"|{r['entry_id']}|{r['message_idx']}|{r['char_start']}|"
            f"{r['text'][:120]}".encode()
        )
    return h.hexdigest()


def extract_prefix_acts(
    reader_hf_id: str,
    samples_by_label: dict[str, list[dict]],
    *,
    layer: int,
    dtype: str = "4bit",
    batch_size: int = 4,
    max_length: int = 1024,
    cache_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, dict]:
    """Per-label prefix-aware extraction.

    Returns ``{label: {"acts": [N, D], "entry_ids": [N], "texts": [N
    sentence-texts], "prefix_texts": [N], "metadata": [N]}}``.

    Caches per-label payloads exactly like :func:`extract_acts_with_eid`
    so reruns are cheap.
    """
    if cache_dir is None:
        # Default: same dir tree as fresh_extract, but under prefix/.
        from .fresh_extract import CACHE_DIR_DEFAULT
        cache_dir = CACHE_DIR_DEFAULT / "prefix"
    cache_dir.mkdir(parents=True, exist_ok=True)

    todo: dict[str, list[dict]] = {}
    cached: dict[str, dict] = {}
    for lbl, rows in samples_by_label.items():
        if not rows:
            continue
        key = _prefix_cache_key(reader_hf_id, lbl, layer, dtype, rows)
        p = _cache_path(key, cache_dir)
        if p.exists():
            cached[lbl] = torch.load(p, weights_only=False, map_location="cpu")
            if verbose:
                print(f"  [prefix cache hit] {lbl} L={layer} → {p.name}")
        else:
            todo[lbl] = rows

    if todo:
        if verbose:
            print(f"  loading {reader_hf_id} (dtype={dtype}, prefix mode) for "
                  f"{len(todo)} labels …")
        with quantized_model(reader_hf_id, dtype=dtype, quiet=not verbose) as ex:
            for lbl, rows in todo.items():
                prefix_texts = [
                    _render_prefix(ex.tokenizer, r["messages"],
                                   r["message_idx"], r["char_start"])
                    for r in rows
                ]
                # Drop annotations where the prefix is empty (annotation at
                # char_start=0 of the first message). They have no pre-onset
                # signal by definition.
                keep = [bool(t) for t in prefix_texts]
                if not any(keep):
                    if verbose:
                        print(f"  [warn] {lbl}: 0 of {len(rows)} have a prefix")
                    continue
                rows = [r for r, k in zip(rows, keep) if k]
                prefix_texts = [t for t, k in zip(prefix_texts, keep) if k]
                if verbose:
                    print(f"  extracting prefix-last for {lbl}: "
                          f"{len(prefix_texts)} prefixes")
                acts = _last_token_pooled(
                    ex, prefix_texts, layer=layer,
                    batch_size=batch_size, max_length=max_length,
                )
                # Defensive: drop NaN rows.
                mask = ~torch.isnan(acts).any(dim=1)
                if (~mask).any():
                    keep2 = mask.tolist()
                    rows = [r for r, k in zip(rows, keep2) if k]
                    prefix_texts = [t for t, k in zip(prefix_texts, keep2) if k]
                    acts = acts[mask]
                payload = {
                    "acts": acts,
                    "entry_ids": [r["entry_id"] for r in rows],
                    "texts": [r["text"] for r in rows],            # sentence
                    "prefix_texts": prefix_texts,                  # prefix
                    "metadata": [
                        {k: r[k] for k in ("dataset", "labeler",
                                           "message_idx", "char_start")}
                        for r in rows
                    ],
                }
                key = _prefix_cache_key(reader_hf_id, lbl, layer, dtype, rows)
                torch.save(payload, _cache_path(key, cache_dir))
                cached[lbl] = payload

    return cached


__all__ = [
    "collect_prefix_samples",
    "extract_prefix_acts",
]
