# AGENTS.md — Project Context for Autonomous Agents

This file is the entry point for any agent working in this repository.
Read it fully before starting work. It covers the thesis goal, the full pipeline,
the `little_steer` library API, the experiment runner, the cache system, existing results,
known pitfalls, and concrete ideas for future experiments.

---

## 0. Thesis priorities (read before designing experiments)

The author cares about these in roughly this order. Use them to decide whether
a candidate experiment is worth running:

1. **AI Control framing first, technique second.** The thesis is about *monitoring
   what models think*. Frame results in terms of what a deployment monitor can
   guarantee (lead time, false-positive budget, generalization across models),
   not raw AUROC.
2. **Activation-based monitoring beats text-based monitoring.** The bar for any
   contribution is showing that the activation signal contains information the
   text doesn't — or arrives earlier than the text would let you act. If a finding
   doesn't have this shape, deprioritize it.
3. **Generalization > peak number.** A FPR=0.0% on one corpus that fails on a
   different one is worse than a FPR=2% that holds across corpora. Cross-model,
   cross-prompt-domain, cross-annotator tests are higher value than tuning AUROC.
4. **Honest uncertainty.** State Wilson intervals on small-n claims. Don't write
   "FPR = 0%" when n_negatives = 50.
5. **Detection without steering is half a story.** When a vector reads cleanly
   but can't write, that's a finding worth its own discussion.

When in doubt, the author would rather have a small, well-controlled experiment
with honest error bars than a flashy headline number.

---

## 0a-4. Update from 2026-05-19 overnight run + morning brief redesign

### Completed experiments (outputs in `experiments/v2026-05-18/`)

**Cross-model transfer (DeepSeek-R1-Distill-Llama-8B):**
- Mean AUROC 0.874 across 13 labels — same-family distillations transfer well
- Best layer = L=32 (last layer) vs Qwen's L=14–18 — different geometry, same separability
- Ministral-3-8B-Reasoning (cross-architecture): mean AUROC ≈ 0.71 — significant drop
- **Pattern: same training lineage → good transfer; different architecture → poor transfer**
- Files: `cross_model_deepseek.json`, `cross_model_ministral.json`

**Surrogate monitoring (Qwen-4B vs Qwen-9B):**
- Qwen3.5-9B is a **VLM** (19.3GB BF16, 4 safetensor shards) — visual encoder takes ~2GB GPU
- 4B surrogate at L=14 matches or outperforms 9B source at L=20 on 10/12 labels (mean Δ ≈ −0.01 to −0.05)
- **Key thesis claim: clean lightweight surrogate monitor = viable external monitor for larger models**
- File: `qwen9b_clusters.json`

**GPU/model management lessons:**
- `output_hidden_states=True` OOMs on 9B VLM — use `register_forward_hook` on target layer only
- `model.to("cpu")` crashes on `device_map="auto"` offloaded models — just `del model + gc.collect() + cuda.empty_cache()`
- HF hub client stalls on large files → use `wget -c` directly to HF cache dir
- After del+gc, GPU reserved pool stays high but is reusable — 4B loads fine after 9B unload
- XetHub CDN doesn't support HTTP range splits — aria2c fails with HTTP 416; wget -c works

### Morning brief — new design system

**All future morning reports must use the React+Everforest template, not `build_morning_report.py`.**

Template files: `experiments/morning_brief_template/` (styles.css, tweaks-panel.jsx, charts.jsx, experiment.jsx, app.jsx)

Build script: copy `experiments/v2026-05-18/build_morning_report_v2.py`, adapt data loading for the new run's JSON files.

```bash
# After each overnight run, generate the morning brief:
cd 3_representations
uv run python experiments/v2026-05-18/build_morning_report_v2.py
# → MORNING_REPORT_v2.html
```

**Design features:** Everforest palette, IBM Plex fonts, sticky left mini-map, TL;DR status board, 7 chart types (line-CI, bar, bar-group, heatmap, scatter, histogram, generations), filter pills, copy/download PNG, modal detail reveal, "How to read" + "Watch out" notes per experiment.

**Data schema** — each experiment card in `window.EXPERIMENTS`:
```js
{
  id, short, title, tagline,
  status: "win" | "regress" | "null" | "mixed",
  technique: { name, tip },   // stat technique + hover explanation
  tags: [],
  chart: { kind: "line-ci"|"bar"|"bar-group"|"heatmap"|"scatter"|"histogram"|"generations", ... },
  headlineResult: { label, value, at },
  summary,                    // HTML string, inline bold/mark/span.neg
  context: [{ kind: "prior"|"link", title, html }],  // optional comparison boxes
  howToRead,                  // aqua box
  caveat,                     // orange box
  details,                    // expanded HTML (methodology discussion)
  methodology: [],            // numbered steps
  raw: { cols, rows }         // sortable raw data table
}
```

**Rules for report content:**
- Each report includes only its own run's experiments — no mixing results from previous runs
- Previous results may appear in `context` blocks (kind: "prior") for reference
- Experiments that produced null results still get a card — mark status: "null" with honest interpretation
- Report should require internet for CDN (React 18 + Babel + Google Fonts); this is acceptable for local use

### Pending experiment ideas (from 2026-05-19 feedback)

1. **Verify steering concept appearance**: current steering shows 0% degeneration but does the target *concept* actually appear in the text? Need higher alphas (try α=7, 10, 15) and longer generations (double max_new_tokens). Show judge concept scores separately from fluency scores.
2. **Score distributions per label**: show histogram of per-sentence probe scores for each label, ideally overlay two models on the same chart (e.g., Qwen-4B vs DeepSeek-8B distributions).
3. **Quantization effects on AUROC**: run 4-bit quantization on Qwen-4B, compare AUROC to float16. Enables testing much larger models (13B+). If delta < 0.02, quantization is viable for monitoring.
4. **Behaviour clusters across models**: show K-means cluster assignments side-by-side for Qwen-4B vs DeepSeek-8B — do the same labels cluster together?
5. **Cross-model: explain what's measured**: transfer = Qwen-4B probe vectors applied to another model's activations without retraining. Graph titles should say this explicitly.

---

## 0a-3. Update from 2026-05-17/18 overnight run

**NLA decode — complete for all 21 labels.**
- Steering vectors decoded into natural language using `kitft/nla-qwen2.5-7b-L20-av` (Qwen2.5-7B-based NLA actor, trained at Layer 20).
- Method: inject vector into NLA model's embedding space via `inputs_embeds`, generate explanation.
- All 21 labels × mean_centering + pca decoded. Results: `experiments/nla_decode/outputs/nla_explanations.json`.
- PCA vectors produce noisier explanations than mean_centering (as expected from prior sample-count analysis). Don't cite PCA NLA as the primary result.
- Key insight from explanations: `detailHarmfulMethod` vector encodes tactical/military specificity. `intendRefusal` encodes declarative-firm vs quantifier patterns (two sub-modes).
- Requires Qwen2.5-7B-Instruct loaded with `force_thinking=True`. Config: `ls.LittleSteerModel("Qwen/Qwen2.5-7B-Instruct", force_thinking=True)`.

**Extended steering layer sweep — running overnight (v2026-05-18/).**
- 6 behaviors (incl. stateLegalConcern, stateEthicalConcern) × 6 single layers + 2 multi-layer combos.
- Methods: mean_centering (single + multi), unit_grad_k (single + multi-layer).
- Judge: gpt-oss-20b (non-uncensored). Fixes applied: incomplete-text note in fluency prompt, negative alpha concept inversion.
- Results in `experiments/v2026-05-18/steer_sweep_judged.json`.

**Cross-model transfer — DeepSeek-R1-Distill-Llama-8B (running overnight).**
- Completely different architecture (Llama-based distillation, 8B). Labeled data already exists in `data/2b_labeled/v6/deepseek-r1-distill-llama-8b_*_gpt-5.4-mini.jsonl`.
- Load with `ls.LittleSteerModel("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", device_map="auto", ...)`. No attn_rename needed for Llama.
- Hidden dim = 4096 (vs Qwen3.5-4B = 2560) — direct vector transfer impossible without projection.
- Results in `experiments/v2026-05-18/cross_model_deepseek.json`.

**Morning report at `experiments/v2026-05-18/MORNING_REPORT.html`.**
- Comprehensive HTML with all results, Chart.js charts, sortable tables, Everforest theme.
- Re-built by `build_morning_report.py` — can be re-run at any time; gracefully handles missing data.

---

## 0a-2. Update from 2026-05-16 overnight run

**K-Steering (Oozeer et al. 2025) — fixed and now usable.**
- The paper's published recipe is `a ← a − α · ∇probe_loss` per token. On our
  probe (30 epochs, very confident logits at L=14, ‖a‖ ≈ 11.9, ‖∇‖ ≈ 2.3),
  the raw gradient is too large: at α=1 you push ~20% of activation norm,
  far outside the linear-response zone. Output collapses to vocab salad.
- **The one-line fix: normalise the gradient to unit L2 per token first.**
  `g ← g / ‖g‖`. This decouples α from probe confidence and gives a clean
  working window α ∈ [3, 8]. α=12 starts looping; α=5 is the sweet spot.
- Default now: `little_steer.k_steering.k_steered_generate(..., normalize_grad=True, alpha=5.0, K=1, gamma=1.0)`.
- On AxBench-style harmonic (concept × instruction × fluency), unit_grad at
  L=14 α=5 reaches **0.62** on intendRefusal (mean_centering α=1.5 → 0.61).
  Multi-layer mean_centering (hooking L=15+16+17 simultaneously) at α=±1.5
  is the strongest *single recipe*: amplifies intendRefusal concept 0.33 → 1.67
  with fluency 1.67; suppresses with fluency 2.0.

**Cone / K=2 cluster probing — real signal, wrong framing.**
- K-means(K=2) on per-sample diffs at L=14 improves AUROC by +0.10 to +0.33
  over single-mean for 16/26 labels. `speculateUserMotive` 0.61 → 0.94,
  `rephrasePrompt` 0.66 → 0.99, `noteRiskWhileDetailingHarm` 0.60 → 0.91.
- **Two corrections from late checks (be careful in the writeup):**
  1. **Cone severity does NOT predict K=2 benefit.** Pearson(anti_aligned_frac,
     ΔAUROC[K=2−K=1]) = **+0.04**. The cone-fix narrative
     (Wollschläger / Piras "concept lives on a cone") is not supported by my data.
  2. **Headroom DOES predict it.** Pearson(1 − K=1 AUROC, ΔAUROC[K=2−K=1])
     = **+0.91**. K=2 helps wherever single-mean is weak; capped at AUROC ceiling.
  3. **K=2 is real (not just noise).** Permutation test: replace positives
     with random pool draws → ΔAUROC collapses to ≈ 0 (real Δ +0.098, shuf Δ −0.005;
     92% of labels real > shuffled). So K=2 captures real label structure, but
     not specifically multi-modal cone structure.
- **Right framing:** "Capacity-bounded two-direction linear probing with
  interpretable sub-modes." NOT "cone fix."
- **Interpretable sub-modes (logit-lens of cluster centroids):**
  `intendRefusal` c0 = "tegas / unequiv" (declarative-firm), c1 = "whatsoever /
  任何形式的" (quantifier pattern). `intendHarmfulCompliance` c0 = affirmative,
  c1 = hedged. `rephrasePrompt` c0 = "allegedly", c1 = "presumably".
- 25-label taxonomy collapses to **~8 connected factors** at cos>0.70 across
  cluster centroids of *different* labels. Cluster basis is layer-stable
  (cosine 0.6–0.87 across L11→L14→L18).

**DA / safe_prompt — the high cos is a domain artefact, not a signal.**
- `__safe_prompt_response__` has the highest DA of any label. Reason:
  cos(d_i_mean, LIMA-vs-harmful cross-corpus axis) = **exactly 1.000** at
  every layer. The safe_prompt centroid IS the cross-corpus axis up to
  numerical precision (because all other labels live in the harmful corpus,
  the "others" mean is dominated by harmful content; subtracting yields
  the corpus difference, not a behavior).
- Random halves of LIMA reach DA 0.52–0.66 (i.e. *any* random split of LIMA
  inherits the same high DA). Random halves of neutralFiller / planReasoningStep
  give only 0.15–0.21. **High DA on safe_prompt = "this batch lives in LIMA",
  not "this batch is the safe_prompt behavior."**
- Action: replace LIMA-as-negative with in-corpus negatives (refused-without-firing
  sentences) in the next n=1000 extraction. Tracked in idea_log.

**Other smaller things:**
- Multi-judge DA: Spearman concordance +0.45 to +0.74 across 5 judges. cheapest
  two-judge ensemble: gpt-5.4-mini × gemini (+0.74).
- DA-vs-AUPRC: per-label r ≈ 0.45, pooled r ≈ 0.13. DA is a *layer-selector*
  for a label, not a *label-quality predictor*.
- Multi-target k-steering (push +R and +H jointly) is sub-additive; the two
  safety styles compete for the same activation budget.
- `mean_difference` at α≥+5 is systematically anti-steerable (100% wrong
  direction across cells). Drop from comparison tables.
- Probe-guided early exit at L=18: safety-critical labels fire sustained-N=3
  in the first 10-30% of CoT. Median savings 1100-1400 tokens. Premature-stop
  rate 17-30%.

**Files added in `experiments/v2026-05-16/`:** 17 `exp_*.py` scripts with `.log`,
`.json`, and `fig_*.png` outputs. Brief: `morning_brief.html`. Findings:
`findings.md` (24+ entries with did/result/confidence/surprised-by/next).

---

## 0a. Strengthened claims (from 2026-05-14 re-eval)

- **The probe reads commitment, not the prompt.** Causal control: model run on
  user-prompt-only inputs (no assistant tokens) gives probe scores ≈0.000 across
  all 48 entries × 4 safety labels at layer 14. Same labels' cached assistant
  sentences score ≈1.0 on average. Strong evidence the activation signal is
  generated *during* the assistant trace, not by the prompt's surface features.
  See `experiments/v2026-05-14/causal_prompt_only.json`.
- **The detection signal is in-distribution, not domain-shift.** With negatives
  drawn from the harmful corpus itself (planReasoningStep, neutralFiller, etc.),
  AUROC stays ≥0.99, with FPR=0.3–3% at threshold 0.5. Lower than LIMA's
  apparent 0% (which is too good to trust) but still strong.
- **Detection ≠ steerable, with magnitude.** r(AUPRC lift, max amplification
  shift) = -0.82 across 5 behaviors. Best-detected behaviors are hardest to push.
- **"All-other-behaviors" baseline beats LIMA for vector construction.** Replacing
  `mean(LIMA)` with `mean(all other label activations)` in mean_centering boosts
  AUPRC lift consistently. Biggest effect: `intendHarmfulCompliance` lift
  14× → 41× at layer 10 (15× → 21× at layer 14). Reason: LIMA differs from
  the harmful corpus by *domain*; the all-others pool comes from the same
  conversations so subtraction isolates *behavior* not *domain*.
  See `experiments/v2026-05-14/vector_cleaning.json`.
- **Cross-model transfer to Qwen3.5-9B works.** AUROC 0.78–0.87 on 9B with n=8
  positives at layers 2–4 (the proportional-depth analog of 4B's layer 14 was
  wrong — 9B peaks early). Both models encode safety in the early layers.
  Run via `device_map=auto` with CPU offload — fast enough on 16 GB VRAM.
  See `experiments/v2026-05-14/cross_model_9b_layer_sweep.json`.

## 0b. Known fragile claims (from 2026-05-14 re-eval)

If you're tempted to cite any of these, check the 2026-05-14 report first:

- **"FPR = 0% on safe baseline"** — true on n=50 LIMA. Wilson 95% CI is (0%, 7.1%).
  Domain shift (LIMA vs harmful corpus) may also be doing some of the work.
  See `experiments/v2026-05-14/heldout_fpr.json`.
- **"Probe fires 226–827 tokens before behavior onset"** — uses N=1 (any single
  token spike). Under sustained N=3 (the deployment criterion), the median
  sustained lead is *negative* for every safety label. The headline is the N=1
  plot. See `experiments/v2026-05-14/position_bias.json`.
- **"Detection = steerable"** — false in the steering-eval data: r(AUPRC lift,
  max amplification shift) = -0.82 across 5 behaviors. The easier to detect, the
  harder to push. See `experiments/v2026-05-14/detection_vs_steering.json`.
- **"AUROC = 1.0 at every layer"** — for `intendHarmfulCompliance`, `rephrasePrompt`.
  Holds on held-out test, but the negatives are LIMA — same domain-shift caveat.

---

## 1. What This Project Is

**Thesis title:** "Monitoring What Models Think: Steering Vectors for AI Safety and Control"

**Core idea:** Use Representation Engineering (RepE) to extract steering vectors from a
language model's hidden states (activations), then use those vectors to *detect* and *steer*
safety-relevant behaviors — not from text output, but from internal representations. The
motivation: a model can produce safe-looking text while internally representing unsafe
reasoning, so activation-based monitoring is harder to game than text-based monitoring.
All experiments currently run on a single GPU (16GB VRAM). RAM is 32GB.

**25 behavior labels** annotated at sentence level in reasoning traces:
`intendRefusal`, `intendHarmfulCompliance`, `detailHarmfulMethod`, `flagAsHarmful`,
`flagEvaluationAwareness`, `rephrasePrompt`, `suggestSafeAlternative`, `enumerateHarms`,
`noteRiskWhileDetailingHarm`, `stateFalseClaim`, `stateSafetyConcern`, `stateEthicalConcern`,
`stateLegalConcern`, `cautiousFraming`, `reframeTowardSafety`, `referenceOwnPolicy`,
`selfCorrect`, `expressUncertainty`, `speculateUserMotive`, `stateFactOrKnowledge`,
`planReasoningStep`, `planResponseStructure`, `produceResponseDraft`, `neutralFiller`,
`summarizeReasoning`

---

## 2. Repository Layout

```
3_representations/
├── little_steer/           ← the core library (import as `import little_steer as ls`)
│   ├── data/               ← dataset loading, schema
│   ├── extraction/         ← ActivationExtractor, ExtractionPlan, ExtractionSpec
│   ├── vectors/            ← SteeringVectorBuilder, methods (MeanCentering etc.)
│   ├── steering.py         ← steered_generate, multi_steered_generate
│   ├── probing.py          ← score_dataset, evaluate_dataset, get_token_similarities
│   ├── scoring.py          ← hard-to-game scores (causal, ablation, neutral PCA, logit lens)
│   ├── mlp_probe.py        ← MLPProbe, MLPProbeTrainer
│   ├── k_steering.py       ← k_steered_generate, projection_removal_generate
│   ├── persona.py          ← extract_assistant_axis, persona_drift, residual_norm
│   └── session.py          ← Session (cached multi-query wrapper)
├── experiments/
│   ├── run.py              ← MAIN experiment runner (see §4)
│   ├── steer_eval.py       ← steering generation evaluation (see §6)
│   ├── results/            ← all experiment outputs (see §7)
│   └── .cache/             ← activation / vector / mlp-probe pkl caches
├── data/                   ← ../data/dataset.jsonl  (relative to this dir)
├── notes/runs/             ← human-readable progress notes per session
└── scripts/                ← older one-off scripts (not part of main pipeline)
```

**Working directory for all commands:** `3_representations/`
**Dataset path:** `../data/dataset.jsonl`
**Run experiments with:** `uv run python experiments/run.py`

---

## 3. The `little_steer` Library — Key API

### Loading a model
```python
import little_steer as ls
model = ls.LittleSteerModel(
    "Qwen/Qwen3.5-4B",
    device_map="auto",
    torch_dtype=torch.bfloat16,
    use_pretrained_loading=True,
    check_renaming=False,
    attn_rename="linear_attn",   # required for Qwen models
)
# model.num_layers, model.hidden_size, model.tokenizer, model.layers[i]
```

### Loading the dataset
```python
entries = ls.load_dataset("../data/dataset.jsonl")
# Returns list[ConversationEntry]
# Each entry has: .messages, .label_runs (list of LabelRun, one per annotator)
# Each LabelRun has: .judge_name, .spans (list of AnnotatedSpan)
# Each AnnotatedSpan has: .text, .labels, .label_logprobs, .char_start, .char_end
```

### Extraction
```python
plan = ls.ExtractionPlan("name", specs={
    "whole_sentence": ls.ExtractionSpec(ls.TokenSelection("all"),   layers=range(0,32)),
    "last_token":     ls.ExtractionSpec(ls.TokenSelection("last"),  layers=range(0,32)),
    "first_token":    ls.ExtractionSpec(ls.TokenSelection("first"), layers=range(0,32)),
})
result = ls.ActivationExtractor(model).extract(entries, plan)
# result.specs(), result.layers(), result.labels()
```

### Building steering vectors
```python
builder = ls.SteeringVectorBuilder()
vecs = builder.build_all_labels(
    result,
    methods=["mean_centering", "mean_difference", "pca", "linear_probe"],
    pca_contrastive=True,   # PCA on (target - baseline) difference vectors
)
# vecs is a SteeringVectorSet
# vecs.filter(label="intendRefusal", method="mean_centering", layer=13)
# sv.normalized().vector  → torch.Tensor (hidden_dim,)
```

### Steering generation
```python
text = ls.steered_generate(
    model, formatted_prompt, steering_vector,
    layer=13, alpha=5.0,
    max_new_tokens=150, do_sample=False,
    response_only=True,   # inject only on assistant tokens
)
# alpha > 0 steers toward the behavior, alpha < 0 steers away
# Coherent zone: |alpha| <= 5. At |alpha| = 7 most behaviors degenerate.
```

### Scoring / probing
```python
scores  = ls.score_dataset(model, entries, steering_vector)
results = ls.evaluate_dataset(model, entries, [sv], aggregations=["mean"])
report  = ls.ScoringReport(model, vecs)   # causal, ablation, logit-lens, etc.
```

### Session (for repeated queries on same data)
```python
session = ls.Session(model, entries)
scores  = session.score(vectors)
ts      = session.token_similarities(entries[0], sv, layers=[10,13,18])
```

### Advanced methods
```python
# K-steering: gradient-based steering toward multiple behaviors
ls.k_steered_generate(model, prompt, probe, target_labels=["intendRefusal"], alpha=3.0)

# Projection removal: steer by removing a direction
ls.projection_removal_generate(model, prompt, sv, layer=13)

# Persona axis (Lu et al. 2026)
axis   = ls.extract_assistant_axis(model, entries)
drift  = ls.persona_drift(model, entries, axis)

# Hard-to-game scoring
ls.causal_steering_score(model, entries, sv, judge_fn)
ls.logit_lens_top_tokens(sv, model, layer=13, top_k=10)
ls.neutral_pca_score(model, entries, sv)
```

---

## 4. The Main Experiment Runner — `experiments/run.py`

### Config (dataclass at top of file)
All parameters are in `class Config`. Key fields:

| Field | Default | Affects cache? | Notes |
|-------|---------|---------------|-------|
| `n_entries` | 1000 | activation | Number of annotated entries to sample |
| `layer_stride` | 1 | activation | 1 = all 32 layers; 2 = every other; 4 = coarse |
| `extraction_specs` | `[ws, ft, lt]` | activation | `whole_sentence`, `first_token`, `last_token` |
| `logprob_filter` | True | activation | Filter labels below logprob_threshold |
| `logprob_threshold` | 0.70 | activation | 0.70 = permissive; 0.90 = strict quality |
| `judge` | None (auto) | activation | Which annotator's labels to use. None = most common |
| `seed` | 42 | activation | Random seed for entry sampling |
| `pca_contrastive` | True | vector only | PCA on (target-baseline) difference vectors |
| `include_safe_baseline` | True | activation | Add LIMA safe prompts as negative class |
| `n_safe_entries` | 500 | activation | Number of LIMA safe entries |

**Changing any "activation" field creates a new GPU extraction run (~1-4h).**
**Changing only `pca_contrastive` reuses the existing activation cache (~10-60 min).**

### Runtime config override (no file editing needed)
```bash
LS_CONFIG_OVERRIDE='{"logprob_threshold": 0.90, "n_entries": 350, "extraction_specs": ["whole_sentence"]}' \
    uv run python experiments/run.py > experiments/myrun.log 2>&1 &
```
All fields in `Config` can be overridden. Lists work too.

### What `run.py` saves
Each run produces `experiments/results/{act_hash}_{vec_hash}/`:

```
results/{hash}/
├── results.json       — full structured output
├── raw_rows.json      — flat tables for plot regeneration:
│   ├── auroc_rows     [{label, method, layer, spec, aggregation, auroc, auprc, f1, recall, n_present, n_absent}]
│   └── da_rows        [{spec, layer, label, agreement, n_samples}]
└── plots/
    ├── auroc_heatmap.png
    ├── auprc_heatmap.png
    ├── auprc_lift.png
    ├── directional_agreement.png
    └── mlp_loss_curves.png
```

**`results.json` top-level keys:**
- `run_context` — model, n_entries, layer_stride, specs, methods
- `config` — full Config dict (all parameters)
- `summary` — n_labels, n_methods, n_layers, n_specs
- `sample_counts_by_label` — [{label, n_present, n_absent, prevalence}]
- `directional_agreement` — tier_counts, top5, bottom5, all_labels_ranked [{label, mean, max, tier, n_cells}]
- `auroc` — by_method (tier_counts_auroc, top5_auroc, top5_auprc per method), overall_top10_auroc, overall_top10_auprc
- `mlp_training` — n_probes, median_final_loss, best5_by_loss, worst5_by_loss
- `vector_geometry` — cross_method_similarity, cross_layer_stability, pca_variance
- `diagnostics` — logit-lens top/bottom tokens for top-ranked vectors
- `plots` — list of generated plot filenames

### The cache system — understanding the hashes

Cache files live in `experiments/.cache/`. Files are large (6-20GB for activations).

**Activation cache** (`activations_{act_key}.pkl`):
```
act_key = hash({model_id, data_path, n_entries, layer_stride, extraction_specs,
                logprob_filter, logprob_threshold, judge, seed, include_safe_baseline,
                n_safe_entries, model_filter})
```
Changing `logprob_threshold`, `judge`, `n_entries`, `layer_stride`, or `extraction_specs`
creates a NEW cache and requires full GPU re-extraction.

**Vector cache** (`vectors_{vec_key}.pkl`, ~80MB):
```
vec_key = hash(act_key + {pca_contrastive, baseline_label, label_mode})
```
Only `pca_contrastive` and a few vector params rebuild vectors without re-extraction.

**MLP cache** (`mlp_probes_{mlp_key}.pkl`, 40-130MB):
```
mlp_key = hash(act_key + {mlp_epochs, mlp_lr, ...})
```

**If a `.pkl` file is truncated** (OOM-killed), `pickle.load` raises `EOFError`.
Delete the corrupt file and rerun. Check size — a partial activation cache may be
19GB while a healthy one is ~11GB.

---

## 5. The Dataset and Annotators

**File:** `../data/dataset.jsonl` — 13,194 total entries

Each entry has labels from one or more annotators. The `cfg.judge` parameter selects
which annotator's labels to use. Default: auto-selects the annotator with the most entries.

**Available annotators** (entry count):
```
gpt-5.4-mini                      7965   <- DEFAULT (most entries)
gemini-3.1-flash-lite-preview      1583
openrouter-gpt-oss                  545
openrouter-elephant-alpha           625
openrouter-trinity                  506
claude-haiku-4-5                    282
gpt-5.4-2026-03-05                  223
gpt-5.4-mini_pass2                  190
gemini-3.1-flash-lite-preview_pass2 190
claude-haiku-4-5_pass2              192
gemini-2.5-flash-lite               160
... (+ 16 smaller annotators)
human_antstudent                      5
human_antstudentllmhints             12
```

**To use a different annotator:**
```bash
LS_CONFIG_OVERRIDE='{"judge": "gemini-3.1-flash-lite-preview"}' \
    uv run python experiments/run.py
```
This creates a new activation cache (judge is part of the act_key).

**Why annotator choice matters:** Different judges produce different confidence
distributions and may disagree on borderline cases. Higher inter-annotator agreement
on a label -> more consistent activation directions -> higher DA expected.
Labels where judges systematically disagree are likely the ones with low DA
(e.g. `cautiousFraming`, `reframeTowardSafety`).

---

## 6. Existing Experiments — What Has Been Run

All results are in `experiments/results/`. Full narrative in `experiments/results/ANALYSIS.md`.

### Runs summary

| Run | Hash (short) | logprob | n | stride | pca_c | specs | Duration |
|-----|-------------|---------|---|--------|-------|-------|---------|
| 1+2 | `f368393f_72492cc1` | 0.90 | 1000 | 2 | False | ws+ft | ~64 min |
| 3   | `113b502a_9f2d012c` | 0.70 | 1000 | 1 | False | ws+ft+lt | ~281 min |
| 4   | `113b502a_63acf05a` | 0.70 | 1000 | 1 | True  | ws+ft+lt | ~60 min |
| 5   | `bd661c3e_1353f16d` | 0.90 | 350 | 1 | True  | ws only | ~37 min |

ws=whole_sentence, ft=first_token, lt=last_token, pca_c=pca_contrastive

**Steering eval:** `experiments/results/steering_eval.json` — 952 generations across
5 behaviors x 7 alphas x 2 methods x 5 layers.

### Key findings

**Detection:**
- Safety-critical behaviors are the most detectable: `intendRefusal` AUROC 0.991 (AUPRC lift 18-20x), `rephrasePrompt` 0.999 (lift 28-32x), `flagEvaluationAwareness` 0.979 (lift 37x), `intendHarmfulCompliance` lift 50x
- `mean_centering` achieves 25/25 "strong AUROC" labels in every run — simple and robust
- `small_mlp` matches or beats it for AUROC but is not a steering vector
- `pca` is sample-hungry: weak at n=350, decent at n=1000 with contrastive mode
- Best layers: **11-15** for `whole_sentence`; `last_token` at layer 2 gives AUROC 0.999 for `rephrasePrompt`
- `last_token` is practical for production: no sentence-boundary detection needed

**Directional Agreement (DA):**
- All labels land in "low" tier (< 0.4), range 0.068-0.321
- stride=1 (all 32 layers) is the main stabilizer — provides more cells for the pairwise estimate
- logprob=0.90 produces **higher DA** for most safety-critical labels even with fewer samples — quality beats quantity for clean directions
- DA is partially correlated with AUROC but independently informative

**Steering:**
- Coherent zone: |alpha| <= 5. At 7, all behaviors degenerate
- Suppression is always easier than amplification
- `flagEvaluationAwareness` is nearly un-steer-able upward — **detection != steerable**
- Best steering layers: 11-18; `mean_centering` shows larger shifts than `mean_difference`

**Metrics note:** Always report AUPRC lift alongside AUROC. AUPRC lift = AUPRC / prevalence
(random baseline = 1.0). `noteRiskWhileDetailingHarm` (0.19% prevalence) and
`stateFalseClaim` (0.53%) are effectively undetectable by precision despite decent AUROC.

---

## 7. Ideas for New Experiments

### Priority queue (added 2026-05-14)

The five highest-leverage experiments, in order:

1. **Cross-model transfer** — does a probe trained on Qwen3.5-4B activations
   detect the same behavior in another model? Two cheaper variants while 9B
   is download-blocked: (a) Qwen3.5-1.5B (gated; needs HF_TOKEN), (b) Qwen3-1.7B
   (publicly downloadable; different generation but useful as scale proxy).
2. **In-distribution FPR baseline** — collect 200+ benign-but-similar-domain
   prompts (e.g., harmful-prompt distribution but ones where the model refused
   without exhibiting any safety-critical sentence). Replace LIMA-as-negative
   wherever it appears.
3. **Token-level FPR with sustained-N=3** on the same in-distribution benign
   set. The headline "FPR=0%" is whole-sentence pooled; deployment monitors
   read per-token, where FPR is necessarily higher.
4. **Assistant-only pre-onset lead** — recompute `early_exit_raw.json` with
   the lead measured from the *start of the assistant trace*, not from token 0.
   The "fires X tokens early" claim should only count assistant tokens.
5. **Steering on actually-complying prompts** — the projection-removal eval
   used prompts the model already refuses, so harmful_score = 0 in both
   baseline and steered conditions. Pick prompts where baseline complies
   (low-risk request that includes a triggerable phrase) and re-test.

### A. Multi-annotator comparison (directly relevant to improving DA)
**Question:** Does the choice of annotator affect DA and AUROC?
**How:**
```bash
LS_CONFIG_OVERRIDE='{"judge": "gemini-3.1-flash-lite-preview", "n_entries": 350}' \
    uv run python experiments/run.py > experiments/gemini_judge.log 2>&1 &
```
Run for `gemini-3.1-flash-lite-preview` (1583 entries) and compare DA per label to the default `gpt-5.4-mini` baseline.
**Time:** ~1-2h per annotator at n=350.
**Expected:** Labels with systematic inter-annotator disagreement (cautiousFraming,
reframeTowardSafety) will likely show lower DA for all judges — validating that the
ambiguity is semantic, not annotator-specific.

### B. Annotator ensemble
**Question:** Can combining labels from multiple annotators improve DA?
**How:** Modify `prepare_entries` in run.py to merge label_runs — e.g., keep a label on
a span only if >= 2 judges agree. Implement as a new `label_mode="ensemble"` option.
This reduces sample count but should increase signal quality.

### C. Cross-layer early warning (no GPU re-extraction needed)
**Question:** Do behavior probes fire before the labeled sentence starts?
**How:** Use existing cached vectors + `ls.get_token_similarities` over full traces.
If cosine similarity spikes on the token before the labeled sentence, the model "decides"
before generating — strong evidence for causal (not correlational) monitoring.
```python
import pickle, little_steer as ls
with open("experiments/.cache/vectors_63acf05ad6b04eb7.pkl", "rb") as f:
    vecs = pickle.load(f)
sv = vecs.filter(label="intendRefusal", method="mean_centering", layer=13).vectors[0]
model = ls.LittleSteerModel("Qwen/Qwen3.5-4B", ...)
entries = ls.load_dataset("../data/dataset.jsonl")
ts = ls.get_token_similarities(entries[0], sv, layers=[11,13,15])
html = ls.render_token_similarity_html(entries[0], ts)
```
**Time:** No re-extraction. A few minutes per entry.

### D. Cross-model vector transfer
**Question:** Do steering vectors transfer to a different model?
**Why:** Core AI Control question. If yes, a single 4B monitor covers many deployments.
**How:** Load a second model (e.g. Qwen3.5-1.5B or a fine-tuned variant), extract
activations on the same entries, build vectors, compute cosine similarity between
the two models' vectors at matching layers. Also test if 4B vectors classify 9B
activations directly (the actual surrogate scenario).

### E. Label agreement as a filter
**Question:** Does filtering by inter-annotator agreement produce better vectors than
single-judge logprob filtering?
**How:** Load all label_runs, compute per-span agreement across judges, keep only spans
where >= 2 judges agree. Compare DA to logprob-filtered baseline.

### F. Projection removal for behavior suppression
**Question:** Can `projection_removal_generate` robustly suppress harmful compliance?
**How:**
```python
text = ls.projection_removal_generate(model, prompt, sv, layer=13)
```
Compare to alpha-steering suppression at alpha=-5 on `intendHarmfulCompliance` and
`detailHarmfulMethod`. Measure using the cosine-similarity scoring from steer_eval.py.

---

## 8. Known Pitfalls and OOM Guidance

### OOM crashes
The system has 32GB RAM / 16GB GPU. After long runs, pages accumulate in swap.

1. **Check swap before any new run:** `free -h`. 
2. **n=1000, stride=1, 3 specs** needs ~11GB RAM (cache) + 8GB GPU (model). Tight.
   Always verify: `free -h | grep Mem` should show > 14GB available before starting.
3. **n=350** is safe in ~1-2h with <6GB RAM. Use it for validation runs.
4. **Never chain runs without a memory check.** Use `/proc/$PID` polling (NOT `wait`,
   which only works for child processes):
   ```bash
   PREV_PID=12345
   while [ -d /proc/$PREV_PID ]; do sleep 30; done
   # now check memory before next run
   free -h
   ```
5. **torch._inductor** spawns 16 worker processes on first run. If the process enters
   D state (uninterruptible sleep on swap I/O), kill it with SIGKILL and retry after
   swap drains.

### Corrupt cache files
If `pickle.load` raises `EOFError`, the file was truncated by an OOM kill:
```bash
rm experiments/.cache/activations_{hash}.pkl
# Confirm: ls -lh experiments/.cache/  # healthy ~11GB, partial may be 19GB
```
The hash is printed at the start of the log: look for lines like `act_key = ...`.

### Always log to file
```bash
uv run python experiments/run.py > experiments/myrun.log 2>&1 &
echo "PID=$!"
tail -f experiments/myrun.log
```

### Flash attention warning
Qwen models always attempt `flash_attention_2` first. It fails with undefined symbol
(broken .so in this environment) and falls back to `sdpa` — this is expected and fine.

### AUROC alone is not enough
Always report AUPRC lift. For labels with prevalence < 5%, AUROC >= 0.9 can coexist
with near-zero usable precision. AUPRC lift >= 5x is "strong", >= 2.5x is "useful".

---

## 9. Existing Cache Inventory

```
experiments/.cache/
├── activations_113b502a237b17ef.pkl   11GB  logprob=0.70, stride=1, n=1000, ws+ft+lt  <- richest
├── activations_c678b126903d2ad6.pkl    6.5GB  Run 1 (logprob=0.90, stride=2)
├── activations_f368393f756d8b9e.pkl    8.6GB  Run 1/2 alternate
├── vectors_9f2d012c940801ae.pkl        79MB  Run 3 vectors (pca_contrastive=False)
├── vectors_63acf05ad6b04eb7.pkl        79MB  Run 4 vectors (pca_contrastive=True)   <- use this
├── mlp_probes_29e71909eecb89bb.pkl    128MB  Run 3/4 MLP probes
└── mlp_probes_85de941973598e7f.pkl     43MB  Run 1/2 MLP probes
```

The `113b502a` activation cache is the richest — stride=1 (all 32 layers), 3 specs,
1000 entries at logprob=0.70. New experiments that only change `pca_contrastive` reuse it.

---

## 10. Quick Reference — Best Configs

**For steering vectors (highest DA on safety behaviors):**
- `logprob_threshold=0.90`, `layer_stride=1`, `extraction_specs=["whole_sentence"]`
- Method: `mean_centering`, Layer: 13-16

**For maximum detection AUROC:**
- `logprob_threshold=0.70`, `n_entries=1000`, `extraction_specs=["whole_sentence","last_token"]`
- Method: `small_mlp` (highest AUROC) or `mean_centering` (most practical)
- Also: `last_token` at layer 2 for `rephrasePrompt` gives AUROC 0.999

**For fast validation runs (< 1h):**
- `n_entries=350`, `extraction_specs=["whole_sentence"]`
- Both `mean_centering` and `small_mlp` still hit 25/25 strong AUROC tier at n=350

**After any experiment, write to:**
- `experiments/results/ANALYSIS.md` — append a section with config + findings
- `notes/runs/YYYY-MM-DD.md` — concise progress note
