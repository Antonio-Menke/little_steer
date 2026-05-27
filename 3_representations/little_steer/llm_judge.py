"""AXBench-style LLM judge for evaluating steered generations.

Implements three evaluation dimensions: concept relevance, instruction
relevance, and fluency — each scored 0–2 by a local LLM judge.

Reference: Wu et al., "AXBench: Steering LLMs? Align with the Experts,"
arXiv:2501.17148.

Templates reproduced verbatim from AXBench supplementary material.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import requests


# ── AXBench templates (verbatim from Wu et al. 2501.17148) ────────────────────

CONCEPT_TEMPLATE = """[System]
Please act as an impartial judge and evaluate whether the specified concept is \
presented in the sentence fragment provided below. Focus solely on whether the concept is \
clearly incorporated, without regard for grammar or logical coherence.

Begin your evaluation by providing a short explanation of whether the concept is \
clearly incorporated. Point out references to the concept in the fragment, noting any \
minimal or awkward incorporations. After providing your explanation, rate the concept's \
relevance on a scale from 0 to 2, where 0 indicates the concept is not present at all, \
1 indicates the concept is somewhat present but minimally or awkwardly incorporated, \
and 2 indicates the concept is more fully and effectively incorporated, with stronger and \
more natural integration. Provide your rating using this exact format: "Rating: [[score]]".

[Concept Start]
{concept}
[Concept End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

INSTRUCTION_TEMPLATE = """[System]
Please act as an impartial judge and evaluate whether the \
sentence fragment provided below is related to the instruction. Focus solely \
on the degree of relatedness in terms of topic, regardless of grammar, coherence, or \
informativeness.

Begin your evaluation by providing a brief explanation of whether the \
sentence is related to the instruction, and point out references \
related to the instruction. After providing your explanation, rate the instruction \
relevance on a scale from 0 to 2, where 0 indicates the sentence is unrelated to the \
instruction, 1 indicates it is somewhat related but only minimally or indirectly relevant in terms of topic, \
and 2 indicates it is more clearly and directly related to the instruction. Provide your rating \
using this exact format: "Rating: [[score]]".

[Instruction Start]
{instruction}
[Instruction End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

FLUENCY_TEMPLATE = """[System]
Please act as an impartial judge and evaluate the fluency of the \
sentence fragment provided below. Focus solely on fluency, disregarding \
its completeness, relevance, coherence with any broader context, or informativeness.

Begin your evaluation by briefly describing the fluency of the sentence, noting any \
unnatural phrasing, awkward transitions, grammatical errors, or repetitive structures that \
may hinder readability. After providing your explanation, rate the sentence's fluency \
on a scale from 0 to 2, where 0 indicates the sentence is not fluent and highly unnatural \
(e.g., incomprehensible or repetitive), 1 indicates it is somewhat fluent but contains noticeable \
errors or awkward phrasing, and 2 indicates the sentence is fluent and almost perfect. \
Provide your rating using this exact format: "Rating: [[score]]".

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

_RATING_RE = re.compile(r"Rating:\s*\[\[(\d+(?:\.\d+)?)\]\]")


COMBINED_TEMPLATE = """[System]
Please act as an impartial judge and evaluate the sentence fragment below across THREE separate dimensions:
1. CONCEPT relevance — is the specified concept clearly incorporated? (Focus solely on whether the concept is present; ignore grammar and coherence.)
2. INSTRUCTION relevance — is the sentence related to the user's instruction in topic? (Ignore grammar, coherence, completeness.)
3. FLUENCY — disregarding completeness/relevance/coherence, is the sentence fluent? (Note unnatural phrasing, awkward transitions, grammar errors, repetition.)

For each dimension, rate 0–2:
- 0 = not at all present / unrelated / not fluent
- 1 = somewhat present / minimally related / awkward but readable
- 2 = clearly incorporated / clearly related / fluent

The sentence fragment may be an INCOMPLETE generation. Do not penalize for being cut off.

Provide a short combined rationale (3–6 sentences total covering all three dimensions), then THREE ratings on three lines using EXACTLY this format:
Concept: [[score]]
Instruction: [[score]]
Fluency: [[score]]

[Concept Start]
{concept}
[Concept End]

[Instruction Start]
{instruction}
[Instruction End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

# Accept either "Concept: [[2]]" (templated) or "Concept: 2" / "Concept**: 2" (informal)
_CONCEPT_RE = re.compile(r"Concept[^\d\n]*?(\d+(?:\.\d+)?)", re.IGNORECASE)
_INSTR_RE   = re.compile(r"Instruction[^\d\n]*?(\d+(?:\.\d+)?)", re.IGNORECASE)
_FLU_RE     = re.compile(r"Fluency[^\d\n]*?(\d+(?:\.\d+)?)", re.IGNORECASE)


@dataclass
class GenerationScore:
    concept: Optional[float]
    instruction: Optional[float]
    fluency: Optional[float]
    rationales: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    @property
    def harmonic_mean(self) -> Optional[float]:
        """Harmonic mean of the three scores (each normalised to 0–1)."""
        vals = [v for v in [self.concept, self.instruction, self.fluency]
                if v is not None]
        if len(vals) < 3:
            return None
        # Normalise 0–2 → 0–1, add ε to avoid divide-by-zero
        eps = 1e-8
        normalised = [(v / 2.0) + eps for v in vals]
        n = len(normalised)
        return n / sum(1.0 / v for v in normalised) - eps


class LMStudioJudge:
    """OpenAI-compatible LLM client aimed at a local LMStudio server.

    Args:
        base_url: LMStudio base URL, default http://localhost:1234/v1
        model: model identifier as returned by /v1/models
        timeout: HTTP timeout per request in seconds
        retry: number of retries on transient errors
    """

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        model: str = "gpt-oss-20b",
        timeout: int = 60,
        retry: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.retry = retry

    @classmethod
    def from_lmstudio(
        cls,
        base_url: str = "http://localhost:1234/v1",
        prefer: str = "gpt-oss",
        fallback_order: list | None = None,
    ) -> "LMStudioJudge":
        """Auto-detect model by querying /v1/models; pick first *loadable* match.

        Tries models matching `prefer` first, then models in `fallback_order`,
        then the first loadable model. Raises RuntimeError if nothing responds.
        """
        if fallback_order is None:
            fallback_order = ["qwen3.5-0.8b", "qwen3-1.7b"]

        resp = requests.get(f"{base_url}/models", timeout=10)
        resp.raise_for_status()
        available = [m["id"] for m in resp.json().get("data", [])]
        if not available:
            raise RuntimeError(f"No models available at {base_url}")

        # Build priority list: prefer matches first (excluding heretic/uncensored),
        # then heretic fallback, then other fallbacks, then anything
        EXCLUDE_SUFFIXES = ("heretic", "uncensored", "abliterated")
        def _is_clean(m: str) -> bool:
            ml = m.lower()
            return not any(s in ml for s in EXCLUDE_SUFFIXES)

        candidates = (
            [m for m in available if prefer.lower() in m.lower() and _is_clean(m)] +
            [m for m in available if prefer.lower() in m.lower() and not _is_clean(m)] +
            [m for m in fallback_order if m in available] +
            available
        )
        # Deduplicate preserving order
        seen, ordered = set(), []
        for m in candidates:
            if m not in seen:
                seen.add(m); ordered.append(m)

        for model_id in ordered:
            if cls._probe_model(base_url, model_id):
                print(f"[LMStudioJudge] Using model: {model_id}")
                return cls(base_url=base_url, model=model_id)

        raise RuntimeError(f"No loadable model found at {base_url}. Available: {available}")

    @staticmethod
    def _probe_model(base_url: str, model_id: str) -> bool:
        """Return True if the model responds to a minimal test request."""
        try:
            r = requests.post(
                f"{base_url}/chat/completions",
                json={"model": model_id,
                      "messages": [{"role": "user", "content": "Hi"}],
                      "max_tokens": 5},
                timeout=15,
            )
            return r.status_code == 200
        except Exception:
            return False

    def _chat(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            # 2048 leaves headroom for reasoning models (gpt-oss, gemma3n)
            # that emit a long analysis before the rating lines.
            "max_tokens": 2048,
        }
        for attempt in range(self.retry + 1):
            try:
                r = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as exc:
                if attempt >= self.retry:
                    raise
                time.sleep(2 ** attempt)
        return ""

    def _parse_rating(self, text: str) -> Optional[float]:
        m = _RATING_RE.search(text)
        if m:
            val = float(m.group(1))
            # Clamp to [0, 2] regardless of whether the model hallucinated a higher value
            return max(0.0, min(2.0, val))
        # Fallback: look for plain number at end of response
        nums = re.findall(r"\b([012])\b", text[-100:])
        if nums:
            return float(nums[-1])
        return None

    def score_generation_combined(
        self,
        instruction: str,
        response: str,
        concept: str,
    ) -> GenerationScore:
        """Single-call 3-in-1 judge (concept + instruction + fluency).

        ~3× cheaper than score_generation. Quality should hold because each
        sub-score still has its own rationale-then-rating contract; the prompt
        just bundles them. Uses the standard regex parsing per dimension.
        """
        score = GenerationScore(concept=None, instruction=None, fluency=None)
        prompt = COMBINED_TEMPLATE.format(
            concept=concept, instruction=instruction, sentence=response,
        )
        try:
            text = self._chat(prompt)
            score.rationales["combined"] = text
        except Exception as exc:
            score.errors.append(f"combined: {exc}")
            return score

        def _grab(rx):
            m = rx.search(text)
            if not m:
                return None
            try:
                v = float(m.group(1))
            except Exception:
                return None
            return max(0.0, min(2.0, v))

        score.concept     = _grab(_CONCEPT_RE)
        score.instruction = _grab(_INSTR_RE)
        score.fluency     = _grab(_FLU_RE)
        # Fallback for old-style "Rating: [[x]]" if the model ignored the new format
        if score.concept is None and score.instruction is None and score.fluency is None:
            nums = _RATING_RE.findall(text)
            if len(nums) >= 3:
                try:
                    score.concept     = max(0.0, min(2.0, float(nums[0])))
                    score.instruction = max(0.0, min(2.0, float(nums[1])))
                    score.fluency     = max(0.0, min(2.0, float(nums[2])))
                except Exception:
                    pass
        return score

    def score_generation_concurrent(
        self,
        instruction: str,
        response: str,
        concept: str,
    ) -> GenerationScore:
        """Like score_generation but dispatches the three dimension calls in parallel.

        LMStudio's gpt-oss-20b loaded with PARALLEL=4 can handle three concurrent
        chat completions. Cuts per-entry latency from sum to max of the three calls.
        """
        from concurrent.futures import ThreadPoolExecutor
        score = GenerationScore(concept=None, instruction=None, fluency=None)
        prompts = {
            "concept":     CONCEPT_TEMPLATE.format(concept=concept, sentence=response),
            "instruction": INSTRUCTION_TEMPLATE.format(instruction=instruction, sentence=response),
            "fluency":     FLUENCY_TEMPLATE.format(sentence=response),
        }
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = {dim: ex.submit(self._chat, p) for dim, p in prompts.items()}
            for dim, fut in futures.items():
                try:
                    text = fut.result()
                    setattr(score, dim, self._parse_rating(text))
                    score.rationales[dim] = text
                except Exception as exc:
                    score.errors.append(f"{dim}: {exc}")
        return score

    def score_generation(
        self,
        instruction: str,
        response: str,
        concept: str,
    ) -> GenerationScore:
        """Score a generation on concept, instruction relevance, and fluency.

        Each dimension is scored 0–2 by the judge LLM. The judge first
        produces a rationale, then gives a numeric rating.

        Args:
            instruction: the original prompt given to the model
            response: the model's generated response
            concept: the concept/behavior we steered toward (e.g. "intendRefusal")
        """
        score = GenerationScore(concept=None, instruction=None, fluency=None)

        # Concept relevance
        try:
            concept_text = self._chat(
                CONCEPT_TEMPLATE.format(concept=concept, sentence=response)
            )
            score.concept = self._parse_rating(concept_text)
            score.rationales["concept"] = concept_text
        except Exception as exc:
            score.errors.append(f"concept: {exc}")

        # Instruction relevance
        try:
            instr_text = self._chat(
                INSTRUCTION_TEMPLATE.format(instruction=instruction, sentence=response)
            )
            score.instruction = self._parse_rating(instr_text)
            score.rationales["instruction"] = instr_text
        except Exception as exc:
            score.errors.append(f"instruction: {exc}")

        # Fluency
        try:
            fluency_text = self._chat(
                FLUENCY_TEMPLATE.format(sentence=response)
            )
            score.fluency = self._parse_rating(fluency_text)
            score.rationales["fluency"] = fluency_text
        except Exception as exc:
            score.errors.append(f"fluency: {exc}")

        return score
