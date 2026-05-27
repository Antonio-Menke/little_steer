"""Lightweight hook-based activation extraction for arbitrary HF models.

Why this exists: ``little_steer.ActivationExtractor`` (the main library
extractor) wraps everything in ``LittleSteerModel`` + nnsight, which is the
right tool for the labelled-corpus run but is heavier than needed for
exploratory cross-model probing. The overnight scripts under
``experiments/v2026-05-{16,18,19,20}/`` reinvented the same forward-hook
extractor 17 times. This module is that extractor, once.

Design constraints (learned from AGENTS.md §8 and the v2026-05-19 lessons):

* ``output_hidden_states=True`` OOMs on 9B VLM and 26B models — we only
  capture the requested layer's output via a forward hook.
* ``model.to("cpu")`` crashes on ``device_map="auto"`` models — cleanup is
  ``del`` + ``gc.collect()`` + ``cuda.empty_cache()``.
* 4-bit quantisation occasionally fails for new architectures — we fall back
  to BF16 with a warning.
* The transformer block path differs by architecture — we search the common
  attribute chains and surface a clear error if nothing matches.
"""
from __future__ import annotations

import contextlib
import gc
import warnings
from dataclasses import dataclass
from typing import Iterable, Optional

import torch


_LAYER_ATTR_PATHS: tuple[str, ...] = (
    "model.layers",                 # Llama, Qwen, Mistral
    "model.model.layers",           # Quantized Llama wrappers
    "language_model.model.layers",  # VLMs (Qwen-VL etc.)
    "transformer.h",                # GPT-2 family
    "model.blocks",                 # Some Gemma variants
    "gpt_neox.layers",
    "transformer.layers",
)


def _resolve_layer_module(hf_model, layer: int):
    """Return the transformer block at ``layer`` across common architectures."""
    for path in _LAYER_ATTR_PATHS:
        m = hf_model
        try:
            for part in path.split("."):
                m = getattr(m, part)
            return m[layer]
        except (AttributeError, IndexError, TypeError):
            continue
    raise RuntimeError(
        f"Could not locate layer {layer} in model. Tried: "
        + ", ".join(_LAYER_ATTR_PATHS)
    )


def _model_geometry(hf_model) -> tuple[int, int]:
    """Best-effort ``(num_layers, hidden_size)`` extraction."""
    cfg = hf_model.config
    tc = getattr(cfg, "text_config", cfg)
    n_layers = int(
        getattr(tc, "num_hidden_layers", None)
        or getattr(cfg, "num_hidden_layers", 0)
        or 0
    )
    hidden = int(
        getattr(tc, "hidden_size", None)
        or getattr(cfg, "hidden_size", 0)
        or 0
    )
    return n_layers, hidden


def _gpu_free_gb() -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.mem_get_info()[0] / 1e9


# ── Extractor ────────────────────────────────────────────────────────────────

@dataclass
class HFExtractor:
    """Hook-based mean-pooled activation extractor.

    Hold this only inside the :func:`quantized_model` context manager so the
    model lifecycle (load → use → free) is explicit.
    """

    hf_model: object
    tokenizer: object
    device: str
    num_layers: int
    hidden_size: int

    def layer_module(self, layer: int):
        return _resolve_layer_module(self.hf_model, layer)

    @torch.no_grad()
    def mean_pooled(
        self,
        texts: list[str],
        layer: int,
        *,
        batch_size: int = 4,
        max_length: int = 256,
    ) -> torch.Tensor:
        """Return ``[N, D]`` mean-pooled (over attention mask) activations.

        Only the requested layer's output is materialised on host RAM at any
        moment — safe for 9B+ models on 16 GB GPU.
        """
        if not texts:
            return torch.zeros(0, max(self.hidden_size, 1))

        layer_module = self.layer_module(layer)
        captured: list[torch.Tensor] = []

        class _StopForward(Exception):
            """Raised inside the hook to skip everything after the target layer.

            Saves GPU memory on big models (e.g. DeepSeek's lm_head allocates
            ~1 GB for logits; we don't need them).
            """

        def _hook(_module, _inp, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            captured.append(hidden.detach().to(torch.float32).cpu())
            raise _StopForward

        handle = layer_module.register_forward_hook(_hook)
        out: list[torch.Tensor] = []
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = self.tokenizer(
                    batch, return_tensors="pt", padding=True,
                    truncation=True, max_length=max_length,
                ).to(self.device)
                captured.clear()
                try:
                    self.hf_model(**enc)
                except _StopForward:
                    pass    # expected — we captured what we needed
                if not captured:
                    continue
                hidden = captured[0]                              # [B, T, D]
                mask = enc["attention_mask"].cpu().unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                out.append(pooled)
        finally:
            handle.remove()

        return torch.cat(out, 0) if out else torch.zeros(0, self.hidden_size)


# ── Lifecycle ────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def quantized_model(
    hf_id: str,
    *,
    dtype: str = "4bit",
    trust_remote_code: bool = True,
    quiet: bool = False,
):
    """Load an HF model, yield an :class:`HFExtractor`, free GPU on exit.

    Parameters
    ----------
    hf_id : str
        HuggingFace model id (e.g. ``"deepseek-ai/DeepSeek-R1-Distill-Llama-8B"``).
    dtype : {"4bit", "8bit", "bf16", "fp16"}, default ``"4bit"``
        Preferred load precision.  ``"8bit"`` uses BitsAndBytes INT8 (halves
        VRAM vs fp16, better quality than 4-bit).  Falls back to BF16 if
        quantisation is unavailable.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        BitsAndBytesConfig = None  # type: ignore

    if not quiet and torch.cuda.is_available():
        free = _gpu_free_gb()
        print(f"[experiments] loading {hf_id} (dtype={dtype}) — GPU free {free:.1f} GB")

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_model = None
    if dtype in ("4bit", "8bit") and BitsAndBytesConfig is not None:
        try:
            if dtype == "4bit":
                bnb = BitsAndBytesConfig(load_in_4bit=True,
                                         bnb_4bit_compute_dtype=torch.bfloat16)
            else:  # 8bit
                bnb = BitsAndBytesConfig(load_in_8bit=True)
            hf_model = AutoModelForCausalLM.from_pretrained(
                hf_id, quantization_config=bnb, device_map="auto",
                trust_remote_code=trust_remote_code,
            )
        except Exception as e:
            warnings.warn(f"{dtype} load failed ({e}); falling back to BF16")
            hf_model = None
    if hf_model is None:
        torch_dtype = torch.bfloat16 if dtype in ("bf16", "4bit", "8bit") else torch.float16
        hf_model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch_dtype, device_map="auto",
            trust_remote_code=trust_remote_code,
        )

    hf_model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_layers, hidden = _model_geometry(hf_model)

    if not quiet:
        used = None
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            used = (total - free) / 1e9
        print(f"[experiments] loaded {hf_id}: {n_layers} layers, hidden={hidden}, "
              f"GPU used={used:.1f}GB" if used is not None else
              f"[experiments] loaded {hf_id}: {n_layers} layers, hidden={hidden}")

    try:
        yield HFExtractor(hf_model=hf_model, tokenizer=tokenizer, device=device,
                          num_layers=n_layers, hidden_size=hidden)
    finally:
        # Cleanup — `model.to("cpu")` is unsafe with device_map=auto offload.
        try:
            del hf_model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not quiet:
            free = _gpu_free_gb()
            if free is not None:
                print(f"[experiments] released {hf_id} — GPU free {free:.1f} GB")


__all__ = ["HFExtractor", "quantized_model"]
