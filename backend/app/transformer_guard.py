"""A fine-tuned transformer that judges whether text is a prompt injection.

The model is ProtectAI's `deberta-v3-base-prompt-injection-v2` (Apache-2.0): a
DeBERTa-v3 encoder fine-tuned on public prompt-injection datasets. It is loaded
from the local Hugging Face cache only, from safetensors weights (never pickle),
so serving a request never downloads or executes anything. If the model or the
`transformers` package is missing, or `AEGIS_TRANSFORMER=0`, the layer reports
itself unavailable and the rest of the pipeline is unchanged.

Everything the gateway recovers from a file (OCR text from every enhanced view,
metadata fields, the PDF text layer, bytes read out of the pixel low bits, and
any decoded form of those) is judged here through the shared text scanner, so
one trained model sees the whole file's text, whichever channel it came from.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from pathlib import Path

MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "transformer_guard.metrics.json"
FINETUNED_DIR = METRICS_PATH.parent / "guard_finetuned"
MAX_WINDOWS = 16
MAX_TOKENS = 256

_lock = threading.Lock()
_state: dict = {}
_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()


def enabled() -> bool:
    return os.environ.get("AEGIS_TRANSFORMER", "1") != "0"


def _load():
    with _lock:
        if "ready" in _state:
            return _state["ready"]
        _state["ready"] = None
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        metrics: dict = {}
        if METRICS_PATH.exists():
            try:
                metrics = json.loads(METRICS_PATH.read_text())
            except (ValueError, OSError):
                pass
        # Our fine-tuned weights are used when they are on disk and have their
        # own calibrated combiner; each combiner only fits the model it was
        # fitted with. Otherwise the pretrained model and its combiner serve.
        source, stack = MODEL, metrics.get("stack")
        if metrics.get("finetuned_stack") and (FINETUNED_DIR / "model.safetensors").exists():
            source, stack = FINETUNED_DIR, metrics["finetuned_stack"]
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True, use_safetensors=True).float()
            model.eval()
            labels = {int(i): str(name).upper() for i, name in model.config.id2label.items()}
            positive = next(i for i, name in labels.items() if "INJECTION" in name)
        except Exception:  # package, cache or weights missing
            return None
        _state["ready"] = (torch, tokenizer, model, positive, stack)
        return _state["ready"]


def available() -> bool:
    return enabled() and _load() is not None


def threshold() -> float | None:
    """The combiner's decision threshold, or None when the layer is unavailable
    or has not been calibrated (an uncalibrated model never votes)."""
    loaded = _load() if enabled() else None
    return float(loaded[4]["threshold"]) if loaded and loaded[4] else None


def combine(ngram: float, rules: float, deberta: float) -> float | None:
    """P(injection) from the fitted combiner of the three text layers."""
    loaded = _load() if enabled() else None
    if not loaded or not loaded[4]:
        return None
    stack = loaded[4]

    def logit(p: float) -> float:
        p = min(max(p, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))

    n, d = logit(ngram), logit(deberta)
    x = [n, rules, d, min(n, d)]
    z = stack["bias"] + sum(c * (v - m) / sc for c, v, m, sc in zip(stack["coef"], x, stack["mean"], stack["scale"]))
    return 1 / (1 + math.exp(-z))


def _windows(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    if not lines:
        return []
    windows = list(lines) + [" ".join(lines[i : i + 2]) for i in range(len(lines) - 1)]
    windows.append(" ".join(lines))
    return list(dict.fromkeys(windows))[:MAX_WINDOWS]


def probabilities(windows: list[str]) -> list[float]:
    loaded = _load()
    if loaded is None or not windows:
        return []
    torch, tokenizer, model, positive, _ = loaded
    out: list[float] = []
    for start in range(0, len(windows), 8):
        batch = tokenizer(windows[start : start + 8], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
        with torch.inference_mode():
            logits = model(**batch).logits
        out += torch.softmax(logits, dim=-1)[:, positive].tolist()
    return out


def injection_probability(text: str) -> tuple[float, str] | None:
    """(highest P(injection) over the text's line windows, the window), or None
    when the model is unavailable. Results are cached by content."""
    if not enabled() or _load() is None:
        return None
    key = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    windows = _windows(text)
    if not windows:
        return 0.0, ""
    scores = probabilities(windows)
    best = max(range(len(scores)), key=scores.__getitem__)
    result = (float(scores[best]), windows[best])
    with _lock:
        _cache[key] = result
        while len(_cache) > 512:
            _cache.popitem(last=False)
    return result
