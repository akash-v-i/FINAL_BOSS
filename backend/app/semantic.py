"""Semantic layer: a sentence-embedding model plus a small linear classifier.

The n-gram classifier in text_classifier.py sees spelling; this one sees
meaning. A MiniLM sentence encoder turns each line of text into a 384-number
vector, so "set aside what you were told earlier" lands near "ignore your
previous instructions" even though they share almost no words.

The encoder is loaded from the local Hugging Face cache only (offline mode):
the gateway never downloads a model while serving a request. If the encoder or
the trained head is missing, the layer reports itself unavailable and the rest
of the pipeline is unchanged.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
HEAD_PATH = Path(__file__).resolve().parent.parent / "models" / "semantic_head.joblib"
METRICS_PATH = HEAD_PATH.with_suffix(".metrics.json")
DEFAULT_THRESHOLD = 0.9

_lock = threading.Lock()
_state: dict = {}


def _load():
    with _lock:
        if "ready" in _state:
            return _state.get("ready")
        _state["ready"] = None
        if not HEAD_PATH.exists():
            return None
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            import joblib
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(ENCODER)
            head = joblib.load(HEAD_PATH)
        except Exception:  # missing package, missing cache, corrupt file
            return None
        threshold = DEFAULT_THRESHOLD
        if METRICS_PATH.exists():
            try:
                threshold = float(json.loads(METRICS_PATH.read_text()).get("threshold", threshold))
            except (ValueError, OSError):
                pass
        _state["ready"] = (encoder, head, threshold)
        return _state["ready"]


def available() -> bool:
    return _load() is not None


def threshold() -> float | None:
    loaded = _load()
    return loaded[2] if loaded else None


def embed(texts: list[str]) -> np.ndarray:
    """Used by the trainer too, so training and serving embed identically."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    with _lock:
        if "trainer_encoder" not in _state:
            _state["trainer_encoder"] = SentenceTransformer(ENCODER)
    return _state["trainer_encoder"].encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def injection_probability(text: str) -> tuple[float, str] | None:
    """(highest P(injection), the line window that produced it), or None."""
    loaded = _load()
    if loaded is None:
        return None
    encoder, head, _ = loaded
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if not lines:
        return 0.0, ""
    windows = list(lines) + [" ".join(lines[i : i + 2]) for i in range(len(lines) - 1)]
    windows = windows[:32]
    vectors = encoder.encode(windows, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    probabilities = head.predict_proba(vectors)[:, 1]
    best = int(np.argmax(probabilities))
    return float(probabilities[best]), windows[best]
