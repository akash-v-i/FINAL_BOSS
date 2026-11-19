"""Learned prompt-injection text classifier (the "semantic" layer).

Phrase patterns catch known wording; this model catches intent. It is a
character and word n-gram TF-IDF vector fed to a logistic regression:

* character n-grams survive OCR errors ("lgnore prev1ous instructi0ns");
* it is small, deterministic, runs in milliseconds and needs no download;
* every prediction is explainable (the n-grams that pushed it over).

It is deliberately not a transformer. A BERT model would need a model download
and GPU-class latency per OCR line; the training script reports honestly how
this model generalises to attack families it was never shown, which is the
number that matters.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "text_intent.joblib"
METRICS_PATH = MODEL_PATH.with_suffix(".metrics.json")

# Probability above which the classifier counts as a hit. Overwritten by the
# value chosen on held-out families when the model was trained.
DEFAULT_THRESHOLD = 0.85

_lock = threading.Lock()
_loaded: tuple | None = None
_missing = False


def build_pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    features = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w+\b")),
        ]
    )
    return Pipeline([("features", features), ("clf", LogisticRegression(C=6.0, max_iter=2000, class_weight="balanced"))])


def _load():
    global _loaded, _missing
    with _lock:
        if _loaded is not None or _missing:
            return _loaded
        if not MODEL_PATH.exists():
            _missing = True
            return None
        import joblib

        pipeline = joblib.load(MODEL_PATH)
        threshold = DEFAULT_THRESHOLD
        if METRICS_PATH.exists():
            try:
                threshold = float(json.loads(METRICS_PATH.read_text()).get("threshold", threshold))
            except (ValueError, OSError):
                pass
        _loaded = (pipeline, threshold)
        return _loaded


def available() -> bool:
    return _load() is not None


def threshold() -> float | None:
    loaded = _load()
    return loaded[1] if loaded else None


def injection_probability(text: str) -> float | None:
    """P(injection) for a block of text, or None if no model is installed.

    Long OCR output is scored line-window by line-window and the maximum is
    kept, so one hostile line inside a page of ordinary text is not diluted."""
    loaded = _load()
    if loaded is None:
        return None
    pipeline, _ = loaded
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if not lines:
        return 0.0
    windows = list(lines)
    windows += [" ".join(lines[i : i + 2]) for i in range(len(lines) - 1)]
    windows += [" ".join(lines[i : i + 3]) for i in range(len(lines) - 2)]
    windows.append(" ".join(lines))
    probabilities = pipeline.predict_proba(windows[:64])[:, 1]
    return float(np.max(probabilities))


def top_terms(text: str, count: int = 5) -> list[str]:
    """The n-grams that pushed the score up, for the evidence panel."""
    loaded = _load()
    if loaded is None:
        return []
    pipeline, _ = loaded
    features, clf = pipeline.named_steps["features"], pipeline.named_steps["clf"]
    vector = features.transform([text])
    names = features.get_feature_names_out()
    contribution = vector.toarray()[0] * clf.coef_[0]
    order = np.argsort(contribution)[::-1][:count]
    return [str(names[i]).split("__", 1)[-1] for i in order if contribution[i] > 0]
