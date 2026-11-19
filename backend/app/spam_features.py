"""SPAM-style steganalysis features (Pevny, Bas and Fridrich).

A natural photograph's neighbouring pixels are strongly correlated, so the
difference between adjacent pixels is usually small and follows a predictable
pattern. Embedding noise breaks that pattern. SPAM measures it directly:

1. take the difference between neighbouring pixels in each of eight directions,
   clipped to [-T, T] (the "residual");
2. count how often each triple of consecutive residuals occurs, as a
   second-order Markov transition table;
3. average the tables for the directions that are symmetric to each other.

The result is a fixed-length vector (686 numbers for T=3) that a simple linear
model can separate. It needs far less training data than a neural network,
which matters here: the whole project has eight photographs to learn from.
"""

from __future__ import annotations

import numpy as np

T = 3
_BINS = 2 * T + 1
FEATURE_COUNT = 2 * _BINS**3


def _transitions(residual_a: np.ndarray, residual_b: np.ndarray, residual_c: np.ndarray) -> np.ndarray:
    index = ((residual_a + T) * _BINS + (residual_b + T)) * _BINS + (residual_c + T)
    counts = np.bincount(index.ravel(), minlength=_BINS**3).astype(np.float64)
    total = counts.sum()
    return counts / total if total else counts


def _clip(diff: np.ndarray) -> np.ndarray:
    return np.clip(diff, -T, T).astype(np.int64)


def channel_features(channel: np.ndarray) -> np.ndarray:
    """686 numbers for one 2-D uint8 plane."""
    x = channel.astype(np.int16)
    # Horizontal and vertical residuals are symmetric within a pair of
    # directions, so each pair is averaged; diagonals form the second block.
    h = _clip(x[:, 1:] - x[:, :-1])
    v = _clip(x[1:, :] - x[:-1, :])
    d1 = _clip(x[1:, 1:] - x[:-1, :-1])
    d2 = _clip(x[1:, :-1] - x[:-1, 1:])

    def along(r: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
        # (left-to-right, right-to-left) triples along an axis.
        if axis == 1:
            a, b, c = r[:, :-2], r[:, 1:-1], r[:, 2:]
        else:
            a, b, c = r[:-2, :], r[1:-1, :], r[2:, :]
        return _transitions(a, b, c), _transitions(c, b, a)

    straight = np.mean([*along(h, 1), *along(v, 0)], axis=0)
    diagonal = np.mean([*along(d1, 1), *along(d1, 0), *along(d2, 1), *along(d2, 0)], axis=0)
    return np.concatenate([straight, diagonal])


def spam_features(rgb: np.ndarray) -> np.ndarray:
    """Features for an RGB image: the mean over the three colour planes."""
    return np.mean([channel_features(rgb[:, :, i]) for i in range(3)], axis=0)
