"""Question-only feature pooling and causal retrieval without semantic labels."""
from __future__ import annotations

import re

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Normalize last axis, leaving zeros unchanged."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def lexemes(body: str) -> list[str]:
    """Extract every visible English alphabetic run or numeral with no task lexicon."""
    return re.findall(r'[a-z]+|[0-9]+', body.lower())


def combine(lexical: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """Unit 512-D cue from independent fixed projections of [N,D] pooled inputs."""
    if lexical.ndim != 2 or lexical.shape != middle.shape:
        raise ValueError('Expected matching lexical and middle arrays')
    rng = np.random.default_rng(6129)
    projections = rng.standard_normal((2, lexical.shape[1], 256))
    a = unit(lexical @ projections[0])
    b = unit(middle @ projections[1])
    return unit(np.concatenate((np.sqrt(3.) * a, b), axis=1))


class Retrieval:
    """Store only previously offered unit features. No grouping or semantic IDs."""

    def __init__(self) -> None:
        self._seen: list[np.ndarray] = []

    def remember(self, vector: np.ndarray) -> None:
        """Store an offered vector with no metadata."""
        self._seen.append(unit(np.asarray(vector, dtype=float)).copy())

    def nearest(self, vector: np.ndarray) -> int | None:
        """Return an earlier record index or abstain if the memory is empty."""
        if not self._seen:
            return None
        return int(np.argmax(np.stack(self._seen) @ unit(np.asarray(vector, dtype=float))))
