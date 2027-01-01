"""Offline, tie-averaged evaluation. Only the scorer sees the topic partition."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from mqr.studies.shoal_loop import TEXTS, TABLE, load, signature

VIEWS = TABLE.with_name('shoal_loop_views.json')
OUT = TABLE.with_name('shoal_loop_score.json')
PLAN = TABLE.parents[1] / 'shoal_loop_direction_plan.md'
SEED = 25013


def retrieval(scores: np.ndarray, correct: np.ndarray) -> tuple[float, float]:
    """Expected AP and top-1 under a uniform ordering within each exact tie."""
    order = np.argsort(-scores)
    y = correct[order]
    bounds = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order])), len(y)]
    hits = 0
    ap = top = 0.0
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        m = int(stop - start)
        c = int(y[start:stop].sum())
        if not start:
            top = c / m
        if c:
            # Conditional on a relevant item occupying offset j, the preceding
            # j positions contain j*(c-1)/(m-1) relevant items in expectation.
            j = np.arange(m)
            ap += c / m * ((hits + 1 + j * ((c - 1) / max(m - 1, 1))) / (start + 1 + j)).sum()
            hits += c
    if not hits:
        raise ValueError('a query must have a positive candidate')
    return float(ap / hits), top


def similarities() -> tuple[list[str], dict[str, np.ndarray]]:
    views = json.loads(VIEWS.read_text())
    order = views['order']
    if views['corpus'] != signature() or views['plan'] != sha256(PLAN.read_bytes()).hexdigest():
        raise ValueError('E25 views mismatch')
    grams = {k: np.array(v) for k, v in views['grams'].items()}
    for name, keys in (('multi', views['keys']), ('e24', load())):
        z = np.array([keys[s] for s in order])
        grams[name] = z @ z.T
    return order, grams


def retrieval_rows(gram: np.ndarray | None, texts: list[str], opposite: bool) -> np.ndarray:
    """Return one [AP, top-1] row per query including same-language self exclusion."""
    n = len(texts)
    ix = np.arange(n)
    rows = np.empty((n, 2))
    for lang in range(2):
        q = ix[ix % 2 == lang]
        g = ix[ix % 2 == (1 - lang if opposite else lang)]
        if gram is not None:
            scores = gram[np.ix_(q, g)]
        else:
            tf = TfidfVectorizer(analyzer='char', ngram_range=(1, 4))
            candidates = tf.fit_transform([texts[i] for i in g])
            queries = tf.transform([texts[i] for i in q])
            scores = (queries @ candidates.T).toarray()
        for i, row in zip(q, scores, strict=True):
            eligible = g != i
            rows[i] = retrieval(row[eligible], g[eligible] // 8 == i // 8)
    return rows


def two_examples(gram: np.ndarray | None, texts: list[str]) -> np.ndarray:
    """Cosine classification from a pair per topic. Labels are used at scoring only."""
    n = len(texts)
    ix = np.arange(n)
    support = ix[ix % 8 < 2]
    q = ix[ix % 8 >= 2]
    if gram is None:
        tf = TfidfVectorizer(analyzer='char', ngram_range=(1, 4))
        x = tf.fit_transform([texts[i] for i in support])
        a = normalize(x[::2] + x[1::2])
        scores = (tf.transform([texts[i] for i in q]) @ a.T).toarray()
    else:
        a, b = support[::2], support[1::2]
        norm = np.sqrt(np.maximum(2 + 2 * gram[a, b], 1e-16))
        scores = (gram[np.ix_(q, a)] + gram[np.ix_(q, b)]) / norm
    best = scores == scores.max(axis=1, keepdims=True)
    return best[np.arange(len(q)), q // 8] / best.sum(axis=1)


def evaluate(gram: np.ndarray | None, texts: list[str]) -> dict:
    result = {}
    cross = retrieval_rows(gram, texts, True)
    within = retrieval_rows(gram, texts, False)
    labels = two_examples(gram, texts)
    for name, vec in dict(
        cross_map=cross[:, 0], cross_top=cross[:, 1], within_top=within[:, 1], two=labels
    ).items():
        result[name] = dict(
            mean=float(vec.mean()),
            topics=vec.reshape(len(texts) // 8, -1).mean(1).tolist(),
            values=vec.tolist(),
        )
    return result


def compare(delta: np.ndarray) -> dict:
    """Paired query-topic bootstrap, with a common fixed candidate pool."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(delta), size=(10000, len(delta)))
    return dict(
        mean=float(delta.mean()),
        topics=delta.tolist(),
        interval=np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist(),
    )


def score() -> dict:
    order, grams = similarities()
    result = {}
    for split, groups in (('novel', TEXTS[8:]), ('prior', TEXTS[:8]), ('joint', TEXTS)):
        texts = [s for g in groups for s in g]
        idx = [order.index(s) for s in texts]
        runs = {k: evaluate(g[np.ix_(idx, idx)], texts) for k, g in grams.items()}
        runs['char'] = evaluate(None, texts)
        changes = {
            k: compare(np.array(runs['multi'][k]['topics']) - runs['e24'][k]['topics'])
            for k in runs['multi']
        }
        result[split] = dict(scores=runs, multi_minus_e24=changes)
    return dict(
        corpus=signature(),
        seed=SEED,
        inputs={f.name: sha256(f.read_bytes()).hexdigest() for f in (TABLE, VIEWS, PLAN)},
        results=result,
    )


if __name__ == '__main__':
    data = score()
    OUT.write_text(json.dumps(data, allow_nan=False) + '\n')
    for name, split in data['results'].items():
        print(name)
        for variant, metrics in split['scores'].items():
            print(variant, ' '.join(f"{100*m['mean']:.2f}" for m in metrics.values()))
        print(split['multi_minus_e24']['cross_map'])
