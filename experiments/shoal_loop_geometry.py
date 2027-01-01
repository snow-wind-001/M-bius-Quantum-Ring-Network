"""Post hoc geometry of E25 retrieval. No fitting, updates or changes to the score."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from experiments.shoal_loop_score import OUT as SCORE, similarities
from mqr.studies.shoal_loop import TEXTS

OUT = SCORE.with_name('shoal_loop_geometry.json')


def distance_stats(g: np.ndarray) -> dict:
    """Use 64 query angles, four positives per row, never feed diagnostics to students."""
    n = len(g)
    labels = np.arange(n) // 8
    lang = np.arange(n) % 2
    other = lang[None, :] != lang[:, None]
    match = labels[None, :] == labels[:, None]
    pos = g[other & match].reshape(n, -1)
    neg = g[other & ~match].reshape(n, -1)
    gap = pos.max(1) - neg.max(1)
    choice = np.where(other, g, -np.inf).argmax(1)
    # These floating-point angles have unique maxima, unlike the TF-IDF control.
    assert np.all((other & (g == g[np.arange(n), choice, None])).sum(1) == 1)
    usage = np.bincount(choice, minlength=n)
    return dict(
        positives=float(pos.mean()),
        negatives=float(neg.mean()),
        average_margin=float(pos.mean() - neg.mean()),
        nearest_margin=float(gap.mean()),
        worst_margin=float(gap.min()),
        worst=int(gap.argmin()),
        errors=int((gap < 0).sum()),
        distinct_neighbors=int((usage > 0).sum()),
        max_uses=int(usage.max()),
        neighbor=choice.tolist(),
        gap=gap.tolist(),
    )


def diagnose() -> dict:
    order, grams = similarities()
    texts = [s for group in TEXTS[8:] for s in group]
    idx = [order.index(s) for s in texts]
    report = {k: distance_stats(g[np.ix_(idx, idx)]) for k, g in grams.items()}
    changes = {}
    for baseline in ('centered', 'e24'):
        old = np.array(report[baseline]['gap']) > 0
        new = np.array(report['multi']['gap']) > 0
        changes[baseline] = dict(
            both=int((old & new).sum()),
            lost=int((old & ~new).sum()),
            gained=int((~old & new).sum()),
            neither=int((~old & ~new).sum()),
        )
    return dict(score=sha256(SCORE.read_bytes()).hexdigest(), novel=report, changes=changes)


if __name__ == '__main__':
    data = diagnose()
    OUT.write_text(json.dumps(data, allow_nan=False) + '\n')
    print(data['changes'])
    words = [s for g in TEXTS[8:] for s in g]
    for label, stats in data['novel'].items():
        print(label, {k: round(v, 4) for k, v in stats.items() if not isinstance(v, list)})
        i = stats['worst']
        print(words[i], words[stats['neighbor'][i]])
