"""E28 post-hoc collision ceilings and action changes. No additional training or GTP requests."""

from __future__ import annotations

from collections import Counter, defaultdict
import json

import numpy as np

from experiments.dune_engine_score import DATA
from experiments.dune_engine_score import TEXTFILE, Exam, Student, first, second, digest
from mqr.studies.dune_engine import require
from mqr.studies.dune_engine_pretrain import Learner, receipts


def ceiling(x: np.ndarray, y: np.ndarray) -> dict:
    """Maximum empirical correct count for arbitrary lookups on a fixed vector."""
    cells = defaultdict(Counter)
    for a, t in zip(x, y, strict=True):
        cells[tuple(a)][int(t)] += 1
    return dict(
        groups=len(cells),
        ambiguous=sum(len(c) > 1 for c in cells.values()),
        strict=len(y),
        attainable=sum(max(c.values()) for c in cells.values()),
    )


def diagnosis(pre: bool) -> dict:
    src = second if pre else first
    raw = json.loads(src.OUT.read_text())
    rows = list(raw['streams'].values())
    bank = receipts(json.loads(first.OUT.read_text())['streams'])[0] if pre else None
    exam = Exam(raw['panels'], json.loads(TEXTFILE.read_text())['keys'])
    methods = ('warm', 'frozen') if pre else ('shared',)
    n = len(rows)
    rng = np.random.default_rng(28311)
    sw = rng.multinomial(n, np.full(n, 1 / n), 5000) / n
    fam = []
    for q in range(2):
        valid = exam.strict[q]
        x = exam.x[valid]
        y = exam.truth[q * 2, valid]
        base = (x[:, 0] > 0) == y
        direct = ceiling(x, y)
        canonical = ceiling(x * x[:, :1], np.where(x[:, 0] > 0, y, 1 - y))
        unanimous = (x == x[:, :1]).all(1)
        # No convex mixture can overturn a wrong unanimous vote.
        board = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), 5000) / len(y)
        details = {}
        for method in methods:
            changed = []
            for row in rows:
                s = Learner(method, bank) if pre else Student(method)
                games = row['games']['warm' if pre else 'shared']
                for e in [e for g in games[:12] for e in g['events']]:
                    move, buy, _ = s.offer(np.array(e['x']), e['code'])
                    if method != 'frozen':
                        require((move, buy) == tuple(e['proposals'][0][:2]), 'replay')
                    s.settle(e['correct'][0] if buy else None)
                p = x @ s.weights(q * 2)
                require((p != 0).all(), 'unexpected decision threshold tie')
                changed.append(((p > 0) == y).astype(int) - base.astype(int))
            d = np.array(changed)
            m = ((sw @ d) * board).sum(1)
            details[method] = dict(
                comparisons=d.size,
                improved=int((d > 0).sum()),
                worsened=int((d < 0).sum()),
                delta=[float(d.mean()), *np.quantile(m, [0.025, 0.975]).tolist()],
            )
        fam.append(
            dict(
                table=direct,
                odd=canonical,
                unanimous=int(unanimous.sum()),
                unanimous_errors=int(sum(unanimous & (~base))),
                effects=details,
            )
        )
    return dict(archive=digest(src.OUT), families=fam)


def main() -> None:
    result = dict(primary=diagnosis(False), pretrained=diagnosis(True))
    path = DATA / 'dune_engine_diagnostics.json'
    content = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if path.exists():
        require(content == path.read_text(), 'diagnostic drift')
    else:
        path.write_text(content)
    print(content)


if __name__ == '__main__':
    main()
