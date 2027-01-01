"""E18: use two actually paid certificates to propose a rule on a third passive log."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis.sound_theory import FIELDS, HORIZONS, natural, score
from mqr.studies.sound_theory import Certificate

PLAN = Path(__file__).with_name('sound_theory_transfer_plan.md')
OUT = PLAN.parent/'results/sound_theory_transfer.json'
SEEDS = range(18801, 18929)
MODES = ('cold', 'random', 'compose')
DOMAINS = ('match', 'shift')


def combine(a: int | None, b: int | None) -> int | None:
    """Use only the saved first side and second delay. No true labels provided."""
    return None if a is None or b is None else 2*(b//2)+(a % 2)


def triplet(seed: int) -> tuple:
    """Three independent board tapes, paired across order restrictions."""
    one, two, three = [natural(100000*j+seed) for j in range(3)]
    rng = random.Random(seed+350000)
    sessions, bills = [], []
    for truth_a in range(16):
        truth_b = rng.randrange(16)
        tapes = [tuple(rng.randrange(50) < 3 for _ in one) for _ in range(3)]
        a, b = Certificate(), Certificate()
        score(a, one, truth_a, tapes[0])
        score(b, two, truth_b, tapes[1])
        hint = combine(a.answer, b.answer)
        truth_c = combine(truth_a, truth_b)
        random_hint = rng.randrange(16) if hint is not None else None
        paid = a.paid+b.paid
        bills.append([paid, int(hint is not None), int(hint == truth_c),
                      int(a.answer == truth_a and b.answer == truth_b)])
        results = []
        for truth in (truth_c, truth_c ^ 2):
            methods = []
            for proposal in (None, random_hint, hint):
                trial = score(Certificate(proposal), three, truth, tapes[2])
                for point in trial:
                    point.append(paid+point[0])
                methods.append(trial)
            results.append(methods)
        sessions.append(results)
    return np.mean(bills, axis=0), np.mean(sessions, axis=0)


def report() -> dict:
    """Bootstrap logs, never individual choices or hypotheses within a log."""
    records = [triplet(seed) for seed in SEEDS]
    history, games = [np.stack(rows) for rows in zip(*records, strict=True)]
    draws = np.random.default_rng(18929).integers(0, len(records), (10000, len(records)))
    contrasts = {}
    for i, domain in enumerate(DOMAINS):
        for j, other in enumerate(MODES[:2]):
            d = games[:, i, 2, -1]-games[:, i, j, -1]
            low, high = np.quantile(d[draws].mean(1), [.025, .975], axis=0)
            contrasts[domain+'-vs-'+other] = dict(mean=d.mean(0).tolist(), lower=low.tolist(),
                                                upper=high.tolist())
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), seeds=[SEEDS.start, SEEDS.stop-1],
                fields=(*FIELDS, 'paid_all'), horizons=HORIZONS, modes=MODES, domains=DOMAINS,
                history_fields=['paid_ab', 'both_stopped', 'hint_correct', 'both_correct'],
                history_mean=history.mean(0).tolist(), history=history.tolist(),
                means=games.mean(0).tolist(), contrasts=contrasts, games=games.tolist())


if __name__ == '__main__':
    output = report()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(output, separators=(',', ':'), allow_nan=False)+'\n')
    print(output['history_mean'])
    print(np.round(np.array(output['means'])[:, :, -1], 5))
    for key, row in output['contrasts'].items():
        print(key, np.round([row['lower'], row['upper']], 5))
