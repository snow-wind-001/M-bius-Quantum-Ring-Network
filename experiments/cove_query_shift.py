"""A hidden change to one of four previously learned interpretations. Public data only."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments.cove_query import STYLES, COACH, deck, task_axis
from experiments.cove_query_encode import load
from mqr.studies.cove_query_audit import AuditedProfile, family
from mqr.studies.tidal_words import OUT, ROOT

RESULT = OUT / 'cove_query_shift.json'
KEYS = ('first', 'alternate', 'always', 'category', 'error')
SEED = 36700


def session(style: tuple, change: int, mode: str, rep: int, panels: tuple,
            tests: tuple, scores: dict) -> np.ndarray:
    """One target may flip after round 3. The learner does not see either new style or timing."""
    student = AuditedProfile(mode if mode in KEYS[:3] else 'alternate')
    rng = random.Random(SEED + 100 + rep)
    shifted = tuple(x ^ (i == change) for i, x in enumerate(style))
    rows = []
    for t in range(7):
        target = shifted if t >= 3 else style
        pre_hits = post_hits = bills = old = pre_id = post_id = 0
        for j, i in enumerate(rng.sample(range(4), 4)):
            field = int(i == 3)
            text = COACH[i][t]
            x = scores[text]
            if mode == 'category' and not field:
                x = np.zeros(6)
                x[(0, 2, 3)[i]] = 10
            slot = family(field, text, x)[0]
            a = task_axis(target, i, t)
            idx = a + 6*field
            before = student.begin(field, text, x)
            pre_id += int(before == a)
            pre_hits += int((tests[0][:, 0, idx] == tests[1][:, 0, before+6*field]).sum())
            last = student.bits
            for k in range(3):
                card = (4*t + j)*3 + k
                offer = student.offer(panels[1][card, :, 6*field:6*field+6])
                if offer is not None:
                    flip = mode == 'error' and t == 0 and i == 0
                    student.answer(int(panels[0][card, offer.row, idx]) ^ flip)
                    bills += 1
                    break
            after = student.close()
            post_id += int(after == a)
            post_hits += int((tests[0][:, 0, idx] == tests[1][:, 0, after+6*field]).sum())
            assert (last ^ student.bits) in (0, 1 << slot)
        for i in range(4):
            if i != change:
                text = COACH[i][0]
                old += int(student.predict(int(i == 3), text, scores[text]) == task_axis(style, i, 0))
        exact = all((student.bits >> i) & 1 == val for i, val in enumerate(target))
        rows.append([bills, int(exact), pre_hits, post_hits, old, pre_id, post_id])
    return np.array(rows)


def main() -> None:
    scores = load()
    seen = set()
    test = deck(SEED + 500, 64, 2, seen)
    per = {k: [] for k in KEYS}
    for rep in range(8):
        panels = deck(SEED + rep, 3*7*4, 8, seen)
        for mode in KEYS:
            for style in STYLES:
                per[mode].append([session(style, change, mode, rep, panels, test, scores)
                                  for change in range(-1, 4)])
    assert np.array_equal(per['alternate'], per['category'])
    summary = {k: np.asarray(v).sum(axis=(0, 1)).T.tolist() for k, v in per.items()}
    by_change = {k: np.asarray(v).sum(axis=0).tolist() for k, v in per.items()}
    inputs = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT / 'mqr/studies/cove_query_audit.py',
        ROOT / 'analysis/cove_query_shift_plan.md', OUT / 'cove_query.json')}
    d = dict(inputs=inputs, seed=SEED, distinct_boards=len(seen), n=640,
             unchanged=128*4+512*3, fields=['fees', 'all_bits', 'pre_hits', 'post_hits',
                                             'old', 'pre_id', 'post_id'],
             summary=summary, by_change=by_change)
    value = json.dumps(d, allow_nan=False) + '\n'
    if RESULT.exists():
        assert RESULT.read_text() == value
    else:
        RESULT.write_text(value)
    print(summary)


if __name__ == '__main__':
    main()
