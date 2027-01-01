"""Matched function classes. Restrict all skill columns to the original cross-products."""
from __future__ import annotations

import copy
import json

import numpy as np

from experiments.bridge_online import CACHE, ROOT, curriculum, first_hit
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student, unit

ARMS = ('plain', 'one', 'two', 'random')


def transform(skills: list[np.ndarray], d: int) -> np.ndarray:
    """Return L [1+2d+d²,k] mapping the ordinary design to the new columns."""
    columns = []
    for skill in skills:
        p, q = skill[:d], skill[d:]
        columns.extend([np.outer(u, q).ravel() for u in np.eye(d)])
        columns.extend([np.outer(p, u).ravel() for u in np.eye(d)])
    if len(skills) == 2:
        u, v = skills
        columns.append((np.outer(u[:d], v[d:]) + np.outer(v[:d], u[d:])).ravel())
    coeff = np.zeros((1 + 2*d + d*d, len(columns)))
    if columns:
        coeff[1+2*d:] = np.stack(columns, axis=1)
    return coeff


class Restricted(Student):
    def design(self, state: np.ndarray) -> np.ndarray:
        """Expand using only different-colour products. Do not duplicate the constant."""
        x = super().design(state)
        if not self.directions:
            return x
        a, b = x[:, 1:1+self.d], x[:, 1+self.d:1+2*self.d]
        left, right = [], []
        columns = [x]
        for s in self.directions:
            left.append(a @ s[:self.d])
            right.append(b @ s[self.d:])
            columns.extend([a*right[-1][:, None], b*left[-1][:, None]])
        if len(left) == 2:
            columns.append(left[0]*right[1]+left[1]*right[0])
        return np.column_stack(columns)

    def expand(self, directions: list[np.ndarray]) -> None:
        self.directions = directions
        self.L = transform(directions, self.d)
        self.w = np.pad(self.w, ((0, self.L.shape[1]), (0, 0)))

    def folded(self) -> np.ndarray:
        cut = self.L.shape[0]
        return self.w[:cut] + self.L @ self.w[cut:]


def study(lm: Language, seed: int, axis: int, drill: Drill, batches: list,
          probe: np.ndarray, terminal: np.ndarray) -> dict:
    schedule = curriculum(seed, axis, 'related')
    qs = [q for _, q in schedule]
    start = Restricted(lm)
    start.expand([])
    pv = start.state(probe)
    x = start.design(pv)
    answer = np.column_stack([labels(probe, q) for q in qs])

    def batch(student: Restricted, moves: np.ndarray, q: int):
        state = student.state(moves)
        choice, _ = student.predict(state, q)
        y = np.where(drill.act(moves, choice, q), choice, -choice)
        student.feedback(state, q, y)
        return state, y

    def accuracy(student: Restricted):
        scores = student.design(pv) @ (student.w @ lm.query[qs].T)
        return (np.where(scores + lm.base[qs] >= 0, 1, -1) == answer).mean(0)

    old, tracks = [], []
    for i, q in schedule[:2]:
        for moves in batches[i]:
            state, y = batch(start, moves, q)
            if tracks:
                tracks[0].append(float(accuracy(start)[0]))
        old.append((start.w @ lm.query[q])[1:1+2*start.d].copy())
        start.retain(state, q, y, reuse=False)
        tracks.append([float(accuracy(start)[i])])
    rng = np.random.default_rng(2*seed+axis)
    rand = [np.concatenate([unit(rng.normal(size=start.d))*np.linalg.norm(v)
                            for v in np.split(s, 2)]) for s in old]
    branches = dict(plain=[], one=old[:1], two=old, random=rand)
    out = dict(seed=seed, axis=axis, arms={})
    for arm, directions in branches.items():
        student = copy.deepcopy(start)
        student.expand(directions)
        np.testing.assert_array_equal(student.folded(), start.w)
        error = 0.
        hist = copy.deepcopy(tracks)
        curve = [float(accuracy(student)[2])]
        for i, q in schedule[2:]:
            for moves in batches[i]:
                state, y = batch(student, moves, q)
                acc = accuracy(student)
                if i == 2:
                    curve.append(float(acc[2]))
                for j in (0, 1):
                    hist[j].append(float(acc[j]))
                err = x @ student.folded() - student.design(pv) @ student.w
                error = max(error, float(np.max(np.abs(err))))
            if i == 2:
                student.retain(state, q, y, reuse=False)
        if error > 1e-10:
            raise RuntimeError('Function-class certificate failed')
        scores = [float((student.predict(student.state(terminal), q)[0] ==
                         labels(terminal, q)).mean()) for q in qs]
        n = first_hit(curve)
        out['arms'][arm] = dict(wait=64 if n is None else n, hit=int(n is not None),
                                curve=curve, terminal=scores, first_end=scores[2],
                                both_end=int(min(scores[2:]) >= .8),
                                drop=max(t[0]-min(t) for t in hist), fold_error=error,
                                coefficients=student.w.size, labels=student.n,
                                projected=sum(o['projected'] for o in student.operations))
    return out


def main() -> None:
    lm = Language.load(CACHE)
    rows = []
    for seed in range(5301, 5333):
        drill = Drill(seed)
        probe, terminal = (np.vstack([drill.draw() for _ in range(8)]) for _ in range(2))
        batches = [[drill.draw() for _ in range(n)] for n in (8, 8, 4, 4)]
        rows.extend(study(lm, seed, axis, drill, batches, probe, terminal) for axis in (0, 1))
    rng = np.random.default_rng(5343)
    ids = np.hstack([rng.choice(np.arange(i, 32, 2), size=(10000, 16)) for i in (0, 1)])
    summary = {}
    waits = {}
    for arm in ARMS:
        records = [r['arms'][arm] for r in rows]
        waits[arm] = np.array([r['wait'] for r in records]).reshape(-1, 2).mean(1)
        summary[arm] = {k: float(np.mean([r[k] for r in records]))
                        for k in ('wait', 'hit', 'first_end', 'both_end', 'drop', 'projected')}
        summary[arm]['max_fold_error'] = max(r['fold_error'] for r in records)
    for arm in ('plain', 'one', 'random'):
        delta = waits['two']-waits[arm]
        summary['two-'+arm] = [float(delta.mean()), *np.quantile(
            delta[ids].mean(1), [.025, .975]).tolist()]
    print(summary)
    (ROOT/'analysis/results/bridge_fixed_class.json').write_text(
        json.dumps(dict(summary=summary, streams=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
