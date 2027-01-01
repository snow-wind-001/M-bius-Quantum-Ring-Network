"""E8 stress study. Hold out an entire pair of operands including all four relations."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations

import numpy as np

from experiments.factor_online import ROOT, course, inputs, questions, run, version
from mqr.studies.factor_language import bodies, FAMILIES, OPS
from mqr.studies.factor_student import Book
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query

PAIRS = list(combinations(range(4), 2))
ARMS = ('atoms', 'pair', 'local', 'ridge', 'lexical', 'flat', 'informed')


def schedule(seed: int) -> tuple:
    hidden = PAIRS[(seed-8201) % 6]
    rng = np.random.default_rng([seed, 826])
    grid = {}
    for op in OPS:
        pairs = [p for p in PAIRS if p != hidden]
        rng.shuffle(pairs)
        grid[op] = pairs
    tasks = [(*grid[op][i], int(op)) for i in range(5) for op in rng.permutation(OPS)]
    return tasks, [(*hidden, op) for op in OPS]


def features(text: str) -> np.ndarray:
    """Fixed visible word sequences, no fitted vocabulary or corpus-dependent statistics."""
    words = lexemes(text)
    x = np.zeros(512)
    for n in range(1, 6):
        for i in range(len(words)-n+1):
            gram = ' '.join(words[i:i+n]).encode()
            h = int.from_bytes(hashlib.blake2b(gram, digest_size=4).digest(), 'big')
            x[h % len(x)] += 1 if h & 512 else -1
    return x/np.linalg.norm(x)


class Control(Book):
    """Ablations. Never export a relaxed experimental controller."""

    def __init__(self, base, arm: str):
        if arm not in ARMS:
            raise ValueError('Unknown control')
        self.arm = arm
        super().__init__(base, mode='flat' if arm in ('flat', 'informed') else 'factor')
        if arm not in ('pair','flat','informed'):
            # Preserve output width for n>=3 and avoid overlap if n=2.
            self.f[:, :-16] = 0.
            n = len(base.atoms)
            if n > self.f.shape[1]-16:
                raise ValueError('At least three available atoms for this test')
            self.f[np.arange(len(self.f))[:, None], self.p[:, :2]] = 1/np.sqrt(2.)

    def prior(self, q: Query) -> tuple:
        mass, choice = super().prior(q)
        if self.arm == 'informed' and choice is None:
            mask = np.isin(self.p[:, 2], OPS)
            mass = mask/mask.sum()
        return mass, choice

    def _step(self, rows: np.ndarray, label: np.ndarray) -> np.ndarray:
        if self.arm == 'local':
            return np.linalg.solve(rows @ rows.T, label-rows @ self.w.T).T @ rows
        if self.arm in ('ridge', 'lexical'):
            x = np.vstack((self.c, rows))
            y = np.vstack((self.f[self.ids], label))
            return np.linalg.solve(x @ x.T+.001*np.eye(len(x)), y).T @ x-self.w
        return super()._step(rows, label)

    def check(self) -> float:
        if self.arm in ('local', 'ridge', 'lexical') and len(self.ids):
            error = np.abs(self.c @ self.w.T-self.f[self.ids])
            if not np.isfinite(error).all():
                raise ArithmeticError('Nonfinite control')
            return float(error.max())
        return super().check()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    s = parser.parse_args().seed
    event, forms = inputs()
    cues = questions()
    lexical = {task:[Query(features(bodies(f, *task)), q.bias, q.scale)
                     for f, q in zip(FAMILIES, cue)] for task, cue in cues.items()}
    base, prefix, batches, _, _, a, b = course(s, event, forms)
    order, held = schedule(s)
    data = base, prefix, batches, order, held, a, b
    obj = dict(seed=s, version=version(), prefix=prefix, gate=base.search.selected,
               base_cost=base.cost(), results=[], actions=[a[0].tolist(), b[0].tolist()],
               prefixes=[[ep.moves[:, :4].tolist() for ep in batch] for batch in batches])
    for mode in ARMS:
        rec = run(s, mode, data, event, forms, lexical if mode == 'lexical' else cues,
                  dev=False, factory=Control)
        obj['results'].append(rec)
    (ROOT/'.external'/f'factor_pairs_{s}.json').write_text(
        json.dumps(obj, allow_nan=False, separators=(',', ':')))
    print(s, 'complete', flush=True)


if __name__ == '__main__':
    main()
