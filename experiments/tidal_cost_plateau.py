"""Continue a previously verified student and compare to their exact registered vocabulary."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

from experiments import tidal_cost_isolate as study

trial = study.trial
SEEDS, PAPER = study.SEEDS, study.PAPER
ARMS = ('isolate', 'late_isolate')
FILE = trial.OUT/'tidal_cost_plateau.json'


def inputs() -> dict:
    items = [Path(__file__).resolve(), trial.ROOT/'analysis/tidal_cost_plateau_plan.md', study.FILE]
    return dict(study.inputs(), **{str(p.relative_to(trial.ROOT)): sha256(p.read_bytes()).hexdigest()
                                   for p in items})


@lru_cache(maxsize=1)
def past() -> dict:
    return json.loads(study.FILE.read_bytes())['rows']


def schedule(seed: int) -> list:
    rows = trial.schedule(seed)[0]
    avoid = {p for t, _, _ in rows for p in (t.u, t.v)}
    names = random.Random(30172000+seed).sample([str(i) for i in range(65536) if str(i) not in avoid], 18)
    vocab = dict(zip(study.base.NAMES, names, strict=True))
    tasks, flips, common = trial.prior.schedule(seed+3000)
    return [(replace(t, u=vocab[t.u], v=vocab[t.v]), i in flips, t.u not in common)
            for i, t in enumerate(tasks)]


def stage(seed: int, pupil: study.Examiner, rows: list, audit: list) -> dict:
    keys = trial.prior.cues()
    records, checks = [], []
    tic = perf_counter()
    for i, (t, _, _) in enumerate(rows, 273):
        pupil.receipts.clear()
        pupil.begin(t.u, t.v, keys[t.text])
        mask, trace, events = pupil.mask, [pupil.guess.best], []
        hits = sum(study.game(pupil, t, random.Random(1000*seed+2*i+j), trace, events) for j in range(2))
        pupil.finish()
        assert pupil.mask & (1 << t.code)
        records.append([mask, pupil.mask, hits, trace, list(pupil.receipts),
                        sha256(bytes(events)).hexdigest(), pupil.memory.last])
        if audit:
            checks.append([pupil.infer(c.u, c.v, keys[c.held]) for c in audit])
    return dict(ledger=records, asked=pupil.log[-91:], held=checks, size=pupil.payload(),
                elapsed=perf_counter()-tic)


def run(job: tuple[int, str]) -> tuple:
    seed, arm = job
    pupil = study.Examiner(arm)
    with patch.object(trial, 'Pupil', lambda name: pupil), patch.object(trial.prior.study, 'game', study.game):
        _, _, original = trial.run(job)
    prev = past()[str(seed)][arm]
    for key in ('ledger', 'snapshots', 'held'):
        assert original[key] == prev[key]
    assert pupil.log == prev['asked']
    rows = schedule(seed)
    archive = [t for t, _, _ in trial.schedule(seed)[0][10:18]]
    record = dict(words=len(pupil.words))
    if arm == 'isolate':
        assert len(pupil.words) == 84
        baseline = study.Examiner()
        baseline.words.update(pupil.words)
        baseline.index.update({w: j for j, w in enumerate(baseline.words)})
        # The inherited integrity check counts verified labels. Rebuild only the counts.
        for h in baseline.words.values():
            baseline.memory.counts[h] += 1
        record['lexicon'] = stage(seed, baseline, rows, [])
    record['full'] = stage(seed, pupil, rows, archive)
    record['clock'] = {k: val.pop('elapsed') for k, val in record.items()
                       if k in ('full', 'lexicon')}
    return seed, arm, record


if __name__ == '__main__':
    past()
    study.table()
    trial.collect(FILE, SEEDS, PAPER, ARMS, run, inputs)
