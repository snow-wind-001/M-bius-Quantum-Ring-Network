"""Count actual feedback requests. Scores on withheld actions stay outside learning."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

from experiments.relay_online import (FORMS, OUT, curriculum, design, load_inputs, material,
                                      test_accuracy)
from mqr.studies.relay_student import Learner, Query
from mqr.studies.relay_route import RouteLearner
from mqr.studies.bridge_board import labels
from mqr.studies.relay_arena import Episode

ARMS = {'fixed': (2, 4), 'two': (2, 2), 'one': (1, 2), 'plain': (0, 2), 'three_windows': (2, 3)}


def lesson(student: Learner, batches: list[Episode], prompts: list[Query], rule: int,
           minimum: int, protect: bool, keep_direction: bool,
           audit: Callable[[], None] | None = None, *, policy: str = 'stop') -> list[dict]:
    """Commit all moves. The gate sees only paid pre-update hits, never offline audits."""
    if not 1 <= minimum <= len(batches) or len(batches) != len(prompts):
        raise ValueError('Invalid teaching schedule')
    if policy not in ('stop', 'novel', 'first_three'):
        raise ValueError('Unknown feedback policy')
    last_paid = None
    seen = set()
    stopped = False
    trace = []
    for j, (ep, q) in enumerate(zip(batches, prompts), 1):
        x = design(ep.states[student.search.selected])
        signs = np.where(student.score(x, q) >= 0, 1, -1)
        games = ep.commit(signs)
        row = dict(actions=signs.tolist(), paid_hits=None)
        key = q.cue.tobytes()
        if not stopped and (policy != 'novel' or key not in seen):
            seen.add(key)
            ok = ep.grade(games, rule)
            target = np.where(ok, signs, -signs)
            row['paid_hits'] = int(ok.sum())
            student.learn(ep.states, q, target)
            stopped = ((policy == 'stop' and j >= minimum and row['paid_hits'] >= 14)
                       or (policy == 'first_three' and j == 3))
            last_paid = (ep.states, q, target)
        trace.append(row)
        if audit is not None:
            audit()
    if protect and last_paid is not None:
        student.retain(*last_paid, store_direction=keep_direction)
    return trace


def study(seed: int, axis: int, forms: list, data: tuple, *,
          arms: dict = ARMS, align: bool = False) -> list[dict]:
    progress, terminal, batches = data
    schedule = curriculum(seed, axis, 'related')
    old = (RouteLearner(32, align=True, continuity=False, seed=seed*2+axis, shared=.25)
           if align else Learner(32, seed=seed*2+axis, shared=.25))
    tracks, bank = [], []
    for i, rule in schedule[:2]:
        for j, ep in enumerate(batches[i]):
            q = forms[FORMS[j % 4]][rule]
            lesson(old, [ep], [q], rule, 1, j == 7, j == 7)
            if old.directions:
                bank.extend(old.directions)
                old.directions = []
            for track, (_, r) in zip(tracks, schedule):
                track.append(test_accuracy(old, forms[0][r], r, progress))
        tracks.append([test_accuracy(old, forms[0][rule], rule, progress)])
    if old.n != 256 or len(bank) != 2:
        raise AssertionError('Incomplete prior')
    results = []
    for arm, (count, minimum) in arms.items():
        policy = minimum if isinstance(minimum, str) else 'stop'
        if policy != 'stop':
            minimum = 4
        model = deepcopy(old)
        model.directions = bank[:count]
        track = deepcopy(tracks)
        traces, paid = [], []
        for i, rule in schedule[2:]:
            prompts = [forms[f][rule] for f in FORMS]
            # Snapshot old accuracy after each update. No audit label enters the gate.
            def observe_window() -> None:
                for line, (_, r) in zip(track, schedule):
                    line.append(test_accuracy(model, forms[0][r], r, progress))

            trace = lesson(model, batches[i], prompts, rule, minimum, i == 2, False,
                           observe_window, policy=policy)
            traces.append(trace)
            paid.append(16*sum(t['paid_hits'] is not None for t in trace))
            track.append([test_accuracy(model, forms[0][rule], rule, progress)])
        if model.n != 256+sum(paid):
            raise AssertionError('Incorrect label ledger')
        end = [[test_accuracy(model, f[rule], rule, terminal) for f in forms]
               for _, rule in schedule]
        for trace, (i, rule) in zip(traces, schedule[2:]):
            for row, ep in zip(trace, batches[i]):
                row['offline_hits'] = int(np.sum(row['actions'] == labels(ep.moves[:, :4], rule)))
                if row['paid_hits'] not in (None, row['offline_hits']):
                    raise AssertionError('Grading and offline audit disagree')
        old_loss = max(t[0]-min(t) for t in track[:2])
        keep = min(min(t) for t in track[:2]) >= .8 and old_loss <= .05 and min(
            p[0] for p in end[:2]) >= .8
        joint = keep and min(t[-1] for t in track[2:]) >= .8 and min(p[0] for p in end[2:]) >= .8
        held = np.array(end)[:, 3:]
        misses = sum(n < 64 and e[0] < .8 for n, e in zip(paid, end[2:]))
        metrics = dict(new=sum(paid), total=model.n, early=sum(n < 64 for n in paid),
                       misses=misses, pre=sum(t['offline_hits'] for tr in traces for t in tr)/128,
                       first=end[2][0], second=end[3][0], old=float(np.mean(np.array(end)[:2, 0])),
                       forgetting=old_loss, joint=int(joint), keep=int(keep),
                       heldout=float(held.mean()), new_heldout=float(held[2:].mean()),
                       robust=int(joint and held.min() >= .8))
        results.append(dict(seed=seed, axis=axis, arm=arm, metrics=metrics,
                            paid=paid, traces=traces, track=track, end=end,
                            cost=model.cost(), updates=model.log[16:]))
    return results


def summarize(records: list[dict], arms: dict = ARMS, reference: str = 'fixed',
              seed: int = 6815) -> dict:
    """Seed-clustered, parity-stratified paired differences against a chosen reference."""
    seeds = sorted(set(r['seed'] for r in records))
    index = {(r['seed'], r['axis'], r['arm']): r['metrics'] for r in records}
    if len(records) != len(index) or len(index) != len(arms)*len(seeds)*2:
        raise ValueError('Incomplete or duplicate records')
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(np.array(seeds) % 2 == k) for k in range(2)]
    ids = np.hstack([rng.choice(s, (10000, len(s))) for s in strata])
    out = {}
    for arm in arms:
        out[arm] = {}
        for key in records[0]['metrics']:
            def values(name: str) -> np.ndarray:
                return np.array([[index[s, a, name][key] for a in (0, 1)] for s in seeds]).mean(1)
            val = values(arm)
            delta = val-values(reference)
            out[arm][key] = dict(mean=float(val.mean()), difference=float(delta.mean()),
                                 ci=np.quantile(delta[ids].mean(1), [.025, .975]).tolist())
    return out


def main() -> None:
    event, p = load_inputs()
    records = []
    for seed in range(6801, 6833):
        data = material(seed, event)
        for axis in (0, 1):
            records.extend(study(seed, axis, p['cue'], data))
    files = [Path(__file__), Path('analysis/relay_budget_plan.md'), Path('experiments/relay_online.py'),
             Path('mqr/studies/relay_student.py'), Path('mqr/studies/relay_arena.py')]
    result = dict(sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  summary=summarize(records), records=records)
    (OUT/'relay_budget.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
    for k, a in result['summary'].items():
        print(k, {n: round(v['mean'], 5) for n, v in a.items()})


if __name__ == '__main__':
    main()
