"""Retrospective control: preserve the norm of *every* source-protected target step."""
from __future__ import annotations

from copy import deepcopy
import json

import numpy as np

from experiments import tidal_engine as sim, tidal_engine_score as score
from experiments.tidal_engine_dev import Delay, GoBoard, public, save
from mqr.studies.tidal_engine_online import DIM, Student, margins, require

PLAN = sim.ROOT / 'analysis/tidal_engine_guard_plan.md'
LOCK = 'ff9e6bdd47cbd94665189dddf55dca746bbefef8492246b70878b4081eb6681c'
OUT = sim.DATA / 'tidal_engine_guard.json'
KINDS = ('shared', 'free', 'equal', 'random', 'far')


def sample(history: list, pair: list, prior: list) -> tuple:
    b, d = GoBoard(10), Delay(8)
    for p in history:
        b.play(p)
        if p < 100:
            d.push(p)
    profile = public(b, d, pair)
    return margins(profile, pair, prior), profile[2].fallback


def choose(kind: str, old: Student, seed: int) -> Student:
    frozen = deepcopy(old)
    if kind == 'far':
        options = [(i, abs(x @ frozen.w)) for i, (x, y) in enumerate(old.examples)
                   if y * x @ frozen.w > 0]
    frozen.switch()
    k = len(frozen.targets)
    if kind in ('free', 'equal'):
        frozen.anchors = np.empty((0, DIM))
    elif kind == 'random':
        rng = np.random.default_rng(seed + 304017)
        frozen.anchors = np.linalg.qr(rng.normal(size=(DIM, k)))[0].T.copy()
    elif kind == 'far':
        rows = []
        for ix, _ in sorted(options, key=lambda t: -t[1]):
            candidate = np.array(rows + [old.examples[ix][0]])
            if np.linalg.cond(candidate) < 1.e4:
                rows.append(old.examples[ix][0])
            if len(rows) == k:
                break
        require(len(rows) == k, 'same protected rank')
        frozen.anchors = np.array(rows)
    frozen.targets = frozen.anchors @ frozen.w
    return frozen


def matched_step(model: Student, bit: int, size: float) -> float:
    """Match actual displacement. A scalar rescaling stays in the projected nullspace."""
    before = model.w.copy()
    step = model.settle(bit)
    require((step > 0) == (size > 0), 'zero step')
    if size > 0:
        model.w[:] = before + (model.w - before) * (size / step)
    actual = float(np.linalg.norm(model.w - before))
    require(abs(actual - size) < 1.e-12, 'length')
    require(np.max(abs(model.anchors @ model.w - model.targets), initial=0.) < 1.e-9,
            'rescaled constraint')
    return actual


def trajectory(stream: dict, seed: int, prior: list) -> dict:
    s = stream['source']
    old = Student('shared', s)
    arms, trace = {}, {}
    games = stream['games']['common'] + stream['games']['shared'][:6]
    for i, g in enumerate(games):
        if i == 6:
            arms = {k:choose(k, old, seed) for k in KINDS}
            trace = {k:dict(weights=[old.w.copy()], lengths=[]) for k in KINDS}
        for t, e in zip(sim.AT, g['events'], strict=True):
            if not e['buy']:
                continue
            x, fallback = sample(g['history'][:t], e['pair'], prior)
            for k, model in (arms or {'shared':old}).items():
                pick, _, z = model.offer(x[e['code'] // 2], e['code'], fallback, paired=True)
                bit = e['ok'] * (1 if e['move'] == pick else -1)
                if k in ('shared', 'free'):
                    step = model.settle(bit)
                else:
                    step = matched_step(model, bit, e['step'])
                if k == 'shared':
                    require(step == e['step'] and z == e['score'], 'protected path')
                if arms:
                    trace[k]['weights'].append(model.w.copy())
                    trace[k]['lengths'].append(step)
        if i == 8:
            for a in trace.values():
                a['first'] = a['weights'][-1]
    return trace


def worst(differences: np.ndarray, counts: np.ndarray, strict: np.ndarray) -> tuple:
    """[time,board] accuracy loss relative to switch. Recompute max within each redraw."""
    cols = strict & np.any(differences != 0., axis=0)
    if not cols.any():
        return 0., np.zeros(len(counts))
    d = differences[:, cols]
    return float(d.sum(1).max() / strict.sum()), (counts[:, cols] @ d.T).max(1) / (counts @ strict)


def main() -> None:
    require(sim.digest(PLAN) == LOCK, 'plan')
    raw = json.loads(sim.OUT.read_text())
    results = json.loads(score.OUT.read_text())
    require(raw['inputs'] == sim.inputs() and results['archive'] == sim.digest(sim.OUT), 'data')
    prior = sim.nets()['point']
    records = [raw['panels'][str(i)] for i in range(sim.N)]
    x, fallback = (np.stack(v) for v in zip(*(sample(r['history'], r['pair'], prior) for r in records)))
    truth = np.array([[sim.answer(op, r['pair'], r['verdict']) for r in records] for op in (0, 2)])
    students = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    source = np.array([s['source'] for s in students])
    boot = score.Bootstrap(source, sim.N, 305000)
    rows = {k:[] for k in KINDS}
    for seed, student in zip(sim.SEEDS, students, strict=True):
        s = student['source']
        for k, path in trajectory(student, seed, prior).items():
            def correct(f: int, w: np.ndarray):
                v = w @ x[:, f].T
                return np.where(truth[f] < 0, .5, (np.where(v == 0., fallback, v) > 0) == truth[f])
            old = correct(s, np.array(path['weights']))
            new = correct(1-s, path['first'])
            point, resamples = worst(old[0] - old, boot.test, truth[s] >= 0)
            rows[k].append(dict(worst=point, boot=resamples, end=new, lengths=path['lengths']))
    totals, contrasts, record = {}, {}, {}
    for k in KINDS:
        def estimate(names: list):
            paired = []
            for s in (0, 1):
                ix = boot.index[s]
                def summary(name):
                    group = [rows[name][i] for i in ix]
                    pt = np.mean([r['worst'] for r in group])
                    rep = np.array([r['boot'] for r in group]).T
                    fixed = np.array([r['worst'] for r in group])
                    end = boot.draw(np.array([r['end'] for r in rows[name]]), truth[1-s] >= 0, s)
                    return [(pt, (rep * boot.students[s]).sum(1)), (pt, boot.students[s] @ fixed), end]
                q = summary(names[0])
                if len(names) == 2:
                    q = [score.delta(a,b) for a,b in zip(q,summary(names[1]),strict=True)]
                paired.append(q)
            return {t:score.combined([paired[0][j], paired[1][j]])
                    for j,t in enumerate(('worst','fixed_worst','end'))}
        totals[k] = estimate([k])
        if k != 'shared':
            contrasts[k] = estimate(['shared', k])
        if k in ('shared', 'free'):
            for metric in ('worst', 'end'):
                require(abs(totals[k][metric]['both'][0] -
                            results['estimates'][k][metric]['both'][0]) < 1.e-10, 'audit')
        record[k] = [dict(worst=r['worst'], lengths=r['lengths']) for r in rows[k]]
        print(k, 'length', np.mean([sum(r['lengths']) for r in rows[k]]),
              {z:t['both'] for z,t in totals[k].items()}, flush=True)
    save(OUT,dict(plan=LOCK, source=sim.digest(score.OUT), trials=record,
                  estimates=totals, diff=contrasts))


if __name__ == '__main__':
    main()
