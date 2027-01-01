"""Matched, prequential Qwen3 two-choice history study. Run with BLAS threads=1."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.bridge_prompts import QUESTIONS
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student, unit

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.external/bridge_qwen.npz'
ARMS = ('related', 'fresh', 'one', 'other', 'plain', 'random', 'none', 'backtrack',
        'sum', 'replace', 'grow', 'both', 'unconditioned', 'symbolic')


def symbolic() -> Language:
    """An explicit colour-slot, row/column and question-ID baseline without Qwen."""
    rows, columns = np.divmod(np.arange(100), 10)
    event = unit(np.column_stack([np.eye(10)[rows], np.eye(10)[columns]]))
    return Language(np.stack([event, event]), np.tile(np.eye(12), (2, 1)),
                    np.zeros(24), np.ones(24))


def curriculum(seed: int, axis: int, arm: str) -> list[tuple[int, int]]:
    """Keep both target tasks and the observed moves fixed across prior conditions."""
    source = 1-axis if arm == 'other' else axis
    depth = {'fresh': 0, 'one': 1}.get(arm, 2)
    old = [(0, 2*source), (1, 2*source+1)][:depth]
    return old + [(2, 8+axis+2*(seed % 2)), (3, 10+axis-2*(seed % 2))]


def first_hit(scores: list[float]) -> int | None:
    return next((i*16 for i, val in enumerate(scores) if val >= .8), None)


def run(lm: Language, seed: int, axis: int, arm: str, drill: Drill,
        panels: tuple[np.ndarray, np.ndarray], batches: list[list[np.ndarray]],
        native: list) -> dict:
    """Use the same layouts per seed, including after skipping a prior task."""
    if arm not in ARMS:
        raise ValueError(arm)
    schedule = curriculum(seed, axis, arm)
    student = Student(symbolic() if arm == 'symbolic' else lm,
                      memory=arm if arm in ('sum', 'replace', 'grow', 'both') else 'signed',
                      guard=arm if arm in ('none', 'backtrack') else 'project',
                      composition=arm != 'plain', conditioned=arm != 'unconditioned')
    control = np.random.default_rng(seed*2+axis) if arm == 'random' else None
    progress, terminal = panels
    old_tracks, phases = [], []
    prediction_seconds, fit_seconds = 0., 0.
    probe_states = {}

    def score(q: int) -> float:
        key = tuple(student.signs)
        if key not in probe_states:
            probe_states[key] = student.state(progress)
        guess, _ = student.predict(probe_states[key], q)
        return float(np.mean(guess == labels(progress, q)))

    for phase, q in schedule:
        curve = [score(q)]
        hits = []
        for moves in batches[phase]:
            t0 = perf_counter()
            state = student.state(moves)
            actions, _ = student.predict(state, q)
            prediction_seconds += perf_counter() - t0
            correct = drill.act(moves, actions, q)
            y = np.where(correct, actions, -actions)
            hits.append(int(correct.sum()))
            t0 = perf_counter()
            student.feedback(state, q, y)
            fit_seconds += perf_counter() - t0
            curve.append(score(q))
            for task, track in old_tracks:
                track.append(score(task))
        if phase < 3:
            t0 = perf_counter()
            student.retain(state, q, y, reuse=phase < 2, random_control=control)
            fit_seconds += perf_counter() - t0
            old_tracks.append((q, [score(q)]))
        phases.append(dict(q=q, online=hits, progress=curve, n80=first_hit(curve)))

    # Terminal layouts are not used during fitting, selection or early stopping.
    test = student.state(terminal)
    for task in phases:
        q = task['q']
        target = labels(terminal, q)
        pred, shift = student.predict(test, q)
        task['terminal'] = float(np.mean(pred == target))
        if arm == 'related':
            native.append((np.full(len(test), q), shift, pred, target))
        if arm != 'symbolic':
            task['paraphrase'] = float(np.mean(student.predict(test, q+12)[0] == target))
        task['cleared'] = float(np.mean(student.predict(np.zeros_like(test), q)[0] == target))
        swapped = student.state(terminal[:, [2, 1, 0, 3]])
        task['black_swap'] = float(np.mean(student.predict(swapped, q)[0] != pred))
    for task, (_, track) in zip(phases, old_tracks):
        task['revisit'] = track
        task['forget'] = track[0]-min(track)
    old = phases[:-2]
    first, second = phases[-2:]
    kept = bool(old) and all(min(t['revisit']) >= .8 and t['forget'] <= .05 and
                             t['terminal'] >= .8 for t in old)
    joint = bool(len(old) == 2 and kept and first['n80'] is not None and
                 first['revisit'][-1] >= .8 and second['progress'][-1] >= .8 and
                 min(first['terminal'], second['terminal']) >= .8)
    ops = student.operations
    slack = [r['slack'] for r in ops if r['slack'] is not None]
    metrics = dict(
        hit=int(first['n80'] is not None),
        wait=64 if first['n80'] is None else first['n80'],
        retained=int(kept) if old else None, joint=int(joint) if len(old) == 2 else None,
        old_drop=max((t['forget'] for t in old), default=None),
        old_end=float(np.mean([t['terminal'] for t in old])) if old else None,
        first64=first['progress'][-1], first_return=first['revisit'][-1],
        first_end=first['terminal'], second_end=second['terminal'],
        both_end=int(min(first['terminal'], second['terminal']) >= .8),
        rewrite=first.get('paraphrase'), cleared=first['cleared'], flip=first['black_swap'],
        online_first=sum(first['online'])/64,
        labels=student.n, steps=len(ops), accepted=sum(r['accepted'] for r in ops),
        projected=sum(r['projected'] for r in ops), reduced=sum(r['halves'] > 0 for r in ops),
        length=sum(r['step'] for r in ops), slack_min=min(slack, default=None),
        infer_us=1e6*prediction_seconds/student.n, train_us=1e6*fit_seconds/len(ops))
    return dict(seed=seed, axis=axis, arm=arm, phases=phases, metrics=metrics,
                resources=student.resources(), updates=ops)


def summarize(rows: list[dict]) -> dict:
    """Pair axes inside seed. Resample seeds separately within each target order."""
    seeds = sorted(set(r['seed'] for r in rows))
    table = {(r['arm'], r['seed'], r['axis']): r['metrics'] for r in rows}
    if len(table) != len(rows) or len(rows) != len(ARMS)*len(seeds)*2:
        raise ValueError('Expected one result per arm, seed and axis')
    stats = {}
    for arm in ARMS:
        runs = [row for row in rows if row['arm'] == arm]
        ms = [row['metrics'] for row in runs]
        stats[arm] = {key: float(np.mean([m[key] for m in ms]))
                      for key in ms[0] if all(m[key] is not None for m in ms)}
        valid = all(m['joint'] is not None for m in ms)
        stats[arm]['both_axes_joint'] = (sum(all(table[arm, seed, ax]['joint']
                                                 for ax in (0, 1)) for seed in seeds)
                                        if valid else None)
        stats[arm]['joint_by_axis'] = ([sum(table[arm, seed, ax]['joint'] for seed in seeds)
                                       for ax in (0, 1)] if valid else None)
        if 'slack_min' in stats[arm]:
            stats[arm]['mean_min_slack'] = stats[arm].pop('slack_min')
            stats[arm]['min_slack'] = min(m['slack_min'] for m in ms)
        stats[arm]['resources'] = runs[0]['resources']
        stats[arm]['pass_curve'] = [sum(m['hit'] and m['wait'] <= n for m in ms)
                                    for n in range(0, 65, 16)]
    rng = np.random.default_rng(5243)
    samples = []
    for parity in (0, 1):
        ids = np.flatnonzero(np.asarray(seeds) % 2 == parity)
        samples.append(rng.choice(ids, (10000, len(ids))))
    indices = np.hstack(samples)
    def interval(values: np.ndarray) -> list[float]:
        means = values.reshape(-1, 2).mean(axis=1)
        bounds = np.quantile(means[indices].mean(axis=1), [.025, .975])
        return [float(means.mean()), *bounds.tolist()]
    comparisons = {}
    keys = ('wait', 'hit', 'first_end', 'old_drop', 'joint', 'both_end')
    for a, b in [('related', arm) for arm in ARMS[1:]] + [('one', 'fresh'), ('replace', 'grow')]:
        pairs = [(table[a, s, ax], table[b, s, ax]) for s in seeds for ax in range(2)]
        diffs = {key: interval(np.array([x[key]-y[key] for x, y in pairs]))
                 for key in keys if all(x[key] is not None and y[key] is not None for x, y in pairs)}
        ratios = [(y['wait']-x['wait'])/y['wait'] for x, y in pairs
                  if x['hit'] and y['hit'] and y['wait'] > 0]
        diffs.update(ratio_pairs=len(ratios), conditional_gain=float(np.mean(ratios)) if ratios else None)
        comparisons[a+'-'+b] = diffs
    return dict(arms=stats, delta=comparisons, seeds=seeds, axes_per_seed=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    start = perf_counter()
    with np.load(CACHE, allow_pickle=False) as data:
        if data['question_text'].tolist() != list(QUESTIONS) or data['event'].shape != (2, 100, 1024):
            raise ValueError('Mismatched question text or model cache')
    lm = Language.load(CACHE)
    rows, native = [], []
    for seed in (range(5101, 5105) if args.dev else range(5201, 5233)):
        drill = Drill(seed)
        panels = tuple(np.vstack([drill.draw() for _ in range(8)]) for _ in range(2))
        batches = [[drill.draw() for _ in range(n)] for n in (8, 8, 4, 4)]
        for axis in (0, 1):
            for arm in ARMS:
                rows.append(run(lm, seed, axis, arm, drill, panels, batches, native))
    report = summarize(rows)
    report.update(seconds=perf_counter()-start, cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),
                  numpy=np.__version__, sources={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                  for name in ('experiments/bridge_online.py', 'mqr/studies/bridge_student.py',
                               'mqr/studies/bridge_board.py', 'experiments/bridge_prompts.py')})
    suffix = '_dev' if args.dev else ''
    out = ROOT / 'analysis/results'
    fields = dict(zip(('question_id', 'shift', 'action', 'truth'),
                      (np.concatenate(t) for t in zip(*native))))
    np.savez(ROOT / f'.external/bridge_native{suffix}.npz', **fields)
    for name, obj in [('online', report), ('streams', rows)]:
        (out / f'bridge_{name}{suffix}.json').write_text(
            json.dumps(obj, allow_nan=False, separators=(',', ':')) + '\n')
    print('Paired runs', len(rows), 'seconds', round(report['seconds'], 2))
    for arm, val in report['arms'].items():
        print(arm, *(round(val.get(k, -1), 4) for k in
                     ('wait', 'hit', 'first_end', 'rewrite', 'old_drop', 'joint', 'projected')))


if __name__ == '__main__':
    main()
