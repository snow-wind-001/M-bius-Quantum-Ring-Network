"""Replay paid E45 pairs into shared parameters. No exam enters the training loop."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from analysis import soundings45_trace_audit as prior
from experiments import berth_text
from mqr.studies import strait46_guard as guard

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis/results'
OUT = DATA/'strait46_guard_train.json'
SEEDS = prior.SEEDS
ARMS = tuple(f'{access}_{mode}' for access in ('id', 'public') for mode in guard.MODES)
STATS = ('raw', 'norm', 'rank', 'active', 'conflict', 'reversed', 'drift', 'residual', 'capped')


def digest(path: Path) -> str:
    return prior.digest(path)


def inputs() -> dict:
    """Link a specific audited set of teaching transcripts and public Qwen cues."""
    locked = json.loads(prior.OUT.read_bytes())
    files = [Path(__file__), Path(guard.__file__), ROOT/'mqr/studies/cove_student.py',
             ROOT/'analysis/strait46_guard_plan.md', prior.OUT, Path(prior.__file__),
             ROOT/'analysis/strait41_alias_audit.py', berth_text.FILE, Path(berth_text.__file__)]
    berth_text.load()
    for seed in SEEDS:
        path = prior.DIR/f'{seed}_pair_memory.json'
        prior.check(locked['logs'][str(path.relative_to(ROOT))] == digest(path), 'wrong transcript')
        files.append(path)
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def receipts(seed: int) -> list:
    """Public key classes and actual paid comparisons, with hidden target discarded."""
    data = json.loads((prior.DIR/f'{seed}_pair_memory.json').read_bytes())
    prior.check(data['arm'] == 'pair_memory' and data['seed'] == seed, 'bad source')
    classes = [(prior.NAMES.index(alias), cue) for _, alias, _, cue, _ in prior.script(seed)]
    lessons = []
    for game in data['record']['games']:
        if game['review']:
            continue
        prior.check(game['idx'] == len(lessons), 'course order')
        offers = []
        for e in game['events']:
            if not e['buy']:
                prior.check(e['bit'] is None, 'unpaid answer')
                continue
            a, b = e['ij']
            d = np.subtract(e['x'][b], e['x'][a])
            offers.append((d, e['points'][b] < e['points'][a], e['bit']))
        prior.check(2 <= len(offers) <= 4, 'teaching budget')
        lessons.append((*classes[len(lessons)], offers))
    prior.check(len(lessons) == 18, 'incomplete stream')
    return lessons


def replay(arm: str, lessons: list, direct: bool = False) -> tuple[dict, list]:
    """Record pre-answer choices, full parameter history and post-update anchor checks."""
    access, mode = arm.split('_')
    model = guard.Shared(mode, direct)
    theta = np.zeros((73, 42))
    observed = np.zeros((72, len(STATS)))
    correct = np.zeros(72, bool)
    margins = np.zeros(18)
    timing = []
    n = 0
    keys, fees = [], []
    for i, (alias, explicit, offers) in enumerate(lessons):
        x = guard.key(alias, explicit, i+1 if access == 'id' else None)
        keys.append(x)
        model.begin(x)
        fees.append(len(offers))
        for delta, tie, answer in offers:
            start = perf_counter_ns()
            gap = delta@model.predict(x)
            choice = bool(tie if abs(gap) <= 1.e-12 else gap > 0.)
            after = perf_counter_ns()
            step = model.update(delta, answer)
            timing.append((after-start, perf_counter_ns()-after))
            correct[n] = choice == answer
            theta[n+1] = model.theta
            observed[n] = [step[field] for field in STATS]
            n += 1
        margins[i] = model.close()
    archived = model.anchors.rows()
    np.testing.assert_allclose(archived[:, -1], margins, rtol=0., atol=1.e-12)
    prior.check(len(model.anchors.blocks) == 3, 'ring count')
    return dict(theta=theta, steps=observed, correct=correct, archived=archived,
                x=np.array(keys), paid=np.array(fees), peak=np.array(model.peak)), timing


def compare(record: dict, control: dict) -> dict:
    """Compare a direct, non-rotating archive without accepting a different action."""
    errors = {}
    for k in ('theta', 'archived'):
        errors[k] = float(np.abs(record[k]-control[k]).max())
        prior.check(errors[k] < 1.e-8, f'different direct path {errors}')
    for k in ('x', 'paid', 'correct', 'peak'):
        np.testing.assert_array_equal(record[k], control[k])
    return errors


def save(out: Path, summary: dict, arrays: dict, clocks: dict | None = None) -> None:
    """Verify existing numerical values and keep the original clocks on reruns."""
    target = out.with_suffix('.npz')
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            prior.check(set(saved.files) == set(arrays), 'archive contents')
            for k, value in arrays.items():
                np.testing.assert_array_equal(saved[k], value)
    else:
        with target.open('xb') as file:
            np.savez_compressed(file, **arrays)
    result = dict(summary, arrays=digest(target))
    if out.exists():
        old = json.loads(out.read_bytes())
        old.pop('timings', None)
        prior.check(old == result, 'report changed')
    else:
        if clocks is not None:
            result['timings'] = clocks
        with out.open('x') as file:
            json.dump(result, file, ensure_ascii=False, indent=1, allow_nan=False)


def main() -> None:
    original = inputs()
    sequences = [receipts(seed) for seed in SEEDS]
    arrays, checks, clocks = {}, {}, {}
    for arm in ARMS:
        entries, times, maximum = [], [], {}
        for lessons in sequences:
            item, timing = replay(arm, lessons)
            direct, _ = replay(arm, lessons, direct=True)
            for k, value in compare(item, direct).items():
                maximum[k] = max(value, maximum.get(k, 0.))
            times.extend(timing)
            entries.append(item)
        prior.check(len(times) == 1135, 'different payment')
        for k in entries[0]:
            arrays[f'{arm}_{k}'] = np.stack([item[k] for item in entries])
        np.testing.assert_array_equal(arrays[arm+'_paid'], arrays['id_plain_paid'])
        clocks[arm] = dict(median_ns=np.median(times, axis=0).tolist(),
                           p95_ns=np.percentile(times, 95, axis=0).tolist())
        checks[arm] = maximum
        print(arm, maximum, flush=True)
    prior.check(inputs() == original, 'source changed')
    save(OUT, dict(sources=original, stats=list(STATS), seeds=list(SEEDS), controls=checks), arrays, clocks)


if __name__ == '__main__':
    main()
