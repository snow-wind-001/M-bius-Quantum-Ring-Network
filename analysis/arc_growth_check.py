"""Independent analytical replay of paid labels, admissions, occupancy and exams."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import arc_growth as first
from experiments import arc_growth_trim as second
from experiments.arc_growth_games import digest, stream
from experiments.arc_growth_trim_games import get
from mqr.studies.arc_growth import lower

SUMMARY = first.RESULT.with_name('arc_growth_check.json')
FOCUS = [2, 4, 10]
SHIFT = [1, 5, 8]


def closed(data: tuple, mode: str) -> np.ndarray:
    """Closed-form FP64 Fourier sum computed from the raw board coordinates."""
    moves, q, programs, truth, noise = data
    points = moves[:, :72].astype(int)
    x = (points // 10 + 4*(points % 10) > 22).reshape(-1, 3, 24)
    assert np.all(x.reshape(-1, 3, 12, 2).sum(2) == 6)
    addr = (q[:, None, None] + np.arange(24)) % 24
    exact = np.take_along_axis(x, addr, 2).reshape(len(q), 72)
    if len(programs) == 72:
        assert np.array_equal(exact, truth)
    else:
        targets = np.repeat(programs, 64)
        correct = exact[np.arange(len(q)), targets]
        assert np.array_equal(truth[targets >= 0], correct[targets >= 0])
    if mode == 'bits' or mode.endswith('clean'):
        return exact
    theta = np.pi / 12 * np.arange(1, 12)[:, None] * np.arange(23, -1, -1)
    base = np.empty((22, 24))
    base[::2] = np.cos(theta) / np.sqrt(12)
    base[1::2] = np.sin(theta) / np.sqrt(12)
    if mode == 'oblique':
        base[1::2] *= 4
        base *= np.sqrt(2 / 17)
    assert np.isclose(np.sum(base**2), 22)
    w = np.linalg.solve(base @ base.T + 11/48 * np.eye(22), base)
    scores = ((2.*x - 1) @ base.T + .5*noise) @ w
    return np.take_along_axis(scores > 0, addr, 2).reshape(len(q), 72)


def nominate(fit: np.ndarray, prior: int | None) -> tuple:
    """Break ties by previous offset, segment order, then integer phase."""
    score = fit.max(axis=1)
    phase = fit.argmax(axis=1)
    if prior is not None:
        phase[fit[:, prior] == score] = prior
    best = max(range(len(fit)), key=lambda i: (score[i], phase[i] == prior))
    return phase, best


def audit(records: list, name: str, raw: np.ndarray, truth: np.ndarray,
          programs: np.ndarray, table: np.ndarray) -> None:
    """Reconstruct without instantiating a student. No use of future judgments."""
    cfg = (first.CONFIG | second.POLICIES)[name]
    owned = set(range(3)) if cfg.search == 'full' else {0}
    frozen, registered, prior = 0, {0}, None
    trim = name in ('trim', 'reserve')
    digital = name == 'queue'
    for lesson, rec in enumerate(records):
        initial, after, saved, trials, paid, packed, hit, work, shadow, made, peak, count, a, b = rec
        assert initial == frozen
        p = programs[lesson]
        if p >= 0:
            assert [a, b] == table[[initial, after], p].tolist()
        else:
            assert [a, b] == [-1, -1]
        pred = raw[64*lesson:64*lesson+64].reshape(64, 3, 24)
        y = truth[64*lesson:64*lesson+64]
        actions = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype='u1')).astype(bool)
        assert hit == (actions == y).sum()
        # Derive labels from the committed actions and paid correctness bits.
        receipts = actions[:paid] == y[:paid]
        labels = actions[:paid] == receipts
        active = frozen // 24
        preference = registered if trim else owned
        order = sorted(range(3), key=lambda i: (i != active, i not in preference, i))
        stages = [order] if trim or cfg.search == 'full' else [order[:1]]
        if not trim and cfg.search == 'serial':
            stages.append(order[1:])
        trial_index = cost = temporary = base = 0
        expected = None
        touched = set()
        for batch in stages:
            touched.update(batch)
            candidate = np.array(batch)
            fit = np.zeros((len(batch), 24), dtype=int)
            quick = []
            for j in range(16):
                phase, best = nominate(fit, prior)
                idx = base + j
                assert actions[idx] == pred[idx, candidate[best], phase[best]]
                fit += pred[idx, candidate] == labels[idx]
                cost += len(candidate)
                temporary += sum(int(k not in owned) for k in candidate)
                if j == 7:
                    if prior is not None:
                        quick = fit[:, prior].tolist()
                        if 8 in quick:
                            expected = int(24*candidate[quick.index(8)] + prior)
                    if trim:
                        assert trials[0] == [batch, quick, fit.max(1).tolist(),
                                             [0]*len(batch), expected]
                    if expected is not None:
                        if not trim:
                            assert trials[trial_index] == [batch, quick, [], [], expected]
                        break
                    if trim:
                        keep = fit.max(1) + 1 >= fit.max()
                        candidate, fit = candidate[keep], fit[keep]
            if expected is not None:
                base += 8
                break
            phase, best = nominate(fit, prior)
            if trim:
                assert trials[1] == [candidate.tolist(), quick, fit.max(1).tolist(),
                                     [0]*len(candidate), None]
                fit, candidate, phase = fit[[best]], candidate[[best]], phase[[best]]
                best = 0
            ix = slice(base + 16, base + 32)
            check = pred[ix, candidate, phase]
            assert np.array_equal(actions[ix], check[:, best])
            votes = (check == labels[ix, None]).sum(axis=0)
            winner = int(votes.argmax())
            if votes[winner] >= 13:
                expected = int(candidate[winner]*24 + phase[winner])
            if trim:
                assert trials[2] == [candidate.tolist(), quick, fit.max(1).tolist(),
                                     votes.tolist(), expected]
            else:
                assert trials[trial_index] == [batch, quick, phase.tolist(), votes.tolist(),
                                              expected]
            base += 32
            cost += 16*len(candidate)
            temporary += 16 * len(set(candidate)-owned)
            trial_index += 1
            if expected is not None:
                break
        assert paid == base
        if not digital:
            assert made == len(touched - owned) and peak == len(owned | touched)
            assert work == cost + (64-paid)*(3 if cfg.dense else 1)
            assert temporary == shadow
        else:
            assert work == shadow == made == peak == 0
        if expected is not None:
            frozen = expected
            if cfg.fast:
                prior = frozen % 24
            registered.add(frozen // 24)
            owned.add(frozen // 24)
        assert frozen == after and sorted(owned) == saved
        assert np.array_equal(actions[paid:], pred[paid:, frozen//24, frozen%24])


def replay(which: str) -> dict:
    old = which == 'first'
    experiment = first if old else second
    data = json.loads(experiment.RESULT.read_bytes())
    assert data['sources'] == (first.sources() if old else second.hashes())
    environment = first.load() if old else second.read()
    draw = stream if old else get
    panel = draw(experiment.PANEL)
    assert environment['data'][str(experiment.PANEL)] == digest(panel)
    tables = {}
    config = first.CONFIG if old else second.POLICIES
    for mode in {cfg.mode for cfg in config.values()}:
        answers = closed(panel, mode)
        table = np.count_nonzero(answers[:, :, None] == panel[3][:, None, :], axis=0)
        assert np.diag(table).tolist() == (data['held'][mode] if old else data['held'])
        tables[mode] = table
    for seed in experiment.SEEDS:
        source = draw(seed)
        assert environment['data'][str(seed)] == digest(source)
        rec = data['students'][str(seed)]
        assert rec['program'] == source[2].tolist()
        bank = {mode: closed(source, mode) for mode in tables}
        for name, cfg in config.items():
            audit(rec['paths'][name], name, bank[cfg.mode], source[3], source[2], tables[cfg.mode])
    return data


def metrics(paths: list, program: list, name: str) -> tuple:
    """Student-level estimands and pooled event counts, including every failure."""
    valid = np.array(program) >= 0
    f = lambda k: np.array([r[k] for r in paths])
    initial, end, fee, work = f(-2)/1536., f(-1)/1536., f(4), f(7)
    first_hit = np.where(initial >= .8, 0, np.where(end >= .8, fee, 65))
    stable = np.where(end < .8, 65, first_hit)
    results = dict(paid=fee.sum(), score=end[valid].mean(), active=f(6)[valid].mean()/64,
                   all_action=f(6).mean()/64, passrate=(end[valid] >= .8).mean(),
                   first=first_hit[valid].mean(), sustained=stable[valid].mean(),
                   histories=work.sum(), ring_steps=96*work.sum(), shadow=f(8).sum(),
                   created=f(9).sum(), peak=f(10).max(),
                   exact=((f(1) == program) & valid).sum()/valid.sum(),
                   final_owned=0 if name == 'queue' else len(paths[-1][2]),
                   owned=0. if name == 'queue' else np.mean([len(row[2]) for row in paths]),
                   first_course=fee[0], last_course=fee[-1])
    for group, index in [('transfer', FOCUS), ('shift', SHIFT), ('other_repeat', [7, 11]),
                         ('null', [3, 9])]:
        results[group + '_paid'] = fee[index].mean()
        results[group + '_action'] = f(6)[index].mean()/64
        if group != 'null':
            results[group + '_score'] = end[index].mean()
            results[group + '_first'] = first_hit[index].mean()
    times = [0, 8, 16, 32, 40, 64]
    for t in times:
        results[f'cum_{t}'] = (first_hit[valid] <= t).mean()
    counts = dict(active=0, sleeping=0, absent=0, right_active=0, right_sleeping=0,
                  right_absent=0, wrong_grow=0, unnecessary=0, null_grow=0, null_accept=0,
                  wrong_band=0, wrong_offset=0, reject=0, fast=0, valid_fast=0,
                  missing_at_end=int((end[valid] < .8).sum()),
                  never=int((first_hit[valid] == 65).sum()), grow=0)
    allocated = {0}
    if name in ('pool', 'reserve', 'dense', 'queue'):
        allocated = set(range(3))
    for row, truth in zip(paths, program):
        before, after, held, checks = row[:4]
        accepted = checks[-1][-1] is not None
        grown = set(held) != allocated
        assert not grown or accepted
        counts['grow'] += int(grown)
        counts['fast'] += int(accepted and row[4] in (8, 40))
        if truth < 0:
            counts['null_accept'] += int(accepted)
            counts['null_grow'] += int(grown)
        else:
            desired = truth // 24
            kind = ('active' if desired == before // 24 else
                    'sleeping' if desired in allocated else 'absent')
            counts[kind] += 1
            counts['right_' + kind] += int(accepted and after == truth)
            counts['wrong_grow'] += int(grown and after != truth)
            counts['unnecessary'] += int(grown and desired in allocated)
            counts['reject'] += int(not accepted)
            counts['wrong_band'] += int(accepted and after // 24 != desired)
            counts['wrong_offset'] += int(accepted and after // 24 == desired and after != truth)
            counts['valid_fast'] += int(accepted and row[4] in (8, 40))
        allocated = set(held)
    return results, counts


def stats(raw: dict, pairs: list) -> dict:
    out = {}
    matrix = {}
    for name, elapsed in raw['clock'].items():
        measures, events = zip(*(metrics(s['paths'][name], s['program'], name)
                                for s in raw['students'].values()))
        keys = list(measures[0])
        matrix[name] = np.array([[m[k] for k in keys] for m in measures], dtype=float)
        assert int(elapsed[2]) == sum(m['paid'] for m in measures)
        out[name] = dict(mean=dict(zip(keys, matrix[name].mean(0).tolist())),
                         counts={k: sum(m[k] for m in events) for k in events[0]},
                         train_us=elapsed[0]*1e6/elapsed[2], infer_us=elapsed[1]*1e6/elapsed[3],
                         ms_student=sum(elapsed[:2])*1e3/len(measures))
    n = len(raw['students'])
    rng = np.random.default_rng(3149001)
    sample = rng.integers(n, size=(10000, n))
    weight = np.stack([np.bincount(row, minlength=n) for row in sample])/n
    changes = {}
    for a, b in pairs:
        delta = matrix[a]-matrix[b]
        ci = np.percentile(weight @ delta, [2.5, 97.5], axis=0)
        changes[a+'-'+b] = dict(zip(keys, np.vstack([delta.mean(axis=0), ci]).T.tolist()))
    return dict(students=n, summary=out, contrasts=changes)


def main() -> None:
    cohort = replay('first')
    extra = replay('second')
    out = {
        'sources': {p.name: sha256(p.read_bytes()).hexdigest() for p in
                    (Path(__file__), first.RESULT, second.RESULT)},
        'bound': dict(eight=lower(8, 8), thirteen=lower(13, 16),
                      error=3*(2**-8 + 697/65536)),
        'first': stats(cohort, [('growth', b) for b in
                                ('one', 'dense', 'pool', 'no_prior', 'oblique', 'queue')]),
        'second': stats(extra, [('trim', b) for b in ('pool', 'reserve', 'growth')])}
    if SUMMARY.exists():
        assert json.loads(SUMMARY.read_bytes()) == out
    else:
        with SUMMARY.open('x') as f:
            json.dump(out, f, indent=2)
    for name in ('first', 'second'):
        for arm, r in out[name]['summary'].items():
            print(arm, *(round(r['mean'][k], 4) for k in ('paid', 'score', 'histories')))


if __name__ == '__main__':
    main()
