"""Check frozen E46 updates using unrounded anchors and an independent score path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import soundings45_trace_audit as original
from analysis import strait41_score as point

DATA = original.DATA
OUT = DATA/'strait46_guard_audit.json'
ROOT = DATA.parents[1]
check = original.check
OPENINGS = np.arange(0, 120, 10)


def read(name: str, paths: list) -> dict:
    path = DATA/f'strait46_guard{name}.json'
    report = json.loads(path.read_bytes())
    paths.append(path)
    for file, digest in report['sources'].items():
        check(original.digest(ROOT/file) == digest, 'changed source '+file)
    if 'arrays' in report:
        archive = path.with_suffix('.npz')
        check(original.digest(archive) == report['arrays'], 'array hash')
        paths.append(archive)
    return report


def address(alias: str, cue: int, number: int | None) -> np.ndarray:
    pos = original.NAMES.index(alias)
    angle = 2*np.pi*(number or (pos*3+cue+1))/19.
    v = np.exp(1j*np.arange(1, 5)*angle)/2
    return np.r_[np.eye(3)[pos], np.eye(3)[cue], v.real, v.imag]/np.sqrt(3.)


def check_history(mode: str, tasks: list, record: dict, states: np.ndarray, archived: np.ndarray,
                  counts: np.ndarray, steps: np.ndarray, online: np.ndarray) -> dict:
    """Reconstruct every raw margin from the actual paid point pair and frozen parameters."""
    i = checks = breaches = 0
    lowest, err, actual = 1., 0., 0.
    old, floors = [], []
    for lesson, game in enumerate(g for g in record['games'] if not g['review']):
        _, alias, _, explicit, _ = tasks[lesson]
        x = address(alias, explicit, lesson+1 if mode.startswith('id_') else None)
        p = np.full(6, 1./6)
        candidates = []
        for e in game['events']:
            if not e['buy']:
                continue
            previous, current = states[i:i+2].reshape(2, 3, 14)
            a, b = e['ij']
            raw = np.subtract(e['x'][b], e['x'][a])
            result = raw @ previous @ x
            pred = e['points'][b] < e['points'][a] if abs(result) <= 1.e-12 else result > 0.
            check((pred == e['bit']) == online[i], 'prediction timing')
            z = raw*(1 if e['bit'] else -1)
            mass = p*(.03+.94/(1.+np.exp(-12*np.r_[z, -z])))
            p = .997*mass/mass.sum()+.0005
            target = p[:3]-p[3:]
            v = target-previous@x
            step = float(np.linalg.norm(current-previous))
            check(abs(steps[i, 0]-np.linalg.norm(v)) < 1.e-10, 'raw step')
            check(abs(step-steps[i, 1]) < 1.e-10 and step <= np.linalg.norm(v)+1.e-10,
                  'actual length')
            check(np.linalg.norm(current@x-target) <= np.linalg.norm(v)+1.e-10, 'new loss')
            if mode.endswith('plain'):
                check(np.linalg.norm(current@x-target) < 1.e-10, 'plain fit')
            if np.linalg.norm(z) > 1.e-10:
                candidates.append(z/np.linalg.norm(z))
            if old:
                m = np.array(floors)
                got = np.asarray(old)@current.ravel()
                difference = got-.75*m
                checks += len(old)
                actual = min(actual, float(difference.min()))
                lowest = min(lowest, float((got/m).min()))
                err = max(err, float(np.abs(got-m).max()))
                breaches += int((difference < -1.e-9).sum())
                if mode.endswith(('project', 'lift')):
                    check(err < 1.e-8, 'raw equality violation')
                if mode.endswith(('slack', 'preserve', 'project', 'lift')):
                    check((got > 0.).all() and actual >= -1.e-9, 'raw interval violation')
            i += 1
        check(i == counts[:lesson+1].sum(), 'snapshot count')
        y = states[i].reshape(3, 14)@x
        eligible = [r for r in candidates if r@y > 1.e-7]
        selected = min(eligible, key=lambda r: round(float(r@y), 10)) if eligible else np.zeros(3)
        margin = float(selected@y)
        check(np.max(np.abs(np.r_[x, selected, margin]-archived[lesson])) < 1.e-11, 'anchor')
        if eligible:
            old.append(np.outer(selected, x).ravel())
            floors.append(margin)
    return dict(checks=checks, breaches=breaches, minimum=lowest, slack=actual, error=err)


def boards() -> tuple:
    """Mix point scores first, then apply signed pair differences."""
    rows = original.panels.panel.load('online')
    pts = np.array([row['points'] for row in rows])
    labels = point.fields(np.array([row['ownership'] for row in rows]), pts, True)
    correct = {s: point.picks(s*labels, pts, True) for s in (1, -1)}
    with np.load(original.MAPS, allow_pickle=False) as cache:
        features = point.fields(cache['online_pair_scores'], pts)
    return pts, correct, features


def rescore(mode: str, tasks: list, states: np.ndarray, fees: np.ndarray, hits: np.ndarray,
            bank: tuple) -> int:
    """Recheck all current tests and every tenth opening on every later paid step."""
    pts, answers, scores = bank
    subset = (OPENINGS[:, None]*3+np.arange(3)).ravel()
    n = int(fees.sum())
    count, start = 0, 0
    for i, (target, alias, axis, cue, sign) in enumerate(tasks):
        x = address(alias, cue, i+1 if mode.startswith('id_') else None)
        weights = states[:n+1].reshape(-1, 3, 14) @ x
        end = start+fees[i]
        selected = (3*np.arange(3)+cue) if not axis else 3*cue+np.arange(3)
        for times, cases, indices in ((slice(start, end+1), np.arange(360), np.arange(120)),
                                      (slice(end+1, n+1), subset, OPENINGS)):
            w = weights[times]
            if not len(w):
                continue
            score = w @ scores[selected][:, cases].reshape(3, -1)
            response = point.picks(score.reshape(len(w), -1, 16), pts[cases])
            recorded = hits[i, times][:, indices]
            truth = answers[sign][target, cases]
            tally = (response == truth).reshape(len(w), -1, 360).sum(axis=2)
            check(np.array_equal(tally, recorded), 'opening mismatch')
            count += tally.size
        start = end
    return count


def summarize(mode: str, raw: dict, result: np.ndarray, report: dict, bank: tuple) -> dict:
    ledger = report['ledger'][mode]
    estimates = report['estimates'][mode]
    paid, steps, correct, states, archived = [raw[mode+'_'+k]
        for k in ('paid', 'steps', 'correct', 'theta', 'archived')]
    checks = []
    observations = 0
    averages = []
    for user, seed in enumerate(original.SEEDS):
        data = json.loads((original.DIR/f'{seed}_pair_memory.json').read_bytes())
        tasks = original.script(seed)
        stats = check_history(mode, tasks, data['record'], states[user], archived[user],
                              paid[user], steps[user], correct[user])
        checks.append(stats)
        observations += rescore(mode, tasks, states[user], paid[user], result[user], bank)
        n = paid[user].sum()
        for i, end in enumerate(paid[user].cumsum()):
            start = end-paid[user, i]
            path = result[user, i, start:n+1].sum(-1).astype(int)
            now = path[:paid[user, i]+1]
            if i < 15:
                worst = path[paid[user, i]:].min()
                averages.append([(now[-1]-worst)/43200, worst/43200, np.nan])
            else:
                last = 0
                for j, count in enumerate(now):
                    if count < 34560:
                        last = j+1
                averages.append([np.nan, np.nan, last if now[-1] >= 34560 else 5])
    observed = np.nanmean(averages, axis=0)
    keys = ['old_loss', 'old_min', 'novel_stable']
    check(np.max(np.abs(observed-[estimates[k][0] for k in keys])) < 1.e-12, 'point estimates')
    check(sum(item['checks'] for item in checks) == ledger['checked'], 'constraint count')
    return dict(opening_counts=observations, minimum=min(item['minimum'] for item in checks),
                raw_slack=min(item['slack'] for item in checks),
                violations=sum(item['breaches'] for item in checks),
                equality_error=max(item['error'] for item in checks))


def main() -> None:
    paths = [Path(__file__), Path(point.__file__), original.MAPS]
    read('_train', paths)
    read('_exam', paths)
    primary = read('', paths)
    extra = read('_slack', paths)
    bank = boards()
    audit = {}
    for report, suffix, grades in ((primary, '_train', '_exam'), (extra, '_slack', '_slack')):
        with (np.load(DATA/f'strait46_guard{suffix}.npz', allow_pickle=False) as raw,
              np.load(DATA/f'strait46_guard{grades}.npz', allow_pickle=False) as arrays):
            for mode in report['ledger']:
                audit[mode] = summarize(mode, raw, arrays[mode], report, bank)
                print(mode, audit[mode], flush=True)
    result = dict(audit=audit, sources={str(p.relative_to(ROOT)): original.digest(p) for p in paths})
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'inconsistent audit')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
