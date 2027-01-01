"""Verify the E36A log and evaluate the entire sequence of students on a blind test."""
from __future__ import annotations

from hashlib import sha256
import json
import random

import numpy as np

from analysis.loom_score import interval, first
from experiments import cove_trial as c
from mqr.studies.cove_student import votes, WIDTH

OUT = c.go.OUT / 'cove_score.json'
TESTS = 512
STAGES = dict(first=slice(6), middle=slice(6, 12), last=slice(12, 18), all=slice(None))


def deck() -> tuple:
    """Generate 512 independent test records. Each is scored without using the actor's features."""
    rng = random.Random(360091)
    cases = []
    values = []
    for i in range(TESTS):
        board = c.go.prefix(rng)
        for _ in range(2 * (i % 16)):
            board.play(c.go.menu(board, rng, 1)[0])
        pair = c.go.menu(board, rng, 2)
        cases.append((board, pair))
        values.append(c.go.raw(board, pair, [board.move_history[-k] for k in c.go.LAGS]))
    assert len(set(b.position_key() for b, _ in cases)) == TESTS
    return cases, np.stack(values)


def load(seed: int, lock: dict) -> dict:
    path = c.PATH / f'{seed}.json'
    image = json.loads(path.read_bytes())
    assert image['inputs'] == lock and image['seed'] == seed
    return image['students']


def verify(seed: int, mode: str, data: dict, language: dict, panel: dict,
           correct: np.ndarray, tasks: list) -> list:
    rows = []
    frozen = {}
    panels = [panel[language[w[0]]] for w, _ in tasks]

    def observe(k, lesson, student, action):
        if action == 'start':
            rows.append(dict(curve=[], style=tasks[k][1][4], drift=0., missed=int(
                tuple(language[t] for t in tasks[k][0]) != tasks[k][1][:2])))
        if action == 'end':
            for j, (words, _) in enumerate(tasks[:k+1]):
                pred = np.round(panels[j] @ student.recall(words), 10) > .5
                if j == k:
                    frozen[words] = pred
                rows[j]['drift'] = max(rows[j]['drift'], float(np.mean(pred != frozen[words])))
                assert np.sum(pred == correct[j]) == rows[j]['curve'][-1]
            return
        guess = np.round(panels[k] @ lesson.w, 10) > .5
        rows[k]['curve'].append(int(np.sum(guess == correct[k])))

    _, _, drift = c.run(seed, mode, language, None, {}, replay=data['log'], observer=observe)
    assert drift < 1.e-7 and data['drift'] < 1.e-7
    if mode == 'bank':
        # Repeated round-off can alter the last digit of a recorded Euclidean norm.
        c.run(seed, mode, language, None, {}, replay=data['log'], direct=True)
    for row, receipt in zip(rows, data['log'], strict=True):
        score = np.array(row['curve']) / TESTS
        n = receipt['paid']
        steps = [m[8] for m in receipt['moves'] if m[6] >= 0]
        assert len(score) == n + 1 == len(steps) + 1
        row.update(n=n, initial=score[0], final=score[-1], first=first(score),
                   stable=first(score, True), action=np.mean([m[7] for m in receipt['moves']]),
                   positive=sum(s > 0 for s in steps), total_step=sum(steps),
                   active=int(receipt['active']), payload=receipt['payload'])
    return rows


def summarize(rows: dict) -> dict:
    a = {m: np.array([[list(r[k] for k in ('n', 'final', 'action', 'first', 'stable',
                                            'active', 'initial', 'positive', 'total_step',
                                            'missed', 'drift')) for r in p[m]] for p in rows])
         for m in c.ARMS}
    styles = np.array([[r['style'] for r in p['bank']] for p in rows])
    out = {}
    groups = {**STAGES, **dict.fromkeys(c.STYLES)}
    for name, mask in groups.items():
        reports = {}
        for m, matrix in a.items():
            if mask is None:
                x = matrix[styles == name].reshape(len(rows), 6, -1)
            else:
                x = matrix[:, mask]
            f = x.reshape(-1, x.shape[-1])
            costs = int(f[:, 0].sum())
            reports[m] = dict(mean=x.mean((0, 1)).tolist(), paid=costs,
                              updates=int(f[:, 7].sum()), step=float(f[:, 8].sum()/costs),
                              passes=int((f[:, 4] < 33).sum()), count=len(f),
                              always=int((f[:, 4] == 0).sum()), zero=int((f[:, 6] >= .8).sum()),
                              reached=int((f[:, 3] < 33).sum()), active=int(f[:, 5].sum()),
                              gained=int(((f[:, 6] < .8) & (f[:, 4] < 33)).sum()),
                              lost=int(((f[:, 6] >= .8) & (f[:, 4] == 33)).sum()),
                              sustained=[int((f[:, 4] <= n).sum()) for n in [0,1,2,3,4,5,6,8,12,16,24,32]])
            if m == 'bank':
                ref = x
                continue
            reports[m]['bank_minus'] = [interval(v) for v in (ref - x).mean(1).T[:5]]
            denom, num = x[..., 4], ref[..., 4]
            ok = (denom > 0) & (denom < 33) & (num < 33)
            reports[m]['transfer'] = [int(ok.sum()), float((1-num[ok]/denom[ok]).mean()) if ok.any() else None]
        out[name] = reports
    for m in c.ARMS[1:]:
        d = a['bank'] - a[m]
        costs = d[:, -6:, 0].mean(1) - d[:, :6, 0].mean(1)
        delta = interval(costs)
        f, b, act = out['last'][m]['bank_minus'][:3]
        out[m] = dict(last_vs_first=delta, gate=bool(f[2] < 0 and b[1] > -.02 and act[1] > -.02
                                                      and (m != 'fresh' or delta[2] < 0)))
    return out


def main() -> None:
    language = c.language_bank()
    cases, values = deck()
    panel = {i: votes(values, i).reshape(TESTS, WIDTH).astype(float) for i in range(6)}
    lock = c.manifest()
    rows, digests, totals, drifts = [], {}, [], []
    latency = {m: [[], [], []] for m in c.ARMS}
    for seed in c.SEEDS:
        image = load(seed, lock)
        digests[str(seed)] = sha256((c.PATH / f'{seed}.json').read_bytes()).hexdigest()
        tasks = c.schedule(seed)
        correct = np.array([[c.label(b, pair, truth) for b, pair in cases] for _, truth in tasks])
        rows.append({m: verify(seed, m, image[m], language, panel, correct, tasks) for m in c.ARMS})
        totals.append(image['pool']['cumulative_requests'])
        for m in c.ARMS:
            drifts.append(image[m]['drift'])
            for group, values_ns in zip(latency[m], image[m]['ns'], strict=True):
                group.extend(values_ns)
        print(seed, flush=True)
    times = {m: [np.percentile(g, [50,95]).tolist() for g in v] for m,v in latency.items()}
    r = dict(summary=summarize(rows), peak_l1=max(drifts), times_ns=times,
             requests=sum(totals), files=digests, rows=rows)
    if OUT.exists():
        assert r == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(r, f, indent=1, allow_nan=False)
    print(r['summary']['fresh'], r['summary']['pool'])


if __name__ == '__main__':
    main()
