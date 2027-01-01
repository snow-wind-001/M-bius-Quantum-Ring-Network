"""Post-hoc diagnosis of the public E46 rehearsal using the original receipts only."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis import strait46_coach_check as script
from analysis import strait46_panel as panel
from analysis.quay44_stream import previous
from experiments import soundings45_coach as base
from experiments.estuary38_coach import check, env
from experiments.strait46_coach import fingerprint

OUT = script.OUT.with_name('strait46_coach_audit.json')
ARMS = ('switch', 'blend', 'latest', 'older', 'uniform')
PRIOR = np.array([.60, .25, .15])


def sources(history: list[dict], label: str, word: str, logits: list[float]) -> tuple:
    """Recover [recent, older, fresh] time distributions and the common region prior."""
    all_time = []
    q = np.exp(np.array(logits)-max(logits))
    region = q/q.sum()
    previous_region = None
    for event in history:
        p = np.array(event['end']['post']).reshape(2, 3, 3)
        if event['label'] == label:
            all_time.append(.95*p.sum((0, 2))+.05/3)
        if event['word'] == word:
            previous_region = p.sum((0, 1))
    if previous_region is not None:
        region = .95*previous_region+.05*region
    options = np.full((3, 3), 1./3)
    if all_time:
        options[0] = all_time[-1]
    if len(all_time) > 1:
        options[1] = np.mean(all_time[:-1], axis=0)
    return options, region


def posteriors(options: np.ndarray, region: np.ndarray, signed: np.ndarray) -> tuple:
    """Batch all prefix lengths. A common sign persists across all observations."""
    reply = .5+.47*np.tanh(6*signed)
    like = np.concatenate([reply, 1.-reply], axis=-1).cumprod(0)
    start = np.tile((options[:, :, None]*region).reshape(3, 9), 2)*.5
    mass = like[:, None, :]*start
    evidence = mass.sum(-1)
    route = PRIOR*evidence**2
    route /= route.sum(1, keepdims=True)
    posterior = mass/evidence[..., None]
    mixed = mass*PRIOR[None, :, None]
    blend = mixed.sum(1)/mixed.sum((1, 2))[:, None]
    switch = (posterior*route[..., None]).sum(1)
    return np.concatenate([switch[:, None], blend[:, None], posterior], axis=1), route, like


def compatible(deltas: np.ndarray, bits: np.ndarray, ties: np.ndarray) -> np.ndarray:
    """Identify fixed, single-column choices agreeing with all purchased responses."""
    d = np.concatenate((deltas, -deltas), axis=1)
    choice = np.where(np.abs(d) <= 1.e-12, ties[:, None], d > 0.)
    return (choice == bits[:, None]).all(0)


def menu(net, d: dict) -> tuple:
    """Rebuild a [16,9] menu exactly as in the fixed rehearsal, with no teacher."""
    prefix = d['prefix']
    seed = 951000000+script.SEED*1000+d['game']*10+d['turn']
    points = env.menu(env.restore(prefix), random.Random(seed), 16)
    matrix = net.menu(prefix, 0, -1, points)
    return points, matrix


def exam(paths: np.ndarray, rule: tuple, cases: tuple) -> np.ndarray:
    """Count independently held-out actions for each [prefix, model, 18] probability vector."""
    x, _, answers, pts, _ = cases
    w = paths[..., :9]-paths[..., 9:]
    fields = (w.reshape(-1, 9)@x.reshape(9, -1)).reshape(-1, len(pts), 16)
    target = answers[rule[2]][3*rule[0]+rule[1]]
    score = (panel.score.picks(fields, pts) == target).sum((1, 2))
    return score.reshape(*paths.shape[:2])


def audit() -> dict:
    """Rebuild the original posterior from frozen menus and direct historical records."""
    record = json.loads(script.OUT.read_bytes())
    check(record['script'] == script.metadata(), 'unexpected script')
    journal = record['journal']
    check(fingerprint(journal['weights']) == journal['contract'], 'journal implementation changed')
    cases = panel.cases()
    net = base._predictor()
    check(net.fingerprints == journal['weights']['more'], 'wrong predictor')
    events = journal['events']
    for event in events:
        board = env.GoBoard(10)
        for move in event['end']['history']:
            if len(board.move_history) in range(8, 49, 4):
                check(previous.canonical(board) not in cases[-1], 'overlapping evaluation board')
            board.play(move)
        check(board.game_over and board.move_history[-2:] == [100, 100], 'incomplete game')
    rows = []
    errors = []
    for j, (label, clause, rule) in enumerate(script.STUDY):
        event = events[j]
        word = sha256(clause.encode()).hexdigest()
        check(event['label'] == label and event['word'] == word, 'course mismatch')
        options, region = sources(events[:j], label, word, event['scores'])
        paid = [r for r in event['rows'] if r['bit'] in (0, 1)]
        bits = np.array([r['bit'] for r in paid])
        deltas, ties = [], []
        for r in paid:
            d = r['decision']
            points, x = menu(net, d)
            a, b = [points.index(i) for i in d['pair']]
            deltas.append(x[b]-x[a])
            ties.append(points[b] < points[a])
        deltas = np.stack(deltas)
        signed = deltas*(2*bits-1)[:, None]
        paths, route, like = posteriors(options, region, signed)
        original = np.array([r['step']['post'] for r in paid])
        errors.extend([float(np.abs(paths[:, 0]-original).max()),
                       float(np.abs(route[-1]-event['closure']['route']).max())])
        ok = compatible(deltas, bits, np.asarray(ties))
        t, s, z = rule
        exact = 9*int(z < 0)+3*t+s
        scores = exam(paths, rule, cases)
        report = {}
        for k, arm in enumerate(ARMS):
            report[arm] = dict(counts=scores[:, k].tolist(),
                               guess=script.decisions(paths[-1, k]),
                               time=paths[-1, k].reshape(2, 3, 3).sum((0, 2)).tolist())
        rows.append(dict(lesson=j+1, target=exact, sources=options.tolist(), region=region.tolist(),
                         compatible=np.flatnonzero(ok).tolist(), likelihood=like[-1].tolist(),
                         signed_deltas=signed.tolist(), route=route.tolist(), results=report))
    check(max(errors) < 1.e-10, 'route or learner disagreement')
    files = (Path(__file__), script.OUT, panel.OUT, panel.ARCHIVE)
    return dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                denominator=43200, error=max(errors), rows=rows)


def main() -> None:
    data = audit()
    if OUT.exists():
        check(json.loads(OUT.read_bytes()) == data, 'different E46 rehearsal audit')
    else:
        with OUT.open('x') as f:
            json.dump(data, f, indent=1, allow_nan=False)
    print('Maximum replay error', data['error'])
    for row in data['rows']:
        print(row['lesson'], row['target'], row['compatible'],
              [r['counts'][-1] for r in row['results'].values()])


if __name__ == '__main__':
    main()
