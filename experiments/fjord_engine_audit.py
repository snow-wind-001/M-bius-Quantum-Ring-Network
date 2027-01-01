"""Post-hoc tests on the exact paid positions, no new teacher access."""
from __future__ import annotations

import json

import numpy as np

from experiments.fjord_engine import (
    DATA, FRESH, HISTORY, LOG, N_EXAM, ROOT, TEXT, Delay, Evidence, GoBoard, audit, bisectors,
    closest, digest, menu, opening, package, predict, spatial,
)
from experiments.fjord_engine_score import bootstrap
from experiments.fjord_engine_continue import AT, TASKS, OUTPUT as CONTINUE, check_game

PLAN = ROOT / 'analysis/fjord_engine_audit_plan.md'
LOCK = '85792b7909d6e0dce6ebf41dac647f8984c832253be68bed3f81ee073c3a8036'
OUTPUT = DATA / 'fjord_engine_audit.json'
ARMS = ('rich', 'bit', 'board', 'uniform')


def spatial_votes(b, d, pairs, models: dict, intervene: bool = False) -> dict:
    fifo = Delay(8, fifo=True)
    for a in b.move_history:
        fifo.push(a)
    if fifo.rows != d.rows:
        raise ValueError('Buffer mismatch')
    x, valid = spatial(b, d)
    mask = bisectors(np.asarray(pairs))
    votes = {}
    for k in ARMS:
        if k == 'uniform':
            field = np.broadcast_to(valid/valid.sum(), (5, 100))
        else:
            net, t = models[k]
            field = predict(net, x, valid, t)
        votes[k] = (mask @ field.T).clip(0., 1.)
    if intervene:
        weights, t = models['rich']
        rev = x.copy()
        rev[:, -HISTORY:] = rev[:, -HISTORY:][:, ::-1]
        blank = x.copy()
        blank[:, -HISTORY:] = 0.
        votes['reversed'] = mask @ predict(weights, rev, valid, t).T
        votes['blank'] = mask @ predict(weights, blank, valid, t).T
    return votes


def verify_continuation(raw: dict) -> dict:
    """Independently reconstruct each committed action, revenue and rule outcome."""
    source = json.loads(CONTINUE.read_text())
    prefix_hashes = set()
    count = 0
    for seed in FRESH:
        for i, pair in enumerate(source['learners'][str(seed)]['games']):
            order, _ = audit(seed, TASKS[i], raw)
            for row in pair.values():
                check_game(row)
                count += 1
                b = GoBoard(10)
                for j, a in enumerate(row['moves']):
                    if j in AT:
                        e = row['events'][AT.index(j)]
                        ans = closest([e['ref']], e['pair'], 0) ^ order[e['slot']]
                        if e['correct'] != (e['action'] == ans):
                            raise ValueError('Live verdict mismatch')
                        prefix_hashes.add(tuple(b.move_history))
                    b.play(a)
    return dict(log=digest(CONTINUE), games=count, calls=count*4,
                unique_prefixes=len(prefix_hashes))


def main() -> None:
    if digest(PLAN) != LOCK:
        raise ValueError('Audit plan')
    models, hashes = package()
    row = json.loads(LOG.read_text())
    if hashes != row['model']:
        raise ValueError('Prior mismatch')
    raw = json.loads(TEXT.read_text())['margins']
    final = {k: np.zeros((len(FRESH), 6, 5, 2)) for k in ARMS}
    stop = np.zeros((len(FRESH), 6, 3), int)
    for i, seed in enumerate(FRESH):
        past = dict.fromkeys(ARMS)
        for phase, course in enumerate(row['activities'][str(seed)]['students']['auto']):
            order, margins = audit(seed, phase, raw)
            current = {k: Evidence(margins, past[k]) for k in ARMS}
            for tick, flag in enumerate(course['paid']):
                b, delay, rng = opening(seed*1000+phase*100+tick, phase)
                pair, slot = menu(b, rng, 2), order.index(rng.randrange(2))
                votes = spatial_votes(b, delay, [pair], models)
                responses = {k: s.offer(votes[k][0], slot, bool(flag))[0] for k, s in current.items()}
                if flag:
                    # Binary labels reconstructed from the committed answer and bought verdict only.
                    label = responses['rich'] ^ int(not course['success'][tick])
                for k, s in current.items():
                    s.settle(bool(label == responses[k]) if flag else None)
            for k, s in current.items():
                final[k][i, phase] = s.read()[:, np.argsort(order)]
            s = current['rich']
            if s.stop != course['stop']:
                raise ValueError('Incorrect stopping')
            wrong = int(s.joint.sum(1).argmax() != order[0])
            stop[i, phase] = [s.stop is not None, wrong, wrong and s.stop is not None]
            past = current
    correct = {k: np.zeros((len(FRESH), 6, N_EXAM)) for k in ARMS}
    known = {k: np.zeros((1, 6, N_EXAM)) for k in ('rich', 'reversed', 'blank')}
    for phase, refs in enumerate(row['exams']):
        for j, ref in enumerate(refs):
            b, delay, rng = opening(22900000+phase*100+j, phase)
            pairs = [menu(b, rng, 2) for _ in range(8)]
            votes = spatial_votes(b, delay, pairs, models, True)
            y = np.array([closest([ref], pair, 0) for pair in pairs])
            truth = np.column_stack((y, 1-y))
            for k in correct:
                p = (votes[k] - .5) @ final[k][:, phase]
                correct[k][:, phase, j] = ((p > 0.) == truth).mean((1, 2))
            for k in known:
                known[k][0, phase, j] = ((votes[k][:, 2] > .5) == y).mean()
    rng = np.random.default_rng(22355)
    ns = len(FRESH)
    sw = rng.multinomial(ns, np.full(ns, 1./ns), 5000)/ns
    bw = [rng.multinomial(N_EXAM, np.full(N_EXAM, 1./N_EXAM), 5000)/N_EXAM for _ in range(6)]
    result = dict(plan=LOCK, log=digest(LOG), continuation=verify_continuation(raw),
                  by_phase_stopped_wrong_both=stop.sum(0).tolist(), equal_FIFO=1536+576)
    for k, control, weights in (('same_paid', correct, sw),
                                ('known_direction', known, np.ones((5000, 1)))):
        result[k] = {arm: dict(mean=bootstrap(v, weights, bw),
                               gap=bootstrap(control['rich']-v, weights, bw))
                     for arm, v in control.items()}
    print(result)
    OUTPUT.write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
