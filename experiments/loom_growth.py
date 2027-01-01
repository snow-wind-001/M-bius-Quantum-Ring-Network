"""E32. One uninterrupted learner per condition with live single-game ring allocation."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.loom_growth_games import DEST, PANEL, ROOT, SEEDS, checked, load, symbols
from mqr.studies.loom_growth import (
    ARMS, BUDGET, Filter, Learner, Memory, Policy, Ring, digital, shift_decoder, shift_read,
)

RESULT = DEST.with_name('loom_growth.json')


def packed(a: np.ndarray) -> str:
    return np.packbits(a).tobytes().hex()


def exams(batch: tuple) -> dict:
    """No learner can inspect these closed-program held-out exam matrices."""
    moves, cue, _, _, truth, noise = batch
    x = symbols(moves[:, :72].astype(int))
    f = Filter('spin')
    d = shift_decoder()
    sources = dict(bits=digital(x),
                   spin=np.stack([Ring(k).run(f, x, noise) for k in range(3)], 1),
                   shift=np.stack([shift_read(k, x, noise, d) for k in range(3)], 1))
    matrices = {}
    for key, raw in sources.items():
        out = np.take_along_axis(raw, (cue[:, None, None]+np.arange(24)) % 24, 2)
        ans = out.reshape(-1, 72)
        matrices[key] = np.count_nonzero(ans[:, :, None] == truth[:, None, :], axis=0).tolist()
    return matrices


def run(policy: Policy, x: np.ndarray, cue: np.ndarray, truth: np.ndarray,
        noise: np.ndarray) -> tuple:
    """Input shapes [game,72], [game], [game], [game,3,22]. The oracle only grades."""
    student, memory = Learner(policy), Memory(policy)
    a, monitor = np.zeros((2, len(x)), dtype=bool)
    alarms, rounds = [], []
    elapsed = dict(free=0., fit=0., probe=0.)
    begin = None
    for j in range(len(x)):
        now = perf_counter()
        bands, mode = student.request()
        observed = memory.observe(x[j:j+1], noise[j:j+1], bands)
        action, kind = student.offer(observed, int(cue[j]))
        assert kind == mode
        a[j] = action
        monitor[j] = mode == 'probe'
        if mode == 'fit' and begin is None:
            begin = j
        receipt = None if mode == 'free' else bool(action == truth[j])
        status = student.settle(receipt)
        if status == 'alarm':
            alarms.append(j)
        if status in ('admit', 'freeze'):
            winner = student.route if status == 'admit' else None
            memory.close(winner)
            rounds.append([begin, j+1, -1 if winner is None else winner])
            begin = None
        elapsed[mode] += perf_counter() - now
    if begin is not None:
        rounds.append([begin, len(x), -2])
        memory.close(None)
    paid = int(monitor.sum()) + sum(end-start for start, end, _ in rounds)
    assert paid == BUDGET - student.remaining
    stats = dict(created=memory.created, histories=memory.histories, shadow=memory.shadow,
                 peak=memory.peak, held=memory.held, final=len(memory.rings))
    return (dict(actions=packed(a), probe=packed(monitor), alarms=alarms, rounds=rounds,
                 paid=paid, hits=int(np.sum(a == truth)), resources=stats), elapsed)


def student(seed: int) -> tuple:
    batch = checked(seed, load())
    moves, t, rules, lengths, truth, noise = batch
    x = symbols(moves[:, :72].astype(int))
    paths, times = {}, {}
    for name, cfg in ARMS.items():
        paths[name], times[name] = run(cfg, x, t, truth, noise)
    for key in ('actions', 'probe', 'alarms', 'rounds', 'paid', 'hits'):
        assert paths['archive'][key] == paths['fixed'][key]
    return str(seed), dict(programs=rules.tolist(), lengths=lengths.tolist(), paths=paths), times


def hashes() -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        DEST, Path(__file__), ROOT/'mqr/studies/loom_growth.py', ROOT/'mqr/studies/arc_growth.py')}


def main() -> None:
    start = perf_counter()
    panel = exams(checked(PANEL, load()))
    records, times = {}, {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for key, record, cost in pool.map(student, SEEDS):
            records[key] = record
            times[key] = cost
            if int(key) % 8 == 0:
                print(key, round(perf_counter()-start, 2), flush=True)
    data = dict(sources=hashes(), records=records, exams=panel)
    if RESULT.exists():
        previous = json.loads(RESULT.read_bytes())
        previous.pop('times')
        assert previous == data
    else:
        with RESULT.open('x') as f:
            json.dump(dict(data, times=times), f, separators=(',', ':'))
    print('Completed all seven policies', perf_counter()-start)


if __name__ == '__main__':
    main()
