"""Disentangle confidence used for the current action and for stopping."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from analysis.tidal_orth_check import compare, examine
from experiments.tidal_orth_calibrate import (
    DIM, LENGTH, OLD, PANEL, RAW, ROOT, evaluate_panel, games, load, play, read,
    sign, student, write_once, decode)
from experiments.tidal_orth_noise_games import BLOCK
from mqr.studies.tidal_orth_noise import Transfer, shifted

PLAN = ROOT / 'analysis/tidal_orth_vote_plan.md'
INPUT = RAW.with_name('tidal_orth_vote_games.json')
DEST = RAW.with_name('tidal_orth_vote.json')


class Vote(Transfer):
    """Weak priors for predictive actions and for termination, with a shared evidence model."""

    def __init__(self, vote_weight: float, stop_weight: float):
        super().__init__(stop_weight > 0.)
        self.vote_weight = vote_weight
        self.stop_weight = stop_weight

    def finish(self, block: int) -> None:
        super().finish(block)
        self.posterior = self.stop_weight * self.shared + (1 - self.stop_weight) / LENGTH

    def offer(self, scores: np.ndarray, r2: np.ndarray) -> tuple[bool, bool]:
        a, buy = super().offer(scores, r2)
        if buy:
            prior = self.shared * self.vote_weight + (1. - self.vote_weight) / LENGTH
            a = bool((self.local * prior) @ np.tanh(scores / (1 - r2)) > 0.)
            self.pending = (a, buy, scores.copy(), r2.copy())
        return a, buy


def gameset() -> dict:
    start = perf_counter()
    seen = set()
    for prior in (load(), json.loads(OLD.read_bytes()), json.loads(RAW.read_bytes())):
        for rec in [prior['panel']] + [s['history'] for s in prior['streams'].values()]:
            seen.update(row.tobytes() for row in decode(rec)[:, :LENGTH].astype('u1'))
    n_before = len(seen)
    menu = certificate()['menu']
    common = play(np.asarray(WITNESS), menu)
    panel = games(np.random.default_rng(3100009), PANEL)
    streams = {str(s): student(s) for s in range(31001, 31129)}
    for game in [panel] + [decode(rec['history']) for rec in streams.values()]:
        for row in game:
            key = row[:LENGTH].astype('u1').tobytes()
            assert key not in seen and play(row, menu) == common
            seen.add(key)
    data = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), distinct=len(seen)-n_before,
                panel=panel[:, :LENGTH].tobytes().hex(), streams=streams)
    write_once(INPUT, data, dict(verified=perf_counter() - start))
    print('New prefixes', data['distinct'], flush=True)
    return data


def teach(agent: Vote, rec: dict, x: np.ndarray, z: np.ndarray, r: np.ndarray) -> dict:
    t = np.array(rec['queries'])
    target = x[np.arange(len(t)), (t + np.repeat(rec['shifts'], BLOCK)) % LENGTH] > 0
    scores = shifted(z, t)
    reliability = shifted(np.tile(r, (len(t), 1)), t)
    actions, purchases, traces = [], [], []
    for i, group in enumerate(rec['order']):
        path = [agent.estimate()]
        for j in range(i * BLOCK, (i + 1) * BLOCK):
            act, buy = agent.offer(scores[j], reliability[j])
            actions.append(act)
            purchases.append(buy)
            agent.settle(bool(act == target[j]) if buy else None)
            if buy:
                path.append(agent.estimate())
        traces.append(path)
        agent.finish(group)
        assert agent.archive[group] == path[-1]
    return dict(trace=traces, actions=np.packbits(actions).tobytes().hex(),
                purchases=np.packbits(purchases).tobytes().hex(), paid=agent.paid,
                hit=(np.asarray(actions) == target).reshape(-1, BLOCK).sum(1).tolist())


def main() -> None:
    raw = gameset()
    pert = np.random.default_rng(3100817)
    panel = sign(raw['panel'])
    code = 'spin_white'
    eps = pert.standard_normal((PANEL, DIM))
    result = evaluate_panel(code, panel, eps)
    _, r2 = read(code, panel, eps)
    result['r2'] = r2.tolist()
    result['students'] = {}
    config = dict(cold=(0., 0.), weak=(.025, .08), strong=(.8, .8))
    cost = []
    for seed, rec in raw['streams'].items():
        x = sign(rec['history'])
        z, r = read(code, x, pert.standard_normal((len(x), DIM)))
        by_method, elapsed = {}, []
        for name, pair in config.items():
            start = perf_counter()
            by_method[name] = teach(Vote(*pair), rec, x, z, r)
            elapsed.append(perf_counter() - start)
        result['students'][seed] = by_method
        cost.append(elapsed)
    summaries, rows = {}, {}
    for name in config:
        out, subjects = examine(raw, {code: result}, name)
        summaries[name], rows[name] = out[code], subjects[code]
    for name in ('weak', 'strong'):
        summaries[name]['gap'] = compare(rows[name], rows['cold'])
        print(name, {k: v for k, v in summaries[name]['gap'].items()
                     if k in ('paid', 'later', 'exception', 'pass_rate')})
    write_once(DEST, dict(study=result, config={k: list(v) for k, v in config.items()},
                          summary=summaries, src=sha256(Path(__file__).read_bytes()).hexdigest(),
                          raw=sha256(INPUT.read_bytes()).hexdigest()),
               dict(ms=(np.mean(cost, axis=0)*1000).tolist()))


if __name__ == '__main__':
    main()
