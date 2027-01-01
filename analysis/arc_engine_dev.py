"""Reproduce exploratory E31 grids. --live-dev80 repeats 80 billed GTP queries."""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import arc_engine as sim
from experiments.arc_engine_score import observe
from experiments.dune_engine import AT, DATA, SayuriGTPClient, discover_sayuri_paths
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import DIM, L, R, features, initial, rank_receipt
from mqr.studies.tidal_engine import Delay, GoBoard, public


def unpack(record: dict) -> tuple:
    b, delay = GoBoard(10), Delay(8)
    for p in record['history']:
        b.play(p)
        delay.push(p)
    x, legal, _ = public(b,delay,record['pair'])
    return b, x.astype(float), legal


def testset(rows: list) -> tuple:
    components = []
    for r in rows:
        p, q = r['verdict']['probabilities']
        if p != q:
            _, x, _ = unpack(r)
            i, j = r['pair']
            components.append((x[j]-x[i],q > p))
    return tuple(np.stack(v) for v in zip(*components))


def ordinal_grid(rows: list) -> dict:
    """Original development design. Only the first 80 boards need a fresh oracle."""
    test, truth = testset(rows[80:])
    models = {(width,ridge):[ridge*np.eye(DIM),ridge*initial(),[]]
              for width in (8,16,32,100) for ridge in (.3,2.,10.)}
    with SayuriGTPClient(*discover_sayuri_paths(),board_size=10,threads=1,playouts=1) as engine:
        for j in range(80):
            b, x, legal = unpack(rows[j])
            p = np.array(engine.raw_policy(b))
            ids = np.flatnonzero(legal)
            np.random.default_rng(j+1121).shuffle(ids)
            for (k,_), (h,rhs,score) in models.items():
                subset = ids[:k]
                a,z = np.triu_indices(len(subset),1)
                f = x[subset][z]-x[subset][a]
                y = np.sign(p[subset][z]-p[subset][a])
                nz = y != 0.
                h += f[nz].T@f[nz]/len(f)
                rhs += y@f/len(f)
                if j in (7,31,79):
                    score.append(float(((test@np.linalg.solve(h,rhs) > 0) == truth).mean()))
    return {str(k):v[-1] for k,v in models.items()}


def candidate(cards: list, kind: str, scale: int, reg: float, test: np.ndarray,
              truth: np.ndarray) -> list:
    """Unprotected 96-card exploratory fit. No measurement becomes learner input."""
    w = initial()*scale
    h = np.eye(DIM)*reg
    result = []
    for j,(f,y) in enumerate(cards):
        if kind == 'log':
            q = 1./(1.+np.exp(-(f@w).clip(-60.,60.)))
            h += f.T@((q*(1.-q))[:,None]*f)/120
            g = ((y > 0)-q)@f/120
        else:
            h += f.T@f/120
            target = {'sign':np.sign(y),'root':np.sign(y)*abs(y)**.5,'gap':y}[kind]
            g = (target-f@w)@f/120
        w += np.linalg.solve(h,g)
        if j in (15,47,95):
            result.append(float(((test@w > 0) == truth).mean()))
    return result


def logistic_grid(rows: list) -> dict:
    test,truth = testset(rows)
    raw = json.loads(sim.OUT.read_text())
    results = {}
    for seed in sim.SEEDS[:6]:
        cards = []
        for game in raw['streams'][str(seed)]['games']['main'][:12]:
            for t, event in zip(AT,game['events'],strict=True):
                x = features(observe(game['history'][:t],event['choices'])[0])
                r = np.array(rank_receipt(event['p']))
                y = r[R]-r[L]
                nz = y != 0
                cards.append((x[R[nz]]-x[L[nz]], y[nz]))
        for kind in ('sign','root','gap','log'):
            for s in ((2,4,8) if kind == 'log' else (1,2)):
                for k in ((.05,.2,.8,3.2) if kind == 'log' else (.5,2.,8.)):
                    value = candidate(cards,kind,s,k,test,truth)
                    results.setdefault(str((kind,s,k)),[]).append(value)
    return {k:np.mean(v,0).tolist() for k,v in results.items()}


def main(live_dev: bool = False) -> None:
    bank = json.loads((DATA/'tidal_engine_games.json').read_text())['panels']
    rows = [bank[str(i)] for i in range(len(bank))]
    if live_dev:
        print(ordinal_grid(rows))
    grid = logistic_grid(rows)
    save(DATA/'arc_engine_dev.json',grid)
    print('highest final value',max(grid.items(),key=lambda row:row[1][-1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-dev80',action='store_true')
    main(parser.parse_args().live_dev80)
