"""Certify every E34 prefix and both legal endings independently of the learner."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from experiments.tidal_orth_games import games, play

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'analysis/results/harbor_ring_games.json'
PLAN = ROOT/'analysis/harbor_ring_plan.md'
SEEDS = tuple(range(34501,34549))
PANEL = 3450001
RANK = np.zeros(100,int)
for c in range(2):
    RANK[sorted(WITNESS[c:72:2])] = np.arange(36)
PLIES = 72
N = 576


def stream(seed: int) -> tuple:
    """Produce 576 histories, [u,v,q] cues, instructor offsets, and a hidden class index."""
    rng = np.random.default_rng(seed)
    seq = rng.permutation(6).tolist()
    offset = rng.integers(17,size=7)
    offset[6] = 0
    old, rows, primary = [],[],[]
    for step,k in enumerate(seq):
        for other in (6,seq[step-1] if step else 6):
            task = (k,other)
            mask = rng.permutation(48)<8
            for extra in mask:
                review = extra and old
                pair = old[int(rng.integers(len(old)))] if review else task
                rows.append([*pair,int(rng.integers(17))])
                primary.append(-1 if extra or (step==0 and task in old) else len(old))
            if task not in old:
                old.append(task)
    return (games(rng,N),np.array(rows),offset,np.array(primary),np.array(old))


def digest(items: tuple) -> str:
    h = sha256()
    for item in items:
        h.update(item.tobytes())
    return h.hexdigest()


def sources() -> dict:
    paths = (PLAN,Path(__file__),ROOT/'mqr/go.py',ROOT/'analysis/reef_memory_check.py',
             ROOT/'experiments/tidal_orth_games.py')
    return {str(k.relative_to(ROOT)):sha256(k.read_bytes()).hexdigest() for k in paths}


def inputs() -> dict:
    data = json.loads(RESULT.read_text())
    assert data['sources']==sources()
    return data


def main() -> None:
    menu = certificate()['menu']
    state = play(np.asarray(WITNESS), menu)
    seen,logs = set(),{}
    for seed in (PANEL,*SEEDS):
        items = (games(np.random.default_rng(seed),1024),) if seed==PANEL else stream(seed)
        if seed!=PANEL:
            assert list(np.bincount(items[3][items[3]>=0]))==[40]*11
        for row in items[0]:
            assert play(row,menu)==state
            key = row.tobytes()
            assert key not in seen
            seen.add(key)
        logs[str(seed)] = digest(items)
        if seed%10==0:
            print(seed,len(seen),flush=True)
    result = dict(sources=sources(),distinct=len(seen),legal=menu,branches=2*len(seen),
                  board=repr(state),digests=logs)
    if RESULT.exists():
        assert inputs()==result
    else:
        with RESULT.open('x') as f:
            json.dump(result,f,indent=2)
    print('Verified',len(seen),'distinct games')


if __name__=='__main__':
    main()
