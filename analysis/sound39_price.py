"""Match two query criteria once on historical, fixed trajectories without the new exam."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.estuary38_score import digest
from experiments import estuary38_general as old
from mqr.studies.estuary38_general import SCALE
from mqr.studies.sound39_risk import gains

OUT = old.env.DATA/'sound39_price.json'


def main() -> None:
    lock = old.inputs()
    offers,files = [],{}
    for seed in old.scene.SEEDS:
        log = old.run.load(seed,lock,old.DIR)['bank']
        # Collect on the actual adaptive model, not on a diverging new rollout.
        def record(i,phase,student,*args):
            if i==0 and phase=='begin':
                choose = student.choose
                def watch(x,pts,review=None):
                    move = choose(x,pts,review)
                    if review is None:
                        offers.append([float(np.max(gains(x*SCALE,student.p@student.cond))),int(move[2])])
                    return move
                student.choose = watch
        old.rollout(seed,'bank',saved=log,observer=record)
        files[str(seed)] = digest(old.DIR/f'{seed}.json')
    g,b = np.array(offers).T
    n = int(b.sum())
    assert len(b)==2592 and n==942
    price = float(np.sort(g)[-n-1:-n+1].mean())
    estimated = g>=price
    assert estimated.sum()==n
    keys = {p.name:digest(p) for p in (Path(__file__), Path('mqr/studies/sound39_risk.py'),
                                       Path('analysis/sound39_price_plan.md'))}
    result = dict(price=price,matched=int(estimated@b),count=n,total=len(b),inputs=files,sources=keys)
    if OUT.exists():
        assert result==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=1)
    print(price,int(estimated@b),n)


if __name__=='__main__':
    main()
