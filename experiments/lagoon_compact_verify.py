"""Diagnose first disagreement per course in the rounded/dual pair."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from experiments.lagoon_study import OUT, courses, evaluate_arm
from mqr.studies.lagoon_agent import outputs
from mqr.studies.lagoon_compact import CompactStudent, RoundedStudent


def collect(seed: int) -> dict:
    tasks,test = courses(seed,False,True)
    traces, hashes = [],[]
    for base in [RoundedStudent,CompactStudent]:
        log = []
        class Probe(base):
            def act(self, menus):
                gap = ask = None
                if self.mass is not None:
                    a = np.partition(self.mass.ravel(),-2)
                    gap = float(a[-1]-a[-2])
                    p = [float(self.mass[outputs(self.state.votes(pair))].sum()) for pair in menus]
                    m = sorted(min(v,1-v) for v in p)
                    ask = m[-1]-m[-2]
                action = super().act(menus)
                log.append(((action.action,action.ask,action.prediction),gap,ask))
                return action
        evaluate_arm(seed,"semantic",tasks,test,False,factory=Probe)
        hashes.append(sha256(str([a[0] for a in log]).encode()).hexdigest())
        traces.append(log)
    first = []
    for i in range(48):
        for j in range(48):
            a,b = [t[i*48+j] for t in traces]
            if a[0]!=b[0]:
                first.append(dict(task=i,index=j,rounded=a,compact=b))
                break
    return dict(hashes=hashes,first=first)


if __name__=="__main__":
    rows = json.loads((OUT/"lagoon_compact.json").read_text())["rows"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify = dict(zip(rows,pool.map(collect,map(int,rows))))
    for seed,r in verify.items():
        assert r["hashes"]==[rows[seed][m]["offers"] for m in ("rounded","compact")]
    first = [a for r in verify.values() for a in r["first"]]
    for row in first:
        print(row)
    (OUT/"lagoon_compact_verify.json").write_text(json.dumps(verify,allow_nan=False)+"\n")

