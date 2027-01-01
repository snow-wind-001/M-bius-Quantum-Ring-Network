"""Reproduce the E24 cost and trajectory comparison on the rotated split."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

from experiments.lagoon_study import courses, evaluate_arm, inputs, summarize, OUT, ROOT
from mqr.studies.lagoon_agent import Readout
from mqr.studies.lagoon_guard import StudentWithGuard
from mqr.studies.lagoon_compact import StrictStudent, CompactStudent, RoundedStudent, Compact, quantized

PLAN = ROOT/"analysis/lagoon_compact_plan.md"
METHODS = dict(semantic=StudentWithGuard, rounded=RoundedStudent, compact=CompactStudent, strict=StrictStudent)


def collect(seed: int) -> tuple:
    tasks,test = courses(seed,False,True)
    rows = {}
    keys = inputs(seed,"semantic",tasks+test)
    order = list(METHODS)
    traces, predictions, final = {},{},{}
    for method in order[seed%4:] + order[:seed%4]:
        decisions = []
        audits = []

        class Audited(METHODS[method]):
            def act(self, menus):
                offer = super().act(menus)
                decisions.append((offer.action,offer.ask,offer.prediction))
                return offer

            def stored(self, X):
                y = super().stored(X)
                if len(X)==64:
                    audits.append(y)
                return y

        s = Audited()
        row = evaluate_arm(seed,"semantic",tasks,test,False,factory=lambda _:s)
        traces[method] = decisions
        predictions[method] = np.stack(audits)
        x = quantized(keys) if method=="rounded" else keys
        z = np.stack([c.scores(x[:,i]) for i,c in enumerate(s.channels)],1)
        final[method] = z
        stats = row["summary"]
        stats["score_ties"] = int(np.sum(np.diff(np.sort(z,axis=2)[:,:,-2:],axis=2)<1e-9))
        stats["constraints"] = s.meter["constraints"]
        stats["failed"] = s.meter["incompatible"]+s.meter["guard_failure"]
        stats["rows"] = sum(len(c.keys) if method in ("compact","strict") else
                            sum(b.used for b in c.blocks) for c in s.channels)
        traces_digest = sha256(str(decisions).encode()).hexdigest()
        row["offers"] = traces_digest
        rows[method] = row
    for method in METHODS:
        m = rows[method]["summary"]
        m["changed_offers_vs_rounded"] = sum(a!=b for a,b in zip(traces["rounded"],traces[method]))
        m["changed_actions_vs_rounded"] = sum(a[0]!=b[0] for a,b in zip(traces["rounded"],traces[method]))
        m["changed_asks_vs_rounded"] = sum(a[1]!=b[1] for a,b in zip(traces["rounded"],traces[method]))
        m["changed_audits_vs_rounded"] = int((predictions["rounded"]!=predictions[method]).sum())
        m["score_abs_vs_rounded"] = float(np.abs(final["rounded"]-final[method]).max())
        m["changed_tasks_vs_rounded"] = sum(a!=b for a,b in zip(rows["rounded"]["ledger"],rows[method]["ledger"]))
    return seed,{k:rows[k] for k in METHODS}


def peak(fn) -> int:
    tracemalloc.start()
    try:
        result = fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def cost() -> dict:
    tasks,test = courses(24901,False,True)
    keys = inputs(24901,"semantic",tasks+test)
    out = {}
    for name in ("semantic","compact","rounded"):
        channels = [Compact() if name=="compact" else Readout("semantic") for _ in range(3)]
        def propose(x):
            if name=="rounded":
                x = quantized(x)
            return [m.propose(k,0) for m,k in zip(channels,x)]

        def score(x):
            if name=="rounded":
                x = quantized(x)
            return [m.scores(k[None,:]) for m,k in zip(channels,x)]

        def commit(x):
            for m,p in zip(channels,propose(x)):
                assert p is not None
                m.commit(p,np.full((5,8),1./8),0)

        for x in keys[:47]:
            commit(x)
        row = dict(write_peak=peak(lambda:propose(keys[47])))
        a = perf_counter()
        for _ in range(100):
            propose(keys[47])
        row["write_us"] = (perf_counter()-a)*1e4
        commit(keys[47])
        row["read_peak"] = peak(lambda:score(keys[48]))
        a = perf_counter()
        for _ in range(400):
            score(keys[48])
        row["read_us"] = (perf_counter()-a)*2500
        out[name] = row
    return out


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as executor:
        rows = dict(executor.map(collect,range(24901,24917)))
    data = summarize(rows,PLAN)
    data["cost"] = cost()
    for path in [Path(__file__),ROOT/"analysis/lagoon_compact_tie_plan.md",ROOT/"mqr/studies/lagoon_compact.py"]:
        data["inputs"][str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
    (OUT/"lagoon_compact.json").write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    for name,stats in data["means"].items():
        print(name,{k:v for k,v in stats.items() if k in ("storage","seconds","total","transfer","all_online","all_final","max_drop","failed")})


if __name__=="__main__":
    main()

