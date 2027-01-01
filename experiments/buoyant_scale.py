"""Full E26 games with original, privately packed, shared, matrix-free and table students."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.sounder_study import ROOT, OUT, caps, game, lock, schedule, seven
from mqr.studies.buoyant_scale import Catalog, PackedSelector
from mqr.studies.sounder_agent import Selector

FILE = OUT/"buoyant_scale.json"
SEEDS = range(27501,27517)
MODES = ("original","replay","shared","cg","dictionary")


@lru_cache(maxsize=1)
def bank() -> Catalog:
    return Catalog(seven().values())


def student(name: str) -> Selector:
    if name=="original":
        return Selector()
    if name=="shared":
        return PackedSelector(catalog=bank())
    return PackedSelector(solver=name)


def materials(seed: int) -> tuple:
    lessons,panels = schedule(seed)
    keys = seven()
    def matrix(tasks):
        return np.stack([[keys[k] for k in t.text] for t in tasks])
    x = matrix([l.task for l in lessons])
    tests = {k:(matrix(ts),np.array([t.lags for t in ts])) for k,ts in panels.items()}
    return lessons,x,tests,caps(seed,len(lessons),0)


def run(seed: int, mode: str, data: tuple) -> dict:
    lessons,x,tests,limits = data
    s = student(mode)
    y = np.array([c.task.lags for c in lessons])
    active = []
    blind = []
    rows = []
    trace = sha256()
    scores = sha256()
    proposal = 0
    opening = 0
    lookup = training = 0.
    start = perf_counter()
    for i,c in enumerate(lessons):
        if c.kind=="change":
            active.remove(c.source)
        t = perf_counter()
        s.begin(x[i],limits[i])
        training += perf_counter()-t
        opening = max(opening,s.size()+s.reserve_bytes())
        initial = list(s.q)
        trajectory = [s.q==c.task.lags]
        hit = 0
        local = sha256()
        for j in range(3):
            log,hits,steps = game(s,c.task,seed*500+i*3+j)
            hit += hits
            payload = json.dumps(log,separators=(",",":")).encode()
            trace.update(payload)
            local.update(payload)
            trajectory.extend(steps)
        s.finish()
        assert s.n==len(trajectory)-1 and s.n<=limits[i] and s.settled
        active.append(i)
        entry = dict(i=i,kind=c.kind,cap=s.cap,fee=s.n,initial=initial,final=list(s.q),
                     curve="".join(str(int(q)) for q in trajectory),formal=int(s.q==c.task.lags),
                     accepted=int(s.accepted),hit=hit,lost=0,digest=local.hexdigest())
        rows.append(entry)
        t = perf_counter()
        stored = s.infer(x[active])
        lookup += perf_counter()-t
        scores.update(stored.astype("<i4").tobytes())
        for j,ok in zip(active,(stored==y[active]).all(axis=1)):
            prev = rows[j]
            prev["lost"] = max(prev["lost"],prev["formal"]-int(ok))
        if i+1==len(lessons) or lessons[i+1].stage!=c.stage:
            blind.append({k:"".join(map(str,(s.infer(u)==gold).all(1).astype(int)))
                          for k,(u,gold) in tests.items()})
    wall = perf_counter()-start
    pool = s.pool.size() if hasattr(s,"pool") else 0
    cat = s.pool.catalog.size() if hasattr(s,"pool") else 0
    st = dict(fee=s.meter["paid"],hits=sum(r["hit"] for r in rows),formal=sum(r["formal"] for r in rows),
              lost=sum(r["lost"] for r in rows),approved=sum(r["accepted"] for r in rows),
              edits=s.meter["edit"],released=s.meter["released"],
              repeated=sum(r["formal"] for r in rows if r["kind"]=="same"),
              changed=sum(r["formal"] for r in rows if r["kind"]=="change"),
              wall=wall,lookup=lookup,begin=training,private=s.size()+s.reserve_bytes(),
              opening=opening,proposal=s.meter["peak_proposal"],pool=pool,public=cat,
              reserve=s.reserve_bytes(),certified=sum(c.size() for c in s.channels),
              hints=sum(h.size() for h in s.hints),drift=max(c.drift for c in s.channels),
              private_if_shared=s.size()+s.reserve_bytes()-pool,
              rows=len({row.tobytes() for row in x.reshape(-1,1024)}))
    for key,bits in blind[-1].items():
        st["probe_"+key] = bits.count("1")/len(bits)
    assert st["fee"]==sum(r["fee"] for r in rows)
    return dict(stats=st,ledger=rows,blind=blind,digest=trace.hexdigest(),old=scores.hexdigest(),
                weights=s.credit.tolist())


def collect(seed: int) -> tuple:
    data = materials(seed)
    order = list(MODES)
    random.Random(seed*27).shuffle(order)
    result = {m:run(seed,m,data) for m in order}
    original = result["original"]
    for m,row in result.items():
        row["stats"]["diverged"] = sum(a["digest"]!=b["digest"] for a,b in
                                       zip(original["ledger"],row["ledger"]))
        row["stats"]["match"] = int(original["digest"]==row["digest"])
        row["stats"]["same_panel"] = int(original["blind"]==row["blind"])
        row["stats"]["same_old"] = int(original["old"]==row["old"])
        row["stats"]["same_weights"] = int(original["weights"]==row["weights"])
    return seed,result


def main() -> None:
    bank()
    hashes = lock()
    for f in (Path(__file__),ROOT/"mqr/studies/buoyant_scale.py",ROOT/"analysis/buoyant_scale_plan.md"):
        hashes[str(f.relative_to(ROOT))] = sha256(f.read_bytes()).hexdigest()
    records = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed,result in pool.map(collect,SEEDS):
            records[seed] = result
            print(seed,[result[k]["stats"]["diverged"] for k in MODES],flush=True)
    names = list(records[SEEDS.start]["original"]["stats"])
    vals = {m:np.array([[r[m]["stats"][k] for k in names] for r in records.values()]) for m in MODES}
    means = {m:dict(zip(names,v.mean(0).tolist())) for m,v in vals.items()}
    draws = np.random.default_rng(17771).integers(len(records),size=(10000,len(records)))
    weights = np.stack([np.bincount(sample,minlength=len(records)) for sample in draws])/len(records)
    contrasts = {}
    for m in MODES[1:]:
        diff = vals[m]-vals["original"]
        lo,hi = np.quantile(weights@diff,[.025,.975],axis=0)
        contrasts[m] = dict(zip(names,np.stack((diff.mean(0),lo,hi),axis=1).tolist()))
    out = dict(inputs=hashes,means=means,minus=contrasts,rows=records)
    FILE.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

