"""Fresh execution and paired identity check of provisional live trials."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.inlet_study import white
from experiments.lagoon_study import menus
from experiments.shoal_scale import OUT, ROOT, SEEDS, stream
from experiments.shore_go import prefix
from mqr.studies.lagoon_agent import encode
from mqr.studies.shoal_scale import Selector
from mqr.studies.shoal_scale_lease import Lease


def reachable(obj, seen: set[int] | None = None) -> int:
    """One CPython heap snapshot of objects owned or referenced by a learner."""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    own = sys.getsizeof(obj)
    if isinstance(obj,dict):
        own += sum(reachable(k,seen)+reachable(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple)):
        own += sum(reachable(k,seen) for k in obj)
    elif hasattr(obj,"__dict__"):
        own += reachable(vars(obj),seen)
    return own


def run(seed: int, mode: str = "lease", profile: bool = False) -> dict:
    items,order,_ = stream(seed)
    x = np.stack([encode(t.text) for t in items])
    learner = Lease() if mode=="lease" else Selector(mode)
    digest = sha256()
    trace = []
    infer = update = 0.
    open_slots = peak = 0
    for turn,(index,back) in enumerate(order):
        rng = random.Random(2543701*seed+turn)
        flips = random.Random(3186367*seed+turn)
        task = items[index]
        t = perf_counter()
        learner.begin(x[index])
        infer += perf_counter()-t
        start = learner.state.width
        prior = learner.meter["slots"]
        board = prefix(rng)
        digest.update(bytes(board.move_history))
        paid = ok = 0
        t = perf_counter()
        if learner.code is None:
            open_slots += 32*learner.state.width
        for p in board.move_history:
            learner.observe(p)
        infer += perf_counter()-t
        for j in range(16):
            candidates = menus(board,rng)
            t = perf_counter()
            offer = learner.act(candidates)
            infer += perf_counter()-t
            if profile and j==0:
                peak = max(peak,reachable(learner))
            move = candidates[0][offer.action]
            board.play(move)
            reply = white(board,rng,None)
            board.play(reply)
            coin,noise = flips.randrange(2),flips.random()<.06
            h = board.move_history[:-2]
            truth = task.answer(h,candidates[0],coin)
            ok += int(truth==offer.action)
            verdict = None
            if offer.ask is not None:
                raw = task.answer(h,candidates[offer.ask],coin)^int(noise)
                verdict = bool(raw==offer.guess)
                paid += 1
            digest.update(bytes([move,reply,truth,6 if verdict is None else offer.ask,
                                2 if verdict is None else offer.guess,2 if verdict is None else int(verdict)]))
            t = perf_counter()
            if learner.code is None:
                open_slots += 2*learner.state.width
            learner.observe(move)
            learner.observe(reply)
            infer += perf_counter()-t
            t = perf_counter()
            learner.receipt(verdict)
            update += perf_counter()-t
        board.play(100)
        board.play(100)
        assert board.game_over and len(board.move_history)==66
        trace.append([index,int(back),ok,paid,start,learner.meter["slots"]-prior,
                      board.score()["margin_black"]])
    meter = learner.meter
    stats = dict(states=meter["slots"]/meter["writes"],infer=infer,update=update,
                 paid=meter["paid"],wake=meter["wake"],release=meter["release"],
                 shadow=meter["shadow_slots"]/meter["writes"],arrays=meter["max_arrays"],
                 provisional=open_slots/meter["writes"],storage=learner.stored_bytes())
    return dict(history=digest.hexdigest(),stats=stats,tape=trace,peak=peak,end=reachable(learner))


def main() -> None:
    original = json.loads(OUT.read_text())["rows"]
    with ProcessPoolExecutor(max_workers=2) as executor:
        replay = dict(zip(SEEDS,executor.map(run,SEEDS)))
    for seed,record in replay.items():
        live = original[str(seed)]["live"]
        assert record["history"]==live["history"]
        assert record["stats"]["paid"]==live["summary"]["paid"]
        for x,y in zip(record["tape"],live["tape"]):
            assert x[:4]==y[:4] and x[6]==y[6] and x[5]<=y[5]
    heap = {}
    for method in ("dynamic","live","lookup","cold","lease"):
        record = run(SEEDS.start,method,True)
        assert record["history"]==original[str(SEEDS.start)]["live" if method=="lease" else method]["history"]
        heap[method] = {k:record[k] for k in ("peak","end")}
    means = {k:float(np.mean([r["stats"][k] for r in replay.values()]))
             for k in replay[SEEDS.start]["stats"]}
    diff = {k:paired([record["stats"][k]-original[str(seed)]["live"]["summary"][k]
                     for seed,record in replay.items()]) for k in ("states","paid","infer","update")}
    paths = [ROOT/"analysis/shoal_scale_lease_plan.md",OUT,Path(__file__),
             ROOT/"mqr/studies/shoal_scale_lease.py"]
    hashes = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}
    out = dict(inputs=hashes,heap=heap,means=means,minus_live=diff,rows=replay)
    print(means,diff,heap,flush=True)
    OUT.with_name("shoal_scale_lease.json").write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

