"""First-stream payload, object, read, edit, checkpoint and fork audit."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

from experiments.buoyant_scale import FILE, ROOT, OUT, MODES, SEEDS, game, materials, student
from experiments.shoal_scale_lease import reachable
from mqr.studies.buoyant_scale import cg, rebuild
from mqr.studies.buoyant_scale_snapshot import dump, restore, fork


def measure(fn, repeats: int = 5) -> dict:
    """Temporary allocations include returned objects. Timing is separate from tracing."""
    fn()
    durations = []
    for _ in range(repeats):
        t = perf_counter()
        result = fn()
        durations.append((perf_counter()-t)*1.e6)
        del result
    tracemalloc.start()
    try:
        result = fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return dict(median_us=float(np.median(durations)),peak=peak)


def profile(name: str, seed: int, baseline: dict) -> dict:
    lessons,x,tests,limits = materials(seed)
    s = student(name)
    trajectory = sha256()
    values = sha256()
    for i,c in enumerate(lessons):
        s.begin(x[i],limits[i])
        for j in range(3):
            rec,_,_ = game(s,c.task,seed*500+3*i+j)
            trajectory.update(json.dumps(rec,separators=(",",":")).encode())
        s.finish()
        for m in s.channels:
            for item in (m.keys,m.labels.astype("<i8"),m.dual,m.weights,m.credit):
                values.update(item.tobytes())
        for h in s.hints:
            for item in (h.basis.keys,h.targets,h.factors):
                values.update(item.tobytes())
        values.update(s.credit.tobytes())
    assert trajectory.hexdigest()==baseline["digest"]
    known = np.stack([c.keys[0] for c in s.channels])
    unknown = tests["A"][0][0]
    assert all(c.find(row) is None for c,row in zip(s.channels,unknown))
    f = deepcopy if name=="original" else fork
    clone = f(s)
    counts = dict(object=reachable(s),additional_clone=reachable((s,clone))-reachable(s),
                  state_path=values.hexdigest())
    if name!="original":
        payload = dump(s)
        counts.update(catalog=reachable(s.pool.catalog),checkpoint=len(payload),
                      pack=measure(lambda:dump(s)),unpack=measure(lambda:restore(payload,s.pool.catalog)))
    counts["fork"] = measure(lambda:f(s))
    counts["read"] = measure(lambda:s.infer(known[None]),50)
    counts["novel"] = measure(lambda:s.infer(unknown[None]),50)
    # Benchmark the joint formal proposal alone, before writing auxiliary data.
    labels = [(int(c.labels[0])+1)%8 for c in s.channels]
    def propose(selector,cues):
        return [m.prepare(row,label) for m,row,label in zip(selector.channels,cues,labels)]
    counts["edit"] = measure(lambda:propose(s,known))
    if name!="original":
        for q in unknown:
            clone.pool.add(q)
    counts["append"] = measure(lambda:propose(clone,unknown))
    proposed = propose(s,known)
    old_keys = [c.keys for c in clone.channels]
    error = 0.
    for c,step,rows,label in zip(clone.channels,proposed,old_keys,labels):
        old = c.scores(rows)
        c.commit(step)
        changed = c.scores(rows)
        assert changed[0].argmax()==label
        error = max(error,float(abs(changed[1:]-old[1:]).max()))
    assert all(int(c.labels[0])!=j for c,j in zip(s.channels,labels))
    counts["other_score_drift"] = error
    return counts


def growth() -> dict:
    gen = np.random.default_rng(27500)
    x = gen.normal(size=(512,1024))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    y = np.eye(8)[np.arange(512)%8]
    rows = {}
    for n in (32,96,256,512):
        p,q = x[:n],y[:n]
        def exact():
            return rebuild(p,.5)@q
        def free():
            return cg(p,q)
        rows[n] = dict(replay=measure(exact,3),cg=measure(free,3),
                       delta=float(abs(exact()-free()).max()),inverse=8*n*n)
    return rows


def main() -> None:
    base = json.loads(FILE.read_text())["rows"][str(SEEDS.start)]
    measured = {}
    for mode in MODES:
        measured[mode] = profile(mode,SEEDS.start,base[mode])
        print(mode,measured[mode]["state_path"],flush=True)
    assert len({measured[k]["state_path"] for k in ("original","replay","shared")})==1
    files = [FILE,Path(__file__),ROOT/"mqr/studies/buoyant_scale.py",
             ROOT/"mqr/studies/buoyant_scale_snapshot.py",ROOT/"experiments/shoal_scale_lease.py"]
    data = dict(scores=measured,stress=growth(),
                inputs={str(k.relative_to(ROOT)):sha256(k.read_bytes()).hexdigest() for k in files})
    (OUT/"buoyant_scale_cost.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()

