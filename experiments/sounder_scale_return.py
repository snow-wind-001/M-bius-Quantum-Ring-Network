"""New held sampling paths with targeted four-bit monitoring and false returns."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.inlet_study import white
from experiments.lagoon_study import menus
from experiments.shore_go import prefix
from experiments.sounder_scale import OUT, ROOT, curriculum, label, summary
from mqr.studies.sounder_scale_return import MODES, Survey

SEEDS = range(26541,26565)


def third_context(seed: int) -> tuple:
    x,order = curriculum(seed)
    current = []
    for i,w,g,t in order:
        if i in (1,3) and w in (2,4):
            if i==1:
                t = g = 8+(g-8+3)%8
            else:
                a,z = divmod(g-16,64)
                b,c = divmod(z,8)
                t = g = 16+64*((a+3)%8)+8*b+(c+3)%8
        current.append((i,w,g,t))
    return x,current


def run(seed: int, mode: str, course: tuple) -> dict:
    x,order = course
    s = Survey(mode)
    bucket = []
    digest = sha256()
    actions = 0.
    fast_wrong = 0
    for step,(i,wave,gold,teacher) in enumerate(order):
        rng = random.Random(seed*113717+step)
        noisy = random.Random(seed*94517+step)
        b = prefix(rng)
        a = perf_counter()
        s.begin(x[i])
        original = s.current
        fast = s.stage=="check" and s.tag in s.fast
        candidate = s.r.candidate
        start = s.cost["slots"]
        width = s.main.width
        for p in b.move_history:
            s.observe(p)
        actions += perf_counter()-a
        hits = paid = 0
        votes = []
        digest.update(bytes(b.move_history))
        for _ in range(16):
            pairs = menus(b,rng)
            a = perf_counter()
            offer = s.act(pairs)
            actions += perf_counter()-a
            act = pairs[0][offer.action]
            b.play(act)
            reply = white(b,rng,None)
            b.play(reply)
            h = b.move_history[:-2]
            coin,flip = noisy.randrange(2),noisy.random()<.06
            truth = label(gold,h,pairs[0],coin)
            hits += int(offer.action==truth)
            receipt = None
            if offer.ask is not None:
                p = pairs[offer.ask]
                receipt = bool(offer.guess==(label(teacher,h,p,coin)^int(flip)))
                paid += 1
                if s.stage=="check":
                    assert offer.guess==label(candidate,h,p,0)
                    assert original<0 or s.pending[1]==label(original,h,p,0)
                    votes.append(int(receipt)+2*int(original>=0 and s.pending[1]!=offer.guess))
            digest.update(bytes([act,reply,truth,6 if receipt is None else offer.ask,
                                 2 if receipt is None else offer.guess,2 if receipt is None else int(receipt)]))
            a = perf_counter()
            s.observe(act)
            s.observe(reply)
            s.receipt(receipt)
            actions += perf_counter()-a
        b.play(100)
        b.play(100)
        assert b.game_over
        fast_wrong += int(fast and s.result=="accept" and s.current!=gold)
        bucket.append(dict(i=i,w=wave,gold=gold,reported=teacher,before=original,after=s.current,
                           stage=s.stage,event=s.result,paid=paid,hits=hits,slots=s.cost["slots"]-start,
                           width=width,score=b.score()["margin_black"],proof=votes,fast=fast,
                           nominee=candidate,next_candidate=s.r.candidate))
    stats = dict(seconds=actions,wrong_archive=fast_wrong,storage=s.stored_bytes())
    for key in ("alarm","learn","watch","check","accept","rejected","wake_version","bypass",
                "fast_accept","fast_rejected","bank_peak","packed_peak","evictions"):
        stats[key] = s.cost[key]
    phases,stats = summary(bucket,stats)
    assert stats["cost"]==stats["learn"]+stats["watch"]+stats["check"]
    for group,fn in (("third",lambda i,w:w==2 and i in (1,3)),
                     ("normal",lambda i,w:i in (0,2) and w>=2),
                     ("late",lambda i,w:i in (1,3) and w>=3)):
        subset = [p for p in phases if fn(p["i"],p["w"])]
        for key in ("paid","right","live"):
            stats[group+"_"+key] = sum(q[key] for q in subset)/len(subset)
    return dict(history=digest.hexdigest(),stats=stats,phases=phases,
                games=bucket if mode=="recall" else [])


def collect(seed: int) -> tuple:
    course = third_context(seed)
    order = list(MODES)
    random.Random(17*seed).shuffle(order)
    return seed,{m:run(seed,m,course) for m in order}


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        data = {}
        for seed,result in pool.map(collect,SEEDS):
            data[seed] = result
            print(seed,result["recall"]["stats"]["cost"],flush=True)
    keys = list(data[SEEDS.start]["review"]["stats"])
    idx = np.random.default_rng(17771).integers(len(data),size=(10000,len(data)))
    w = np.array([np.bincount(r,minlength=len(data)) for r in idx])/len(data)
    tables = {m:np.array([[s[m]["stats"][key] for key in keys] for s in data.values()]) for m in MODES}
    means = {m:dict(zip(keys,table.mean(0).tolist())) for m,table in tables.items()}
    contrasts = {}
    for a,b in (("recall","review"),("target","sparse"),("recall","target"),("recall","blind"),
                ("target","review")):
        d = tables[a]-tables[b]
        lo,hi = np.quantile(w@d,[.025,.975],axis=0)
        contrasts[a+"_"+b] = dict(zip(keys,np.stack([d.mean(0),lo,hi],axis=1).tolist()))
    files = [ROOT/"analysis/sounder_scale_return_plan.md",Path(__file__),
             ROOT/"mqr/studies/sounder_scale_return.py",ROOT/"experiments/sounder_scale.py",
             ROOT/"mqr/studies/sounder_scale.py"]
    out = dict(inputs={str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest() for f in files},
               rows=data,means=means,diff=contrasts)
    OUT.with_name("sounder_scale_return.json").write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

