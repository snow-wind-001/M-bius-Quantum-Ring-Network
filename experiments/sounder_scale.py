"""Blind reversals and misleading supervision under repeated real Go interactions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.inlet_study import white
from experiments.keel_play import closest
from experiments.lagoon_study import courses, menus
from experiments.shore_go import prefix
from mqr.studies.lagoon_agent import encode
from mqr.studies.lagoon_loop import TABLE
from mqr.studies.shoal_scale import fingerprint
from mqr.studies.sounder_scale import ARMS, Controller, depth

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/"analysis/sounder_scale_plan.md"
OUT = ROOT/"analysis/results/sounder_scale.json"
SEEDS = range(26501,26533)


def curriculum(seed: int) -> tuple:
    tasks,_ = courses(seed,False,True)
    x = np.stack([encode(t.text) for t in tasks[:9]])
    assert len(set(map(fingerprint,x)))==9
    rng = random.Random(seed*371)
    rows = []
    for i,t in enumerate(tasks[:9]):
        a,b,c = t.lags
        mux = 16+64*a+8*(b-8)+c-24
        short = (a,b)[i%2]
        wrong = rng.choice([k for k in range(8) if k!=a])
        for wave in range(5):
            target = ((short,mux)[(wave+int(i>=2))%2] if i<4 else
                      -1 if i==8 else mux if i==5 else a)
            rows.append((target,wrong))
    order = []
    lengths = [5]+rng.sample([6,7,8,9],4)
    for wave,n in enumerate(lengths):
        for j in range(n):
            for i in rng.sample(range(9),9):
                gold,wrong = rows[i*5+wave]
                stale = wave==0 and (i==7 or (i==6 and j<2))
                order.append((i,wave,gold,wrong if stale else gold))
    return x,order


def label(code: int, h: list[int], pair: tuple, coin: int) -> int:
    if code<0:
        return coin
    if code<16:
        return closest(h,pair,code)
    a,z = divmod(code-16,64)
    b,c = divmod(z,8)
    route = closest(h,pair,24+c)
    return closest(h,pair,(a,8+b)[route])


def summary(games: list[dict], metrics: dict) -> tuple:
    phases = []
    for i in range(9):
        for wave in range(5):
            part = [g for g in games if g["i"]==i and g["w"]==wave]
            first = part[0]
            target = first["gold"]
            end = part[-1]["after"]
            codes = [first["before"]]+[g["after"] for g in part]
            n = 1+max((j for j,c in enumerate(codes) if c!=target),default=-1)
            paid = sum(g["paid"] for g in part)
            cap = sum(g["paid"] for g in part[:n]) if end==target else 145
            closed = [g for g in part if g["before"]==target and g["stage"]=="watch"
                      and g["width"]==depth(target) and g["slots"]==64*depth(target)]
            phases.append(dict(i=i,w=wave,start=first["before"],end=end,gold=target,
                               right=int(end==target),live=sum(g["hits"] for g in part)/(16*len(part)),
                               cap=cap,paid=paid,seen=int(bool(closed)),after_hits=closed[0]["hits"] if closed else -1,
                               harm=int(first["before"]==target and any(c!=target for c in codes)),
                               entry=first["hits"]/16,alarms=sum(g["event"]=="alarm" for g in part)))
    metrics.update(live=sum(g["hits"] for g in games)/(len(games)*16),
                   win=sum(g["score"]>0 for g in games)/len(games),
                   cost=sum(g["paid"] for g in games),slots=sum(g["slots"] for g in games)/(64*len(games)),
                   attacks=sum(g["reported"]!=g["gold"] for g in games))
    for name,pred in (("switch",lambda i,w:i<4 and w>0),("back",lambda i,w:i<4 and w>=2),
                      ("stable",lambda i,w:4<=i<=5 and w>0),
                      ("transient",lambda i,w:i==6 and w==0),
                      ("stale",lambda i,w:i==7 and w==0),("repair",lambda i,w:i==7 and w==1),
                      ("endfix",lambda i,w:i in (6,7) and w==4),
                      ("coin",lambda i,w:i==8),("end",lambda i,w:i!=8 and w==4),
                      ("initial",lambda i,w:i<6 and w==0)):
        rows = [p for p in phases if pred(p["i"],p["w"])]
        for k in ("live","right","cap","paid","harm","entry","alarms"):
            metrics[name+"_"+k] = sum(p[k] for p in rows)/len(rows)
    for name,small in (("down",True),("up",False)):
        rows = [p for p in phases if p["i"]<4 and p["w"]>0 and (p["gold"]<16)==small]
        for k in ("right","seen","paid"):
            metrics[name+"_"+k] = sum(r[k] for r in rows)/len(rows)
    return phases,metrics


def run(seed: int, arm: str, course: tuple) -> dict:
    x,order = course
    s = Controller(arm)
    tags = list(map(fingerprint,x))
    ledger = []
    digest = sha256()
    infer = update = 0.
    expected = [-1]*9
    lost = 0
    for t,(i,wave,gold,reported) in enumerate(order):
        rng = random.Random(seed*113717+t)
        noise = random.Random(seed*94517+t)
        board = prefix(rng)
        digest.update(bytes(board.move_history))
        before = s.cost["slots"]
        a = perf_counter()
        s.begin(x[i])
        incumbent = s.current
        nominee = s.r.candidate
        width = s.main.width
        for p in board.move_history:
            s.observe(p)
        infer += perf_counter()-a
        hits = paid = 0
        witness = []
        for _ in range(16):
            pairs = menus(board,rng)
            a = perf_counter()
            offer = s.act(pairs)
            infer += perf_counter()-a
            move = pairs[0][offer.action]
            board.play(move)
            reply = white(board,rng,None)
            board.play(reply)
            h = board.move_history[:-2]
            coin,flip = noise.randrange(2),noise.random()<.06
            truth = label(gold,h,pairs[0],coin)
            hits += int(offer.action==truth)
            receipt = None
            if offer.ask is not None:
                pair = pairs[offer.ask]
                y = label(reported,h,pair,coin)^int(flip)
                receipt = bool(y==offer.guess)
                paid += 1
                if s.stage=="check":
                    assert label(nominee,h,pair,0)==offer.guess
                    if incumbent>=0:
                        assert label(incumbent,h,pair,0)==s.pending[1]
                    witness.append(int(receipt)+2*int(s.pending[1]!=offer.guess and incumbent>=0))
            digest.update(bytes([move,reply,truth,offer.ask if receipt is not None else 6,
                                 offer.guess if receipt is not None else 2,
                                 int(receipt) if receipt is not None else 2]))
            a = perf_counter()
            s.observe(move)
            s.observe(reply)
            infer += perf_counter()-a
            a = perf_counter()
            s.receipt(receipt)
            update += perf_counter()-a
        board.play(100)
        board.play(100)
        assert board.game_over and len(board.move_history)==66
        if s.result=="accept":
            expected[i] = s.current
            for j,k in enumerate(tags):
                if k in s.book:
                    lost |= int(s.memory.read(s.book[k].route,x[j])!=expected[j])
        ledger.append(dict(i=i,w=wave,gold=gold,reported=reported,before=incumbent,after=s.current,
                           stage=s.stage,event=s.result,paid=paid,hits=hits,slots=s.cost["slots"]-before,
                           width=width,nominee=nominee,next_candidate=s.r.candidate,proof=witness,
                           score=board.score()["margin_black"]))
    stats = dict(infer=infer,update=update,lost=lost,patches=s.memory.patches,storage=s.stored_bytes(),
                 shadow=s.cost["shadow_slots"]/(64*len(order)),
                 deviation=max((m.cross for m in s.memory.channels),default=0.))
    for key in ("bank_peak","packed_peak","trial_peak","program_votes","closed","expanded","replaced",
                "blocked","reopen","shrink","alarm","learn","watch","check","wake_version",
                "exhausted","rejected","nominated","accept","evictions"):
        stats[key] = s.cost[key]
    phases,stats = summary(ledger,stats)
    assert stats["cost"]==sum(stats[k] for k in ("learn","watch","check"))
    return dict(history=digest.hexdigest(),stats=stats,phases=phases,
                games=ledger if arm in ("review","instant","global") else [])


def collect(seed: int) -> tuple:
    course = curriculum(seed)
    order = list(ARMS)
    random.Random(seed*633).shuffle(order)
    rows = {m:run(seed,m,course) for m in order}
    for arm in ("fixed","fifo","lookup"):
        assert rows[arm]["history"]==rows["review"]["history"]
    return seed,{k:rows[k] for k in ARMS}


def main() -> None:
    records = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed,row in pool.map(collect,SEEDS):
            records[seed] = row
            print(seed,row["review"]["stats"]["switch_right"],flush=True)
    keys = records[SEEDS.start]["review"]["stats"]
    idx = np.random.default_rng(17771).integers(len(records),size=(10000,len(records)))
    weights = np.array([np.bincount(j,minlength=len(records)) for j in idx])/len(records)
    vals = {m:np.asarray([[s[m]["stats"][k] for k in keys] for s in records.values()]) for m in ARMS}
    means = {m:dict(zip(keys,a.mean(axis=0).tolist())) for m,a in vals.items()}
    pairs = {}
    for m in ARMS[1:]:
        change = vals["review"]-vals[m]
        low,high = np.quantile(weights@change,[.025,.975],axis=0)
        pairs[m] = dict(zip(keys,np.stack([change.mean(0),low,high],axis=1).tolist()))
    files = [PLAN,TABLE,Path(__file__),ROOT/"mqr/studies/sounder_scale.py",
             ROOT/"mqr/studies/shoal_scale.py",ROOT/"mqr/studies/lagoon_compact.py"]
    hashes = {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest() for f in files}
    result = dict(inputs=hashes,means=means,review_minus=pairs,rows=records)
    OUT.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

