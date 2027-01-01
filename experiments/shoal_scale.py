"""Paired full-go evaluation of causal role/depth choice and old cue return."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.inlet_study import white
from experiments.keel_play import closest
from experiments.lagoon_study import Task, courses, menus
from experiments.shore_go import prefix
from mqr.studies.lagoon_agent import encode
from mqr.studies.lagoon_loop import TABLE
from mqr.studies.shoal_scale import (ARMS, Evidence, Selector, alternatives, family,
                                     fingerprint, program)

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/"analysis/shoal_scale_plan.md"
OUT = ROOT/"analysis/results/shoal_scale.json"
SEEDS = range(25501,25533)


@dataclass(frozen=True)
class Item:
    """Teacher-only program and visible cue. A missing program is an independent coin."""
    text: tuple[str,...]
    lags: tuple[int,...]
    kind: str

    def answer(self, h: list[int], pair: tuple, coin: int) -> int:
        if not self.lags:
            return coin
        index = closest(h,pair,self.lags[2]) if len(self.lags)>1 else 0
        return closest(h,pair,self.lags[index])

    def code(self) -> int:
        if self.kind=="N":
            return -1
        if self.kind!="M":
            return self.lags[0]
        a,b,c = self.lags
        return program(2,(a,b-8,c-24))


def task(t: Task, kind: str) -> Item:
    return Item(t.text,t.lags if kind=="M" else (t.lags[int(kind=="B")],),kind)


def stream(seed: int) -> tuple:
    train,blind = courses(seed,False,True)
    rng = random.Random(82211*seed)
    items,order = [],[]
    seen = {t.text for t in train+blind}
    for wave in range(6):
        start = len(items)
        kinds = rng.sample("AABBMMMM",8)
        items += [task(t,g) for t,g in zip(train[8*wave:8*wave+8],kinds)]
        while True:
            mixed = tuple(rng.choice(train).text[j] for j in range(3))
            if mixed not in seen:
                break
        seen.add(mixed)
        items.append(Item(mixed,(),"N"))
        for _ in range(3):
            group = [(i,False) for i in range(start,start+9)]
            if wave:
                for g,k in zip("ABM",[1,1,2]):
                    choices = [i for i in range(start) if items[i].kind==g]
                    group.extend((i,True) for i in rng.sample(choices,k))
            rng.shuffle(group)
            order.extend(group)
    ids = [i for i,t in enumerate(items) if t.kind!="N"]
    order += [(i,True) for i in rng.sample(ids,len(ids))]
    return items,order,[task(t,"M") for t in blind]


def read_all(s: Selector, keys: np.ndarray, tags: list[bytes]) -> list[int | None]:
    """Evaluation-only old behavior audit, no writes or receipts."""
    if s.exact:
        return [s.book.get(k) for k in tags]
    preds = np.stack([m.scores(keys[:,i]).argmax(1) for i,m in enumerate(s.channels)],axis=1)
    return [int(program(s.book[k],p)) if k in s.book and s.book[k]>=0 else s.book.get(k)
            for k,p in zip(tags,preds)]


def replay(events: list, marginal: list | None) -> tuple[int,int]:
    """Return the first admissible program and cost on a fixed paid tape."""
    state = Evidence.create(np.asarray(marginal) if marginal is not None else None)
    for size,raw,y,_ in events:
        vote = alternatives([int(raw,16)],size)[0]
        code = state.update(size,vote,y)
        if code is not None:
            return code,state.paid
    return -1,49


def run(seed: int, arm: str, lessons: tuple) -> dict:
    items,order,blind = lessons
    keys = np.stack([encode(t.text) for t in items])
    tags = [fingerprint(k) for k in keys]
    assert len(set(tags))==54 and len(order)==270
    s = Selector(arm)
    rec = [dict(g=t.kind,gold=t.code(),paid=0,hits=0,opened=0,revisit=0,
                revisit_hits=0,lost=0,committed=None,slots=0,margin=0) for t in items]
    matched = arm in ("dynamic","cold")
    tape = []
    digest = sha256()
    infer = update = 0.
    points = 0.
    won = 0
    t_start = perf_counter()
    for turn,(idx,back) in enumerate(order):
        teacher = items[idx]
        entry = rec[idx]
        rng = random.Random(2543701*seed+turn)
        noiser = random.Random(3186367*seed+turn)
        start = perf_counter()
        s.begin(keys[idx])
        infer += perf_counter()-start
        if matched and not entry["opened"]:
            entry["marginal"] = s.prior(keys[idx])[0].tolist()
            entry["events"] = []
        entry["opened"] += 1
        before = s.meter["slots"]
        paid = hits = 0
        board = prefix(rng)
        digest.update(bytes(board.move_history))
        start = perf_counter()
        for move in board.move_history:
            s.observe(move)
        infer += perf_counter()-start
        at_start = s.state.width
        for step in range(16):
            pairs = menus(board,rng)
            start = perf_counter()
            offer = s.act(pairs)
            infer += perf_counter()-start
            act = pairs[0][offer.action]
            board.play(act)
            w = white(board,rng,None)
            board.play(w)
            coin,flip = noiser.randrange(2),noiser.random()<.06
            history = board.move_history[:-2]
            target = teacher.answer(history,pairs[0],coin)
            hits += int(offer.action==target)
            correct = None
            if offer.ask is not None:
                y = teacher.answer(history,pairs[offer.ask],coin)^int(flip)
                correct = bool(offer.guess==y)
                paid += 1
                trial = s.trials[s.tag]
                if matched:
                    entry["events"].append([s.state.width,format(s.pending[0],"x"),y,offer.ask])
            digest.update(bytes([act,w,target,6 if correct is None else offer.ask,
                                2 if correct is None else offer.guess,2 if correct is None else int(correct)]))
            start = perf_counter()
            s.observe(act)
            s.observe(w)
            infer += perf_counter()-start
            start = perf_counter()
            s.receipt(correct)
            update += perf_counter()-start
            if correct is not None and s.code is not None:
                entry["committed"] = s.code
                entry["margin"] = trial.ev.margin
                entry["evidence"] = trial.ev.log_e
                entry["turn"] = [turn,step]
                for record,pred in zip(rec,read_all(s,keys,tags)):
                    if record["committed"] is not None:
                        record["lost"] |= int(record["committed"]!=pred)
        board.play(100)
        board.play(100)
        assert board.game_over and len(board.move_history)==66
        margin = board.score()["margin_black"]
        points += margin
        won += int(margin>0)
        spent = s.meter["slots"]-before
        tape.append([idx,int(back),hits,paid,at_start,spent,margin])
        if back:
            assert paid==0
            entry["revisit"] += 16
            entry["revisit_hits"] += hits
        else:
            entry["paid"] += paid
            entry["hits"] += hits
            entry["slots"] += spent
    elapsed = perf_counter()-t_start
    assert not s.trials and len(s.book)==len(items)
    assert sum(q["paid"] for q in rec)==s.meter["paid"]
    if matched:
        for r in rec:
            for kind in ("cold","warm"):
                r[kind] = replay(r["events"],r["marginal"] if kind=="warm" else None)
            measured = r["warm" if arm=="dynamic" else "cold"][0]
            assert measured==r["committed"] or s.meter["blocked"]
    blind_codes = []
    if not s.exact:
        test = np.stack([encode(t.text) for t in blind])
        components = np.stack([m.scores(test[:,i]).argmax(1) for i,m in enumerate(s.channels)],axis=1)
        blind_codes = [int(program(2,p)) for p in components]
    else:
        blind_codes = [-1]*len(blind)
    stats = dict(paid=s.meter["paid"],states=s.meter["slots"]/s.meter["writes"],
                 shadow=s.meter["shadow_slots"]/s.meter["writes"],
                 active=s.meter["deployed_slots"]/s.meter["writes"],
                 sealed=sum(c==t.code() for c,t in zip(blind_codes,blind))/len(blind),
                 loss=max(r["lost"] for r in rec),storage=s.stored_bytes(),
                 arrays=s.meter["max_arrays"],trial=s.meter["max_trial"],
                 live=sum(t[2] for t in tape)/s.meter["actions"],
                 old=sum(r["revisit_hits"] for r in rec)/sum(r["revisit"] for r in rec),
                 old_first=sum(next(t[2] for t in tape if t[0]==i and t[1])
                               for i,r in enumerate(rec) if r["g"]!="N")/(16*48),
                 win=won/len(tape),points=points/len(tape),infer=infer,update=update,elapsed=elapsed,
                 votes=s.meter["votes"],shadow_votes=s.meter["shadow_votes"],
                 channels=sum(len(c.keys) for c in s.channels),
                 wake=s.meter["wake"],sleep=s.meter["sleep"],reuse=s.meter["reuse"],
                 expand=s.meter["expand"],freeze=s.meter["freeze"],release=s.meter["release"],
                 accept=s.meter["accepted"],blocked=s.meter["blocked"],
                 max_drift=max((m.cross for m in s.channels),default=0.))
    for name,group in (("A","A"),("B","B"),("M","M"),("N","N"),("rule","ABM"),
                       ("early","ABM"),("late","ABM")):
        part = [r for r in (rec[:18] if name=="early" else rec[-18:] if name=="late" else rec)
                if r["g"] in group]
        def avg(fn):
            return sum(fn(r) for r in part)/len(part)
        stats[name+"_paid"] = avg(lambda r:r["paid"])
        stats[name+"_right"] = avg(lambda r:r["committed"]==r["gold"])
        stats[name+"_mistake"] = avg(lambda r:r["committed"]>=0 and r["committed"]!=r["gold"])
        stats[name+"_live"] = avg(lambda r:r["hits"]/48)
        stats[name+"_slots"] = avg(lambda r:r["slots"]/192)
        if name!="N":
            stats[name+"_capped"] = avg(lambda r:r["paid"] if r["committed"]==r["gold"] else 49)
            stats[name+"_depth"] = avg(lambda r:r["committed"]>=0 and
                                       family(r["committed"])==family(r["gold"]))
        if matched and name!="N":
            for key in ("warm","cold"):
                stats[name+"_"+key] = avg(lambda r:r[key][0]==r["gold"])
                stats[name+"_"+key+"_capped"] = avg(lambda r:r[key][1] if r[key][0]==r["gold"] else 49)
    return dict(summary=stats,rec=rec,meter=dict(s.meter),tape=tape,history=digest.hexdigest(),
                blind=blind_codes)


def collect(seed: int) -> tuple:
    lessons = stream(seed)
    seq = list(ARMS)
    random.Random(seed*1403).shuffle(seq)
    rows = {name:run(seed,name,lessons) for name in seq}
    for name in ("fifo","hold"):
        assert rows[name]["history"]==rows["dynamic"]["history"]
        assert rows[name]["blind"]==rows["dynamic"]["blind"]
    return seed,{a:rows[a] for a in ARMS}


def summarize(rows: dict) -> dict:
    means = {}
    diff = {}
    same = {}
    for arm in ARMS:
        keys = next(iter(rows.values()))[arm]["summary"]
        means[arm] = {k:float(np.mean([r[arm]["summary"][k] for r in rows.values()])) for k in keys}
        if arm!="dynamic":
            diff[arm] = {k:paired([r["dynamic"]["summary"][k]-r[arm]["summary"][k]
                                    for r in rows.values()]) for k in keys}
    for arm in ("dynamic","cold"):
        stats = [r[arm]["summary"] for r in rows.values()]
        same[arm] = {q+suffix:paired([s[q+"_warm"+suffix]-s[q+"_cold"+suffix] for s in stats])
                     for q in ("A","B","M","rule","early","late") for suffix in ("","_capped")}
    return dict(means=means,dynamic_minus=diff,matched=same)


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = {}
        for seed,result in pool.map(collect,SEEDS):
            rows[seed] = result
            print(seed,round(result["dynamic"]["summary"]["rule_right"],3),flush=True)
    paths = [PLAN,TABLE,Path(__file__),ROOT/"mqr/studies/shoal_scale.py",
             ROOT/"mqr/studies/lagoon_compact.py",ROOT/"mqr/studies/shore_go.py",
             ROOT/"experiments/lagoon_study.py"]
    hashes = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}
    out = dict(inputs=hashes,rows=rows,**summarize(rows))
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()

