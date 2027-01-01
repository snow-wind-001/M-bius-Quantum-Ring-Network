"""Independent, closed-form recheck of paid tapes and legal suffix interventions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments.estuary_scale import replay
from experiments.fjord_scale import cube
from experiments.shoal_scale import ARMS, Item, OUT, ROOT, SEEDS, stream
from mqr.studies.shoal_scale import Selector, alternatives


def independent(row: dict, warm: bool) -> list[int]:
    """No model methods. Calculate all prefix likelihoods from the paid bit string."""
    events = row["events"]
    assert len(events)==row["paid"] and all(event[0]==32 for event in events)
    raw = [int(e[1],16) for e in events]
    address = np.array([[(v>>(2*j))&1 for j in range(32)] for v in raw])
    a,b,c = np.indices((8,8,8)).reshape(3,-1)
    mux = np.where(address[:,24+c],address[:,8+b],address[:,a])
    votes = np.concatenate([address[:,:16],mux],axis=1)
    correct = votes==np.array([e[2] for e in events])[:,None]
    wins = correct.cumsum(axis=0)
    x,y,z = np.asarray(row["marginal"]) if warm else np.full((3,8),1/8)
    prior = np.concatenate((x,y,x[a]*y[b]*z[c]))/3
    assert abs(prior.sum()-1)<1.e-12
    likelihood = prior*np.power(1.88,wins)*np.power(.12,np.arange(1,len(wins)+1)[:,None]-wins)
    e = likelihood.sum(1)
    p = likelihood.max(1)/e
    for step in np.flatnonzero((p>=.995)&(e>=256)):
        j = int(likelihood[step].argmax())
        if j>=8 and wins[step,j]<2+wins[step,:(16 if j>=16 else 8)].max():
            continue
        return [j,int(step+1)]
    return [-1,49]


def legal() -> dict:
    """Exhaust all addresses on independent same-board MUX or paired interventions."""
    rng = random.Random(25500048)
    fingerprint = sha256()
    all_predictions = []
    state = Selector("dynamic").state
    state.resize(32)
    for code in range(528):
        if code<16:
            lags = (code,)
            item = Item((),lags,"A" if code<8 else "B")
        else:
            j = code-16
            lags = (j//64,8+(j//8)%8,24+j%8)
            item = Item((),lags,"M")
        histories,pair = cube(item,rng)
        base = None
        labels = []
        for i,h in enumerate(histories):
            board = replay(h)
            identity = board.position_key(),board.legal_moves()
            if base is None:
                base = identity
            assert identity==base and all(q in identity[1] for q in pair)
            state.start()
            for point in h:
                state.observe(point)
            bits = alternatives([state.votes(pair)],32)[0]
            y = item.answer(h,pair,0)
            labels.append(y)
            assert bits[code]==y
            all_predictions.append(bits)
            fingerprint.update(bytes(h+list(pair)+[y]))
        if 8<=code<16:
            assert histories[0][-8:]==histories[1][-8:] and labels[0]!=labels[1]
        elif code>=16:
            assert all(histories[j][-16:]==histories[j+4][-16:] for j in range(4))
            assert sum(labels[j]!=labels[j+4] for j in range(4))==2
            assert labels==[0,1,0,1,0,0,1,1]
    classes = len(np.unique(np.packbits(np.stack(all_predictions).T,axis=1),axis=0))
    assert classes==528
    return dict(programs=classes,boards=len(all_predictions),sha256=fingerprint.hexdigest())


def audit(data: dict) -> dict:
    for filename,h in data["inputs"].items():
        assert sha256((ROOT/filename).read_bytes()).hexdigest()==h
    counts = Counter()
    for seed in SEEDS:
        items,order,_ = stream(seed)
        arms = data["rows"][str(seed)]
        for method in ARMS:
            block = arms[method]
            if method in ("hold","fifo"):
                assert arms["dynamic"]["history"]==block["history"]
            ledger = block["rec"]
            assert len(ledger)==54 and len(block["tape"])==270
            assert sorted(a["g"] for a in ledger)==sorted("AABBMMMMN"*6)
            assert sum(r["paid"] for r in ledger)==block["summary"]["paid"]
            assert sum(t[3] for t in block["tape"])==block["summary"]["paid"]
            assert sum(t[5] for t in block["tape"])==block["meter"]["slots"]
            assert block["meter"]["writes"]==270*64
            assert sum(v[2] for v in block["tape"])==round(block["summary"]["live"]*270*16)
            assert all(tuple(t[:2])==(i,back) for t,(i,back) in zip(block["tape"],order))
            assert all(t[3]==0 for t in block["tape"] if t[1])
            for r,t in zip(ledger,items):
                counts["courses"] += 1
                assert r["gold"]==t.code()
                if r["committed"]>=0:
                    assert r["evidence"]>=np.log(256)-1.e-10
                    assert r["committed"]<8 or r["margin"]>=2
                if method in ("cold","dynamic"):
                    for label in ("cold","warm"):
                        assert independent(r,label=="warm")==r[label]
                        counts["independent_tests"] += 1
                    counts["paid_replayed"] += len(r["events"])
            counts["games"] += len(block["tape"])
            counts["arms"] += 1
    return dict(counts=counts,source=sha256(OUT.read_bytes()).hexdigest(),legal=legal())


if __name__=="__main__":
    info = audit(json.loads(OUT.read_text()))
    print(info)
    OUT.with_name("shoal_scale_verify.json").write_text(json.dumps(info,indent=2)+"\n")

