"""Fresh-cohort replication of proactive calibration under changing instructions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.sail_calibration import ROOT, REQUESTS, WORDS, language, questions, lesson, closest, PAIR
from mqr.studies.sail_guard import Guard, verdict, VOTES, MASKS

PLAN = ROOT/'analysis/sail_guard_plan.md'
OUT = ROOT/'analysis/results/sail_guard.json'
SEEDS = range(17501,17629)
MODES = ('guard','wake','full','reuse','independent','check')


def verify() -> dict:
    """Enumerate all true words, all current proposals and all 128 noise tapes."""
    rows = {}
    for old in range(16):
        for target in range(16):
            word = VOTES[list(MASKS[:7]),target].astype(int)
            d = int((word[:4]!=VOTES[list(MASKS[:4]),old]).sum())
            hit = cost = 0.
            for v in range(128):
                p = .06**v.bit_count()*.94**(7-v.bit_count())
                bits = []
                for j,b in enumerate(word):
                    bits.append(int(b)^(v>>j&1))
                    guess = verdict(bits,(old,))
                    if guess is not None:
                        break
                hit += p*(target==guess)
                cost += p*len(bits)
            rows.setdefault(d,[]).append([hit,cost])
    # Cost also depends on how the conflict projects onto masks 3 and 5.
    return {d:dict(minimum=np.min(v,axis=0).tolist(),maximum=np.max(v,axis=0).tolist(),
                   pairs=len(v)) for d,v in rows.items()}


def run(seed: int) -> dict:
    data,r = language(),random.Random(seed+1726011)
    terms = [(s,j) for pair in REQUESTS[:4] for j,s in enumerate(pair)]
    r.shuffle(terms)
    addr = r.sample(range(8),8)
    alt = addr.copy()
    idx = r.sample(range(8),4)
    for j,i in enumerate(idx):
        alt[i] = addr[idx[j-1]]
    flip = set(r.sample(range(8),4))
    panel = np.array([g for _,_,g in questions(seed)])
    tapes = [([r.random()<.06 for _ in range(7)],[r.randrange(8) for _ in range(7)]) for _ in range(48)]
    result = {}
    for mode in MODES:
        result[mode] = {}
        for domain in ('stable','change'):
            guard,book = Guard(),({},{},data)
            rows = []
            for z in range(6):
                changed = domain=='change' and z in (2,3)
                block = []
                for i,(text,d) in enumerate(terms):
                    j = (i+z)%8
                    lag = (alt if changed else addr)[j]
                    sign = d^int(changed and i in flip)
                    item = text,WORDS[j]
                    tape = tapes[z*8+i]
                    if mode not in ('guard','wake','full'):
                        block.append(lesson((*item,lag,sign),tape,book,mode,panel,install=True)[:4]+['soft'])
                        continue
                    guard.start(item,mode)
                    for n,noise in enumerate(tape[0]):
                        history,c = guard.ask()
                        gold = closest(history,PAIR,lag)^sign
                        value = guard.settle(bool(gold==c)^noise)
                        if value is not None:
                            break
                    code,event = value
                    score = np.mean((panel[:,code//2]^(code%2))==(panel[:,lag]^sign))
                    block.append([n+1,int(code==2*lag+sign),float(score),code,event])
                rows.append(block)
            result[mode][domain] = rows
    return result


if __name__=='__main__':
    verification = verify()
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),exact=verification,
                   rows=dict(zip(SEEDS,pool.map(run,SEEDS),strict=True)))
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
