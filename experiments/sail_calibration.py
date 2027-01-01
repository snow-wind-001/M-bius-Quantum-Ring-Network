"""Actively selected teaching boards. Hidden clean targets never reach Calibration."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.keel_play import ROOT, REQUESTS, WORDS, language, closest, questions
from mqr.studies.sail_calibration import MASKS, PAIR, Calibration, belief

PLAN = ROOT/'analysis/sail_calibration_plan.md'
OUT = ROOT/'analysis/results/sail_calibration.json'
MODES = ('reuse','independent','check','uniform','code','random')
SEEDS = range(17401,17465)


def lesson(task: tuple, tape: tuple, book: tuple, mode: str, panel: np.ndarray, *,
           install: bool = False) -> list:
    text,signal,lag,sign = task
    sides,lags,lang = book
    noise,masks = tape
    prior = belief(0. if mode in ('uniform','code') else lang[text].logit,
                   sides.get(text),lags.get(signal))
    agent = Calibration(prior,7 if mode=='code' else int(mode=='check'))
    trace = []
    while not agent.ready:
        n = len(agent.bits)
        mask = MASKS[n] if mode=='code' else masks[n] if mode=='random' else None
        history,choice = agent.ask(mask)
        actual = closest(history,PAIR,lag)^sign
        verdict = bool(choice==actual)^noise[n]
        trace.extend([*agent.pending,int(verdict)])
        agent.settle(verdict)
    q = agent.q.reshape(8,2)
    if install and mode not in ('independent','code'):
        sides[text],lags[signal] = q.sum(0),q.sum(1)
    chosen = int(q.argmax())
    acc = np.mean((panel[:,chosen//2]^(chosen%2))==(panel[:,lag]^sign))
    return [len(agent.bits),int(chosen==2*lag+sign),float(acc),chosen,float(q.max()),bytes(trace).hex()]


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
    tapes = [([r.random()<.06 for _ in range(7)],[r.randrange(8) for _ in range(7)]) for _ in range(56)]

    def tasks(shift,changing):
        return [(s,WORDS[(i+shift)%8],(alt if changing else addr)[(i+shift)%8],
                 d^int(changing and i in flip)) for i,(s,d) in enumerate(terms)]
    results = {}
    for mode in MODES:
        result = {}
        for domain in ('stable','change'):
            book = {},{},data
            logs,exams = [],[]
            for z in range(6):
                block = []
                for i,task in enumerate(tasks(z,domain=='change' and z in (2,3))):
                    if z==0 and i%2==0 or z==1 and i==0:
                        exams.append([lesson(x,tapes[j+48],book,mode,panel)
                                      for j,x in enumerate(tasks(6,False))])
                    block.append(lesson(task,tapes[8*z+i],book,mode,panel,install=True))
                logs.append(block)
            result[domain] = logs
            if domain=='stable':
                result['probes'] = exams
            elif exams!=result['probes']:
                raise ArithmeticError('Future changes leaked')
        results[mode] = result
    return results


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        payload = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),rows=dict(zip(SEEDS,pool.map(run,SEEDS),strict=True)))
    OUT.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n')
