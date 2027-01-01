"""E18 fresh stream test of sharing decisions under structured and unstructured operators."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

from experiments.sound_play import ROOT, DATA, SHIFTS, language, Exam, play
from mqr.studies.sound_route import Routed

PLAN = ROOT/'analysis/sound_route_plan.md'
OUT = DATA/'sound_route.json'
POLICIES = ('pooled','always','never','separate','strict','early','early_strict')
SEEDS = range(18301,18333)
DOMAINS = ('cyclic','irregular','mixed')


def run(args: tuple) -> tuple:
    seed,domain = args
    lang,panel = language(),Exam(seed)
    group = (set(range(8)) if domain=='cyclic' else set() if domain=='irregular'
             else set(random.Random(seed+18880000).sample(range(8),4)))
    truth = {m for j,m in enumerate(SHIFTS) if j in group}
    rows = {}
    for method in POLICIES:
        model = Routed(lang.__getitem__,method)
        v = play(seed,domain,method,lang,panel,student=model)
        active = set(model.router.active)
        correct = len(SHIFTS)-len(active^truth)
        rows[method] = dict(paid=v['paid'],hits=sum(a['hits'].count('1') for a in v['stages']),
                            old=v['old'],ms=v['ms'],checksum=v['trace'],
                            eligible=len(active),right=correct,events=model.router.events,
                            risk=model.router.scores,wrong_use=sum(c[2] for m,c in model.counters.items()
                                                                  if m not in truth),
                            total_use=sum(c[2] for m,c in model.counters.items()),
                            depths=len(model.router.owned),frozen=len(model.changes))
    return seed,domain,rows


def experiment() -> dict:
    result = {d:{} for d in DOMAINS}
    result['plan'] = sha256(PLAN.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for s,d,v in pool.map(run,[(s,d) for d in DOMAINS for s in SEEDS]):
            result[d][str(s)] = v
            if s%8==0:
                print(d,s,flush=True)
    return result


if __name__=='__main__':
    OUT.write_text(json.dumps(experiment(),separators=(',',':'),allow_nan=False)+'\n')
