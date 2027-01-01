"""E35 additional speech-act shift. Real user acceptance/rejection, disjoint new examples."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np
import torch

from experiments import pier_real as base
from experiments.pier_real_source import allocate, unused

PLAN = base.ROOT/'analysis/pier_real_shift_plan.md'
LOCK = 'fbbe49467dbad8a1e487aa8e2852be70c6b117299032cbe0d9934e6945586985'
OUT = base.ROOT/'analysis/results/pier_real_shift.json'


def pairs(raw: bytes) -> list:
    """Match within the same public annotation field, with no repeated record or dialogue."""
    rows, past, seen = unused(raw)
    previous = [r for selection in allocate(rows).values() for r in selection]
    past.update(x[1] for x in previous)
    seen.update(x[2] for x in previous)
    base.require(len(past) == 2040 and len(seen) == 2040, 'exclusion')
    rng = random.Random(3510)
    by = defaultdict(list)
    for row in rows:
        if row[1] not in past and row[2] not in seen:
            by[row[0]].append(row)
    active = [name[:-7] for name in by if name.endswith('.reject')]
    for group in by.values():
        rng.shuffle(group)
    out = []
    for key in sorted(active, key=lambda a: (len(by[a+'.reject']),a)):
        for negative in by[key+'.reject']:
            if negative[1] in past or negative[2] in seen:
                continue
            positive = next((r for r in by[key+'.accept']
                            if r[1] not in past and r[2] not in seen
                            and r[1] != negative[1] and r[2] != negative[2]), None)
            if positive is None:
                continue
            for r in (positive,negative):
                past.add(r[1])
                seen.add(r[2])
            out.append((positive,negative))
    rng.shuffle(out)
    return out


def prepare(raw: bytes, source: tuple) -> tuple:
    """Continue the original two courses, dropping the ride branch and all its feedback."""
    available = pairs(raw)
    n = min(len(available)//4,8)
    base.require(n > 0, 'empty cohort')
    texts, labels, streams, meta = source
    x, y, stages = [], [], []
    rng = np.random.default_rng(3511)
    tag = sha256()
    counts = Counter()
    for idx in range(n):
        old = []
        for stage in streams[idx][:2]:
            block = []
            for subset in stage:
                ids = []
                for key in subset:
                    ids.append(len(x))
                    x.append(texts[key])
                    y.append(labels[key])
                block.append(np.array(ids))
            old.append(tuple(block))
        teaching, quiz = [], []
        for j, pair in enumerate(available[4*idx:4*idx+4]):
            counts[pair[0][0][:-7]] += 1
            for label, row in enumerate(pair):
                (teaching if j < 2 else quiz).append(len(x))
                tag.update((row[0]+row[1]).encode())
                x.append((3,row[3][-2][1],row[3][-1][1]))
                y.append(label)
        empty = np.array([],dtype=np.int64)
        stages.append(old+[(rng.permutation(teaching),rng.permutation(quiz)),(empty,empty)])
    return x,np.asarray(y),stages,dict(pairs_available=len(available), students=n,
        new_dialogues=8*n, old_dialogues=12*n, fields=dict(counts), source_split=meta['split'],
        split=tag.hexdigest())


def question(row: tuple) -> list:
    """Same order swap on a task requiring the customer's decision."""
    if row[0] != 3:
        return base.prompts(row)
    agent = "Agent: " + row[1].replace("<|", "< |")
    user = "Customer: " + row[2].replace("<|", "< |")
    a, b = "accepted the proposal", "rejected or requested a change to the proposal"
    return [[f"{text}\nHow did the customer respond to the proposed detail?\n"
             f"A. {x}\nB. {y}\nAnswer only A or B."
             for x,y in ((a,b),(b,a))] for text in (agent,user,agent+'\n'+user)]


def block(model, tok, payload: tuple, first: int) -> dict:
    x, y, streams, _ = payload
    group = streams[first:first+2]
    q, meta = base.encode(model,tok,x,group,question)
    stages = base.schedule(group,model.device)
    labels = torch.as_tensor(y,device=model.device)
    paid = torch.full_like(labels,-1)
    for teach,_ in stages[:3]:
        paid[teach] = labels[teach]
    for _,exam in stages[:3]:
        base.require((paid[exam] == -1).all(), 'label firewall')
    score, old, audit = base.play(q,stages,paid)
    truth = labels[stages[2][1]]
    right = {name:((v < 0) == truth[:,None]).sum(-1).tolist() for name,v in score.items()}
    flips = {name:((v < 0) != (score['live_transfer'] < 0)).sum(-1).tolist() for name,v in score.items()}
    retained = {}
    for name,v in old.items():
        mode,_,j = name.split('_')[:3]
        p = old[f'{mode}_old_{j}']
        retained[name] = dict(right=int(((v < 0) == labels[stages[int(j)][1]]).sum()),
                              flips=int(((v < 0) != (p < 0)).sum()))
    audit.pop('times')
    return dict(encoding=meta,audit=audit,right=right,flips=flips,retained=retained,
                scores=sha256(torch.stack(list(score.values())).cpu().numpy().tobytes()).hexdigest())


def assess(model,tok,payload: tuple) -> dict:
    base.require(sha256(PLAN.read_bytes()).hexdigest()==LOCK, 'shift plan')
    base.require(not any(p.requires_grad for p in model.parameters()), 'frozen model')
    t0 = perf_counter()
    n = len(payload[2])
    groups = [block(model,tok,payload,i) for i in range(0,n,2)]
    elapsed = perf_counter()-t0
    draws = np.random.default_rng(3512).integers(n, size=(10000,n))
    count = {a:np.vstack([g['right'][a] for g in groups]) for a in groups[0]['right']}
    primary = count['live_transfer'][:,2]
    def ci(other: np.ndarray) -> list:
        d = (primary-other)*25.
        return [float(d.mean()), *np.quantile(d[draws].mean(1), [.025,.975]).tolist()]
    contrasts = {a:ci(v[:,2]) for a,v in count.items()}
    contrasts['full_cold'] = ci(count['live_cold'][:,4])
    contrasts['full_transfer'] = ci(count['live_transfer'][:,4])
    return dict(plan=LOCK,source=payload[-1],model=base.file_digest(base.DEFAULT_MODEL/'model.safetensors'),
                data=base.FINGERPRINT,groups=groups,counts={k:v.sum(0).tolist() for k,v in count.items()},
                contrasts=contrasts, elapsed_s=elapsed)


def save(result: dict,verify: bool) -> None:
    if verify:
        from analysis.pier_real_replay import compare
        previous = json.loads(OUT.read_text())
        print('E35 shift counts verified, numerical audit', compare(previous, result))
    else:
        OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    args = cli.parse_args()
    base.setup()
    raw = base.download()
    payload = prepare(raw,base.prepare(raw))
    model,tok = base.load_frozen(base.DEFAULT_MODEL, 'cuda')
    save(assess(model,tok,payload), args.verify)
