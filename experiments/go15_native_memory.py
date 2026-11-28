"""Compress the actual Go14 point memory while preserving all sixteen rotation channels."""
import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go15_memory as study
from mqr.go import GoBoard


class SlotMemory:
    """Average writes at positions p modulo slots; int8 includes dynamic scales."""
    def __init__(self,lanes,slots,rings,quant):
        self.slots,self.rings,self.quant=slots,rings,quant
        self.values=torch.zeros(lanes,rings,slots,16,dtype=torch.int8 if quant else torch.float32)
        self.scale=torch.ones(lanes,rings,1,1) if quant else None

    def byte_size(self):
        return self.values[0].numel()*self.values.element_size()+(4*self.rings if self.quant else 0)

    def decoded(self):
        return self.values.float()*self.scale if self.quant else self.values

    def push(self,rotations,writes):
        # Slot p % S averages the physical points p, p+S, ... in that order.
        writes=writes[:,-self.rings:].reshape(len(writes),self.rings,-1,self.slots,16).mean(2)
        value=self.decoded()@rotations[:,-self.rings:]+writes
        if self.quant:
            self.scale=(value.abs().amax((-1,-2),keepdim=True)/127).clamp_min(1e-12)
            self.values=(value/self.scale).round().clamp(-127,127).to(torch.int8)
        else:
            self.values=value


@torch.no_grad()
def measure(seed):
    torch.set_num_threads(1)
    study.go.check_lock()
    original=json.loads((study.OUT/f"go15_memory_{seed}.json").read_text())
    source=study.OUT/f"go14_games_spatial_frozen_seed{seed}.json"
    assert original["game_sha256"]==study.old.sha(source)
    games=json.loads(source.read_text())["games"]
    agent,encoder=study.go.build(seed,"spatial")
    prepared=torch.load(study.go.DIRECTORY/f"prepared-{seed}.pt",weights_only=True)
    agent.load_state_dict(prepared["models"]["spatial"])
    core=agent.core
    banks={(s,r,b):SlotMemory(len(games),s,r,b==8)
           for s in (10,25,100) for r in (2,6) for b in (8,32)}
    boards=[GoBoard(10) for _ in games]
    samples=defaultdict(list)
    rng=random.Random(seed+930000)
    full=None
    max_error=0.
    for t in range(max(len(g["moves"]) for g in games)):
        for g,board in zip(games,boards):
            if t<len(g["moves"]):
                board.play(g["moves"][t])
        x=torch.cat([encoder.encode_board(b) for b in boards])
        writes=core.input_forcing(x).reshape(len(games),6,100,16)
        rotations=x.new_zeros(len(games),6,16,16)
        for j in core.active_transition_indices:
            rotations[:,j]=(1-core.leak_rates[j])*core.conditioned_transition(j,x).transpose(-2,-1)
        for bank in banks.values():
            bank.push(rotations,writes)
        _,full=core.forward_step(x,state=full)
        reference=torch.stack(full.rings,1).reshape_as(banks[100,6,32].values)
        max_error=max(max_error,float((banks[100,6,32].values-reference).abs().max()))
        if t<18 or t%4:
            continue
        decoded={k:v.decoded() for k,v in banks.items()}
        for lane,g in enumerate(games):
            if t>=len(g["moves"]):
                continue
            for lag in study.DELAYS:
                q=g["moves"][t-lag]
                distractors=[g["moves"][t-j] for j in range(2,19,2) if j!=lag and g["moves"][t-j] not in (q,100)]
                if q==100 or not distractors:
                    continue
                other=rng.choice(distractors)
                for key,state in decoded.items():
                    s=key[0]
                    samples[key,lag,lane<16].append((state[lane,:,q%s]-state[lane,:,other%s]).flatten())
    assert max_error<2e-4
    rows=[]
    for key,bank in banks.items():
        for lag in study.DELAYS:
            x=torch.stack(samples[key,lag,True]).double()
            y=torch.stack(samples[key,lag,False]).double()
            w=torch.linalg.solve(x.T@x+.01*torch.eye(x.size(1),dtype=x.dtype),x.sum(0))
            diff=y.float()@w.float()
            score=float(((diff>0).float()+.5*(diff==0).float()).mean())
            rows.append({"slots":key[0],"rings":key[1],"bits":key[2],"state_bytes":bank.byte_size(),
                         "probe_bytes":4*w.numel(),"delay":lag,"accuracy":score,"train":len(x),"test":len(y)})
            ref=next(r for r in original["rows"] if r["kind"]=="go14_spatial" and r["delay"]==lag)
            assert (len(x),len(y))==(ref["train"],ref["test"])
            if key==(100,6,32):
                assert abs(score-ref["accuracy"]) <= 1/len(y)
    study.go.prior.save_json({"seed":seed,"rows":rows,"max_full_state_error":max_error,
           "source":study.old.sha(Path(__file__))},study.OUT/f"go15_native_memory_{seed}.json")
    print(seed,"native storage",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(measure,study.go.SEEDS))
