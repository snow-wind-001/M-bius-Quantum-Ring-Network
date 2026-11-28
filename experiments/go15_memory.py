"""Persistent bytes versus delayed action retrieval on disjoint, replayed 10x10 games."""
import argparse
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go14_readability as go
from experiments import go13_algorithm as old
from mqr.go import GoBoard

DELAYS=(4,8,16)
WIDTHS=(8,32,128)
OUT=ROOT/"analysis"/"results"


class CompactTrace:
    """Persistent dynamic state is exactly width fp32 or int8 entries per lane."""
    def __init__(self, code, rotation, lanes, quantized):
        self.code,self.rotation,self.quantized=code,rotation,quantized
        self.state=torch.zeros(lanes,code.shape[1],dtype=torch.int8 if quantized else torch.float32)
        self.keys={lag:code@torch.linalg.matrix_power(rotation,lag) for lag in DELAYS}

    def push(self, moves):
        decoded=self.state.float()/32 if self.quantized else self.state
        value=.95*(decoded@self.rotation)+self.code[moves]
        self.state=(value*32).round().clamp(-127,127).to(torch.int8) if self.quantized else value

    def query(self,lane,lag,q,other):
        state=self.state[lane].float()
        if self.quantized:
            state=state/32
        return (self.keys[lag][q]-self.keys[lag][other])*state


class MoveCache:
    def __init__(self, capacity,lanes):
        self.history=torch.zeros(lanes,capacity,dtype=torch.uint8)
        self.cursor=torch.zeros(lanes,dtype=torch.uint8)
        self.valid=self.cursor.clone()

    def push(self,moves):
        self.history[torch.arange(len(moves)),self.cursor.long()]=moves.to(torch.uint8)
        self.cursor=(self.cursor+1)%self.history.shape[1]
        self.valid=(self.valid+1).clamp_max(self.history.shape[1])

    def query(self,lane,lag,q,other):
        if lag>=self.valid[lane]:
            return .5
        old_move=int(self.history[lane,(int(self.cursor[lane])-1-lag)%self.history.shape[1]])
        assert old_move==q and q!=other
        return 1.


@torch.no_grad()
def measure(seed):
    torch.set_num_threads(1)
    go.check_lock()
    source=OUT/f"go14_games_spatial_frozen_seed{seed}.json"
    games=json.loads(source.read_text())["games"]
    assert [g["index"] for g in games]==list(range(24))
    train_openings={tuple(g["opening"]) for g in games[:16]}
    assert not train_openings.intersection(tuple(g["opening"]) for g in games[16:])
    lanes=len(games)
    agent,enc=go.build(seed,"spatial")
    prepared=torch.load(go.DIRECTORY/f"prepared-{seed}.pt",weights_only=True)
    assert prepared["source"]==go.source_hashes()
    agent.load_state_dict(prepared["models"]["spatial"])
    generator=torch.Generator().manual_seed(seed+820000)
    traces,bytes_used={},{}
    for width in WIDTHS:
        code=torch.randn((101,width),generator=generator)/width**.5
        orth=torch.linalg.qr(torch.randn((width,width),generator=generator)).Q
        scale=torch.linspace(-.34657359,.34657359,width).exp()
        for name,matrix in (("orth",orth),("identity",torch.eye(width)),("similar",orth*scale[None,:]/scale[:,None])):
            for quant in (False,True):
                key=f"{name}_{width}_{'int8' if quant else 'fp32'}"
                traces[key]=CompactTrace(code,matrix,lanes,quant)
                bytes_used[key]=width*(1 if quant else 4)
    bytes_used["go14_spatial"]=38400
    caches={k:MoveCache(k,lanes) for k in (4,5,8,9,16,17)}
    boards=[GoBoard(10) for _ in games]
    rng=random.Random(seed+930000)
    history=None
    samples=defaultdict(list)
    cache_scores=defaultdict(list)
    for t in range(max(len(g["moves"]) for g in games)):
        moves=torch.tensor([g["moves"][t] if t<len(g["moves"]) else 100 for g in games])
        for lane,b in enumerate(boards):
            if t<len(games[lane]["moves"]):
                b.play(int(moves[lane]))
        x=torch.cat([enc.encode_board(b) for b in boards])
        _,history=agent.core.forward_step(x,state=history)
        for trace in traces.values():
            trace.push(moves)
        for cache in caches.values():
            cache.push(moves)
        if t<18 or t%4:
            continue
        for lane,game in enumerate(games):
            if t>=len(game["moves"]):
                continue
            for lag in DELAYS:
                q=game["moves"][t-lag]
                distractors=[game["moves"][t-j] for j in range(2,19,2) if j!=lag and game["moves"][t-j] not in (q,100)]
                if q==100 or not distractors:
                    continue
                other=rng.choice(distractors)
                fold="train" if lane<16 else "test"
                for k,trace in traces.items():
                    samples[k,lag,fold].append(trace.query(lane,lag,q,other))
                # Both positions share the same frozen spatial ring and the same linear probe.
                features=[h[lane].reshape(100,16) for h in history.rings]
                samples["go14_spatial",lag,fold].append(torch.cat([h[q]-h[other] for h in features]))
                if fold=="test":
                    for capacity,cache in caches.items():
                        cache_scores[capacity,lag].append(cache.query(lane,lag,q,other))
    assert all(b.game_over and b.consecutive_passes==2 for b in boards)
    rows=[]
    for k,size in bytes_used.items():
        for lag in DELAYS:
            x=torch.stack(samples[k,lag,"train"]).double()
            y=torch.stack(samples[k,lag,"test"]).double()
            # Least squares on mirrored two-choice pairs, targets +1/-1, intercept zero.
            w=torch.linalg.solve(x.T@x+torch.eye(x.size(1),dtype=x.dtype)*.01, x.sum(0))
            diff=y.float()@w.float()
            score=float(((diff>0).float()+.5*(diff==0).float()).mean())
            rows.append(dict(kind=k,delay=lag,state_bytes=size,probe_bytes=4*w.numel(),accuracy=score,
                             train=len(x),test=len(y)))
    for (capacity,lag),v in cache_scores.items():
        rows.append(dict(kind=f"fifo_{capacity}",delay=lag,state_bytes=capacity+2,probe_bytes=0,
                         accuracy=sum(v)/len(v),train=0,test=len(v)))
    go.prior.save_json({"seed":seed,"game_sha256":old.sha(source),"source":old.sha(Path(__file__)),
        "train_games":16,"test_games":8,"rows":rows},OUT/f"go15_memory_{seed}.json")
    print(seed,"memory completed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(go.SEEDS))
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(measure,args.seeds))
