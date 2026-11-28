"""Shared transformer and counterfactual local-pursuit controls, evaluated separately."""
import argparse
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go15_tactical as t
from mqr.studies import go_tactics as task
from mqr.go import GoBoard


class SharedTransformer(nn.Module):
    """Canonical pre-norm attention and MLP shared across all thinking depths."""
    def __init__(self):
        super().__init__()
        self.input=nn.Conv2d(12,16,1)
        self.layer=nn.TransformerEncoderLayer(16,2,32,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        y,x=torch.meshgrid(torch.arange(10),torch.arange(10),indexing="ij")
        frequencies=torch.tensor([.15,.3,.6,1.2])
        ax=x.flatten()[:,None]*frequencies
        ay=y.flatten()[:,None]*frequencies
        self.register_buffer("position",torch.cat((ax.sin(),ax.cos(),ay.sin(),ay.cos()),1))
        self.score=nn.Linear(16,1)

    def forward(self,evidence,moves,depth):
        if not 1<=depth<=8:
            raise ValueError("invalid thinking depth")
        state=self.input(evidence).flatten(2).transpose(1,2)+self.position
        scores=[]
        for _ in range(depth):
            state=self.layer(state)
            scores.append(self.score(state).squeeze(-1).gather(1,moves))
        return scores


def counterfactual(rows, rng, excluded, count=48):
    result=[]
    for root in rows:
        target=root.target
        y,x=divmod(target,10)
        outside=[i for i in range(100) if abs(i//10-y)+abs(i%10-x)>2]
        for _ in range(80):
            stones=list(root.previous.board)
            for i in outside:
                a=rng.random()
                stones[i]=root.previous.to_play if a<.1 else -root.previous.to_play if a<.36 else 0
            prior=GoBoard.from_stones(10,black=[i for i,s in enumerate(stones) if s==1],
                white=[i for i,s in enumerate(stones) if s==-1],to_play=root.previous.to_play)
            if not prior.is_legal(target):
                continue
            board=prior.copy()
            if board.play(target).captures:
                continue
            if {i for i,s in enumerate(stones) if s and not prior._group_and_liberties(stones,i)[1]}:
                continue
            key=(tuple(prior.to_play*c for c in board.board),target)
            if key in excluded:
                continue
            if board._group_and_liberties(board.board,target)[1]!=set(root.moves):
                continue
            ans=task.classify(board,target,root.moves)
            if ans and ans[0]!=root.label:
                result.extend((root,task.TacticalProblem(prior,board,target,root.moves,*ans)))
                excluded.add(key)
                break
        if len(result)==2*count:
            break
    if not result:
        raise RuntimeError("no verified counterfactuals")
    return result


def run(seed):
    torch.set_num_threads(1)
    reader=t.reader_for(seed)
    seen=set()
    train=task.problems(2048,random.Random(seed+430000),seen)
    test=task.problems(320,random.Random(seed+540000),seen)
    candidates=task.problems(320,random.Random(seed+1040000),seen)
    challenge=counterfactual(candidates,random.Random(seed+1050000),seen)
    packed=t.pack(reader,train)
    tests={"ordinary":t.pack(reader,test),"challenge":t.pack(reader,challenge)}
    torch.manual_seed(seed+650000)
    transformer=SharedTransformer()
    opt=torch.optim.Adam(transformer.parameters(),lr=.003)
    for start in range(0,len(train),16):
        sl=slice(start,start+16)
        scores=transformer(packed[0][sl],packed[1][sl],8)
        loss=torch.stack([F.cross_entropy(scores[k-1],packed[2][sl]) for k in t.DEPTHS]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    shared=task.TacticalWorkHead()
    saved=torch.load(ROOT/"checkpoints/go15"/f"work-{seed}.pt",weights_only=True)
    assert saved["source"]==[t.old.sha(Path(t.__file__)),t.old.sha(Path(task.__file__))]
    shared.load_state_dict(saved["head"])
    report={"seed":seed,"source":t.old.sha(Path(__file__)),"challenge":[t.describe(p) for p in challenge],
            "results":{},"parameters":sum(p.numel() for p in transformer.parameters())}
    for mode,head in (("shared",shared),("transformer",transformer)):
        head.eval()
        for split,batch in tests.items():
            rows={}
            for k in t.DEPTHS:
                pred,elapsed=t.predictions(head,batch,k)
                correct=pred==batch[-1]
                if k==1:
                    first=correct
                rows[k]={"choices":pred.tolist(),"seconds":elapsed,"correct":int(correct.sum()),
                         "wrong_to_right":int((~first&correct).sum()),"right_to_wrong":int((first&~correct).sum())}
                if split=="challenge":
                    rows[k]["pairs_both"]=int(correct.reshape(-1,2).all(1).sum())
            report["results"][mode+"_"+split]=rows
    t.go.prior.save_json(report,t.OUT/f"go15_controls_{seed}.json")
    print(seed,"matched flips",len(challenge)//2,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=list(t.go.SEEDS))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,args.seeds))
