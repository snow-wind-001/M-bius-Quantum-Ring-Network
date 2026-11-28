"""Verified local pursuit choices, shared latent work, and paired complete 10x10 games."""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go14_readability as go
from experiments import go13_algorithm as old
from mqr.go import GoBoard, HeuristicGoTeacher, DefensiveGoTeacher
from mqr.studies import go_tactics as task

DEPTHS=(1,2,4,8)
OUT=ROOT/"analysis"/"results"


def reader_for(seed):
    go.check_lock()
    prepared=torch.load(go.DIRECTORY/f"prepared-{seed}.pt",weights_only=True)
    assert prepared["source"]==go.source_hashes()
    agent,encoder=go.build(seed,"spatial")
    agent.load_state_dict(prepared["models"]["spatial"])
    return task.TacticalReader(agent.eval(),encoder)


def pack(reader, rows, *, reset=False):
    chunks=[]
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        state=None if reset else reader.observe([p.previous for p in batch])[1]
        observed,_=reader.observe([p.board for p in batch],state)
        chunks.append(reader.mark(observed,torch.tensor([p.target for p in batch])))
    return (torch.cat(chunks),torch.tensor([p.moves for p in rows]),
            torch.tensor([p.label for p in rows]))


def describe(p):
    return {"prior":p.previous.board,"victim":p.previous.to_play,"target":p.target,
            "moves":p.moves,"label":p.label,"depth":p.depth}


@torch.no_grad()
def predictions(head, batch, depth):
    features,moves,_=batch
    start=time.perf_counter()
    actions=torch.cat([head(features[s:s+16],moves[s:s+16],depth)[-1].argmax(1)
                       for s in range(0,len(moves),16)])
    return actions,time.perf_counter()-start


def train(seed):
    reader=reader_for(seed)
    seen=set()
    train_rows=task.problems(2048,random.Random(seed+430000),seen)
    test_rows=task.problems(320,random.Random(seed+540000),seen)
    train_batch=pack(reader,train_rows)
    test_batch=pack(reader,test_rows)
    reset=pack(reader,test_rows,reset=True)
    labels=test_batch[-1]
    result={"seed":seed,"generator_seed_offsets":[430000,540000],"train_examples":len(train_rows),
            "test":[describe(p) for p in test_rows],"models":{},"ring_hash":old.parameter_hash(reader.agent),
            "source":[old.sha(Path(__file__)),old.sha(Path(task.__file__))]}
    checkpoint=None
    for mode in ("shared","untied","attention"):
        torch.manual_seed(seed+650000)
        head=task.TacticalWorkHead(mode)
        opt=torch.optim.Adam(head.parameters(),lr=.003)
        features,moves,answers=train_batch
        online=[]
        for start in range(0,len(answers),16):
            chunk=slice(start,start+16)
            output=head(features[chunk],moves[chunk],8)
            online.append(int((output[-1].detach().argmax(1)==answers[chunk]).sum()))
            loss=torch.stack([F.cross_entropy(output[k-1],answers[chunk]) for k in DEPTHS]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        measures={}
        for depth in DEPTHS:
            pred,elapsed=predictions(head,test_batch,depth)
            correct=pred==labels
            if depth==1:
                first=correct
            measures[depth]={"correct":int(correct.sum()),"wrong_to_right":int((~first&correct).sum()),
                             "right_to_wrong":int((first&~correct).sum()),"seconds":elapsed,
                             "choices":pred.tolist()}
        cf,_=predictions(head,reset,8)
        result["models"][mode]={"parameters":sum(p.numel() for p in head.parameters()),
                               "updates":len(online),"preupdate_correct":online,
                               "depths":measures,"reset_correct":int((cf==labels).sum())}
        if mode=="shared":
            checkpoint=head.state_dict()
    go.prior.save_torch({"head":checkpoint,"source":result["source"],"seed":seed},
                        ROOT/"checkpoints/go15"/f"work-{seed}.pt")
    go.prior.save_json(result,OUT/f"go15_tactical_{seed}.json")
    print(seed,"tactical checked",flush=True)


def target_group(board):
    seen=set()
    candidates=[]
    for p,color in enumerate(board.board):
        if color!=-board.to_play or p in seen:
            continue
        group,libs=board._group_and_liberties(board.board,p)
        seen.update(group)
        if len(libs)==2 and all(board.is_legal(i) for i in libs):
            candidates.append((-len(group),min(group),tuple(sorted(libs))))
    return min(candidates)[1:] if candidates else None


@torch.no_grad()
def games(seed):
    reader=reader_for(seed)
    head=task.TacticalWorkHead()
    saved=torch.load(ROOT/"checkpoints/go15"/f"work-{seed}.pt",weights_only=True)
    assert saved["source"]==[old.sha(Path(__file__)),old.sha(Path(task.__file__))]
    head.load_state_dict(saved["head"])
    head.eval()
    records=[]
    for idx in range(24):
        opening=go.prior.opening(seed+740000+idx//2,10,(4,24,60)[idx//2%3])
        color=1 if idx%2==0 else -1
        for depth in (1,8):
            board,state=GoBoard(10),None
            opp=DefensiveGoTeacher() if idx//2%2 else HeuristicGoTeacher()
            fallback=HeuristicGoTeacher()
            decisions=[]
            while not board.game_over:
                observed,state=reader.observe([board],state)
                ply=len(board.move_history)
                if ply<len(opening):
                    action=opening[ply]
                elif board.to_play!=color:
                    action=opp.select_move(board)
                else:
                    action=fallback.select_move(board)
                    target=None if action==board.pass_action else target_group(board)
                    if target:
                        p,moves=target
                        scores=head(reader.mark(observed,torch.tensor([p])),torch.tensor([moves]),depth)
                        chosen=moves[int(scores[-1].argmax())]
                        decisions.append([ply,p,*moves,action,chosen])
                        action=chosen
                board.play(action)
            replay=GoBoard(10)
            for a in board.move_history:
                replay.play(a)
            assert replay.consecutive_passes==2 and replay.score()==board.score()
            records.append({"index":idx,"opening":opening,"depth":depth,"student_color":color,
                "moves":board.move_history,"win":int(board.winner()==color),
                "margin":color*board.score()["margin_black"],"queries":decisions})
    go.prior.save_json({"seed":seed,"games":records},OUT/f"go15_games_{seed}.json")
    print(seed,"48 games replayed",flush=True)


def run(job):
    seed,stage=job
    torch.set_num_threads(1)
    if stage in ("both","train"):
        train(seed)
    if stage in ("both","games"):
        games(seed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("both","train","games"),default="both")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(go.SEEDS))
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,[(s,args.stage) for s in args.seeds]))
