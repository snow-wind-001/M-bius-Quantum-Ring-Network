"""Confirm the selected spatial replay policies on new, de-duplicated test boards."""
import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go15_rehearsal as study
from mqr.studies.go_replay import PackedPairReplay


def board_key(record):
    board=study.old.boards(record)[-1]
    return tuple(board.board),board.to_play,record["query"]


def run(seed):
    torch.set_num_threads(1)
    study.go.check_lock()
    go,old=study.go,study.old
    prepared=torch.load(go.DIRECTORY/f"prepared-{seed}.pt",weights_only=True)
    assert prepared["source"]==go.source_hashes()
    out=ROOT/"analysis/results"
    indices=json.loads((out/f"go15_online_{seed}.json").read_text())["anchor_indices"]
    prior=prepared["data"]
    excluded={board_key(row) for rows in prior.values() for row in rows}
    fresh=old.make_data(SimpleNamespace(seed=seed+1260000,a_pairs=4,b_pairs=4,test_pairs=288))
    result={"seed":seed,"source":old.sha(Path(__file__)),"rows":{},"after":{},"prior_keys":len(excluded)}
    evals={}
    for task in ("a","b"):
        rows=[]
        candidates=fresh[task+"_test"]
        for i in range(0,len(candidates),2):
            keys={board_key(r) for r in candidates[i:i+2]}
            if not keys & excluded:
                rows.extend(candidates[i:i+2])
                excluded.update(keys)
            if len(rows)==512:
                break
        assert len(rows)==512
        result["rows"][task]=rows
        evals[task+"_test"]=old.materialize(rows)
    a,b=old.materialize(prior["a_train"]),old.materialize(prior["b_train"])
    anchors=a.subset(indices)
    buffer=PackedPairReplay(128,seed+1150000)
    for start in range(0,len(a.labels),2):
        buffer.add_pair(a.subset(slice(start,start+2)))
    for variant in ("free","adaptive"):
        agent,_=study.study.build(seed,"spatial")
        agent.load_state_dict(prepared["models"]["spatial"])
        result["before"]=study.study.evaluate(agent,evals)
        with torch.no_grad():
            floors=.5*(2*anchors.labels-1)*study.queried_logits(study.history_output(agent,anchors.features),anchors.queries)
        guard=study.ReadableBehaviorConstraint(anchors,floors) if variant=="adaptive" else None
        learner=study.FeasibleRuleLearner(agent,variant=variant,constraint=guard)
        learner.optimizer.load_state_dict(copy.deepcopy(prepared["optimizers"]["spatial"]))
        learner.updates=128
        for window in range(64):
            learner.step(study.combine(b.subset(slice(16*window,16*(window+1))),buffer.get([2*window,2*window+1])))
        result["after"][variant]={"fresh":study.study.evaluate(agent,evals),
            "original":study.study.evaluate(agent,{k:old.materialize(prior[k]) for k in ("a_test","b_test")}),
            "hash":old.parameter_hash(agent)}
    go.prior.save_json(result,out/f"go15_holdout_{seed}.json")
    print(seed,"independent boards",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,study.go.SEEDS))
