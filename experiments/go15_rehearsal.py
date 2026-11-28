"""Use the same finite behavioral anchors for a small, explicitly counted replay loss."""
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import go15_online as study
from experiments import go14_readability as go
from experiments import go13_algorithm as old
from mqr.studies import go_replay
from mqr.go_feasible import FeasibleRuleLearner,ReadableBehaviorConstraint
from mqr.go_research import OnlineRuleLearner,RuleBatch,queried_logits,history_output


def combine(a,b):
    return RuleBatch(torch.cat((a.features,b.features),1),torch.cat((a.queries,b.queries)),torch.cat((a.labels,b.labels)))


def run(seed, diverse=False):
    torch.set_num_threads(1)
    go.check_lock()
    out=ROOT/"analysis/results"
    main=json.loads((out/f"go15_online_{seed}.json").read_text())
    path=go.DIRECTORY/f"prepared-{seed}.pt"
    assert old.sha(path)==main["checkpoint"] and main["source"]==old.sha(Path(study.__file__))
    saved=torch.load(path,weights_only=True)
    data={k:old.materialize(v) for k,v in saved["data"].items()}
    anchor=data["a_train"].subset(main["anchor_indices"])
    result={"source":old.sha(Path(__file__)),"seed":seed,"anchor_indices":main["anchor_indices"],"methods":{}}
    if diverse:
        result["buffer_source"]=old.sha(Path(go_replay.__file__))
        buffer=go_replay.PackedPairReplay(128,seed+1150000)
        for start in range(0,len(data["a_train"].labels),2):
            buffer.add_pair(data["a_train"].subset(slice(start,start+2)))
        result["unique_old_rows"]=256
        result["buffer_tensor_bytes"]=buffer.tensor_bytes
    for layout in study.LAYOUTS:
        agent,_=study.build(seed,layout)
        if layout=="identity":
            base=torch.load(go.DIRECTORY/f"base-{seed}.pt",weights_only=True)
            agent.spatial_skip_heads.load_state_dict(base["base"])
            learner=OnlineRuleLearner(agent)
            for start in range(0,2048,16):
                learner.step(data["a_train"].subset(slice(start,start+16)))
            params=copy.deepcopy(agent.state_dict())
            moments=copy.deepcopy(learner.optimizer.state_dict())
        else:
            params,moments=saved["models"][layout],saved["optimizers"][layout]
        for variant in ("free","adaptive"):
            agent.load_state_dict(params)
            with torch.no_grad():
                floors=.5*(2*anchor.labels-1)*queried_logits(history_output(agent,anchor.features),anchor.queries)
            guard=ReadableBehaviorConstraint(anchor,floors) if variant=="adaptive" else None
            learner=FeasibleRuleLearner(agent,variant=variant,constraint=guard)
            learner.optimizer.load_state_dict(copy.deepcopy(moments))
            learner.updates=128
            t=time.perf_counter()
            steps=[]
            for window in range(64):
                start=16*window
                offset=4*(window%4)
                update=learner.step(combine(data["b_train"].subset(slice(start,start+16)),
                    buffer.get([2*window,2*window+1]) if diverse else anchor.subset(slice(offset,offset+4))))
                steps.append({k:update[k] for k in ("accepted","step_norm","feedback","active","backtracks")})
            with torch.no_grad():
                actual=(2*anchor.labels-1)*queried_logits(history_output(agent,anchor.features),anchor.queries)
            violations=int((actual<floors-1e-5).sum())
            assert not guard or violations==0
            entry={"after":study.evaluate(agent,data),"feedback":1024,"replay_reads":256,
                   "replay_tensor_bytes":buffer.tensor_bytes if diverse else study.tensor_bytes([anchor.features,anchor.labels,anchor.queries]),
                   "steps":steps,"seconds":time.perf_counter()-t,"violations":violations}
            result["methods"][layout+"_"+variant]=entry
    name="diverse" if diverse else "rehearsal"
    go.prior.save_json(result,out/f"go15_{name}_{seed}.json")
    print(seed,"replay done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)

    p.add_argument("--diverse",action="store_true",help="Replay a uniform stream reservoir of 128 historical pairs")
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,go.SEEDS,[args.diverse]*len(go.SEEDS)))
