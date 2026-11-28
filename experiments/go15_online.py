"""Matched online protection on historical Go14 streams. Run from the repository root."""
import argparse
import copy
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import go13_algorithm as old
from experiments import go14_readability as go
from mqr.go_feasible import FeasibleRuleLearner, ReadableBehaviorConstraint
from mqr.go_research import OnlineRuleLearner, RuleBatch

LAYOUTS = ("spatial", "identity", "previous")


def identity_carry(core, index, value, x, *, transpose=False):
    """Identical forward and transpose at every location for rho times identity."""
    return (1 - core.leak_rates[index]).to(value) * value


def build(seed, layout):
    agent, encoder = go.build(seed, "spatial" if layout == "identity" else layout)
    if layout == "identity":
        agent.core.carry = MethodType(identity_carry, agent.core)
    return agent, encoder


def metrics(score):
    return {k: score[k] for k in ("accuracy", "both_correct", "pairs", "loss")}


def evaluate(agent, data):
    return {k: metrics(old.evaluate(agent, data[k + "_test"])) for k in ("a", "b")}


def mixed(a, b):
    """A,B,A triples preserve both stream orders with a common 16-row cadence."""
    order = torch.arange(2 * len(b.labels)).reshape(-1, 2)
    indices = torch.stack((order[:, 0], torch.arange(len(b.labels)) + len(a.labels), order[:, 1]), 1).flatten()
    return RuleBatch(torch.cat((a.features, b.features), 1)[:, indices],
                     torch.cat((a.queries, b.queries))[indices], torch.cat((a.labels, b.labels))[indices])


def tensor_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        return 0
    return sum(tensor_bytes(v) for v in value)


def run(seed):
    torch.set_num_threads(1)
    go.check_lock()
    path = go.DIRECTORY / f"prepared-{seed}.pt"
    prep = torch.load(path, weights_only=True)
    assert prep["source"] == go.source_hashes()
    prior = torch.load(go.DIRECTORY / f"base-{seed}.pt", weights_only=True)["base"]
    data = {k: old.materialize(v) for k, v in prep["data"].items()}
    a, b = data["a_train"], data["b_train"]
    snapshots, margins = {}, {}
    result = {"seed": seed, "source": old.sha(Path(__file__)), "checkpoint": old.sha(path),
              "layouts": {}, "order": "A,B,A", "feedback_per_update": 16}
    for layout in LAYOUTS:
        agent, _ = build(seed, layout)
        if layout == "identity":
            agent.spatial_skip_heads.load_state_dict(prior)
            learner = OnlineRuleLearner(agent)
            curve = []
            for start in range(0, 2048, 16):
                if start in (0,32,128,512,1024):
                    curve.append({"feedback": start, "a": metrics(old.evaluate(agent, data["a_test"]))})
                learner.step(a.subset(slice(start, start+16)))
            curve.append({"feedback": 2048, "a": metrics(old.evaluate(agent, data["a_test"]))})
            snapshots[layout] = (copy.deepcopy(agent.state_dict()), copy.deepcopy(learner.optimizer.state_dict()))
        else:
            snapshots[layout] = (prep["models"][layout], prep["optimizers"][layout])
            agent.load_state_dict(snapshots[layout][0])
            curve = [{"feedback": e["feedback"], "a": metrics(e["a"])} for e in prep["curves"][layout]]
        margins[layout] = (2*a.labels-1) * torch.tensor(old.evaluate(agent, a)["logits"])
        result["layouts"][layout] = {"a_curve": curve, "before_b": evaluate(agent,data),
                                     "resources": go.resources(agent), "variants": {}}
    lowest = torch.stack(list(margins.values())).amin(0).reshape(-1,2).amin(1)
    ranked = [int(i) for i in lowest.argsort(descending=True) if lowest[i] > .02]
    selected, strata = [], set()
    for i in ranked:
        row = prep["data"]["a_train"][2*i]
        y,x = divmod(row["query"],10)
        group = (y//5,x//5,row["to_play"])
        if group not in strata:
            strata.add(group)
            selected.append(i)
    selected.extend(i for i in ranked if i not in selected)
    indices = [2*i+j for i in selected[:8] for j in (0,1)]
    assert len(indices)==16
    result["anchor_indices"] = indices
    joint = mixed(a,b)
    for layout in LAYOUTS:
        for variant in ("free","adaptive","interleaved"):
            agent, _ = build(seed,layout)
            guard = None
            if variant == "interleaved":
                agent.spatial_skip_heads.load_state_dict(prior)
                learner = OnlineRuleLearner(agent)
                stream = joint
            else:
                agent.load_state_dict(snapshots[layout][0])
                if variant == "adaptive":
                    guard = ReadableBehaviorConstraint(a.subset(indices), .5*margins[layout][indices])
                learner = FeasibleRuleLearner(agent, variant=variant, constraint=guard)
                learner.optimizer.load_state_dict(copy.deepcopy(snapshots[layout][1]))
                learner.updates = 128
                stream = b
            t = time.perf_counter()
            steps, curve = [], {}
            for start in range(0,len(stream.labels),16):
                update = learner.step(stream.subset(slice(start,start+16)))
                steps.append({k:update[k] for k in ("accepted","step_norm","raw_step_norm","feedback","active","backtracks")})
                if start+16 in (32,128,512,1024) and variant!="interleaved":
                    curve[start+16] = evaluate(agent,data)
            entry = {"after":evaluate(agent,data),"curve":curve,"steps":steps,"seconds":time.perf_counter()-t,
                     "optimizer_bytes":tensor_bytes(learner.optimizer.state_dict()),"constraint_bytes":0,
                     "hash":old.parameter_hash(agent)}
            if guard:
                actual = guard.margins(agent).detach()
                assert (actual >= guard.floors-1e-5).all()
                entry.update(floors=guard.floors.tolist(), final_margins=actual.tolist(),
                    constraint_bytes=tensor_bytes([guard.anchors.features,guard.anchors.labels,guard.anchors.queries,guard.floors,guard.normals]))
            result["layouts"][layout]["variants"][variant] = entry
        print(seed,layout,"completed",flush=True)
    go.prior.save_json(result, ROOT/"analysis"/"results"/f"go15_online_{seed}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=list(go.SEEDS))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,args.seeds))
