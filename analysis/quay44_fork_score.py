"""One-step effects under the same factual prefix, with paired teacher receipts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import quay44_stream as stream
from experiments import quay44_fork as fork

OUT = fork.run.ref.env.DATA/'quay44_fork.json'


def assess(seed: int, mode: str, cases: tuple, keys: dict, words: dict) -> dict:
    """Evaluate each intervention exactly once without allowing its answer to persist."""
    source = fork.run.load(seed,mode,keys)
    charges = fork.load(seed,mode)
    tasks = fork.run.tasks(seed,mode.endswith('_shift'))
    X,_,truth,points,_ = cases
    rows = []
    def record(i, prior, pair):
        task,(axis,_,cue) = tasks[i]
        indexes = [3*j+words[cue] if axis==0 else 3*words[cue]+j for j in range(3)]
        answer = truth[task[2]][fork.run.ref.env.AXES.index(task[:2])]
        post = np.stack([pair[k] for k in ('target','joint')])
        scores = X[indexes].reshape(3,-1).T@stream.base.signed(post).T
        correct = stream.base.old.space.picks(scores.T.reshape(2,360,16),points)==answer
        counts = correct.reshape(2,120,360).sum(-1)
        names = [stream.winner(p[:3]+p[3:]) for p in post]
        old = stream.winner(prior[:3]+prior[3:])
        rows.append(dict(hits=counts,actual=task[axis],name=np.array(names),first=old,
                         same=int(charges[i]['same']),calls=charges[i]['calls']))
    fork.intervention(source,tasks,mode,saved=charges,observer=record)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def analyze(arrays: list) -> dict:
    """The two source trajectories remain paired within each learner in every draw."""
    users,boards = stream.weights()
    first,second,truth,hits,same,calls = (
        np.stack([a[key] for a in arrays]) for key in ('first','name','actual','hits','same','calls'))
    correct = (second==truth[...,None]).astype(np.int64)
    assert np.all(second[same==1,0]==second[same==1,1])
    affected = (first!=-1)&(first!=truth)
    result = {}
    for stage,sl in stream.STAGES.items():
        credit = correct[:,:,sl]
        n = credit[...,0].size
        pos = credit[...,0]-credit[...,1]
        users_by_lesson = users@pos.sum((0,2))
        points = hits[:,:,sl,0,:]-hits[:,:,sl,1,:]
        user_points = points.sum((0,2))
        net = (users*(boards@user_points.T).astype(np.int64)).sum(1)
        changed = int((same[:,:,sl]==0).sum())
        record = dict(n=n,changed=changed,calls=int(calls[:,:,sl].sum()),
                      right=credit.sum((0,1,2)).tolist(),
                      first_wrong=int(affected[:,:,sl].sum()),
                      corrected=credit[affected[:,:,sl]].sum(0).tolist(),
                      gained=int((pos==1).sum()),lost=int((pos==-1).sum()),
                      points=int(net[0]),
                      meaning=stream.paired.interval(users_by_lesson,n),
                      accuracy=stream.paired.interval(net,n*43200))
        result[stage] = record
    return result


def main() -> None:
    keys = fork.run.sources()
    words = fork.run.ref.env.lang.load()
    cases = stream.exam()
    files = [Path(__file__), Path(fork.__file__), Path(stream.__file__),
             stream.OUT,stream.OUT.with_suffix('.npz')]
    assert stream.digest(files[-1])==json.loads(stream.OUT.read_bytes())['arrays']
    data,stats = {},{}
    with np.load(files[-1],allow_pickle=False) as full:
        for mode in fork.MODES:
            paths = [fork.DIR/f'{seed}_{mode}.json' for seed in fork.run.SEEDS]
            files.extend(paths)
            entries = [assess(seed, mode, cases, keys, words) for seed in fork.run.SEEDS]
            rec = {k:np.stack([r[k] for r in entries]) for k in entries[0]}
            world = 'shift' if mode.endswith('_shift') else 'stable'
            arm = 'bank' if mode.startswith('target') else 'joint'
            true_hits = full[f'{world}_{arm}_hits'][:,:,2]
            np.testing.assert_array_equal(true_hits,rec['hits'][:,:,int(arm=='joint')])
            data[mode] = rec
            stats[mode] = analyze([rec])
            print(mode,stats[mode]['middle'],flush=True)
    for name,suffix in [('stable',''),('shift','_shift')]:
        section = analyze([data[m+suffix] for m in ('target','joint')])
        stats[name+'_mean'] = section
        print(name,section['middle'])
    stats['sources'] = {str(p):stream.digest(p) for p in files}
    stream.base.old.inlet40_score.save(OUT,stats,data)


if __name__ == '__main__':
    main()
