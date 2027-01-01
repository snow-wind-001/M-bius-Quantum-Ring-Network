"""E41B paired assessment, including zero-cost, supplied-key and dense frozen diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import inlet40_score, sound39_score, strait41_score as space
from analysis.estuary38_stats import summarize
from experiments import strait41_alias as run, strait41_panel as panel
from mqr.studies.strait41_alias import ARMS, Lexicon, UNIFORM, require

OUT = run.env.DATA / 'strait41_alias_score.json'


class Pathway:
    def __init__(self, lessons: list, policy: str | None = None):
        self.labels = [item[1][1] for item in lessons]
        self.shadow = Lexicon(policy) if policy else None
        self.checks = []
        self.tracks = []
        self.returns = []
        self.anchors = []

    def record(self, k: int, phase: str, actor: Lexicon, *evidence) -> None:
        student = self.shadow or actor
        if self.shadow:
            if phase == 'begin':
                student.begin(self.labels[k])
            elif phase == 'end':
                student.seal()
            else:
                student.update(*evidence)
        if phase == 'end':
            self.returns.append(np.stack([student.recall(j) for j in range(k+1)]))
            np.testing.assert_allclose(self.returns[-1][-1], self.tracks[-1][-1], atol=1.e-10,rtol=0.)
            saved = student.read(k)
            if saved[6]>1.e-9:
                self.anchors.append((k, saved[3:6], saved[6]))
        elif phase == 'begin':
            self.tracks.append([student.p.copy()])
        else:
            self.tracks[k].append(student.p.copy())
            for j,d,m in self.anchors:
                if self.labels[j] == self.labels[k] and student.policy != 'solo':
                    self.checks.append(float(d@student.p - m))


def paths(seed: int, logs: dict) -> dict:
    tasks = run.tasks(seed)
    arms = {name:Pathway(tasks) for name in ARMS}
    same,free = Pathway(tasks, 'solo'), Pathway(tasks,'free')
    direct = Pathway(tasks)

    def record(*args):
        for path in (arms['bank'],same,free):
            path.record(*args)
    for name in ARMS:
        run.rollout(seed,name,saved=logs[name],observer=record if name=='bank' else arms[name].record)
    arms.update(same=same,free=free)
    run.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=direct.record)
    for a,b in zip(direct.tracks+direct.returns,arms['bank'].tracks+arms['bank'].returns,strict=True):
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-9)
    return arms


def grade(path: Pathway, tasks: list, cases: tuple, mode: str) -> dict:
    """Measure at every paid prefix and each subsequent closure, fixed independent exams."""
    x,labels,points = cases
    hits = np.zeros((9,17,120), np.uint16)
    old = np.zeros((9,9,120), np.uint16)
    paid = np.zeros(9, np.int64)
    ends = []
    text = run.env.lang.load()
    for i,(target,(axis,_,cue)) in enumerate(tasks):
        other = text[cue] if mode!='blank' else 0
        ids = [3*j+other if axis==0 else 3*other+j for j in range(3)]
        source = x[ids].reshape(3,-1).T
        key = labels[run.env.AXES.index(target)]
        w = np.stack(path.tracks[i]+[r[i] for r in path.returns[i:]])
        if mode in ('prior','dense_prior'):
            w[:] = UNIFORM
        if mode in ('given','dense_given'):
            w[:] = np.eye(3)[target[axis]]
        n = len(path.tracks[i])
        ends.append(w[n-1])
        scores = (source @ w.T).T.reshape(len(w),360,16)
        count = (space.picks(scores,points)==key).reshape(len(w),120,360).sum(-1)
        old[i:,i] = count[n:]
        hits[i,:n] = count[:n]
        hits[i,n:] = count[n-1]
        if mode not in ('prior','given','dense_prior','dense_given'):
            paid[i] = n-1
        else:
            assert np.all(hits[i]==hits[i,0])
        assert (hits[i,-1]==old[i,i]).all()
    bad = sum(c < -1.e-8 for c in path.checks)
    if mode!='free':
        require(bad==0,'anchor violation')
    return dict(paid=paid,hits=hits,old=old,end=np.stack(ends),
                guard=np.array([len(path.anchors),len(path.checks),bad]))


def diagnostic(data: dict, tasks: list) -> dict:
    target = np.array([[q[0][q[1][0]] for q in student] for student in tasks])
    t = np.array([[q[0][0] for q in student] for student in tasks])
    axis = np.array([[q[1][0] for q in student] for student in tasks])
    masks = dict(all=t>=0,level=t==0,change=t>0,hidden_time=axis==0,hidden_scope=axis==1,
                 first=np.indices(t.shape)[1]<3,last=np.indices(t.shape)[1]>=6)
    stats = {}
    for name,row in data.items():
        scores = row['hits'][:,:,-1].sum(2)/43200.
        learned = row['end'].argmax(2)==target
        held = scores>=.8
        initial = data['dense_prior' if name.startswith('dense') else 'prior']['hits'][:,:,0].sum(2)>=34560
        stats[name] = {key:dict(n=int(mask.sum()),accuracy=float(scores[mask].mean()),
                           paid=int(row['paid'][mask].sum()),passed=int(held[mask].sum()),
                           unique=int((held & ~initial & mask).sum()), lost=int((initial & ~held & mask).sum()),
                           recognized=int((learned&mask).sum()) if name not in ('prior','dense_prior') else None)
                       for key,mask in masks.items()}
    return stats


def main() -> None:
    keys = run.sources()
    exam = panel.load()
    bank = run.env.DATA/'strait41_alias_maps.npz'
    points = np.array([r['points'] for r in exam])
    y = np.array([r['ownership'] for r in exam])
    labels = space.picks(space.fields(y,points,True),points,True)
    prior = np.stack([space.prior(r['history']) for r in exam])
    seen = {run.env.restore(r['history'][:len(r['history'])-4*t]).position_key()
            for r in exam for t in range(3)}
    # All actions are complete before the frozen alternative is loaded.
    logs = [run.base.run.load(s,keys,run.DIR) for s in run.SEEDS]
    for group in logs:
        for arm in group.values():
            for game in arm['games']:
                sound39_score.verify_game(game,(seen,))
    if not bank.exists():
        models,_ = space.maps_for_set(exam,'cuda',space.fit.CACHE)
        np.testing.assert_array_equal(models['prior'],prior)
        with bank.open('xb') as f:
            np.savez_compressed(f, full=models['full'], exam=space.fit.digest(panel.OUT),
                                fit=space.fit.digest(space.fit.OUT))
    with np.load(bank,allow_pickle=False) as z:
        assert z['exam']==space.fit.digest(panel.OUT) and z['fit']==space.fit.digest(space.fit.OUT)
        dense = z['full']
    cases = [(space.fields(m,points),labels,points) for m in (prior,dense)]
    rows = []
    for seed,log in zip(run.SEEDS,logs,strict=True):
        trace = paths(seed,log)
        row = {}
        for name in (*trace, 'prior','given','blank','dense','dense_prior','dense_given'):
            row[name] = grade(trace.get(name,trace['bank']),run.tasks(seed),
                              cases[int(name.startswith('dense'))],name)
        np.testing.assert_array_equal(row['same']['paid'],row['bank']['paid'])
        np.testing.assert_array_equal(row['bank']['hits'][:3],row['solo']['hits'][:3])
        rows.append(row)
        print(seed,flush=True)
    data = {a:{k:np.stack([r[a][k] for r in rows]) for k in rows[0][a]} for a in rows[0]}
    result = summarize(data)
    result['gates'] = sound39_score.ref.gates(result)
    result['diagnostic'] = diagnostic(data,[run.tasks(seed) for seed in run.SEEDS])
    result['guards'] = {a:row['guard'].sum(0).tolist() for a,row in data.items()
                        if a in (*ARMS,'free','same')}
    result['ledger'] = {m:sound39_score.account(logs,m) for m in ARMS}
    for name,item in result['ledger'].items():
        item['calls'] = sum(e['calls'] for log in logs for g in log[name]['games'] for e in g['events'])
        item['frozen'] = item['paid'][1]-item['nonzero']
    result['explicit'] = sum(run.env.lang.load()[cue]==target[1-axis]
                             for s in run.SEEDS for target,(axis,_,cue) in run.tasks(s))
    result['cases'] = {str(s):space.fit.digest(run.DIR/f'{s}.json') for s in run.SEEDS}
    result['sources'] = {p.name:space.fit.digest(p) for p in [Path(__file__),panel.OUT,bank]}
    inlet40_score.save(OUT,result,data)
    print(result['gates'])


if __name__=='__main__':
    main()
