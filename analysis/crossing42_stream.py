"""E42B. Score paid prefixes only, including the opening state and every retained lesson."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis import strait41_alias_score as old
from experiments import crossing42_panel as panel, crossing42_run as run
from mqr.studies.crossing42_student import ARMS, Student, require

OUT = run.env.DATA/'crossing42_stream.json'
SOURCE = run.env.DATA/'crossing42_score.npz'


class Trace:
    """Only posteriors, lookup names and per-close readouts. Never stores a test answer."""

    def __init__(self, method: str='safe'):
        self.method = method
        self.tracks = []
        self.old = []

    def observe(self, phase: str, student: Student) -> None:
        if phase=='begin':
            self.tracks.append([student.post.copy()])
        elif phase=='paid':
            self.tracks[-1].append(student.post.copy())
        else:
            w = np.stack([student.recall(j,self.method) for j in range(len(student.aliases))])
            self.old.append(w)
            np.testing.assert_allclose(w[-1], signed(self.tracks[-1][-1]),atol=1.e-10,rtol=0.)


def signed(post: np.ndarray) -> np.ndarray:
    return post[..., :3]-post[..., 3:]


def vote(cards: list, labels: list) -> Trace:
    """Only count correct choices. Maximize over a separate nuisance sign per lesson."""
    trace = Trace()
    sums = {}
    ends = []
    for key, replies in zip(labels,cards,strict=True):
        prior = sums.setdefault(key,np.zeros(3))
        correct = np.zeros(6)
        path = []
        for i in range(len(replies)+1):
            score = correct+np.tile(prior,2)
            tied = (score==score.max()).astype(float)
            path.append(tied/tied.sum())
            if i<len(replies):
                delta,answer,tie = replies[i]
                gap = np.r_[delta,-delta]
                correct += np.where(np.abs(gap)<=1.e-12,tie,gap>0.)==answer
        sums[key] = prior+np.maximum(correct[:3],correct[3:])
        trace.tracks.append(path)
        ends.append(signed(path[-1]))
        trace.old.append(np.stack(ends))
    return trace


def paths(seed: int, logs: dict) -> dict:
    names = [v[1] for _,v in run.tasks(seed)]
    recorded = {m:Trace() for m in (*ARMS,'direct','same','wrong')}
    recorded.update(half=Trace('half'),fixed=Trace('fixed'))
    replies = [[] for _ in names]
    shadows = {'same':Student('solo'),'wrong':Student('bank')}

    def bank(idx,phase,actor,*args):
        for which in ('bank','half','fixed'):
            recorded[which].observe(phase,actor)
        if phase=='paid':
            replies[idx].append(args)
        for name,shadow in shadows.items():
            if phase=='begin':
                shadow.begin(names[idx])
                if name=='wrong':
                    # Rotate the inherited tuple of meanings, not the instructor or answer.
                    shadow.post = np.roll(shadow.post.reshape(2,3),1,axis=1).reshape(6)
            elif phase=='paid':
                shadow.update(*args[:2])
            else:
                shadow.seal()
            recorded[name].observe(phase,shadow)

    for name in (*ARMS,'direct'):
        def store(idx,phase,student,*unused):
            recorded[name].observe(phase,student)
        policy = 'bank' if name=='direct' else name
        run.rollout(seed,policy,saved=logs[policy],direct=name=='direct',
                    observer=bank if name=='bank' else store)
    direct = recorded.pop('direct')
    for a,b in zip(direct.tracks+direct.old,recorded['bank'].tracks+recorded['bank'].old,strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-9,rtol=0.)
    recorded['vote'] = vote(replies,names)
    recorded.update(no_history=recorded['bank'],known_side=recorded['bank'],known_name=recorded['bank'],
                    given=recorded['bank'],exact=recorded['bank'],zero=recorded['bank'])
    return recorded


def exam() -> tuple:
    raw = panel.load('online')
    points = np.array([r['points'] for r in raw])
    with np.load(SOURCE,allow_pickle=False) as scores:
        maps = scores['online_rank_scores']
    teacher = old.space.fields(np.array([r['ownership'] for r in raw]),points,True)
    answers = {s:old.space.picks(s*teacher,points,True) for s in (1,-1)}
    if not np.all(answers[1] != answers[-1]):
        print('tied comparisons',np.count_nonzero(answers[1]==answers[-1]))
    ordinary = old.space.fields(maps,points)
    clipped = ordinary.copy()
    clipped[3:6] = ordinary[:3]
    clipped[6:] = ordinary[:3]
    seen = {run.env.restore(r['history'][:len(r['history'])-4*t]).position_key()
            for r in raw for t in range(3)}
    return ordinary,clipped,answers,points,seen


def condition(post: np.ndarray, name: str, which: int, sign: int) -> np.ndarray:
    """Diagnostics fix hidden variables after the fact. No extra assumption enters a query."""
    if name=='known_name':
        post = post*np.tile(np.eye(3)[which],2)
    elif name=='known_side':
        post = post*np.repeat([sign>0,sign<0],3)
    else:
        return signed(post)
    return signed(post/post.sum(1,keepdims=True))


def grade(trace: Trace, tasks: list, cases: tuple, mode: str, words: dict) -> dict:
    x,cut,labels,points,_ = cases
    hits = np.zeros((9,17,120),np.uint16)
    old_scores = np.zeros((9,9,120),np.uint16)
    paid = np.zeros(9,int)
    for i,(q,(axis,_,cue)) in enumerate(tasks):
        other = q[1-axis] if mode=='exact' else words[cue]
        index = [3*j+other if axis==0 else 3*other+j for j in range(3)]
        features = cut if mode=='no_history' else x
        source = features[index].reshape(3,-1).T
        answer = labels[q[2]][run.env.AXES.index(q[:2])]
        path = condition(np.stack(trace.tracks[i]),mode,q[axis],q[2])
        n = len(path)
        if mode in ('given','exact','zero'):
            w = np.zeros((1,3))
            if mode!='zero':
                w[0,q[axis]] = q[2]
            n = 1
            tags = np.repeat(w,10-i,0)
        elif mode in ('known_side','known_name'):
            tags = np.concatenate((path,np.repeat(path[-1:],9-i,0)))
        else:
            tags = np.concatenate((path,np.stack([r[i] for r in trace.old[i:]])))
        paid[i] = n-1
        # Merge identical weights before multiplying. Every occurrence is still scored.
        weights,reverse = np.unique(tags,axis=0,return_inverse=True)
        scores = (source@weights.T).T.reshape(len(weights),360,16)
        counts = (old.space.picks(scores,points)==answer).reshape(len(weights),120,360).sum(-1)
        seq = counts[reverse.reshape(-1)]
        old_scores[i:,i] = seq[n:]
        hits[i,:n] = seq[:n]
        hits[i,n:] = seq[n-1]
        np.testing.assert_array_equal(hits[i,-1],old_scores[i,i])
    return dict(paid=paid,hits=hits,old=old_scores)


def student(seed: int, logs: dict, cases: tuple, words: dict) -> dict:
    tasks = run.tasks(seed)
    for arm in ARMS:
        for game in logs[arm]['games']:
            old.sound39_score.verify_game(game,cases)
    ordered = paths(seed,logs)
    row = {name:grade(path,tasks,cases,name,words) for name,path in ordered.items()}
    for name in (*ARMS,'same','vote','wrong'):
        np.testing.assert_array_equal(row['zero']['hits'][:,0],row[name]['hits'][:,0])
        np.testing.assert_array_equal(row['bank']['hits'][:3],row['solo']['hits'][:3])
    for name in ('half','fixed'):
        np.testing.assert_array_equal(row['bank']['hits'],row[name]['hits'])
    return row


def breakdown(data: dict, curriculum: list, words: dict) -> dict:
    t = np.array([[q[0] for q,_ in row] for row in curriculum])
    side = np.array([[q[2] for q,_ in row] for row in curriculum])
    axis = np.array([[axis for _,(axis,_,_) in row] for row in curriculum])
    right = np.array([[q[1-a]==words[cue] for q,(a,_,cue) in row] for row in curriculum])
    late = np.indices(t.shape)[1]>=6
    masks = dict(all=t>=0,level=t==0,four=t==1,eight=t==2,change=t!=0,black=side>0,white=side<0,
                 hidden_time=axis==0,hidden_scope=axis==1,explicit=right,misread=~right,
                 late=late,late_change=late&(t!=0),late_level=late&(t==0))
    for j in range(3):
        for s in range(3):
            masks[f't{j}s{s}'] = (t==j)&np.array([[q[1]==s for q,_ in row] for row in curriculum])
    result = {}
    for name,row in data.items():
        scores = row['hits'].sum(-1)/43200.
        passed = scores>=.80
        stable = ((~passed)*np.arange(1,18)).max(-1)
        result[name] = {}
        for group,mask in masks.items():
            if mask.any():
                result[name][group] = dict(n=int(mask.sum()),paid=int(row['paid'][mask].sum()),
                    at_start=int(passed[:,:,0][mask].sum()),passed=int(passed[:,:,-1][mask].sum()),
                    start=float(scores[:,:,0][mask].mean()),end=float(scores[:,:,-1][mask].mean()),
                    stable=float(stable[mask].mean()))
    return result


def account(logs: list, name: str, syllabus: list) -> dict:
    item = old.sound39_score.account(logs,name)
    guards = [log[name]['guard'] for log in logs]
    items = [e for log in logs for g in log[name]['games'] for e in g['events']]
    item['calls'] = sum(e['calls'] for e in items)
    item['field_ns'] = np.quantile([e['field_ns'] for e in items],[.5,.95]).tolist()
    item['min_ratio'] = min(v['ratio'] for v in guards)
    item['guard'] = {k:sum(v[k] for v in guards) for k in ('checks','clips','reversed')}
    item['anchors'] = sum(r['margin']>1.e-9 for log in logs for r in log[name]['lessons'])
    post = np.array([[r['post'] for r in log[name]['lessons']] for log in logs]).reshape(len(logs),9,2,3)
    true = np.array([[(int(q[2]<0),q[a]) for q,(a,_,_) in row] for row in syllabus])
    item['identified'] = {}
    for key,weights,labels in [('side',post.sum(3),true[:,:,0]),('name',post.sum(2),true[:,:,1]),
                               ('both',post.reshape(len(logs),9,6),true[:,:,0]*3+true[:,:,1])]:
        maximum = weights.max(2,keepdims=True)
        unique = (np.abs(weights-maximum)<1.e-10).sum(2)==1
        match = unique&(weights.argmax(2)==labels)
        item['identified'][key] = dict(correct=int(match.sum()),ties=int((~unique).sum()),
                                        stage=[int(s.sum()) for s in np.split(match,3,axis=1)])
    return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--first',action='store_true')
    args = parser.parse_args()
    keys = run.sources()
    seeds = run.SEEDS[:1] if args.first else run.SEEDS
    words = run.env.lang.load()
    logs = [run.base.run.load(s,keys,run.DIR) for s in seeds]
    tests = exam()
    rows = []
    for seed,log in zip(seeds,logs,strict=True):
        rows.append(student(seed,log,tests,words))
        print(seed,flush=True)
    data = {m:{k:np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
    curriculum = [run.tasks(seed) for seed in seeds]
    summary = breakdown(data,curriculum,words)
    if args.first:
        print(summary['bank']['all'])
        return
    stats = old.summarize(data)
    stats['gates'] = old.sound39_score.ref.gates(stats)
    stats['diagnostic'] = summary
    stats['ledger'] = {m:account(logs,m,curriculum) for m in ARMS}
    stats['files'] = {str(s):run.fit.old.digest(run.DIR/f'{s}.json') for s in seeds}
    files = [SOURCE,panel.PATHS['online'],Path(__file__),Path(old.sound39_score.__file__),
             Path('analysis/estuary38_stats.py')]
    stats['sources'] = {p.name:run.fit.old.digest(p) for p in files}
    old.inlet40_score.save(OUT,stats,data)
    print(stats['gates'])


if __name__=='__main__':
    main()
