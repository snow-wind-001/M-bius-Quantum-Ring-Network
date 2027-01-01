"""E46. Matched paid histories with and without belief-dependent source weighting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import strait46_stream as main
from mqr.studies.strait46_student import Student, infer, probability

OUT = main.run.env.DATA/'strait46_matched.json'
PAIRS = dict(change=('switch','fixed'),transfer=('switch','reset'),
             power=('switch','blend'),wide=('blend','fixed'))
STAGES = ('all','stable','change','recovery','shock','novel','wording')


def marginal(options: np.ndarray, scope: np.ndarray, weights: np.ndarray,
             paid: list[np.ndarray]) -> tuple:
    """Independently construct two time marginals using the raw second moment."""
    likelihood = np.ones(18)
    for z in paid:
        likelihood *= probability(z)
    evidence = .5*likelihood.reshape(2,3,3).sum(0)@scope
    q = weights@options
    m = (options.T*weights)@options
    cov = m-np.outer(q,q)
    z = q@evidence
    mu = evidence*q/z
    extra = evidence@cov@evidence
    correction = (evidence*(cov@evidence)-mu*extra)/(z*z+extra)
    powered = evidence*(m@evidence)/(evidence@m@evidence)
    assert np.max(np.abs(mu+correction-powered))<1.e-12
    return mu,powered,correction


def replay(seed: int, target: str, log: dict, panel: tuple) -> dict:
    """Evaluate a complete replacement reader or only a local one-step ablation."""
    local = target=='local'
    student = Student('switch' if local else target)
    raw = {**main.run.old.scores(), **main.run.words.load()}
    paid,hits,errors,moved = [],[],[],[]
    lessons = [g for g in log['games'] if not g['review']]
    for i,(g,(truth,(_,name,word))) in enumerate(zip(lessons,main.run.tasks(seed),strict=True)):
        assert g['idx']==i
        student.begin(name,word,np.asarray(raw[word]))
        options = student.options(name)
        states = [student.p]
        shift,err = [0.],[0.]
        for event in g['events']:
            if not event['buy']:
                assert event['bit'] is None
                continue
            a,b = event['ij']
            gap = np.subtract(event['x'][b],event['x'][a])
            student.update(gap,event['bit'])
            if local:
                plain,_ = infer(options,student.zone,student.source_prior(),student.cards,False)
                p,q,c = marginal(options,student.zone,student.source_prior(),student.cards)
                err.append(max(np.max(np.abs(p-plain.reshape(2,3,3).sum((0,2)))),
                               np.max(np.abs(q-student.post.reshape(2,3,3).sum((0,2))))))
                shift.append(np.linalg.norm(c,ord=1)/2)
                states.append(plain[:9]-plain[9:])
            else:
                states.append(student.p)
        if local:
            np.testing.assert_allclose(student.post,log['lessons'][i]['post'],rtol=0.,atol=1.e-12)
            assert max(err)<1.e-12 and shift[1]<1.e-12
            errors.append(max(err))
            moved.append(np.array(shift)[np.minimum(np.arange(5),len(shift)-1)])
        student.seal()
        n = len(states)-1
        counts = main.count_cases(np.stack(states),truth,panel)
        hits.append(counts[np.minimum(np.arange(5),n)])
        paid.append(n)
    result = dict(hits=np.asarray(hits,np.uint16),paid=np.asarray(paid,np.int64))
    if local:
        result.update(error=np.asarray(errors),variation=np.asarray(moved))
    return result


def effects(aa: np.ndarray, ba: np.ndarray, ab: np.ndarray, bb: np.ndarray) -> dict:
    """Doubled effects preserve all integer totals until the final rescaling."""
    rule = aa-ba+ab-bb
    path = aa-ab+ba-bb
    total = 2*(aa-bb)
    assert np.array_equal(rule+path,total) and np.all(rule[:,0]==0)
    return dict(rule=rule,path=path,total=total)


def estimate(z: np.ndarray, size: int) -> dict:
    return {k:main.paired.interval(z[:,j],size*(43200 if j in (3,5,6) else 1))
            for j,k in enumerate(('cost','first_pass','stable','end','held','first','second'))}


def compare(observed: dict, shadow: dict) -> dict:
    people,boards = main.weights()
    draws = {name:main.bootstrap(v,people,boards) for name,v in {**observed,**shadow}.items()}
    masks = main.groups()
    result = {}
    for contrast,(a,b) in PAIRS.items():
        names = [a,b+'_on_'+a,a+'_on_'+b,b]
        for v,t in ((names[1],a),(names[2],b)):
            np.testing.assert_array_equal(shadow[v]['paid'],observed[t]['paid'])
            np.testing.assert_array_equal(shadow[v]['hits'][:,:3],observed[t]['hits'][:,:3])
        result[contrast] = {}
        for stage in STAGES:
            diff = effects(*(draws[k][stage] for k in names))
            n = 36*int(masks[stage].sum())
            result[contrast][stage] = {label:estimate(z,n) for label,z in diff.items()}
    local = shadow['local_on_switch']
    np.testing.assert_array_equal(local['hits'][:,:,:2],observed['switch']['hits'][:,:,:2])
    result['local'] = {}
    result['error'] = float(local['error'].max())
    for stage in STAGES:
        mask = masks[stage]
        d = draws['switch'][stage]-draws['local_on_switch'][stage]
        value = estimate(d,18*int(mask.sum()))
        pair = [v['hits'][:,mask,-1].sum(-1) for v in (observed['switch'],local)]
        value['improved'] = int((pair[0]>pair[1]).sum())
        value['worse'] = int((pair[1]>pair[0]).sum())
        value['variation'] = local['variation'][:,mask].mean((0,1)).tolist()
        result['local'][stage] = value
    return result


def run() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--wait',type=int,default=0)
    limit = time.monotonic()+p.parse_args().wait
    def wait(f):
        while not f.exists():
            if time.monotonic()>limit:
                raise FileNotFoundError(f)
            time.sleep(5)
    panel = main.exam.cases()
    inputs = main.run.sources()
    entries = {}
    pairs = [(a,b) for a,b in PAIRS.values()]+[(b,a) for a,b in PAIRS.values()]+[('local','switch')]
    for seed in main.run.SEEDS:
        logs = {}
        for reader,source in pairs:
            if source not in logs:
                wait(main.run.DIR/f'{seed}_{source}.json')
                logs[source] = main.run.load(seed,source,inputs)
            values = replay(seed,reader,logs[source],panel)
            entries.setdefault(reader+'_on_'+source,[]).append(values)
        print(seed,flush=True)
    wait(main.OUT)
    base = json.loads(main.OUT.read_bytes())
    f = main.OUT.with_suffix('.npz')
    assert base['arrays']==main.digest(f)
    assert all(main.digest(Path(k))==d for k,d in base['sources'].items())
    shadow = {k:{v:np.stack([i[v] for i in rows]) for v in rows[0]} for k,rows in entries.items()}
    with np.load(f,allow_pickle=False) as z:
        actual = {a:{k:z[a+'_'+k] for k in ('paid','hits')} for a in logs}
    result = compare(actual,shadow)
    src = [Path(__file__),Path('analysis/strait46_matched.md'),main.OUT,Path(main.__file__),f]
    result['sources'] = {str(p):main.digest(p) for p in src}
    main.save(OUT,result,shadow)
    print('error',result['error'])


if __name__=='__main__':
    run()
