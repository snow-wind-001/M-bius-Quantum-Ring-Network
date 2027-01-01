"""Offline E38 aggregate reconstruction. No dataset, checkpoint or CUDA required."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path

import numpy as np

from experiments.estuary38_loop_woz import LOCK,PLAN,OUT,files


def require(test: bool, what: str) -> None:
    if not test:
        raise ValueError(what)


def check(r: dict) -> None:
    require(r['input_files']==files() and r['input_files'][PLAN]==LOCK,'Inputs')
    require(r['data']['total']==312 and r['data']['sentences']==336 and
            r['data']['prior_excluded']==3304 and sum(r['data']['natural'].values())==6,'Coverage')
    require(r['model']['params']==596049920 and r['model']['intervened']==168,'Qwen')
    require(r['model']['reference_error']<.002 and r['model']['cache_error']<.002,'Cache')
    draws = np.random.default_rng(38072).integers(6,size=(10000,6))
    def interval(arr):
        lo,hi = np.quantile(arr[draws].mean(1),[.025,.975])
        return np.array([arr.mean(),lo,hi])
    records = r['runs']
    main = np.array(records['live']['per_student'])[:,1:].sum(1)
    for name,row in records.items():
        x = np.array(row['per_student'])
        if x.shape!=(6,3) or x.max()>8 or x.min()<0 or x.sum()!=row['correct']:
            raise ValueError(name+' test count')
        after = x[:,1:].sum(1)
        target = interval(after*6.25)
        require(np.allclose(target,row['last_two'],atol=1.e-10,rtol=0),name+' late')
        diff = main-after
        require(np.allclose(interval(diff*6.25),row['difference']['pp'],atol=1.e-10,rtol=0),name+' difference')
        p = sum(np.dot(xi,diff)>=diff.sum() for xi in product((-1,1),repeat=6))/64
        require(row['difference']['p']==p,name+' randomization')
        require(row['natural']['unique']==24,name+' natural')
        if 'per_student' in row['natural']:
            mean = sum(row['natural']['per_student'])/144
            require(isclose(mean,row['natural']['mean'],abs_tol=1.e-6),name+' natural mean')
        if 'levels' not in row:
            continue
        require(row['paid']==sum(row['levels'])==72 and row['moved']+row['levels'][-1]<=72,
                name+' payment count')
        require(row['grad_nonzero']<=72 and row['min_slack']>=-1.e-6,name+' constraints')
        require(row['course_hits'][0][0]==24,name+' initial balance')
        require([z[-1] for z in row['course_hits']]==x.sum(0).tolist(),name+' lessons')
        a = row['acquisition']
        for k in ('first','stable'):
            counts = a[k]['counts']
            require(counts==sorted(counts) and isclose(5-sum(counts)/18,a[k]['mean']),name+' penalty')
        require(a['stable']['counts'][-1]==int((x>=7).sum()),name+' final count')
        require(a['first']['counts'][0]+a['novel']-a['lost']==int((x>=7).sum()),name+' changes')
    passed = all(records[m]['difference']['pp'][1]>0 for m in ('cut','same_cut','linear'))
    require(passed==r['passed'],'Locked decision')


def extension(root: dict, extra: dict) -> None:
    here = Path(__file__).parent
    for key,name in [('code','estuary38_loop_extra.py'),('lock','estuary38_loop_extra_plan.md')]:
        require(extra[key]==sha256((here/name).read_bytes()).hexdigest(),'Supplement source')
    require(extra['primary']==sha256(OUT.read_bytes()).hexdigest(),'Supplement dependency')
    lexical = root['runs']['lexical']['correct']
    for name,r in extra['results'].items():
        require(r['correct']==lexical+r['fixed']-r['harmed'],name+' substitution')
        c = r['counters']
        require((c['interventions'],c['blocks'])==(72,36),name+' rectangles')
        require(c['both_correct']<=c['flipped'] and c['perfect']<=c['three_or_more'],name+' paired')
        require(r['correct']==2*c['both_correct']+72-c['flipped'],name+' counterfactual accounting')
    require(extra['results']['add_cut']['counters']['perfect']==0,'Additive ceiling')


if __name__=='__main__':
    r = json.loads(OUT.read_bytes())
    check(r)
    extension(r,json.loads(OUT.with_name('estuary38_loop_extra.json').read_bytes()))
    print('E38 primary and supplemental accounting verified')
