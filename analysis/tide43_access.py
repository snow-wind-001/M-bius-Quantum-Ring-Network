"""E43. Replace a single source at one lesson boundary, leaving the prefix intact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import tide43_switch_score as prior
from analysis.estuary38_stats import _interval, SEED
from mqr.studies.crossing42_student import probability

run = prior.run
OUT = prior.ref.env.DATA/'tide43_access.json'
CHOICES = ('actual','earlier','latest','both')


def marginal(row: dict) -> np.ndarray:
    return np.asarray(row['post']).reshape(2,3).sum(0)


def isolated(log: dict, syllabus: list) -> dict:
    """Do not update the source credibility or any other lesson under an intervention."""
    paths = {name:prior.base.Trace() for name in CHOICES}
    for i,(_,(_,key,_)) in enumerate(syllabus):
        lesson = log['lessons'][i]
        previous = [marginal(log['lessons'][j]) for j in range(i) if syllabus[j][1][1]==key]
        assert len(previous)==i//3
        q = np.full((3,3),1./3)
        if previous:
            q[0] = previous[-1]
        if len(previous)>1:
            q[1] = np.mean(previous[:-1],axis=0)
        cards = []
        for game in log['games']:
            if game['review'] or game['idx']!=i:
                continue
            for e in game['events']:
                if e['buy']:
                    a,b = e['ij']
                    x = np.asarray(e['x'])
                    cards.append((2*e['bit']-1)*(x[b]-x[a]))
        assert len(cards)==lesson['paid']
        for name,tr in paths.items():
            options = q.copy()
            if name in ('earlier','both'):
                options[1] = 1./3
            if name in ('latest','both'):
                options[0] = 1./3
            start = np.array(lesson['start'])@options
            post = [np.tile(start,2)*.5]
            for z in cards:
                r = post[-1]*probability(z)
                post.append(.997*r/r.sum()+.0005)
            tr.tracks.append(post)
            # Single-lesson interventions are not used for old-score estimates.
            tr.old.append(np.stack([prior.base.signed(np.asarray(t[-1])) for t in tr.tracks]))
        np.testing.assert_allclose(paths['actual'].tracks[i][-1],lesson['post'],rtol=0.,atol=1.e-12)
    return paths


def estimate(hits: dict) -> dict:
    rng = np.random.default_rng(SEED)
    def draws(n):
        return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1./n),2500)])
    learners,openings = draws(18),draws(120)
    stats = {}
    for start in range(0,len(learners),64):
        users = learners[start:start+64]
        boards = openings[start:start+64]
        values = {}
        for name,arr in hits.items():
            correct = (boards@arr.reshape(-1,120).T).astype(np.int64).reshape(-1,18,9,17)
            values[name] = dict(first=correct[:,:,:,1],end=correct[:,:,:,-1],
                                stable=((correct<34560)*np.arange(1,18)).max(-1))
        for name in CHOICES[1:]:
            for metric,v in values[name].items():
                diff = values['actual'][metric]-v
                for stage,sl in (('middle',slice(3,6)),('late',slice(6,9))):
                    term = (diff[:,:,sl]*users[:,:,None]).sum((1,2))/54.
                    if metric!='stable':
                        term /= 43200.
                    stats.setdefault((name,stage,metric),[]).append(term)
    return {m:{s:{k:_interval(np.concatenate(stats[m,s,k])) for k in ('first','end','stable')}
               for s in ('middle','late')} for m in CHOICES[1:]}


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    deadline = time.monotonic()+cli.parse_args().wait
    while not prior.OUT.exists():
        if time.monotonic()>=deadline:
            raise FileNotFoundError(prior.OUT)
        time.sleep(4)
    keys = run.sources()
    words = prior.ref.env.lang.load()
    cases = prior.main_score.exam()
    source = prior.OUT.with_suffix('.npz')
    assert prior.digest(source)==json.loads(prior.OUT.read_bytes())['arrays']
    result,arrays = {},{}
    with np.load(source,allow_pickle=False) as src:
        for mode in ('stable','bank'):
            student = 'stable_bank' if mode=='stable' else 'bank'
            rows = []
            for seed in run.SEEDS:
                tasks = run.tasks(seed,mode=='bank')
                paths = isolated(run.load(seed,mode,keys),tasks)
                rows.append({m:prior.base.grade(t,tasks,cases,'bank',words)['hits'] for m,t in paths.items()})
            hit = {m:np.stack([r[m] for r in rows]) for m in CHOICES}
            np.testing.assert_array_equal(hit['actual'],src[student+'_hits'])
            np.testing.assert_array_equal(hit['actual'][:,:6],hit['earlier'][:,:6])
            key = 'stable' if mode=='stable' else 'shift'
            result[key] = estimate(hit)
            arrays[key] = hit
            print(key,result[key]['earlier']['late'],flush=True)
    result['sources'] = {p.name:prior.digest(p) for p in (
        Path(__file__),Path('analysis/tide43_access_plan.md'),source,prior.OUT,
        Path(prior.base.__file__),Path(run.__file__))}
    prior.base.old.inlet40_score.save(OUT,result,arrays)


if __name__=='__main__':
    main()
