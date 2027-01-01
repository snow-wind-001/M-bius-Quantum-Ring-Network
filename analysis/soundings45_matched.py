"""Evaluate all four paths for each matched transfer contrast without any new labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import soundings45_fusion_score as fs, soundings45_stream as primary
from experiments import soundings45_fusion as fusion, soundings45_run as main
from mqr.studies.crossing42_student import probability

OUT = main.env.DATA/'soundings45_matched.json'
PAIRS = dict(memory=('pair_memory','pair_fresh'), more_memory=('more_memory','more_fresh'),
             mutual=('pair_joint','pair_reset'),semantic=('both','alias'),history=('both','reset'))


def movement(p: np.ndarray, likelihood: np.ndarray, smooth: float) -> np.ndarray:
    """Return the covariance-form posterior increment including optional smoothing."""
    matrix = np.diag(p)-np.outer(p,p)
    return (1.-smooth)*(matrix@likelihood)/(p@likelihood) + smooth*(1./len(p)-p)


def shadow(seed: int, reader: str, log: dict, cases: tuple) -> tuple:
    """Replay only actual receipts, with a different student's prior and credit update."""
    x,_,answers,points,_ = cases
    full = reader in fusion.ARMS
    if full:
        student = fusion.Fusion(reader)
        tasks = fusion.tasks(seed)
        scores = fusion.scores()
    else:
        student = main.actor(reader.split('_')[1])
        tasks = main.curriculum(seed)
        words = main.env.lang.load()
    lectures = [g for g in log['games'] if not g['review']]
    counts,fees = [],[]
    worst = 0.
    for i,(game,(truth,(axis,key,cue))) in enumerate(zip(lectures,tasks,strict=True)):
        assert game['idx']==i
        if full:
            student.begin(key,cue,np.asarray(scores[cue]))
            source = x.reshape(9,-1).T
        else:
            student.begin(key)
            idx = [3*j+words[cue] if axis==0 else 3*words[cue]+j for j in range(3)]
            source = x[idx].reshape(3,-1).T
        path = [student.p]
        for e in game['events']:
            if not e['buy']:
                assert e['bit'] is None
                continue
            a,b = e['ij']
            delta = np.subtract(e['x'][b],e['x'][a])
            ell = probability((2*e['bit']-1)*delta)
            before = student.post.copy()
            student.update(delta,e['bit'])
            err = student.post-before-movement(before,ell,0. if full else .003)
            worst = max(worst,float(np.abs(err).max()))
            path.append(student.p)
        student.seal()
        assert len(path)-1==log['lessons'][i]['paid']
        fees.append(len(path)-1)
        pred = (source@np.stack(path).T).T.reshape(-1,360,16)
        bits = primary.spatial.base.ref.picks(pred,points)
        answer = answers[truth[2]][main.env.AXES.index(truth[:2])]
        hits = (answer==bits).reshape(-1,120,360).sum(-1)
        counts.append(hits[np.minimum(np.arange(5),len(hits)-1)])
    assert worst<1.e-12
    return np.asarray(counts,np.uint16),np.asarray(fees),worst


def decompose(aa: np.ndarray, ba: np.ndarray, ab: np.ndarray, bb: np.ndarray) -> dict:
    """Twice each paired effect, preserving integer totals."""
    use = aa-ba+ab-bb
    path = aa-ab+ba-bb
    total = 2*(aa-bb)
    assert np.array_equal(use+path,total)
    assert (use[:,0]==0).all()
    return dict(evidence=use,trajectory=path,actual=total)


def score(cells: list, full: bool) -> dict:
    students,boards = primary.weights()
    groups = primary.masks()
    if full:
        draws = [fs.bootstrap(v,students,boards) for v in cells]
        sections = dict(all=162,first=54,middle=54,late=54)
    else:
        sections = {k:int(groups[k].sum()) for k in ('all','change','recovery','novel')}
        draws = [primary.earlier.performance(v,{k:groups[k] for k in sections},students,boards)
                 for v in cells]
    result = {}
    for section,n in sections.items():
        effects = decompose(*(r[section] for r in draws))
        summary = {}
        for label,v in effects.items():
            summary[label] = {name:primary.paired.interval(v[:,j],2*n*(43200 if j in (3,5,6) else 1))
                              for j,name in enumerate(('cost','n80','stable','end','held','first','second'))}
        result[section] = summary
    return result


def main_program() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    deadline = time.monotonic()+parser.parse_args().wait
    def wait_for(path):
        while not path.exists():
            if time.monotonic()>=deadline:
                raise FileNotFoundError(path)
            time.sleep(4)
    cases = primary.panels()
    keys = {k:main.sources(k) for k in cases}
    keys['fusion'] = fusion.sources()
    matrices,results = {},{}
    for stage in ('primary','fusion'):
        full = stage=='fusion'
        module = fusion if full else main
        groups = {k:names for k,names in PAIRS.items() if (names[0] in fusion.ARMS)==full}
        for label,arms in groups.items():
            for i,reader in enumerate(arms):
                source = arms[1-i]
                model = 'more' if full else reader.split('_')[0]
                collected = []
                for seed in module.SEEDS:
                    path = module.DIR/f'{seed}_{source}.json'
                    wait_for(path)
                    item = module.load(seed,source,keys['fusion' if full else model])
                    collected.append(shadow(seed,reader,item if full else item['record'],cases[model]))
                hits,paid,err = zip(*collected,strict=True)
                matrices[reader+'_on_'+source] = dict(hits=np.stack(hits),paid=np.stack(paid),
                                                      error=np.array(err))
                print(reader,source,max(err),flush=True)
        report = fs.OUT if full else primary.OUT
        wait_for(report)
        fields = report.with_suffix('.npz')
        prev = json.loads(report.read_bytes())
        assert primary.digest(fields)==prev['arrays']
        for name,digest in prev['sources'].items():
            assert primary.digest(Path(name)) == digest
        with np.load(fields,allow_pickle=False) as actual:
            def original(m):
                return {k:actual[m+'_'+k] for k in ('hits','paid')}
            for label,(a,b) in groups.items():
                cells = (original(a),matrices[b+'_on_'+a],matrices[a+'_on_'+b],original(b))
                for i,j in ((0,1),(2,3)):
                    assert np.array_equal(cells[i]['paid'],cells[j]['paid'])
                    np.testing.assert_array_equal(cells[i]['hits'][:,:3],cells[j]['hits'][:,:3])
                results[label] = score(cells,full)
                print('scored',label,flush=True)
    sources = [Path(__file__),Path('analysis/soundings45_matched.md'),primary.OUT,fs.OUT,
               primary.OUT.with_suffix('.npz'),fs.OUT.with_suffix('.npz')]
    results['sources'] = {str(path):primary.digest(path) for path in sources}
    primary.base.old.inlet40_score.save(OUT,results,matrices)


if __name__=='__main__':
    main_program()
