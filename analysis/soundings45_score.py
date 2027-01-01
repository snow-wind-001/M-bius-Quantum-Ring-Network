"""Blind assessment of E45 endpoint and paired corrections, with signed teachers."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis import soundings45_extra_audit as audit, crossing42_score as base
from analysis.strait41_audit import decisions
from experiments import soundings45_panel as panel, soundings45_fit as training
from experiments.crossing42_predict import Predictor

OUT = panel.env.DATA/'soundings45_score.json'
ARCHIVE = OUT.with_suffix('.npz')
digest = base.fit.old.digest
MODES = ('more','point','pair')


@torch.no_grad()
def triangle(model: torch.nn.Module, x: torch.Tensor) -> dict:
    """Test finite-precision symmetry and additivity on original-orientation boards."""
    totals = []
    for batch in x.split(30):
        h = training.features(model.base,batch)
        a,b,c = (h[:,j] for j in range(3))
        d = model.readout.correction
        first = d(a,b)
        totals.append(torch.stack((first+d(b,a), d(a,a), first+d(b,c)+d(c,a))))
    magnitudes = torch.cat(totals,1).abs().cpu().numpy().astype(float)
    return dict(swap=float(magnitudes[0].max()), self=float(magnitudes[1].max()),
                mean_cycle=float(magnitudes[2].mean()), max_cycle=float(magnitudes[2].max()))


def forecasts(rows: list, device: str) -> tuple:
    _, encoded = base.encoded(rows)
    x = torch.tensor(encoded,device=device)
    data, checks, timing = {},{},{}
    for mode in MODES:
        model = Predictor('more',device) if mode == 'more' else training.Paired(mode,device)
        start = perf_counter()
        raw = [model.forecast(chunk) for chunk in x.split(30)]
        timing[mode] = perf_counter()-start
        single,orbit = [np.concatenate(values,axis=1) for values in zip(*raw,strict=True)]
        data[mode] = orbit.mean(0)
        np.testing.assert_array_equal(data[mode][:,0],data['more'][:,0])
        for j,seed in enumerate(base.fit.old.SEEDS):
            data[f'{mode}_{seed}'] = orbit[j]
            data[f'{mode}_{seed}_single'] = single[j]
            if mode != 'more':
                checks[f'{mode}_{seed}'] = triangle(model.networks[j],x)
    return data,checks,timing


def signed(rows: list, data: dict) -> tuple:
    pts = np.asarray([r['points'] for r in rows])
    target = np.asarray([r['ownership'] for r in rows])
    rng = np.random.default_rng(410928)
    draws = np.vstack([np.ones(120),rng.multinomial(120,np.full(120,1./120),2500)])
    scores, arrays = {},{}
    for sign in (1,-1):
        actual = base.ref.picks(sign*base.ref.fields(target,pts,True),pts,True)
        truth,mag,ties = decisions(sign*target,pts,True)
        np.testing.assert_array_equal(actual,truth)
        models, choices = {},{}
        for mode,maps in data.items():
            pred = base.ref.picks(sign*base.ref.fields(maps,pts),pts)
            np.testing.assert_array_equal(pred,decisions(sign*maps,pts,False)[0])
            if mode in MODES:
                choices[mode] = pred
            correct = pred==actual
            counts = correct.reshape(9,120,360).sum(2).astype(np.uint16)
            key = mode if sign==1 else mode+'_white'
            arrays[key+'_correct'] = counts
            samples = draws @ counts.T/43200.
            stats = {k:base.ref._interval(samples[:,s].mean(1)) for k,s in base.ref.SECTIONS.items()}
            stats.update(per_task=samples[0].tolist(), passed=int((samples[0,3:]>=.8).sum()),
                         gate=bool((samples[0,3:]>=.8).all() and stats['change'][1]>=.8))
            models[mode] = stats
        delta = {}
        for left,right in (('pair','point'),('pair','more'),('point','more')):
            diff = (choices[left]==actual).astype(int)-(choices[right]==actual)
            samples = draws @ diff.reshape(9,120,360).sum(2).T/43200.
            four = diff[3:6]
            delta[f'{left}-{right}'] = dict(
                intervals={k:base.ref._interval(samples[:,s].mean(1)) for k,s in base.ref.SECTIONS.items()},
                wins=(four>0).sum((1,2)).tolist(), losses=(four<0).sum((1,2)).tolist(),
                by_margin={k:[int(four[keep].sum()),int(keep.sum())] for k,keep in
                           [('below_05',mag[3:6]<600000),('other',mag[3:6]>=600000)]})
        oracle = np.logical_or.reduce([p==actual for p in choices.values()]).sum((1,2))
        scores[str(sign)] = dict(models=models,delta=delta,oracle=oracle.tolist(),
                                 teacher_ties=ties.sum((1,2)).tolist())
    arrays.update({k+'_scores':v for k,v in data.items()})
    return scores,arrays


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    audit.verify()
    result,timing,arrays = {},{},{}
    for part in ('exam','online'):
        rows = panel.load(part)
        pred,cycles,timing[part] = forecasts(rows,'cuda')
        signed_stats,values = signed(rows,pred)
        result[part] = dict(cycles=cycles,by_sign=signed_stats)
        arrays.update({part+'_'+k:v for k,v in values.items()})
        for m in MODES:
            r = signed_stats['1']['models'][m]
            print(part,m,r['passed'],r['four'],r['change'],flush=True)
    result['both'] = {m: all(result[part]['by_sign']['1']['models'][m]['gate']
                              for part in panel.PATHS) for m in MODES}
    result['lift'] = {m:all(result[p]['by_sign']['1']['delta']['pair-'+m]['intervals']['four'][1]>0
                            for p in panel.PATHS) for m in ('point','more')}
    audit.verify()
    if ARCHIVE.exists():
        with np.load(ARCHIVE,allow_pickle=False) as z:
            assert set(z.files) == set(arrays)
            for k,v in arrays.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        with ARCHIVE.open('xb') as f:
            np.savez_compressed(f,**arrays)
    files = [Path(__file__),Path(base.__file__),Path(base.ref.__file__),Path(base.audit.__file__),
             Path(audit.__file__),audit.OUT,training.OUT,ARCHIVE,*panel.PATHS.values()]
    result['sources'] = {p.name:digest(p) for p in files}
    if OUT.exists():
        saved = json.loads(OUT.read_bytes())
        saved.pop('seconds')
        assert saved == result
    else:
        with OUT.open('x') as f:
            json.dump(dict(result,seconds=timing),f,indent=1,allow_nan=False)
    print(result['both'],result['lift'])


if __name__=='__main__':
    main()
