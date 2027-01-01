"""E42. Two independent panels, paired opening-level contrasts and independent decision audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis import strait41_audit as audit, strait41_score as ref
from experiments import crossing42_panel as panels, crossing42_scale as scale
from experiments.crossing42_predict import Predictor, fit
from mqr.studies.crossing42_shape import enrich

ORDER = ('rank','shape','joint','full','static')


def encoded(rows: list) -> tuple:
    public = [row['history'] for row in rows]
    x = np.stack([fit.old.tape.encode(history) for history in public])
    for v,h in zip(x,public,strict=True):
        np.testing.assert_array_equal(v,fit.old.tape.encode(h,True))
    return x,np.stack([enrich(v) for v in x])


def predict(mode: str, values: tuple, device: str) -> tuple:
    result,seconds = {},{}
    if mode in (*fit.MODES,*scale.MODES):
        saved = json.loads((fit.OUT/f'crossing42_fit_{mode}.json').read_bytes())
        sources = scale.inputs(mode) if mode in scale.MODES else fit.inputs(mode)
        assert saved['inputs']==sources
    else:
        assert fit.old.provenance()==json.loads(fit.old.OUT.read_bytes())['inputs']
    actor = Predictor(mode,device)
    shape = mode in ('shape',*scale.MODES)
    x = torch.tensor(values[int(shape)],device=device)
    for variant in ((mode,) if mode=='static' else (mode,mode+'_cut')):
        if variant!=mode:
            x = x.clone()
            x[:,:,16:(24 if shape else 32)] = 0.
        start = perf_counter()
        chunks = [actor.forecast(batch) for batch in x.split(30)]
        seconds[variant] = perf_counter()-start
        single,orbit = [np.concatenate(items,axis=1) for items in zip(*chunks,strict=True)]
        result[variant] = orbit.mean(0)
        if variant==mode:
            for i,seed in enumerate(fit.old.SEEDS):
                result[f'{mode}_{seed}_single'] = single[i]
                result[f'{mode}_{seed}'] = orbit[i]
            current = np.zeros_like(orbit[0])
            current[:,0] = result[mode][:,0]
            result[mode+'_now'] = current
    return result,seconds


def verify(rows: list, predictions: dict, arrays: dict) -> dict:
    pts = np.array([r['points'] for r in rows])
    truth,mag,_ = audit.decisions(np.array([r['ownership'] for r in rows]),pts,True)
    low = mag[3:]<600000
    out = {}
    for mode,maps in predictions.items():
        bits = audit.decisions(maps,pts,False)[0]
        correct = bits==truth
        np.testing.assert_array_equal(correct.reshape(9,120,360).sum(2),arrays[mode+'_correct'])
        change = correct[3:]
        out[mode] = dict(small=[int(change[low].sum()),int(low.sum())],
                         other=[int(change[~low].sum()),int((~low).sum())])
    return out


def summarize(rows: list, pred: dict, scaled: bool) -> tuple:
    report, arrays = ref.evaluate(rows,pred)
    report['detail'] = verify(rows,pred,arrays)
    counts = {name:arrays[name+'_correct'][3:].mean(0)/360. for name in pred}
    rng = np.random.default_rng(410928)
    draws = np.vstack([np.ones(120),rng.multinomial(120,np.full(120,1./120),2500)])
    modes = scale.MODES if scaled else ORDER
    pairs = ([('more','repeat'),('more','shape'),('repeat','shape')] if scaled else
             [('rank','full'),('joint','rank'),('shape','rank'),('shape','full')])
    for mode in modes:
        for suffix in ('_now','_cut'):
            if mode+suffix in pred:
                pairs.append((mode,mode+suffix))
    report['differences'] = {a+'-'+b:ref._interval(draws@(counts[a]-counts[b])/120.)
                             for a,b in pairs}
    report['gates'] = {k:s['passed']==6 and s['accuracy'][1]>=.80
                       for k,s in report['scores']['change'].items() if k in modes}
    return report,arrays


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    cli.add_argument('--scaled',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    base = fit.OUT/'crossing42_score.npz'
    dest = fit.OUT/('crossing42_scaled.json' if args.scaled else 'crossing42_score.json')
    path = dest.with_suffix('.npz')
    methods = scale.MODES if args.scaled else ORDER
    timings,combined,all_arrays = {},{},{}
    for part in ('exam','online'):
        rows = panels.load(part)
        x = encoded(rows)
        if args.scaled:
            with np.load(base,allow_pickle=False) as values:
                pred = {k:values[f'{part}_{k}_scores'] for k in ('full','static','prior','shape')}
        else:
            pred = {'prior':np.stack([ref.prior(r['history']) for r in rows])}
        for name in methods:
            estimates,t = predict(name,x,args.device)
            pred.update(estimates)
            timings[part+'_'+name] = t
        report,arrays = summarize(rows,pred,args.scaled)
        combined[part] = report
        all_arrays.update({part+'_'+k:v for k,v in arrays.items()})
        for name in methods:
            s = report['scores']['change'][name]
            print(part,name,s['accuracy'],s['passed'],min(s['per_task']))
    combined['passed_both'] = [name for name in methods if all(combined[p]['gates'][name]
                                                               for p in ('exam','online'))]
    if path.exists():
        with np.load(path,allow_pickle=False) as archive:
            assert set(archive)==set(all_arrays)
            for k,v in all_arrays.items():
                np.testing.assert_array_equal(archive[k],v)
    else:
        np.savez_compressed(path,**all_arrays)
    sources = [Path(__file__),Path(ref.__file__),Path(audit.__file__),fit.old.OUT,
               Path('experiments/crossing42_predict.py'),*panels.PATHS.values(),path]
    sources += [fit.OUT/f'crossing42_fit_{k}.json' for k in methods if k not in ('full','static')]
    if args.scaled:
        sources.append(base)
    combined['sources'] = {p.name:fit.old.digest(p) for p in sources}
    if dest.exists():
        previous = json.loads(dest.read_bytes())
        previous.pop('seconds')
        assert previous==combined
    else:
        with dest.open('x') as f:
            json.dump(dict(combined,seconds=timings),f,indent=1,allow_nan=False)
    print('passed',combined['passed_both'])


if __name__=='__main__':
    main()
