"""Paired estimates for fixed lightweight three-frame readouts on sealed E45 panels."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis import crossing42_score as prior
from analysis import soundings45_panel_audit as audit
from experiments import soundings45_head_fit as train
from experiments import soundings45_panel as panel
from mqr.studies.soundings45_head import local_features

OUT = panel.env.DATA/'soundings45_head_score.json'
ARCHIVE = OUT.with_suffix('.npz')
data = train.data
MODES = ('more', *train.MODES)
PAIRINGS = (('nonlinear','linear'), ('linear','more'), ('nonlinear','more'))


def students() -> dict:
    """Load all registered fits before requesting evaluation histories."""
    record = json.loads(train.REPORT.read_bytes())
    if train.inputs() != record['inputs']:
        raise ValueError('changed fit')
    return {mode:[train.load(mode,s,record['models'][f'{mode}_{s}']['final']) for s in train.SEEDS]
            for mode in train.MODES}


@torch.no_grad()
def predict(maps: np.ndarray, fits: dict) -> dict:
    """Evaluate the mean correction in float64 on the exact original maps."""
    x = torch.tensor(maps, dtype=torch.float32)
    kernels = torch.tensor(train.fit.OPS.reshape(300,100),dtype=torch.float32)/12.
    features = local_features(x,kernels)
    output = {'more':maps}
    for name, models in fits.items():
        residual = np.mean([m.residual(features).double().numpy() for m in models], axis=0)
        current = maps.copy()
        current[:,1:] -= residual
        output[name] = current
    return output


def summarize(counts: dict) -> dict:
    """Compute marginal intervals for paired 120-opening counts, 360 items per opening."""
    rng = np.random.default_rng(410928)
    w = np.vstack([np.ones(120),rng.multinomial(120,np.full(120,1./120),2500)])
    scores = {}
    for mode in MODES:
        hits = counts[mode+'_correct']
        if hits.shape != (9,120) or np.min(hits)<0 or np.max(hits)>360:
            raise ValueError('invalid per-opening counts')
        scores[mode] = w @ hits.T / 43200.
        np.testing.assert_array_equal(scores[mode][:,:3], scores['more'][:,:3])
    out = {}
    for key, ix in prior.ref.SECTIONS.items():
        means = {m:s[:,ix].mean(1) for m,s in scores.items()}
        out[key] = dict(
            models={m:dict(accuracy=prior.ref._interval(means[m]),
                           passed=int((s[0,ix]>=.8).sum()),
                           per_task=s[0,ix].tolist()) for m,s in scores.items()},
            delta={f'{a}-{b}':prior.ref._interval(means[a]-means[b]) for a,b in PAIRINGS})
    changes = out['change']['models']
    out['gates'] = {'primary':out['four']['delta']['nonlinear-linear'][1]>0.}
    out['gates']['fixed'] = [
        m for m in train.MODES if out['four']['delta'][m+'-more'][1]>0.
        and changes[m]['passed']==6 and changes[m]['accuracy'][1]>=.80]
    return out


def counts(rows: list, forecasts: dict) -> dict:
    """Verify exact grouped decisions against an independent implementation."""
    pts = np.array([r['points'] for r in rows])
    labels = np.array([r['ownership'] for r in rows])
    correct = prior.ref.picks(prior.ref.fields(labels,pts,True),pts,True)
    output = {}
    for name, maps in forecasts.items():
        hits = prior.ref.picks(prior.ref.fields(maps,pts),pts) == correct
        output[name+'_correct'] = hits.reshape(9,-1,360).sum(-1).astype(np.uint16)
    return output


def training_diagnostic(fits: dict) -> dict:
    """Describe in-sample performance only. Read only after the fit is frozen."""
    rows = data.training_rows()
    maps = data.load()
    totals = {m:np.zeros(9,dtype=np.int64) for m in MODES}
    for first in range(0,len(rows),180):
        block = slice(first,first+180)
        scores = counts(rows[block],predict(maps[block],fits))
        for m in MODES:
            totals[m] += scores[m+'_correct'].sum(1,dtype=np.int64)
    return {m:(x/(len(rows)*120)).tolist() for m,x in totals.items()}


def main() -> None:
    data.configure()
    fits = students()
    keys = audit.check_inputs()
    net = data.Predictor('more','cuda')
    meta = json.loads(data.OUT.read_bytes())
    assert net.fingerprints == meta['fingerprints']
    results, arrays, times = {}, {}, {}
    for part in ('exam','online'):
        rows = panel.load(part)
        start = perf_counter()
        maps = data.forecast([x['history'] for x in rows],net)
        mid = perf_counter()
        predictions = predict(maps,fits)
        times[part] = [mid-start,perf_counter()-mid]
        fields = counts(rows,predictions)
        stats = summarize(fields)
        stats['detail'] = prior.verify(rows,predictions,fields)
        results[part] = stats
        arrays.update({part+'_'+k:v for k,v in fields.items()})
        arrays.update({part+'_'+k+'_scores':v for k,v in predictions.items()})
        print(part,stats['four'],flush=True)
    assert keys == audit.check_inputs()
    results['primary'] = all(results[k]['gates']['primary'] for k in keys)
    results['fixed'] = [m for m in train.MODES if all(m in results[k]['gates']['fixed'] for k in keys)]
    results['training_per_task'] = training_diagnostic(fits)
    if ARCHIVE.exists():
        with np.load(ARCHIVE,allow_pickle=False) as saved:
            assert set(saved)==set(arrays)
            for k,v in arrays.items():
                np.testing.assert_array_equal(saved[k],v)
    else:
        with ARCHIVE.open('xb') as f:
            np.savez_compressed(f,**arrays)
    files = [ARCHIVE, train.REPORT, audit.OUT, Path(__file__), Path(audit.__file__),
             Path(panel.__file__), Path(prior.__file__), Path(prior.audit.__file__),
             Path(prior.ref.__file__), *panel.PATHS.values()]
    results['sources'] = {p.name:data.digest(p) for p in files}
    if OUT.exists():
        old = json.loads(OUT.read_bytes())
        old.pop('times')
        assert old==results
    else:
        with OUT.open('x') as f:
            json.dump(dict(results,times=times),f,indent=1,allow_nan=False)
    print(results['primary'],results['fixed'])


if __name__ == '__main__':
    main()
