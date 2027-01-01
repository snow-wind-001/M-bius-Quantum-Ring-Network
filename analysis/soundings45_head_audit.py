"""Post hoc fixed-output oracle and independent integer checks. No counterfactual labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import soundings45_head_score as study


OUT = study.panel.env.DATA/'soundings45_head_audit.json'


def fields(maps: np.ndarray) -> np.ndarray:
    """Use explicit edge-aware neighborhood sums with exact teacher scale 12."""
    snapshots = maps.copy()
    snapshots[:,1:] = maps[:,:1]-maps[:,1:]
    out = np.empty((9,len(maps),100),dtype=maps.dtype)
    groups = (((0,0),), ((1,0),(-1,0),(0,1),(0,-1)),
              ((1,1),(-1,1),(1,-1),(-1,-1)))
    for k in range(100):
        row,col = divmod(k,10)
        for s,group in enumerate(groups):
            neighbors = [(row+i)*10+col+j for i,j in group
                         if 0<=row+i<10 and 0<=col+j<10]
            out[s::3,:,k] = snapshots[:,:,neighbors].sum(2).T*(12//len(neighbors))
    return out


def compare(maps: np.ndarray, pts: np.ndarray, sign: int) -> tuple:
    """Rebuild the [9,N,120] decisions at the original candidate indices, for either sign."""
    value = fields(maps)[:,np.arange(len(maps))[:,None],pts]
    a,b = np.triu_indices(16,1)
    diff = sign*(value[:,:,b]-value[:,:,a])
    tie = np.abs(diff)<=(0. if maps.dtype.kind=='i' else 12.e-12)
    return np.where(tie,pts[:,b]<pts[:,a],diff>0),tie,np.abs(diff)


def audit(rows: list, data: dict, sign: int, start: int) -> dict:
    """Return a ceiling for selecting among the three already-fitted decisions."""
    points = np.asarray([row['points'] for row in rows])
    correct,tie,gaps = compare(np.asarray([r['ownership'] for r in rows]),points,sign)
    hits = {}
    for method in study.MODES:
        action,_,_ = compare(data[method+'_scores'],points,sign)
        hits[method] = action == correct
        if sign==1:
            grouped = hits[method].reshape(9,120,360).sum(-1)
            np.testing.assert_array_equal(grouped,data[method+'_correct'])
    live = np.stack(list(hits.values()))
    agreements = np.all(live==live[0],axis=0)
    base = hits['more']
    by_arm = {m:dict(right=v.sum((1,2)).tolist(), rescued=(v & ~base).sum((1,2)).tolist(),
                     lost=(base & ~v).sum((1,2)).tolist()) for m,v in hits.items()}
    raw = hits['nonlinear'][3:6].astype(np.int64)-hits['linear'][3:6].astype(np.int64)
    per_game = raw.reshape(3,120,3,120).sum((0,3))
    per_opening = per_game.sum(1)
    cases = []
    for i in np.argsort(-np.abs(per_opening),kind='stable')[:2]:
        cases.append(dict(opening=start+int(i),delta=int(per_opening[i]),
                          styles=per_game[i].tolist(),median_abs_gap=(
                              np.median(gaps[3:6,3*i:3*i+3],axis=(0,2))/12.e6).tolist()))
    # Regenerate paired intervals by integer differences followed by one division.
    rng = np.random.default_rng(410928)
    draws = rng.multinomial(120,np.full(120,1./120),2500)
    bounds = np.percentile((draws@per_opening)/129600.,[2.5,97.5])
    return dict(oracle=live.any(0).sum((1,2)).tolist(),all_wrong=(~live.any(0)).sum((1,2)).tolist(),
                disagree=(~agreements).sum((1,2)).tolist(),ties=tie.sum((1,2)).tolist(),models=by_arm,
                four_contrast=[float(per_opening.sum()/129600.),*bounds.tolist()],
                most_influential=cases)


def main() -> None:
    keys = study.audit.check_inputs()
    scores = json.loads(study.OUT.read_bytes())
    assert study.data.digest(study.ARCHIVE)==scores['sources'][study.ARCHIVE.name]
    record = dict(components={p.name:study.data.digest(p)
                  for p in (Path(__file__),study.ARCHIVE,study.OUT,study.audit.OUT)})
    with np.load(study.ARCHIVE,allow_pickle=False) as z:
        for k in keys:
            rows = study.panel.load(k)
            arrays = {field[len(k)+1:]:z[field] for field in z.files if field.startswith(k+'_')}
            record[k] = {name:audit(rows,arrays,sgn,study.panel.STARTS[k])
                         for name,sgn in (('positive',1),('negative',-1))}
            np.testing.assert_allclose(record[k]['positive']['four_contrast'],
                scores[k]['four']['delta']['nonlinear-linear'],atol=1.e-15,rtol=0.)
    if OUT.exists():
        assert record==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as file:
            json.dump(record,file,allow_nan=False,indent=1)
    print({k:record[k]['positive']['oracle'][3:6] for k in keys})


if __name__ == '__main__':
    main()
