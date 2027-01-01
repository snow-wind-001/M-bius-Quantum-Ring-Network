"""Re-test the already implemented cold-only question selector on independent paired streams."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from experiments import prism_query as c, loom_study as a
from mqr.studies.tidal_words import OUT

SEEDS = tuple(range(33501,33565))
MODES = ('basepick','coldpick','active','eager','share')
FILE = OUT/'prism_prefix.npz'


def lock() -> dict:
    return {**c.lock(),**c.b.base.inputs(__file__,'analysis/prism_prefix_plan.md')}


def run(seed: int) -> dict:
    tasks = c.b.schedule(seed,'break')
    record = {}
    for mode in MODES:
        tic = perf_counter()
        s = c.student(a.FEATURE['semantic'],mode)
        out = dict(moves=np.empty((42,2,16,6),np.uint8),request=np.full((42,2,16,3),-1,np.int8),
                   w=np.empty((42,12)),curve=np.full((42,33),-1,np.int16),turns=np.zeros((42,32)),
                   gate=np.zeros((42,2)),elapsed=np.zeros(3),cross=np.zeros(42,dtype=np.int16))
        seen = {}
        for j,task in enumerate(tasks):
            start = getattr(s,'admissions',0)
            c.lesson(seed,j,task,s,mode,out,out['elapsed'])
            key,_,old = task
            if old:
                np.testing.assert_array_equal(s.w,seen[key])
            else:
                seen[key] = s.w.copy()
            out['cross'][j] = getattr(s,'admissions',0)-start
            assert all(np.array_equal(s.saved[k],w) for k,w in seen.items() if k!=key)
        assert s.paid==out['moves'][:,:,:,4].sum()==(out['request'][:,:,:,2]>=0).sum()
        out['elapsed'][2] = perf_counter()-tic
        record.update({'break_'+mode+'_'+k:v for k,v in out.items()})
    return record


def main() -> None:
    start = perf_counter()
    W,_ = a.build()
    args = dict(semantic=c.b.lang.load()),W,a.panel(330025,1024)@W
    rows = []
    with ProcessPoolExecutor(max_workers=4,initializer=a.init,initargs=args) as workers:
        for j,row in enumerate(workers.map(run,SEEDS)):
            rows.append(row)
            if j%8==7:
                print(j+1,round(perf_counter()-start,2),flush=True)
    arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays.update(seeds=SEEDS,modes=MODES,worlds=('break',),inputs=json.dumps(lock(),sort_keys=True),
                  exam=330025)
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as old:
            assert set(old)==set(arrays)
            for k,v in arrays.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(old[k],v)
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f,**arrays)


if __name__=='__main__':
    main()
