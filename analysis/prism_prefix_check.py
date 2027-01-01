"""Verify equality of all interactions up to the first admission, including chosen teaching pairs."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from experiments import prism_prefix as e
from analysis.prism_replay import build, panel, init, replay, slices, interval, FRESH


def main() -> None:
    path = e.FILE.with_name('prism_prefix_check.json')
    w,_ = build()
    args = e.c.b.lang.load(),w,panel(330025,1024)@w
    with np.load(e.FILE,allow_pickle=False) as f, ProcessPoolExecutor(
            max_workers=3,initializer=init, initargs=args) as pool:
        assert json.loads(str(f['inputs']))==e.lock()
        p,q = 'break_basepick_', 'break_coldpick_'
        arrays = [f[k] for k in (p+'moves',p+'curve',p+'w',q+'moves',p+'request',q+'request')]
        a,b,c,d,g,h = arrays
        for moves,queries in ((a,g),(d,h)):
            assert np.array_equal(moves[...,4]>0,queries[...,2]>=0)
            assert np.all(queries[moves[...,4]==0]==-1)
        jobs = [(seed,'break',(a[i],b[i],c[i],None,d[i],g[i],h[i])) for i,seed in enumerate(e.SEEDS)]
        runs = list(pool.map(replay,jobs))
        y = np.stack([r[0] for r in runs])
        np.testing.assert_array_equal(y[:,:,0]>0, f[p+'cross'][:,FRESH]>0)
        assert np.all(y[:,:,7][y[:,:,0]==0]==32)
        output = dict(hash=sha256(e.FILE.read_bytes()).hexdigest(),max_error=max(r[1] for r in runs),
                      purchases=int(y[:,:,6].sum()),changed=int(((a[...,4]>0)&
                          (a[...,:2]!=g[...,:2]).any(-1)).sum()),shared=int(y[:,:,7].sum()))
        for name,mask in slices(e.SEEDS,'break').items():
            vals = y[mask]
            output[name] = dict(count=len(vals),entered=int(vals[:,0].sum()),same=int((vals[:,7]==32).sum()),
                                mean=float(vals[:,7].mean()),end=int(vals[:,2].sum()))
        print(output)
    if path.exists():
        assert output==json.loads(path.read_text())
    else:
        path.write_text(json.dumps(output,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
