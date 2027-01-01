"""C and D receipt audits. Verify all selected pairs, verdicts and independent exam trajectories."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import numpy as np

from analysis.prism_replay import build, init, panel, replay, slices, interval
from experiments import prism_query as c, prism_floor as d
from mqr.studies.tidal_words import OUT


def audit(module, primary: str, exam: int, worlds: tuple) -> None:
    path = module.FILE
    dest = OUT/(path.stem+'_check.json')
    matrix,_ = build()
    x = panel(exam,1024)@matrix
    output = dict(hash=sha256(path.read_bytes()).hexdigest())
    with np.load(path,allow_pickle=False) as f, ProcessPoolExecutor(
            max_workers=3, initializer=init, initargs=(c.b.lang.load(),matrix,x)) as pool:
        assert json.loads(str(f['inputs'])) == module.lock()
        for world in worlds:
            a = world+'_'+primary+'_'
            moves,curve,w,requests = [f[a+k] for k in ('moves','curve','w','request')]
            paid = moves[...,4].astype(bool)
            assert np.all(requests[~paid]==-1) and np.all(requests[paid]>=0)
            changed = paid & (moves[...,:2]!=requests[...,:2]).any(-1)
            trained = int(np.sum(np.minimum(12,paid.sum((2,3)))))
            block = dict(bought=int(paid.sum()),changed=int(changed.sum()),designed=trained,
                         positions=int(paid.size),games=int(paid.size//16))
            floor = []
            if primary=='floor':
                floor = [f[a+'floor']]
                control,original,fraction = np.moveaxis(floor[0],-1,0)
                mask = fraction>=0.
                assert (control>=0).sum()==trained and fraction[mask].min()>=.90
                block.update(affected=int((control!=original).sum()),limited=int(mask.sum()),
                             retained=float(fraction[mask].min()))
            jobs = [(seed,world,[moves[i],curve[i],w[i],None,None,requests[i]]+[v[i] for v in floor])
                    for i,seed in enumerate(module.SEEDS)]
            runs = list(pool.map(replay,jobs))
            y = np.stack([r[0] for r in runs])
            block['max_error'] = max(r[1] for r in runs)
            assert int(y[:,:,6].sum())==block['bought']
            for part,mask in slices(module.SEEDS,world).items():
                block[part] = {k:interval((mask*y[:,:,i]).sum(1)/mask.sum(1)) for i,k in enumerate(
                    ('ever','dropped','end','actions','different','first','fee'))}
            output[world] = block
            print(primary,world,{k:v for k,v in block.items() if not isinstance(v,dict)},flush=True)
    if dest.exists():
        assert output==json.loads(dest.read_text())
    else:
        dest.write_text(json.dumps(output,allow_nan=False)+'\n')


if __name__=='__main__':
    audit(c,'active',330023,c.WORLDS)
    audit(d,'floor',330024,('break',))
