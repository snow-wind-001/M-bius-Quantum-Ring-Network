"""Numerical extent of the distance guarantee, and cases where direction alignment decreases."""
import json
import numpy as np

from analysis.pier_score import summarize
from experiments import pier_fold as b
from analysis.loom_score import interval

OUT = b.FILE.with_name('pier_geometry.json')


def metrics(x: np.ndarray, counts: np.ndarray) -> dict:
    """Rows aggregate only real purchases. Intervals use one mean per person."""
    valid = np.isfinite(x[...,0])
    np.testing.assert_array_equal(valid.sum(-1),counts)
    assert np.isfinite(x[valid]).all() and np.isnan(x[~valid]).all()
    v = x[valid]
    means = np.array([person[mask].mean(0) for person,mask in zip(x,valid,strict=True)])
    return dict(payments=len(v),before=float(v[:,0].mean()),after=float(v[:,1].mean()),
                operations=int(v[:,2].sum()),maximum_square_norm_change=float(v[:,4].max()),
                quantized_changes=int((v[:,5]>1.e-10).sum()),
                distance_decreases=int((v[:,6]>1.e-10).sum()),
                distance_increases=int((v[:,6]<-1.e-10).sum()),distance_gain=interval(means[:,6]),
                cosine_improves=int((v[:,7]>1.e-10).sum()),cosine_drops=int((v[:,7]<-1.e-10).sum()),
                cosine_gain=interval(means[:,7]))


def main() -> None:
    summarize(b.FILE,b.lock(),b.SEEDS,b.EXAM,b.ARMS)
    stats = {}
    with np.load(b.FILE,allow_pickle=False) as z:
        for arm in ('fold','project','center','cold_fold'):
            r = metrics(z[arm+'_geometry'],z[arm+'_rows'][...,0])
            assert r['distance_increases']==0
            if arm!='project':
                assert r['maximum_square_norm_change']<1.e-11
            stats[arm] = r
    if OUT.exists():
        assert stats==json.loads(OUT.read_text())
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
