"""Re-pool E43 paired exam contrasts as integer totals before interpolation."""
from __future__ import annotations

import numpy as np

from analysis.estuary38_stats import SEED


def interval(values: np.ndarray, denominator: int) -> list:
    """Observed integer value and 2,500 resamples. Quantile indices 62.475 and 2436.525."""
    assert values.shape==(2501,) and values.dtype.kind=='i'
    x = np.sort(values[1:])
    return [int(values[0])/denominator,
            int(21*x[62]+19*x[63])/(40*denominator),
            int(19*x[2436]+21*x[2437])/(40*denominator)]


def totals(row: dict, students: np.ndarray, openings: np.ndarray) -> dict:
    """Keep integer units until the final division, including all failed lessons."""
    def pooled(values, w):
        # The largest exact integer here is 43,200, far below 2**53.
        counts = w@values.reshape(-1,120).T
        assert np.all(counts==np.rint(counts))
        return counts.astype(np.int64).reshape(len(w),18,9,-1)
    assert np.all(row['paid']<=8)
    assert np.all(row['hits'][:,:,8:]==row['hits'][:,:,8:9])
    hit = row['hits'][:,:,:9].astype(float)
    old = row['old'].astype(float)
    out = dict(cost=students@row['paid'].astype(np.int64))
    pieces = []
    for i in range(0,len(students),64):
        w = openings[i:i+64]
        p = students[i:i+64,:,None]
        now = pooled(hit,w)
        over = now>=34560
        assert not np.any(over[:,:,:,0])
        stable = np.where(over[:,:,:,-1],((~over)*np.arange(1,10)).max(-1),17)
        past = pooled(old,w)
        drop = np.stack([now[:,:,j,-1]-past[:,:,j:,j].min(2) for j in range(8)],axis=2)
        def combine(v):
            return (p*v).sum(1)
        pieces.append(dict(stable=combine(stable),held=combine(over[:,:,:,-1]),
                           end=combine(now[:,:,:,-1]),worst=combine(drop)))
    out.update({k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]})
    return out


def verify(data: dict, names: tuple, stats: dict) -> None:
    """Independently check subject/opening and low-start intervals of actual arms."""
    rng = np.random.default_rng(SEED)
    def weights(n):
        return np.vstack([np.ones(n,np.int64),rng.multinomial(n,np.full(n,1./n),2500)])
    users,boards = weights(18),weights(120).astype(float)
    bank = totals(data['bank'],users,boards)
    for m in names:
        control = totals(data[m],users,boards)
        for k,v in bank.items():
            diff = v-control[k]
            for stage,sl in [('middle',slice(3,6)),('late',slice(6,None)),('all',slice(None))]:
                matrix = diff[:,sl]
                denom = 18*matrix.shape[1]*(43200 if k in ('end','worst') else 1)
                exact = interval(matrix.sum(1),denom)
                existing = stats['difference'][m][stage][k]
                np.testing.assert_allclose(existing,exact,rtol=0.,atol=1.e-12)
                stats['difference'][m][stage][k] = exact
                if k=='stable':
                    low = stats['common_low'][m][stage]
                    assert low['n']==18*matrix.shape[1]
                    np.testing.assert_allclose(low['difference'][k],exact,rtol=0.,atol=1.e-12)
                    low['difference'][k] = exact
            if k=='cost':
                trend = interval(diff[:,6:].sum(1)-diff[:,:3].sum(1),54)
                total = interval(diff.sum(1),18)
                np.testing.assert_allclose(stats['difference'][m]['late_minus_early']['cost'],trend,
                                           rtol=0.,atol=1.e-12)
                np.testing.assert_allclose(stats['cumulative'][m][-1],total,rtol=0.,atol=1.e-12)
                stats['difference'][m]['late_minus_early']['cost'] = trend
                stats['cumulative'][m][-1] = total
