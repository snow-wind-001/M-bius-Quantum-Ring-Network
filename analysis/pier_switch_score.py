"""Audit delegated control and measure sustained attainment with censored failures."""
import json
import numpy as np

from experiments import pier_switch as d
from analysis.pier_score import summarize, FRESH, groups

OUT = d.FILE.with_name('pier_switch_events.json')


def main() -> None:
    summarize(d.FILE,d.lock(),d.SEEDS,d.EXAM,d.ARMS)
    stats = {}
    with np.load(d.FILE,allow_pickle=False) as z:
        masks = groups(z['block'])
        for k in ('relay','act','ask'):
            prob = z[k+'_audit'][...,0]
            purchase = z[k+'_moves'][:,FRESH][...,4].astype(bool)
            cold = prob>=1./3.
            stats[k] = {}
            for group in ('whole','one','two','other','two_first','two_rest'):
                idx = masks[group]
                flag = cold[idx]
                paid = purchase[idx]
                stats[k][group] = dict(offers=int(flag.size),cold=int(flag.sum()),
                                       paid=int(paid.sum()),paid_cold=int((flag&paid).sum()),
                                       switched_in=int((flag[:,1:]&~flag[:,:-1]).sum()),
                                       switched_out=int((~flag[:,1:]&flag[:,:-1]).sum()),
                                       initial=int(flag[:,0].sum()),courses=len(flag))
    print(stats['relay'])
    if OUT.exists():
        assert stats==json.loads(OUT.read_text())
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,allow_nan=False,indent=2)


if __name__=='__main__':
    main()
