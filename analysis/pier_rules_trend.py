"""Post-hoc classroom trends, without treating repeated lessons as independent teachers."""
import json
import numpy as np

from analysis.pier_rules_score import OUT,interval


def main() -> None:
    rows = json.loads(OUT.read_text())['rows']
    host,paid,wrong,hits = (np.array([[c[k] for c in p] for p in rows])
                            for k in ('host','paid','missed','hits'))
    assert hits.shape==(16,12,3)
    diff = (hits[:,:,0]-hits[:,:,1])/32.
    costs = 2*(1-2*host)*(paid-16)
    result = dict(totals=hits.sum((0,1)).tolist(),mistakes=wrong.sum(0).tolist())
    for y,name in [(diff,'advantage'),(costs,'cost')]:
        first = y[:,:4].mean(1)
        clean = (1-wrong[:,8:]).astype(bool)
        assert clean.sum(1).min()>0
        end = (y[:,8:]*clean).sum(1)/clean.sum(1)
        result[name] = dict(last_first=interval(y[:,8:].mean(1)-first),
                            correct_address_only=interval(end-first))
    dest = OUT.with_name('pier_rules_trend.json')
    if dest.exists():
        assert json.loads(dest.read_text())==result
    else:
        with dest.open('x') as f:
            json.dump(result,f,indent=2)
    print(result)


if __name__=='__main__':
    main()
