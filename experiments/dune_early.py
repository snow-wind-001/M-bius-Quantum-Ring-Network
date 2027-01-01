"""Last E28 cohort. Keep decisions reversible until actual verification."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from experiments import dune_consensus as parent
from mqr.studies.dune_consensus import Consensus
from mqr.studies.dune_early import Early

protocol = parent.protocol
SEEDS = range(28601,28633)
ARMS = ('early','late_early','forest','vote','half','separate','early_queue','early_table')
PLAN = protocol.base.ROOT/'analysis/dune_early_plan.md'
FILE = protocol.base.OUT/'dune_early.json'


def inputs() -> dict:
    paths = (Path(__file__),PLAN,protocol.base.ROOT/'mqr/studies/dune_early.py')
    return dict(parent.inputs(),**{str(p.resolve().relative_to(protocol.base.ROOT)):sha256(p.read_bytes()).hexdigest()
                                     for p in paths})


def run(job: tuple) -> tuple:
    model = protocol.Forest
    students, first = [], []
    def create(name):
        if name in ('forest','separate'):
            s = model(name)
        elif name=='vote':
            s = Consensus()
        else:
            s = Early(name.removeprefix('late_'))
        students.append(s)
        play = s.offer
        def capture(pair):
            a,pay = play(pair)
            if s.turn==1:
                first.append(0)
            if pay and not first[-1]:
                first[-1] = s.turn
            return a,pay
        s.offer = capture
        return s
    start = perf_counter()
    with patch.object(protocol,'Forest',create):
        s,w,a,row = protocol.run(job)
    row['counts'] = dict(students[0].count)
    row['time'] = perf_counter()-start
    for r,k in zip(row['ledger'],first,strict=True):
        r['first_query'] = k
        assert bool(k)==bool(r['paid'])
    return s,w,a,row


def main() -> None:
    old = json.loads(FILE.read_text()) if FILE.exists() else None
    h = inputs()
    grid = protocol.base.paper(2822000)
    data = {s:{} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,w,a,r in pool.map(run,[(s,'dispersed',a) for s in SEEDS for a in ARMS]):
            data[s][a] = r
            if old:
                assert all(old['rows'][str(s)][a][k]==v for k,v in r.items() if k!='time')
            if a==ARMS[-1]:
                row = data[s]
                assert row['early']['digest']==row['early_queue']['digest']==row['early_table']['digest']
                print(s,flush=True)
    assert inputs()==h
    if old:
        assert old['scores']==grid.tolist() and old['inputs']==h
        print('full replay OK')
    else:
        FILE.write_text(json.dumps(dict(inputs=h,scores=grid.tolist(),rows=data),
                                   allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
