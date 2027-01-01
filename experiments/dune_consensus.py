"""Fresh exhaustive exposure experiment. Reuse the preceding stream driver in each worker."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from experiments import dune_all as protocol
from mqr.studies.dune_consensus import Consensus

SEEDS = range(28501,28533)
ARMS = ('vote','late_vote','forest','late','separate','vote_table','vote_queue','fixed')
PLAN = protocol.base.ROOT/'analysis/dune_consensus_plan.md'
FILE = protocol.base.OUT/'dune_consensus.json'


def inputs() -> dict:
    paths = (Path(__file__),PLAN,protocol.base.ROOT/'mqr/studies/dune_consensus.py')
    return dict(protocol.inputs(),**{str(p.resolve().relative_to(protocol.base.ROOT)):sha256(p.read_bytes()).hexdigest()
                                     for p in paths})


def run(job: tuple) -> tuple:
    model = protocol.Forest
    students = []
    def create(name):
        s = Consensus(name.removeprefix('late_')) if 'vote' in name else model(name)
        students.append(s)
        return s
    # Each worker has its own module and serves one job at a time.
    start = perf_counter()
    with patch.object(protocol,'Forest',create):
        s,w,a,row = protocol.run(job)
    row['counts'] = dict(students[0].count)
    row['time'] = perf_counter()-start
    return s,w,a,row


def main() -> None:
    old = json.loads(FILE.read_bytes()) if FILE.exists() else None
    h = inputs()
    grid = protocol.base.paper(2818000)
    data = {s:{w:{} for w in protocol.WORLD} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for s,w,a,r in pool.map(run,[(s,w,a) for s in SEEDS for w in protocol.WORLD for a in ARMS]):
            data[s][w][a] = r
            if old:
                assert all(old['rows'][str(s)][w][a][k]==v for k,v in r.items() if k!='time')
            if a==ARMS[-1]:
                assert r['snapshots'][-1]['checks']>0
                row = data[s][w]
                assert row['vote']['digest']==row['vote_queue']['digest']==row['vote_table']['digest']
                if w==protocol.WORLD[-1]:
                    print(s,flush=True)
    assert h==inputs()
    if old:
        assert old['scores']==grid.tolist() and old['inputs']==h
        print('full replay OK')
    else:
        FILE.write_text(json.dumps(dict(inputs=h,scores=grid.tolist(),rows=data),
                                   allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
