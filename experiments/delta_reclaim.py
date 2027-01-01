"""E20. At eight-lesson boundaries, verify ring-off behavior before releasing proposals."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
import json

import numpy as np

from experiments.delta_confirm import OUT as CONFIRM
from experiments.delta_discover import DATA, ROOT, digest, run
from experiments.shore_retire import graduate
from mqr.studies.delta_agent import new_task
from mqr.studies.delta_discover import Transient
from mqr.studies.shore_agent import Student

PLAN = ROOT/'analysis/delta_reclaim_plan.md'
OUT = DATA/'delta_reclaim.json'


class Compact(Transient):
    """Only immutable completed proposals are reclaimable. The live readout stays trainable."""

    def __init__(self, source: dict, k: int = 12):
        super().__init__(source,k)
        self.indices = {}
        self.serving = None
        self.audit = []

    def recover(self, word: str):
        """Rebuild proposals with original snapshot and exact de-duplication order."""
        original = self.book[word]
        selection = self.indices[word]
        snapshot = [(self.labels[i],self.library[i].astype(int)) for i in selection]
        result = new_task(snapshot,2,'guard')
        result.wins,result.receipts,result.visits = original.wins,original.receipts,original.visits
        return result

    def release(self) -> None:
        if self.pending is not None or not self.committed or self.committed!=len(self.book):
            raise ValueError('Need a committed lesson')
        # Verification uses the same offer rule but allows counterfactual visits to old words.
        view = Student()
        view.names,view.weights,view.book = self.names,self.weights,self.book
        offline,checked = graduate(view)
        before = sum(v.maps.nbytes for v in self.book.values())
        compact = {}
        for w,old in self.book.items():
            trial = self.recover(w)
            if len(old.maps) and (not np.array_equal(trial.maps,old.maps) or trial.source!=old.source):
                raise ArithmeticError('Failed to recover proposals')
            if not np.allclose(trial.posterior()[0],self.read(w),rtol=0,atol=1.e-8):
                raise ArithmeticError('Recovered probabilities changed')
            rest = copy(old)
            rest.maps,rest.source = np.empty((0,8),dtype=np.uint8),[]
            compact[w] = rest
        blob = offline.pack()
        audit = dict(n=self.committed,checked=checked,bytes=len(blob),released=before,
                     indices=sum(i.nbytes for i in self.indices.values()),sha256=sha256(blob).hexdigest())
        self.book,self.serving = compact,offline
        self.audit.append(audit)

    def remember(self, word: str) -> None:
        before = np.asarray(self.ranking,dtype=np.int32)
        super().remember(word)
        self.indices[word] = before
        if self.committed%8==0:
            self.release()


def verify(job: tuple) -> tuple:
    seed,record = job
    models = []

    def create(source):
        p = Compact(source)
        models.append(p)
        return p

    _,now = run(seed,record['source'],create)
    result = {}
    for d,p in zip(('reuse','fresh'),models,strict=True):
        for a,v in now[d].items():
            old = record['live'][d][a]
            if v['paid']!=old['paid']:
                raise ArithmeticError('Changed bill')
            for x,y in zip(v['rows'],old['rows'],strict=True):
                if any(x[k]!=y[k] for k in y if k not in ('ms','extra_ms')):
                    raise ArithmeticError('Changed trajectory')
        if len(p.audit)!=3 or any(t.maps.size for t in p.book.values()):
            raise ArithmeticError('Incomplete retirement')
        result[d] = dict(audit=p.audit,before=record['live'][d]['search']['size'],
                         after=sum(p.payload().values())+p.audit[-1]['indices']+p.audit[-1]['bytes'])
    print(seed,flush=True)
    return seed,result


def main() -> None:
    old = json.loads(CONFIRM.read_text())
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = dict(pool.map(verify,[(int(k),v) for k,v in old['rows'].items()]))
    stats = {}
    for domain in ('reuse','fresh'):
        d = [r[domain] for r in rows.values()]
        stats[domain] = dict(before=np.mean([p['before'] for p in d]),after=np.mean([p['after'] for p in d]),
                             checked=sum(a['checked'] for p in d for a in p['audit']),
                             policy=np.mean([p['audit'][-1]['bytes'] for p in d]))
    data = dict(plan=digest(PLAN),source=digest(CONFIRM),summary=stats,rows=rows)
    OUT.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
