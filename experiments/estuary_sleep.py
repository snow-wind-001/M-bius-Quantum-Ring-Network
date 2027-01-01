"""Compile only stopped, credited lessons after a complete ring-off action check."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json

import numpy as np

from experiments.estuary_confirm import OUT as SOURCE, SEEDS
from experiments.estuary_study import DATA, ROOT, digest, sequence, setup
from mqr.studies.estuary_agent import Diagnostic, Delay, Request, masks

PLAN = ROOT/'analysis/estuary_sleep_plan.md'
OUT = DATA/'estuary_sleep.json'
VOTES = (np.arange(256)[:,None]>>np.arange(8))&1


def table(signed: np.ndarray) -> bytes:
    """All action bits for an unchanging primary sentence. Stored by row, then vote."""
    score = (.5+.5*signed@(2.*VOTES.T-1.)).round(10)
    return np.packbits(score>.5,bitorder='little').tobytes()


def compile_policy(reference: np.ndarray, learned: np.ndarray) -> bytes:
    if not np.allclose(reference,learned,atol=1.e-8,rtol=0):
        raise ArithmeticError('Posterior response mismatch')
    outcome = table(learned)
    if table(reference)!=outcome:
        raise ArithmeticError('Unstable policy on a ballot')
    return outcome


class Retired(Diagnostic):
    """One-sided compilation. No ordinary feedback is bought after a lesson stops."""
    def __init__(self, mode: str = 'joint', **kwargs):
        self.policy = {}
        self.checks = self.offers = self.failed = self.freed = self.epoch = 0
        super().__init__(mode,**kwargs)

    def activate(self, *args) -> None:
        previous = self.active
        super().activate(*args)
        if self.active!=previous:
            epoch = len(self.sealed)//8
            if self.epoch<epoch:
                self.release()
                self.epoch = epoch
            if self.active in self.policy:
                if not self.done or self.policy[self.active]!=table(self.response()):
                    raise ArithmeticError('Frozen behavior changed on wake')
                self.delay = Delay(8,True)

    def clear_board(self) -> None:
        super().clear_board()
        if self.active in self.policy:
            self.delay = Delay(8,True)

    def release(self) -> None:
        if self.pending is not None:
            raise ValueError('Unsettled')
        b = self.bank
        for block in b.blocks:
            w = block.matrix
            if w is None:
                w,_ = b._fit(block.keys,b.references(block.names))
            for key,name in zip(block.keys,block.names,strict=True):
                if name not in self.sealed or name==self.active:
                    continue
                t = b.stats[name]
                saving = t.maps.nbytes+t.prior.nbytes+t.state.paths.nbytes
                if saving<=256 or name in self.policy or t.state.risk>.08:
                    continue
                try:
                    value = compile_policy((w@key).reshape(8,8),t.state.signed)
                except ArithmeticError:
                    self.failed += 1
                    continue
                v = copy(t)
                v.state = copy(t.state)
                v.maps,v.source,v.prior,v.state.paths = np.empty((0,8),np.uint8),[],np.empty(0),np.empty(0)
                self.policy[name],b.stats[name] = value,v
                self.checks += 2048
                self.freed += saving

    def ask(self, index: int, points: list[int], *, teach: bool) -> Request:
        if self.active not in self.policy:
            return super().ask(index,points,teach=teach)
        if teach or not self.done or self.pending is not None or len(points)!=2:
            raise ValueError('Frozen lesson')
        _,votes = masks(self.delay.rows,points)
        code = int(np.packbits(votes.astype(bool),bitorder='little')[0])
        value = self.policy[self.active]
        c = (value[index*32+code//8]>>(code%8))&1
        d = Request(index,tuple(points),c,False,'test')
        self.pending = d,votes[0].astype(bool)
        self.offers += 1
        return d


def work(job: tuple) -> tuple:
    seed,expected = job
    args = setup(seed)
    out = {}
    for a in ('joint','cold'):
        p = Retired()
        r = sequence(seed,a,*args,factory=lambda *x,**kw:p)
        old = expected[a]
        for x,y in zip(r['lessons'],old['lessons'],strict=True):
            if any(v!=y[k] for k,v in x.items() if k!='ms' and not (k=='transfer' and x['role']=='return')):
                raise AssertionError('Deployment changed')
        if old['paid']!=r['paid']:
            raise ArithmeticError('Billing changed')
        before = sum(old['payload'].values())
        after = sum(r['payload'].values())+sum(map(len,p.policy.values()))
        if before-after!=p.freed-len(p.policy)*256:
            raise ArithmeticError('Size mismatch')
        out[a] = dict(before=before,after=after,checked=p.checks,abstain=p.failed,active=p.offers,
                      retired=len(p.policy),paid=p.paid)
    print(seed,flush=True)
    return seed,out


def main() -> None:
    records = json.loads(SOURCE.read_text())['rows']
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(work,[(i,records[str(i)]) for i in SEEDS[:16]]))
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),archive=digest(SOURCE),rows=rows),indent=1)+'\n')


if __name__=='__main__':
    main()
