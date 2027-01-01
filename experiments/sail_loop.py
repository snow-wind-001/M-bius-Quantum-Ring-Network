"""Qwen3-0.6B closed-loop paid trials and independently executable consolidation."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from experiments.jetty_online import Session, SEEDS, ROOT, digest
from mqr.studies.sail_loop import Transfer, distill, approve, Compact

PLAN = ROOT/'analysis/sail_plan.md'
OUT = ROOT/'analysis/results/sail_loop.json'


class Study(Session):
    @torch.no_grad()
    def consolidate(self, records: list) -> dict:
        # Rerun earlier *inputs* at the final teacher, withholding one window in four.
        m,k,q,_,_ = zip(*(v for stream in self.train for v in stream))
        args = self.inputs(np.stack(m), k, q)
        ids = self.ids.repeat(len(records))
        def run(mode):
            return torch.cat([self.student(self.text, ids[i], *(a[i] for a in args), mode)[0]
                              for i in torch.arange(len(ids),device=self.device).split(256)]).reshape(-1,self.n).T
        teacher = run('live')
        cut = run('cut')
        ok = self.inputs([r['evidence'] for r in records])[0].T != 0
        hold = torch.arange(len(records),device=self.device)%4 == 3
        params = self.student.w
        h = self.student(self.text, ids, *args, 'cut')[1]
        features = (self.text.query[args[2]]*h[:,None]).view(-1,self.n,params.shape[-1]).transpose(0,1)
        w = distill(features,teacher-cut,ok & ~hold)
        compact = Compact(params[:,0].clone(), params[:,1]+w)
        inp = self.text.heading, self.text.value, self.text.query
        closed = compact.predict(*inp, ids, *args).view(-1,self.n).T
        passed = approve(teacher,closed,ok,hold)
        released = compact.release(passed)
        # Run materialized student rows with no reference to the source weights.
        idx = torch.arange(len(released.read),device=self.device).repeat(len(records))
        if len(idx):
            check = released.predict(*inp,idx,*(a[passed.repeat(len(records))] for a in args))
            if not torch.equal(check > 0,closed[passed].T.flatten() > 0):
                raise ArithmeticError('Compaction changed behavior')
            np.savez(ROOT/'.external/sail_compact.npz',gate=released.gate.cpu().numpy(),
                     read=released.read.cpu().numpy(),seed=np.asarray(self.seeds)[passed.cpu().numpy()])
        def misses(z, valid):
            return (((teacher>0)!=(z>0)) & valid).sum(1).tolist()
        data = dict(passed=passed.tolist(),closed_flips=misses(closed,ok),cut_flips=misses(cut,ok),
                    held_flips=misses(closed,ok & hold),change=w.norm(dim=1).tolist(),
                    eligible=ok.sum(1).tolist(),released_bytes=(released.read.numel()*8))
        original = params[:,1].clone()
        try:
            params[:,1].copy_(compact.read)
            data['exams'] = self.exams('cut')
        finally:
            params[:,1].copy_(original)
        return data

    def exams(self, branch: str) -> dict:
        result = {c:self.examine(branch,j,64) for j,c in enumerate('ABNUH')}
        result['rename'] = self.examine(branch,4,64,True)
        return result

    def evaluate(self, mode: str) -> dict:
        self.reset()
        self.opt = Transfer(self.student, 'plain' if mode in ('direct','even') else mode)
        branch = mode if mode in ('direct','even') else 'live'
        rows,curve,old = [],[],[]
        start = perf_counter()
        for j in range(4):
            course = [self.examine(branch,j)['route']]
            for u in range(4):
                for t in range(4):
                    rows.append(self.transact(branch,16*j+4*u+t))
                course.append(self.examine(branch,j)['route'])
            curve.append(course)
            old.append([self.examine(branch,a)['route'] for a in range(j+1)])
            if j<3:
                self.opt.seal()
        result = dict(rows=rows,curve=curve,old=old,effects=self.opt.effects,
                      exams=self.exams(branch),mass=self.student.masses(self.text).tolist())
        if mode=='skill':
            result['cut'] = self.exams('cut')
            result['retire'] = self.consolidate(rows)
        result['seconds'] = perf_counter()-start
        print(mode, result['seconds'], np.mean(result['exams']['H']['hit']),flush=True)
        return result


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    s = Study(SEEDS,'cuda',2)
    out = dict(plan=digest(PLAN.read_bytes()),meta=s.meta,runs={})
    for mode in ('skill','plain','random','direct','even'):
        out['runs'][mode] = s.evaluate(mode)
        out['peak'] = torch.cuda.max_memory_allocated()
        OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
