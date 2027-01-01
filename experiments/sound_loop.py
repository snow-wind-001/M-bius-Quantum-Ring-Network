"""E18. Learn online whether Qwen3 writeback improves the paid student."""
from __future__ import annotations

from copy import copy
import json
from math import log
from time import perf_counter

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.jetty_online import Session, SEEDS, ROOT, digest
from experiments.jetty_stream import HEADERS, MAPPING, QUESTIONS
from mqr.studies.jetty_loop import Text
from mqr.studies.sail_loop import Transfer
from mqr.studies.sound_loop import Gated, contrast

PLAN = ROOT/'analysis/sound_loop_plan.md'
OUT = ROOT/'analysis/results/sound_loop.json'
EXTRA = ('My pick is {} rather than {}.', 'Discard {}. Retain {}.',
         'I prefer {} over {}.', 'Leave {} out and go with {}.')
# Keep the usual blue-first presentation even in discard-first questions.
ADDED = tuple(s.format(a,b) for s in EXTRA for a,b in [('blue','red'),('red','blue')])
MODES = ('adaptive','direct','fixed','raw','plain','even')


class Stream(Session):
    @torch.no_grad()
    def configure(self, model, tokenizer):
        self.original = Text.encode(model,tokenizer,HEADERS,MAPPING,QUESTIONS+ADDED)
        self.centered = copy(self.original)
        self.centered.query = contrast(self.original.part.ref[:len(QUESTIONS+ADDED)])
        self.text = self.centered

    @torch.no_grad()
    def test_extra(self, branch: str, index: int, rename: bool) -> dict:
        # Only the evaluator uses the meaning of reversed templates. Score the
        # action for its correct route using the same layout as the intervention.
        if index%2==0:
            return self.examine(branch,index+5,64,rename)
        old = self.panels[64]
        mail,sender,tone,answer,layout = old
        try:
            self.panels[64] = mail,sender,tone,1-answer,layout
            return self.examine(branch,index+5,64,rename)
        finally:
            self.panels[64] = old

    def exams(self, branch: str) -> dict:
        return dict(A=self.examine(branch,0,64),H=self.examine(branch,4,64),
                    rename=self.examine(branch,4,64,True),
                    extra=[self.test_extra(branch,i,False) for i in range(4)],
                    both=[self.test_extra(branch,i,True) for i in range(4)])

    def evaluate(self, mode: str) -> dict:
        start = perf_counter()
        adaptive = mode in ('adaptive','even','plain')
        self.text = self.original if mode=='raw' else self.centered
        self.student = Gated(list(self.seeds),self.text.heading.size(1),adaptive).to(self.device)
        self.opt = Transfer(self.student,'plain' if mode=='plain' else 'skill')
        branch = mode if mode in ('direct','even') else 'live'
        curve,rows,old = [],[],[]
        for j in range(4):
            course = [self.examine(branch,j)['route']]
            for u in range(4):
                for t in range(4):
                    row = self.transact(branch,16*j+4*u+t)
                    if adaptive:
                        bit = self.inputs(row['evidence'])[0]
                        row['losses'] = self.student.settle(bit).tolist()
                        row['weight_after'] = self.student.odds.sigmoid().tolist()
                    rows.append(row)
                course.append(self.examine(branch,j)['route'])
            curve.append(course)
            old.append([self.examine(branch,a)['route'] for a in range(j+1)])
            if j<3:
                self.opt.seal()
        trained = perf_counter()-start
        out = dict(curve=curve,rows=rows,old=old,exams=self.exams(branch),
                   seconds=trained,effects=self.opt.effects)
        if adaptive:
            costs = np.array([r['losses'] for r in rows]).sum(0)
            regret = costs[:,2]-costs[:,:2].min(1)
            if regret.max()>log(2)+1.e-5:
                raise ArithmeticError('Prequential mixture bound failed')
            out['regret'] = regret.tolist()
        if mode=='adaptive':
            out['cut'] = self.exams('cut')
            out['force'] = self.exams('force')
        print(mode,round(trained,2),score(out['exams'])['extra'].mean(),flush=True)
        return out


def score(exam: dict) -> dict:
    return {k:np.mean([r['hit'] for r in v],0) if isinstance(v,list) else np.array(v['hit'])
            for k,v in exam.items()}


def summary(runs: dict) -> dict:
    scores = {k:score(r['exams']) for k,r in runs.items()}
    out = {}
    for k,r in runs.items():
        passed = np.array(r['curve'])>=.80
        time = np.where(passed.any(1),passed.argmax(1)*4,17)[1:]
        drop = np.mean([np.max([np.subtract(r['old'][j][j],v[j]) for v in r['old'][j:]],0)
                        for j in range(3)],0)
        scores[k].update(old_drop=drop,n80=time.mean(0))
        steps = np.array([row['step'] for row in r['rows']])
        out[k] = dict(missed=int((time==17).sum()),mean_step=steps.mean(),moved=int((steps>0).sum()))
    for k in ('cut','force'):
        scores[k] = score(runs['adaptive'][k])
        out[k] = {}
    for k,v in scores.items():
        out[k]['mean'] = {s:t.mean() for s,t in v.items()}
        out[k]['adaptive_minus'] = {s:paired(scores['adaptive'][s]-t) for s,t in v.items()}
    return out


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    s = Stream(SEEDS,'cuda',2)
    runs = {k:s.evaluate(k) for k in MODES}
    out = dict(plan=digest(PLAN.read_bytes()),meta=s.meta,runs=runs,summary=summary(runs),
               peak=torch.cuda.max_memory_allocated())
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
