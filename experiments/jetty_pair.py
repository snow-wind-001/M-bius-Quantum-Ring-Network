"""E15 follow-up. Paired semantic probe, real reinjection, and paid local correction."""
from __future__ import annotations

import argparse
from time import perf_counter
import json

import numpy as np
import torch

from experiments.bridge_minicpm import token_pair
from experiments.jetty_online import ROOT, SEEDS, DATA, Session, Online, Text, digest
from experiments.jetty_stream import HEADERS, MAPPING, QUESTIONS, panels
from mqr.studies.jetty_pair import opposite, Check, Paired, SecondPulse

PLAN = ROOT/'analysis/jetty_pair_plan.md'
UNSEEN = ('Take {a} over {b}.', 'Pass over {b} in favor of {a}.',
          'Please retain {a} and discard {b}.', 'Discard {b} but retain {a}.',
          'Do not discard {a} and do not retain {b}.',
          'Do not retain {b} and do not discard {a}.',
          'Use {a} rather than {b}.', 'Instead of {b}, use {a}.')
STRINGS = QUESTIONS+tuple(t.format(a=a,b=b) for t in UNSEEN
                         for a,b in [('blue','red'),('red','blue')])
MODES = ('double','single','simple','bypass','relay')


class Study(Session):
    extra = True

    def configure(self, model, tokenizer):
        self.text = Text.encode(model,tokenizer,HEADERS,MAPPING,STRINGS)
        self.swap, = self.inputs([STRINGS.index(opposite(s)) for s in STRINGS])
        prompt = 'Select one side. A means left and B means right. Answer:'
        forms, ids = token_pair(tokenizer,[prompt])
        self.decoder = SecondPulse(model,tokenizer,prompt,ids.tolist())
        self.meta['native'] = dict(tokens=forms,ids=ids.tolist(),relative=self.decoder.relative,
                                   cap=float(self.decoder.cap),derivative=float(self.decoder.rate))
        self.new_panel = tuple(np.stack(a) for a in zip(*(panels(s+159000,64) for s in self.seeds)))
        self.replay = {}

    def reset(self):
        self.student = Paired(list(self.seeds),self.text.heading.shape[-1],self.swap,self.decoder)
        self.student.to(self.device)
        self.opt = Online(self.student)
        self.snapshots = [self.snapshot()]

    def snapshot(self) -> dict:
        return {k:v.detach().clone() for k,v in self.student.state_dict().items()}

    def transact(self, mode, t):
        data = super().transact(mode,t)
        if (t+1)%16==0:
            self.snapshots.append(self.snapshot())
        return data

    @torch.no_grad()
    def transfer(self, mode: str, j: int) -> dict:
        """Predictions fixed during local comparison. No new verdict changes the ancestor."""
        mail,k,q,_,trials = zip(*(item for group in self.new[8*j:8*j+8] for item in group))
        m,u,v = self.inputs(np.stack(mail),k,q)
        if mode=='first':
            # Non-neural: teacher-independent lexical rule, trust 'Official record.'
            index = ((m[:,:,0]==u[:,None]) & (m[:,:,1]==0)).long().argmax(1)
            first = torch.tensor([int(s.index('red')<s.index('blue')) for s in STRINGS],device=self.device)
            pred = (m[torch.arange(len(m),device=self.device),index,2]^first[v]).cpu().numpy()
            hit = float(first[10+2*j]==0)
            zero = np.full(self.n,hit)
            _,_,_,answers,layout = self.new_panel
            pos = np.arange(self.n)[:,None]
            actions = self.new_test[pos,layout,0,answers^(1-int(hit))]
            exact = self.new_test[pos,layout,1,answers]
            scores = (actions==exact).mean((1,2))
        else:
            pred = (self.student(self.text,self.ids.repeat(8),m,u,v,mode)[0]>0).long().cpu().numpy()
            score = self.examine(mode,j+5,64)
            zero = np.array(score['route'])
            scores = np.array(score['hit'])
        # Count the actual action hit rate if the final route is reversed.
        if mode=='first':
            other = (self.new_test[pos,layout,0,answers^int(hit)]==exact).mean((1,2))
        else:
            layout,answers = self.new_panel[-1],self.new_panel[-2]
            pos = np.arange(self.n)[:,None]
            p = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(d),dtype=np.uint8))
                          for d in score['decisions']])
            other = (self.new_test[pos,layout,0,p^1]==self.new_test[pos,layout,1,answers]).mean((1,2))
        scenarios = {}
        for symmetric in (False, True):
            rows = []
            for i in range(self.n):
                c = Check(symmetric)
                history = []
                for n in range(8):
                    index = i+n*self.n
                    base = int(pred[index])
                    pick = base ^ int(c.validating)
                    # Same simulator, layout and action imply exactly the same receipt.
                    # Cache only executed trials. Each arm is charged separately.
                    key = (j,index,pick)
                    if key not in self.replay:
                        self.replay[key] = trials[index].submit(pick)
                    evidence, verdict, _ = self.replay[key]
                    c.settle(evidence*(2*base-1))
                    history.append([base,pick,int(verdict),int(evidence)])
                    if c.choice is not None:
                        break
                flip = c.choice==1
                rows.append(dict(paid=c.paid,choice=c.choice,receipts=history,
                                 route=1-zero[i] if flip else zero[i],
                                 hit=other[i] if flip else scores[i]))
            scenarios['balanced' if symmetric else 'review'] = rows
        return dict(zero=zero.tolist(),initial=scores.tolist(),**scenarios)

    def paired(self, mode: str, smoke: bool) -> dict:
        data = self.run(mode,smoke)
        cut = {'double':'sever','single':'cut'}.get(mode)
        if cut:
            data['exams'][cut] = {key:self.examine(cut,stage,length) for key,stage,length in
                                 [('H64',4,64),('A64',0,64)]}
        old_test, old_panel = self.test, self.panels[64]
        self.test, self.panels[64] = self.new_test, self.new_panel
        data['transfer'] = []
        if mode in ('double','simple','single'):
            for state in self.snapshots:
                self.student.load_state_dict(state)
                data['transfer'].append([self.transfer(mode,j) for j in range(8)])
        if mode=='simple':
            data['first'] = [self.transfer('first',j) for j in range(8)]
        self.test, self.panels[64] = old_test, old_panel
        return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    torch.manual_seed(15)
    torch.set_num_threads(1)
    start = perf_counter()
    s = Study(SEEDS[:2] if args.smoke else SEEDS,'cuda',args.workers)
    runs = {k:s.paired(k,args.smoke) for k in MODES}
    out = dict(plan=digest(PLAN.read_bytes()),meta=s.meta,runs=runs,
               peak=torch.cuda.max_memory_allocated(),wall_s=perf_counter()-start,
               unique_transactions=len(s.replay))
    path = DATA/'jetty_pair_smoke.json' if args.smoke else ROOT/'analysis/results/jetty_pair.json'
    path.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
