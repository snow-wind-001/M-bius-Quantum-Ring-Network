"""Balanced role interventions in a causal Qwen3-MQR feedback loop."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.jetty_online import ROOT, SEEDS, Session, digest
from experiments.jetty_stream import HEADERS, MAPPING
from experiments.relay_consolidate import chat
from mqr.studies.delta_loop import Coupled, Interface
from mqr.studies.jetty_loop import Text
from mqr.studies.sail_loop import Transfer
from mqr.studies.sound_loop import Gated, contrast

PLAN = ROOT/'analysis/delta_loop_plan.md'
OUT = ROOT/'analysis/results/delta_loop.json'


def phrases() -> list[str]:
    """Public instruction texts only. No roles or assignments enter the text encoder."""
    words = [s.split('. ',1)[1] for s in PLAN.read_text().splitlines() if s.partition('.')[0].isdigit()]
    if len(words)!=20 or any(w.count('{}')!=2 for w in words):
        raise ValueError('Plan changed')
    return words+['Discard {}. Retain {}.']


def balanced(train: list, seeds: tuple) -> tuple:
    """Preserve target colors and games. One half of each group asks for the second word."""
    if len(train)!=64 or any(len(v)!=len(seeds) for v in train):
        raise ValueError('Expected 64 trials per student')
    result = [list(row) for row in train]
    roles = np.zeros((len(seeds),64),dtype=int)
    for i,seed in enumerate(seeds):
        rng = np.random.default_rng([seed,203003])
        for j in range(4):
            section = range(j*16,(j+1)*16)
            for sender in range(2):
                for tone in range(2):
                    ids = [a for a in section if train[a][i][1:3]==(sender,2*j+tone)]
                    if len(ids)!=4:
                        raise ArithmeticError('Incorrect role design')
                    for a,r in zip(ids,rng.permutation([0,1,1,0]),strict=True):
                        roles[i,a] = r
                        msg,k,_,t,g = train[a][i]
                        result[a][i] = msg,k,4*j+2*int(r)+(tone^int(r)),t,g
    return result,roles


def unpack(value: dict, answer: np.ndarray) -> np.ndarray:
    bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(x),np.uint8))
                     for x in value['decisions']])
    return bits==answer


class Roles(Session):
    @torch.no_grad()
    def configure(self, model, tokenizer) -> None:
        texts = [w.format(a,b) for w in phrases() for a,b in [('blue','red'),('red','blue')]]
        self.text = Text.encode(model,tokenizer,HEADERS,MAPPING,tuple(texts))
        self.text.query = contrast(self.text.part.ref[:len(texts)])
        prompts = [chat(tokenizer,f'Instruction: "{s}"\nWhich color should be selected?\n'
                        f'A. {a}\nB. {b}\nReply only A or B.')
                   for s in texts for a,b in [('blue','red'),('red','blue')]]
        ids = [tokenizer.encode(c,add_special_tokens=False) for c in 'AB']
        if any(len(i)!=1 for i in ids):
            raise ValueError('Need two atomic labels')
        ids = [i[0] for i in ids]
        if any(tokenizer.encode(p+c)!=tokenizer.encode(p)+[i] for p in prompts for i,c in zip(ids,'AB')):
            raise ValueError('Answer boundary')
        t = self.text.adapter = Interface.create(model,tokenizer,prompts,ids)
        q = torch.arange(len(texts),device=model.device)
        ctrl = torch.ones(len(q),device=model.device)
        scores = t.response(q,ctrl)
        error = float((scores-t.endpoints).abs().max())
        mid = t.response(q,.6*ctrl)
        if error>.002 or not torch.isfinite(mid).all():
            raise ArithmeticError(f'Endpoint mismatch {error}')
        self.meta.update(endpoint_error=error,uncontrolled=t.endpoints.tolist(),mid=mid.tolist(),
                         texts=texts,prefix_bytes=sum(p.numel()*p.element_size()
                            for kv in t.segment.prefix.values() for p in kv))
        self.train,roles = balanced(self.train,self.seeds)
        self.meta['roles'] = roles.tolist()

    def evaluate(self, mode: str, items: range, rename: bool = False) -> dict:
        panel = self.panels[64]
        answer = panel[3]
        tests,ok = [],[]
        try:
            for j in items:
                y = answer^int(j%2==1 or j==20)
                self.panels[64] = (*panel[:3],y,panel[4])
                v = self.examine(mode,j,64,rename)
                tests.append(v)
                ok.append(unpack(v,y))
        finally:
            self.panels[64] = panel
        success = np.array(ok)
        result = dict(tests=tests,route=success.mean((0,2)).tolist(),
                      hit=np.mean([a['hit'] for a in tests],0).tolist())
        if len(items)>1:
            result['pair'] = (success[::2]&success[1::2]).mean((0,2)).tolist()
        return result

    def assess(self, mode: str) -> dict:
        t = perf_counter()
        result = {k:self.evaluate(mode,r,f) for k,r,f in
                  [('familiar',range(8),False),('new',range(8,20),False),
                   ('both',range(8,20),True),('discard',range(20,21),False)]}
        print('evaluation',mode,round(perf_counter()-t,3),np.mean(result['new']['hit']),flush=True)
        return result

    def fit(self, arm: str) -> tuple:
        hidden = arm.startswith('hidden')
        cls = Gated if hidden else Coupled
        args = [arm=='hidden_live'] if hidden else []
        self.student = cls(list(self.seeds),1024,*args).to(self.device)
        self.opt = Transfer(self.student,'skill')
        mode = arm.removeprefix('hidden_')
        start = perf_counter()
        rows = []
        for i in range(64):
            if i and i%16==0:
                self.opt.seal()
            r = self.transact(mode,i)
            if arm=='hidden_live':
                self.student.settle(self.inputs(r['evidence'])[0])
            rows.append(r)
        elapsed = perf_counter()-start
        print('train',arm,round(elapsed,3),flush=True)
        return dict(rows=rows,seconds=elapsed,parameters=sum(p.numel() for p in self.student.parameters()),
                    mass=self.student.masses(self.text).tolist()), self.assess(mode)


def describe(arms: dict) -> dict:
    report = {}
    for panel in ('familiar','new','both','discard'):
        scores = {}
        for metric in (('hit','route') if panel=='discard' else ('hit','route','pair')):
            a = {k:np.array(v[panel][metric]) for k,v in arms.items()}
            scores[metric] = {k:dict(mean=w.mean(),live_minus=paired(a['live']-w)) for k,w in a.items()}
            scores[metric]['hidden_comparison'] = {
                k:paired(a['hidden_live']-a[k]) for k in ('hidden_direct','hidden_cut')}
        report[panel] = scores
    return report


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.68)
    s = Roles(SEEDS,'cuda',2)
    runs,arms = {},{}
    for key in ('live','direct','hidden_direct','hidden_live'):
        runs[key],arms[key] = s.fit(key)
        if key=='live':
            for k,mode in [('cut','direct'),('zero','zero'),('fixed','fixed'),
                           ('order','order'),('swap','swap'),('even','even')]:
                arms[k] = s.assess(mode)
        if key=='hidden_live':
            arms['hidden_cut'] = s.assess('cut')
    out = dict(plan=digest(PLAN.read_bytes()),meta=s.meta,arms=arms,runs=runs,
               summary=describe(arms),peak=torch.cuda.max_memory_allocated(),
               reserved=torch.cuda.max_memory_reserved())
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    print('done',out['peak'],flush=True)


if __name__=='__main__':
    main()
