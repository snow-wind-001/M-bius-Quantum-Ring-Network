"""Native Qwen last-MLP LoRA from certified E24 decisions. No task memory at evaluation."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lagoon_study import OUT,ROOT,courses
from experiments.sound_lora import (ANCHORS,CHECK,OTHER,DEFAULT_MODEL,behavior,chat,
                                    inputs,load_frozen)
from mqr.studies.lagoon_loop import TEXTS
from mqr.studies.sound_lora import Retained,install,residual

PLAN = ROOT/'analysis/lagoon_fold_plan.md'
DATA = OUT/'lagoon_study.json'
WORDS = sorted(t for g in TEXTS for t in g[2:])
BANDS = ('recent','middle','early')
OFF = (0,8,24)
FORMS = (
    'My Go archive, {band} band. Which slot (1-8) is assigned to the topic of "{text}"? One digit.',
    'Private Go review. Give the digit, 1 through 8, for the {band} band cue "{text}".',
    'In my {band} history of Go moves, what number does "{text}" mean? Answer 1 to 8 only.',
    'Return a single digit from 1 to 8. In our Go code, "{text}" refers to which {band} slot?',
)
STEP = 3*len(WORDS)
END = STEP*len(FORMS)
PROMPTS = [fmt.format(text=t,band=b) for fmt in FORMS for b in BANDS for t in WORDS]
ALL = PROMPTS+list(ANCHORS+CHECK+OTHER)


def task_index(t) -> list[int]:
    return [len(WORDS)*j+WORDS.index(text) for j,text in enumerate(t.text)]


def eligible(parts: dict) -> bool:
    return bool(parts['known']>0 and parts['fit']==2*parts['known']
                and parts['dev']>=.90*parts['known'] and parts['check']['flips']<=1
                and parts['check']['kl']<=.05)


class Engine:
    def __init__(self, device: str):
        self.model,self.tok = load_frozen(DEFAULT_MODEL,device)
        self.head,self.norm = self.model.lm_head,self.model.model.norm
        self.mlp = self.model.model.layers[-1].mlp
        self.digits = []
        example = chat(self.tok,PROMPTS[0])
        for i in range(1,9):
            d = self.tok.encode(str(i),add_special_tokens=False)
            if len(d)!=1 or self.tok.encode(example+str(i))!=self.tok.encode(example)+d:
                raise ValueError('Unexpected vocabulary boundary')
            self.digits.append(d[0])
        self.x,self.z,base = inputs(self.model,self.tok,ALL,batch=8)
        self.ref = base[END:].clone()
        self.origin = self.pred(base[:END])
        self.left = F.normalize(self.head.weight[self.digits]*self.norm.weight,dim=1).T.contiguous()
        self.table = self.x.new_full((base.shape[1],),-1,dtype=torch.long)
        self.table[self.digits] = torch.arange(8,device=device)

    def pred(self,scores) -> list[int]:
        return [self.digits.index(i) if i in self.digits else -1 for i in scores.argmax(1).tolist()]

    def score(self,factor: Retained,ids) -> torch.Tensor:
        z = residual(self.x[ids],self.z[ids],factor.right,self.left)
        return self.head(self.norm(z))

    def proposal(self,state: Retained,idx: list[int],labels: list[int],method: str) -> Retained:
        ids = idx+[i+STEP for i in idx]
        targets = labels+labels
        digit = [self.digits[i] for i in targets]
        p = torch.arange(len(ids),device=self.x.device)
        scores = self.score(state,ids)
        gap = scores.max(1).values-scores[p,digit]
        raw = residual(self.x[ids],self.z[ids],state.right,self.left)
        unit = (self.head.weight[digit]*self.norm.weight).norm(dim=1)
        scale = (gap+10.)*raw.square().mean(1).sqrt()/unit
        coeff = raw.new_zeros(len(ids),8)
        coeff[p,targets] = scale
        after = state.proposal(self.x[ids],coeff,protect=method!='free')
        if method=='anchors':
            return Retained(after.right,state.basis,state.coefficient_bound,state.remainder_bound)
        return after

    def output(self,state: Retained) -> list[int]:
        ids = []
        for j in range(0,END,96):
            ids += self.pred(self.score(state,slice(j,min(END,j+96))))
        return ids

    def audit(self,factor: Retained) -> dict:
        """Install, run full native inference, then restore regardless of verification."""
        old = install(self.mlp,factor.right,self.left)
        try:
            direct = inputs(self.model,self.tok,ALL,batch=8)[2]
        finally:
            self.mlp.down_proj = old
        gap,changes = 0.,0
        for start in range(0,len(ALL),48):
            k = slice(start,start+48)
            estimate = self.score(factor,k)
            gap = max(gap,float((direct[k]-estimate).abs().max()))
            changes += int((direct[k].argmax(-1)!=estimate.argmax(-1)).sum())
        if changes or gap>.02:
            raise ArithmeticError((gap,changes))
        return dict(gap=gap,changes=changes,prompts=len(ALL))

    def run(self,seed: int,record: dict,method: str) -> dict:
        tasks,blind = courses(seed)
        ledger = record['ledger']
        state = Retained.begin(self.x[END:END+16],8)
        old,known,curve = [],[],[]
        for block in range(6):
            idx,y = [],[]
            for j in range(8*block,8*block+8):
                item = ledger[j]
                if not item['accepted']:
                    continue
                idx.extend(task_index(tasks[j]))
                y.extend(q-a for q,a in zip(item['q'],OFF))
            if method!='base' and idx:
                state = self.proposal(state,idx,y,method)
            old.extend(idx)
            known.extend(y)
            pred = self.origin if method=='base' else self.output(state)
            check = self.score(state,slice(END,None))
            def verify(start):
                return behavior(self.ref[start:start+16],check[start:start+16])
            def agree(k):
                return sum(pred[i+STEP*k]==a for i,a in zip(old,known))
            result = dict(known=len(known),fit=agree(0)+agree(1),dev=agree(2),check=verify(16),
                          anchors=verify(0),old_rank=len(state.basis))
            result['pass_gate'] = eligible(result)
            # All subsequent fields are evaluation only, never used in a future fit.
            result['other'] = verify(32)
            def test(rows):
                hits = [[pred[3*STEP+i]==a-b for i,a,b in zip(task_index(t),t.lags,OFF)]
                        for t in rows]
                return dict(exact=int(np.all(hits,axis=1).sum()),parts=int(np.sum(hits)),
                            size=len(rows))
            result['training_cues'] = test(tasks[:8*block+8])
            result['unseen_cues'] = test(blind)
            result['safe'] = bool(result['pass_gate'] and
                                  result['training_cues']['parts']>=.90*3*(block+1)*8 and
                                  result['unseen_cues']['exact']>=record['blind'][block]['correct']-2 and
                                  result['other']['flips']<=1)
            curve.append(result)
        return dict(curve=curve,params=state.right.numel()+self.left.numel(),
                    basis_bytes=state.basis.nbytes,
                    native=self.audit(state) if seed==24501 and method=='protected' else None)


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(24800)
    start = perf_counter()
    data = json.loads(DATA.read_text())['rows']
    engine = Engine('cuda')
    result = {}
    for i in range(24501,24509):
        result[i] = {a:engine.run(i,data[str(i)]['semantic'],a)
                     for a in ('base','free','anchors','protected')}
        print(i,result[i]['protected']['curve'][-1],flush=True)
    out = dict(inputs={f.name:sha256(f.read_bytes()).hexdigest() for f in (DATA,PLAN)},
               rows=result,seconds=perf_counter()-start,gpu_peak=torch.cuda.max_memory_allocated(),
               device=torch.cuda.get_device_name(),torch=str(torch.__version__),checkpoint=DEFAULT_MODEL.name)
    (OUT/'lagoon_fold.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
