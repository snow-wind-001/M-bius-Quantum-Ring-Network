"""E18 follow-up: fit actual native relative margins and retest language interference."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.sound_lora import Engine, PLAY, WORDS, DATA, ROOT, SEEDS, ARMS, index
from mqr.studies.sound_lora import residual
from mqr.studies.sound_margin import step

PLAN = ROOT/'analysis/sound_repair_plan.md'
STORE = ROOT/'.external/sound_margin.npz'
OUT = DATA/'sound_margin.json'


class Relative(Engine):
    def train(self, data: dict, arm: str) -> tuple:
        known = [i for i,w in enumerate(WORDS) if w in data]
        target = [data.get(w,-1) for w in WORDS]
        if arm=='permuted':
            values = [target[i] for i in known]
            for i,v in zip(known,values[1:]+values[:1]):
                target[i] = v
        old,reference = [],None
        state = self.zero
        response = self.head(self.left.T*self.norm.weight)
        for slots in (known[:4],known[4:]):
            if not slots:
                continue
            ids = index(slots,0,4)
            y = [target[i%8] for i in ids]
            raw = residual(self.x[ids],self.z[ids],state.right,self.left)
            digit = torch.tensor([self.digits[i] for i in y],device=self.device)
            s = step(self.head(raw*self.norm.weight),response[y],digit,raw.square().mean(1).sqrt()*2.)
            coeff = raw.new_zeros(len(ids),8)
            coeff[torch.arange(len(ids),device=self.device),y] = s
            state = state.proposal(self.x[ids],coeff,protect=arm!='free')
            if not old:
                old = ids
                reference = self.scores(state,ids).argmax(1)
        return state,old,reference


@torch.no_grad()
def main() -> None:
    torch.manual_seed(18001)
    start = perf_counter()
    records = json.loads(PLAY.read_text())['cyclic']
    model = Relative('cuda')
    bank = []
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),source=sha256(PLAY.read_bytes()).hexdigest(),
               digits=model.digits,base=model.summary(model.base,{},[],None),rows={})
    for seed in SEEDS:
        data = records[str(seed)]['shared']['drafts'][1]
        result = {}
        for arm in ARMS:
            state,old,ref = model.train(data,arm)
            logits = model.scores(state,slice(None))
            row = model.summary(logits,data,old,ref)
            if arm=='protected':
                row['native'] = model.verify_native(state,logits)
                if row['fit']!=4*len(data):
                    raise ArithmeticError('Relative margin violated')
                bank.append(state.right.float().cpu().numpy())
            result[arm] = row
        out['rows'][seed] = result
        if seed%8==0:
            print(seed,result['protected']['fit'],result['protected']['dev'],flush=True)
    np.savez(STORE,seeds=SEEDS,left=model.left.cpu().numpy(),right=np.stack(bank))
    out.update(peak=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start,
               archive=sha256(STORE.read_bytes()).hexdigest())
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
