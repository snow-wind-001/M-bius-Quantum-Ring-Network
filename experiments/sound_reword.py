"""Test the attribution of gains to skill geometry on new, lexically matched queries."""
from __future__ import annotations

import json
import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.sound_loop import Stream, Gated, Transfer, Text, contrast, HEADERS, MAPPING
from experiments.sound_loop import OUT as PRIOR, ROOT, SEEDS, digest

OUT = ROOT/'analysis/results/sound_reword.json'
PLAN = ROOT/'analysis/sound_reword_plan.md'


def templates() -> tuple:
    phrases = tuple(line.split('. ',1)[1] for line in PLAN.read_text().splitlines()
                    if line.partition('.')[0].isdigit())
    if len(phrases)!=12 or any(s.count('{}')!=2 for s in phrases):
        raise ValueError('Unexpected set of phrases')
    return tuple(t.format(a,b) for t in phrases for a,b in [('blue','red'),('red','blue')])


class Reword(Stream):
    def configure(self, model, tokenizer):
        super().configure(model,tokenizer)
        self.blind = Text.encode(model,tokenizer,HEADERS,MAPPING,templates())
        self.blind.query = contrast(self.blind.part.ref[:24])
        # Reuse the identical learned-value and header inputs at evaluation.
        self.blind.heading,self.blind.value = self.centered.heading,self.centered.value

    @torch.no_grad()
    def assess(self, branch: str) -> dict:
        self.text = self.blind
        old = self.panels[64]
        _,_,_,answer,_ = old
        result,correct = [],[]
        try:
            for i in range(12):
                self.panels[64] = (*old[:3],answer^(i%2),old[4])
                r = self.examine(branch,i,64)
                pred = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8))
                                 for s in r['decisions']])
                correct.append(pred==self.panels[64][3])
                result.append(r)
        finally:
            self.panels[64] = old
            self.text = self.centered
        hit = np.array([r['hit'] for r in result])
        ok = np.array(correct)
        return dict(all=hit.mean(0).tolist(),former=hit[::2].mean(0).tolist(),
                    latter=hit[1::2].mean(0).tolist(),route=ok.mean((0,2)).tolist(),
                    pairs=(ok[::2]&ok[1::2]).mean((0,2)).tolist(),per_template=hit.mean(1).tolist(),
                    exams=result)

    def run_one(self, mode: str, expected: list) -> dict:
        self.text = self.centered
        self.student = Gated(list(self.seeds),self.text.heading.size(1),mode!='direct').to(self.device)
        self.opt = Transfer(self.student,{'plain':'plain','random':'random'}.get(mode,'skill'))
        branch = 'direct' if mode=='direct' else 'live'
        rows = []
        for i in range(64):
            row = self.transact(branch,i)
            if expected and any(list(row[k])!=expected[i][k] for k in ['pick','bit','evidence','hits']):
                raise ArithmeticError('Training did not replicate')
            if mode!='direct':
                self.student.settle(self.inputs(row['evidence'])[0])
            if i in (15,31,47):
                self.opt.seal()
            rows.append({k:row[k] for k in ('pick','bit','evidence','step','hits')})
        return dict(training=rows,**self.assess(branch))


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    s = Reword(SEEDS,'cuda',2)
    source = json.loads(PRIOR.read_text())['runs']
    result = {}
    for mode in ('adaptive','plain','random','direct'):
        result[mode] = s.run_one(mode,source.get(mode,{}).get('rows',[]))
        if mode=='adaptive':
            result['cut'] = s.assess('cut')
        print(mode,np.mean(result[mode]['all']),flush=True)
    fields = ('all','former','latter','route','pairs')
    means = {k:{f:np.mean(r[f]) for f in fields} for k,r in result.items()}
    delta = {k:{f:paired(np.subtract(result['adaptive'][f],r[f])) for f in fields}
             for k,r in result.items() if k!='adaptive'}
    out = dict(plan=digest(PLAN.read_bytes()),source=digest(PRIOR.read_bytes()),means=means,
               adaptive_minus=delta,runs=result)
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
