"""Compare centered hidden queries with frozen native answer contrasts, without action labels."""
from __future__ import annotations

from copy import copy
import json
import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.relay_consolidate import chat
from experiments.sound_loop import Stream, Text, HEADERS, MAPPING, QUESTIONS, ADDED, SEEDS, ROOT, digest
from experiments.sound_reword import Reword, templates
from mqr.studies.sound_loop import contrast
from mqr.studies.sound_intent import signed_order

PLAN = ROOT/'analysis/sound_intent_plan.md'
OUT = ROOT/'analysis/results/sound_intent.json'


def additional() -> tuple:
    texts = tuple(line.split('. ',1)[1] for line in PLAN.read_text().splitlines()
                  if line.partition('.')[0].isdigit())
    if len(texts)!=12 or any(t.count('{}')!=2 for t in texts):
        raise ValueError('Incomplete intervention panel')
    return tuple(t.format(a,b) for t in texts for a,b in [('blue','red'),('red','blue')])


@torch.no_grad()
def scores(model, tokenizer, phrases: tuple) -> tuple:
    prompts = [chat(tokenizer,f'Instruction: "{s}"\nWhich color should be selected?\n'
                    f'A. {a}\nB. {b}\nReply only A or B.')
               for s in phrases for a,b in [('blue','red'),('red','blue')]]
    labels = [tokenizer.encode(c,add_special_tokens=False) for c in 'AB']
    if any(len(x)!=1 for x in labels):
        raise ValueError('Single-token labels required')
    ids = [x[0] for x in labels]
    if any(tokenizer.encode(p+c)!=tokenizer.encode(p)+[i] for p in prompts for i,c in zip(ids,'AB')):
        raise ValueError('New token boundary')
    rows = []
    for i in range(0,len(prompts),16):
        seq = tokenizer(prompts[i:i+16],return_tensors='pt',padding=True,
                        add_special_tokens=False).to(model.device)
        mask = seq.attention_mask
        pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
        h = model.model(**seq,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
        rows.append(h @ model.lm_head.weight[ids].T)
    z = torch.cat(rows).view(-1,2,2)
    return z,signed_order(z)


class Intent(Reword):
    @torch.no_grad()
    def configure(self, model, tokenizer):
        Stream.configure(self,model,tokenizer)
        self.heads,self.details = [],[]
        self.normal = self.centered
        axis = self.centered.query[0]
        for i,words in enumerate((QUESTIONS+ADDED,templates(),additional())):
            t = self.normal if not i else Text.encode(model,tokenizer,HEADERS,MAPPING,words)
            t.heading,t.value = self.normal.heading,self.normal.value
            t.query = contrast(t.part.ref[:len(words)])
            alt = copy(t)
            pair,gap = scores(model,tokenizer,words)
            alt.query = gap.sign().unsqueeze(1)*axis
            self.heads.append((t,alt))
            self.details.append(dict(phrases=words,scores=pair.tolist(),gap=gap.tolist()))

    def assess(self, branch: str) -> dict:
        out = {}
        for k,pair in zip(('previous','new'),self.heads[1:]):
            self.blind = pair[self.variant]
            out[k] = super().assess(branch)
        return out


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    s = Intent(SEEDS,'cuda',2)
    runs,means,delta = {},{},{}
    for arm in ('intent','direct','contrast'):
        s.variant = int(arm!='contrast')
        s.centered = s.heads[0][s.variant]
        runs[arm] = s.run_one('direct' if arm=='direct' else 'adaptive',[])
        if arm=='intent':
            runs['cut'] = s.assess('cut')
        print(arm,np.mean(runs[arm]['new']['pairs']),flush=True)
    for k in ('previous','new'):
        fields = ('all','former','latter','route','pairs')
        means[k] = {a:{f:np.mean(r[k][f]) for f in fields} for a,r in runs.items()}
        delta[k] = {a:{f:paired(np.subtract(runs['intent'][k][f],r[k][f])) for f in fields}
                    for a,r in runs.items() if a!='intent'}
    out = dict(plan=digest(PLAN.read_bytes()),terms=s.details,runs=runs,means=means,intent_minus=delta)
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
