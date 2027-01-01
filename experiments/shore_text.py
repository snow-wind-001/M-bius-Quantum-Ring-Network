"""Frozen name keys and position-balanced instruction scores, with no skill labels."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/shore_plan.md'
OUT = ROOT/'analysis/results/shore_text.json'
WORDS = ('birch','coral','dew','flame','kite','lily','mint','pearl','rose','sand','wave','zephyr')
PAIRS = (('Pick the nearer point.','Pick the farther point.'),
         ('Move as close as possible to my reference.','Move as far as possible from my reference.'),
         ('尽量靠近这个参照点。','尽量远离这个参照点。'),
         ('Choose the shorter distance.','Choose the longer distance.'),
         ('Avoid the more distant option.','Avoid the nearer option.'),
         ('不要选距离更大的那个点。','不要选距离更小的那个点。'))


class Language:
    def __init__(self, device: str):
        self.model,self.tok = load_frozen(DEFAULT_MODEL,device)
        self.tok.padding_side = 'left'
        self.projection = torch.randn(1024,64,generator=torch.Generator().manual_seed(19031)).to(device)
        ids = [self.tok.encode(x,add_special_tokens=False) for x in 'AB']
        if not all(len(t)==1 for t in ids):
            raise ValueError('Expected atomic answer tokens')
        self.choices = [v[0] for v in ids]

    def tokens(self, texts: list):
        data = self.tok(texts,padding=True,add_special_tokens=False,return_tensors='pt').to(self.model.device)
        mask = data.attention_mask
        return dict(**data,position_ids=(mask.cumsum(1)-1).masked_fill(mask==0,0),use_cache=False)

    @torch.no_grad()
    def keys(self, names: list) -> list:
        x = self.tokens([f'My private Go instruction is called {w}.' for w in names])
        h = self.model.model(**x,output_hidden_states=True).hidden_states[18][:,-1]
        return torch.nn.functional.normalize(h@self.projection).double().tolist()

    @torch.no_grad()
    def margins(self, texts: list) -> list:
        prompts = [chat(self.tok,f'Go instruction: "{s}"\nWhat should I choose?\nA. {a}\nB. {b}\nReply only A or B.')
                   for s in texts for a,b in [('a smaller distance','a larger distance'),
                                              ('a larger distance','a smaller distance')]]
        if any(self.tok.encode(p+c)!=self.tok.encode(p)+[i] for p in prompts for i,c in zip(self.choices,'AB')):
            raise ValueError('Unexpected answer boundary')
        hidden = self.model.model(**self.tokens(prompts)).last_hidden_state[:,-1]
        z = hidden@self.model.lm_head.weight[self.choices].T
        gap = (z[:,0]-z[:,1]).view(-1,2)
        return (.5*(gap[:,0]-gap[:,1])).tolist()


def main() -> None:
    torch.set_num_threads(3)
    engine = Language('cpu')
    texts = [s for p in PAIRS for s in p]
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),model=DEFAULT_MODEL.name,
               count=sum(t.numel() for t in engine.model.parameters()),
               keys=dict(zip(WORDS,engine.keys(WORDS))),margins=dict(zip(texts,engine.margins(texts))))
    OUT.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(out['margins'])


if __name__=='__main__':
    main()
