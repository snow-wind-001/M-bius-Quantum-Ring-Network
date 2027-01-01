"""Diagnostic: A/B after an answer prefix on the original unedited evaluation menus."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import torch

from experiments.sound_transfer import DATA, ROOT, Engine, SEEDS, prompts, install, actions
from experiments.relay_consolidate import chat

PREFIX = 'The correct choice is'
OUT = DATA/'sound_action.json'


@torch.no_grad()
def complete(engine, strings: list) -> torch.Tensor:
    """Prime the same final three words for every scenario, without the chosen action."""
    model,tok = engine.model,engine.tokenizer
    seq = tok([chat(tok,p)+PREFIX for p in strings],add_special_tokens=False,
              padding=True,return_tensors='pt').to(model.device)
    mask = seq.attention_mask
    pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
    z = model.model(**seq,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
    return model.lm_head(z)


@torch.no_grad()
def main() -> None:
    e = Engine('cuda')
    ab = []
    for opt in (' A',' B'):
        t = e.tokenizer.encode(opt,add_special_tokens=False)
        if len(t)!=1 or e.tokenizer.encode(PREFIX+opt)!=e.tokenizer.encode(PREFIX)+t:
            raise ValueError('Invalid suffix')
        ab.extend(t)
    weights = {}
    for arm in ('margin','early'):
        path = ROOT/f'.external/sound_{arm}.npz'
        if sha256(path.read_bytes()).hexdigest()!=json.loads((DATA/f'sound_{arm}.json').read_text())['archive']:
            raise ValueError('Archive mismatch')
        with np.load(path,allow_pickle=False) as z:
            weights[arm] = [torch.tensor(z[k],device=e.device) for k in ('right','left')]
    result = {}
    for i,seed in enumerate(SEEDS):
        normal,digits,truth = prompts(seed)
        vals = dict(digit=actions(complete(e,digits),truth,ab))
        for arm in ('base','margin','early'):
            layer = e.model.model.layers[0 if arm=='early' else -1].mlp
            original = layer.down_proj
            try:
                if arm=='margin':
                    install(layer,weights[arm][0][i],weights[arm][1])
                elif arm=='early':
                    install(layer,weights[arm][0],weights[arm][1][i])
                vals[arm] = actions(complete(e,normal),truth,ab)
            finally:
                layer.down_proj = original
        result[seed] = vals
        if seed%8==0:
            print(seed,flush=True)
    OUT.write_text(json.dumps(dict(prefix=PREFIX,ids=ab,rows=result),indent=1)+'\n')


if __name__=='__main__':
    main()
