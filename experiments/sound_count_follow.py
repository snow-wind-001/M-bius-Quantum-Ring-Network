"""Encode quantity phrases without access to a student's private mapping."""
import json

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.sound_play import DATA

PHRASES = ('an empty basket','a single candle','a pair of gloves','a trio of singers',
           'a quartet of musicians','five silver coins','half a dozen eggs','seven days in a week')
ASK = ('Write the quantity using Arabic numerals. Count individual objects.\n'
       'nine dancers = 9\nten blue chairs = 10\na dozen oranges = 12\n')


@torch.no_grad()
def main() -> None:
    model,tok = load_frozen(DEFAULT_MODEL,'cuda')
    tok.padding_side = 'left'
    order = [5,0,2,6,7,1,3,4]
    terms = [PHRASES[i] for i in order]
    prompts = [ASK+s+' = ' for s in terms]
    codes = [tok.encode(str(i),add_special_tokens=False) for i in range(8)]
    if any(len(x)!=1 for x in codes):
        raise ArithmeticError('Non-atomic digit')
    tokens = tok(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
    mask = tokens.attention_mask
    pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
    logits = model.lm_head(model.model(**tokens,position_ids=pos,use_cache=False).last_hidden_state[:,-1])
    subset = logits[:,[v[0] for v in codes]]
    out = dict(model=DEFAULT_MODEL.name,question=ASK,values=dict(zip(terms,subset.argmax(1).tolist())),
               raw=dict(zip(terms,[tok.decode([v]) for v in logits.argmax(1).tolist()])),
               scores=dict(zip(terms,subset.tolist())))
    (DATA/'sound_count_follow.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['values'],out['raw'])


if __name__=='__main__':
    main()
