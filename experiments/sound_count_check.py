"""Use the fixed E18 quantity prompt on the predeclared follow-up phrases."""
from hashlib import sha256
import json

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.sound_count_follow import ASK
from experiments.sound_play import DATA, ROOT

PLAIN = ('zero brass keys','one white sail','two glass jars','three yellow roses',
         'four round tables','five young owls','six oak leaves','seven wooden bowls')
PRESSURE = ('no passengers','a lone island','a couple of buttons',"a triangle's corners",
            'the legs of a horse','the fingers on one hand',"a standard die's faces",'the days in one week')
PLAN = ROOT/'analysis/sound_confirm_plan.md'
OUT = DATA/'sound_count_check.json'


@torch.no_grad()
def main() -> None:
    model,tok = load_frozen(DEFAULT_MODEL,'cuda')
    tok.padding_side = 'left'
    terms = sorted(PLAIN+PRESSURE)
    seq = tok([ASK+s+' = ' for s in terms],padding=True,return_tensors='pt',
              add_special_tokens=False).to(model.device)
    mask = seq.attention_mask
    pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
    logits = model.lm_head(model.model(**seq,position_ids=pos,use_cache=False).last_hidden_state[:,-1])
    ids = [tok.encode(str(i),add_special_tokens=False) for i in range(8)]
    if not all(len(v)==1 for v in ids):
        raise ArithmeticError('Bad digit')
    subset = logits[:,[row[0] for row in ids]]
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),model=DEFAULT_MODEL.name,question=ASK,
               values=dict(zip(terms,subset.argmax(1).tolist())),
               raw=dict(zip(terms,[tok.decode([i]) for i in logits.argmax(1).tolist()])),
               scores=dict(zip(terms,subset.tolist())))
    OUT.write_text(json.dumps(out,indent=2)+'\n')
    print(out['values'],out['raw'])


if __name__=='__main__':
    main()
