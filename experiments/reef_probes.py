"""Small conditional Qwen contrasts. Neither calibration nor prompt order uses the test set."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import load_frozen, DEFAULT_MODEL
from experiments.buoyant_rotate import Reader, chat, NULL
from experiments.reef_encode import digest
from mqr.studies.reef_extra import UNSEEN
from mqr.studies.reef_words import TRAIN
from mqr.studies.buoyant_words import ROOT, OUT

FILE = OUT/'reef_probes.json'
TEXTS = tuple(sorted(x for g in TRAIN+UNSEEN for x in g))
assert len(set(TEXTS))==len(TEXTS)==116
QUESTIONS = (
    ('我们执黑，白刚刚走完。棋谱从末尾起逐手往前数。指令「{}」里的目标是哪个？',
     (('白棋','黑棋'),('对方下的棋','己方下的棋'),('最近两手之一','十六或三十二手前'),
      ('倒数第十六手','倒数第三十二手'),('最后一手棋','倒数第二手棋'))),
    ('We are Black. White just played. Count both colors from the end of the Go game record. '
     'Which of the two alternatives better describes the intended move in this request?\n{}',
     (('White','Black'),('the opponent placed it','we placed it'),('one of the latest two','16 or 32 moves back'),
      ('16 plies back','32 plies back'),('last move','second to last move'))),
)


def inputs() -> dict:
    return digest([Path(__file__).resolve(),ROOT/'mqr/studies/reef_extra.py',ROOT/'mqr/studies/reef_words.py',
                   ROOT/'analysis/reef_compact_plan.md',ROOT/'experiments/buoyant_rotate.py',
                   ROOT/'experiments/reef_encode.py'])


class Probes:
    def __init__(self, device: str):
        self.net,self.tok = load_frozen(DEFAULT_MODEL,device)
        self.native = Reader(self.net,self.tok)
        tokens = [self.tok.encode(t,add_special_tokens=False) for t in 'AB']
        assert all(len(z)==1 for z in tokens)
        self.ids = [z[0] for z in tokens]
        self.tokens = 0
        self.bias = np.mean([self.raw(t) for t in NULL],0)

    @torch.inference_mode()
    def raw(self, text: str) -> np.ndarray:
        prompts = [chat(self.tok,f'{form.format(text)}\nA. {a}\nB. {b}\nAnswer A or B.')
                   for form,group in QUESTIONS for pair in group for a,b in (pair,pair[::-1])]
        data = self.tok(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to(self.net.device)
        mask = data.attention_mask
        self.tokens += int(mask.sum())
        pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
        z = self.net.model(**data,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
        vals = self.net.lm_head(z)[:,self.ids].double().cpu().numpy()
        paired = (vals[:,1]-vals[:,0]).reshape(10,2)
        return .5*(paired[:,0]-paired[:,1])

    def encode(self, text: str) -> list:
        return [(self.raw(text)-self.bias).tolist(),self.native.predict(2,text)[0]]


def main() -> None:
    h = inputs()
    torch.set_num_threads(1)
    t = perf_counter()
    model = Probes('cuda')
    setup = perf_counter()-t
    result = dict(rows={s:model.encode(s) for s in TEXTS},inputs=h,setup=setup,
                  elapsed=perf_counter()-t,tokens=model.tokens,native=model.native.tokens,
                  peak=torch.cuda.max_memory_allocated(),bias=model.bias.tolist())
    print({k:v for k,v in result.items() if k not in ('rows','inputs')})
    assert h==inputs()
    if FILE.exists():
        old = json.loads(FILE.read_bytes())
        assert old['inputs']==h and old['rows']==result['rows']
    else:
        FILE.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
