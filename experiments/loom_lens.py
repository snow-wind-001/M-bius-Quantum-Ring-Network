"""Instrument-grounded Qwen language questions, with option rotation and no demonstrations."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.loom_encode import Encoder, chat, scaled
from experiments.loom_pairs import number
from mqr.studies.loom_words import CARDS
from mqr.studies.tidal_words import OUT, ROOT

FILE = OUT/'loom_lens.npz'
META = OUT/'loom_lens.json'
GROUPS = (
    ('Which Go feature is described? Match the quantity, not its value.\n{}\n',
     ('liberties of the new chain','number of stones in the new chain','distance to nearest board edge',
      'white neighbors','density of black stones nearby','distance from center of board')),
    ('下面是围棋教练的描述，请判断对应哪一项棋盘指标。\n{}\n',
     ('落子后新棋块的气数','新棋串的子数','到最近边线的距离','相邻白子数','附近的黑子密度','到中心的距离')),
)


@torch.no_grad()
def ask(e: Encoder, words: list[str]) -> np.ndarray:
    lines = []
    for word in words:
        for prompt,names in GROUPS:
            for k in range(6):
                options = '\n'.join(f'{a}. {names[(i+k)%6]}' for i,a in enumerate('ABCDEF'))
                lines.append(chat(e.tok,prompt.format(word)+options+'\nReply with one letter.'))
    items = e.tok(lines,add_special_tokens=False,padding=True,return_tensors='pt').to(e.device)
    mask = items.attention_mask
    pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
    e.tokens += int(mask.sum())
    x = e.model.model(**items,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
    idx = [e.tok.encode(a,add_special_tokens=False)[0] for a in 'ABCDEF']
    y = e.model.lm_head(x)[:,idx].cpu().double().numpy().reshape(-1,2,6,6)
    return np.stack([np.roll(y[:,:,i],i,axis=-1) for i in range(6)],axis=2)


def locks() -> dict:
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT/'analysis/loom_lens_plan.md',
        ROOT/'experiments/loom_encode.py', ROOT/'experiments/loom_pairs.py', ROOT/'mqr/studies/loom_words.py')}


def vectors() -> np.ndarray:
    info = json.loads(META.read_bytes())
    assert info['inputs']==locks() and info['hash']==sha256(FILE.read_bytes()).hexdigest()
    with np.load(FILE,allow_pickle=False) as z:
        return z['raw'].mean((1,2))


def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    e = Encoder()
    keys = [i for i,w in enumerate(CARDS) if number(w) is None]
    raw = np.zeros((len(CARDS),2,6,6))
    tic = perf_counter()
    for j in range(0,len(keys),3):
        ids = keys[j:j+3]
        raw[ids] = ask(e,[CARDS[i] for i in ids])
    if FILE.exists():
        np.testing.assert_allclose(vectors(),raw.mean((1,2)),atol=.0002,rtol=.0001)
        return
    np.savez_compressed(FILE,raw=raw)
    info = dict(inputs=locks(),hash=sha256(FILE.read_bytes()).hexdigest(),tokens=e.tokens,
                elapsed=perf_counter()-tic,peak=torch.cuda.max_memory_allocated(),seconds=perf_counter()-t)
    META.write_text(json.dumps(info,allow_nan=False)+'\n')
    print(info)


if __name__=='__main__':
    main()
