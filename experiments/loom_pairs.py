"""Compare two utterances directly using a frozen, local Qwen model or an explicit numeral."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

from experiments.loom_encode import Encoder, chat
from mqr.studies.loom_words import CARDS
from mqr.studies.tidal_words import OUT, ROOT

FILE = OUT/'loom_pairs.npz'
META = OUT/'loom_pairs.json'


def number(s: str) -> int | None:
    p = re.findall(r'\d+',s)
    return int(p[0]) if len(p)==1 else None


def questions(q: str, prev: str) -> list[str]:
    en = (f'Go move evaluation. Do both phrases measure exactly the same attribute? '
          f'Being related to the same board is insufficient.\n1. {q}\n2. {prev}\n')
    cn = (f'判断围棋的两种说法所指的具体指标是否相同。都和围棋有关不算相同。'
          f'\n第一句：{prev}\n第二句：{q}\n')
    return [en+'A. Same quantity\nB. Different quantities\nReply A or B.',
            en+'A. Different quantities\nB. Same quantity\nReply A or B.',
            cn+'A. 同一指标\nB. 不同指标\n仅答 A 或 B。',cn+'A. 不同指标\nB. 同一指标\n仅答 A 或 B。']


@torch.no_grad()
def pairs(e: Encoder, rows: list) -> np.ndarray:
    prompts = [chat(e.tok,p) for q,prev in rows for p in questions(q,prev)]
    mask_inp = e.tok(prompts,add_special_tokens=False,padding=True,return_tensors='pt').to(e.device)
    mask = mask_inp.attention_mask
    pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
    e.tokens += int(mask.sum())
    v = e.model.model(**mask_inp,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
    ids = [e.tok.encode(s,add_special_tokens=False)[0] for s in ('A','B')]
    z = e.model.lm_head(v)[:,ids].cpu().double().numpy()
    return (z[:,0]-z[:,1]).reshape(-1,4)*np.array([1,-1,1,-1])


def lock() -> dict:
    return {str(f.relative_to(ROOT)):sha256(f.read_bytes()).hexdigest() for f in (
        Path(__file__).resolve(),ROOT/'analysis/loom_pairs_plan.md',ROOT/'mqr/studies/loom_words.py',
        ROOT/'experiments/loom_encode.py')}


def scores() -> np.ndarray:
    meta = json.loads(META.read_bytes())
    assert meta['inputs']==lock() and meta['hash']==sha256(FILE.read_bytes()).hexdigest()
    with np.load(FILE,allow_pickle=False) as z:
        return z['score'].mean(-1)


def main() -> None:
    torch.set_num_threads(1)
    e = Encoder()
    tic = perf_counter()
    keys = [i for i,s in enumerate(CARDS) if number(s) is None]
    n = len(CARDS)
    score = np.full((n,n,4),-100.)
    for i,w in enumerate(CARDS):
        for j,t in enumerate(CARDS):
            if w==t or (number(w) is not None and number(t)==number(w)):
                score[i,j] = 100.
    todo = [(i,j) for i in keys for j in keys if i!=j]
    for u in range(0,len(todo),8):
        rows = todo[u:u+8]
        logits = pairs(e,[(CARDS[i],CARDS[j]) for i,j in rows])
        for v,(i,j) in zip(logits,rows):
            score[i,j] = v
        if u%240==0:
            print(u,perf_counter()-tic)
    if FILE.exists():
        np.testing.assert_allclose(scores(),score.mean(2),rtol=1.e-4,atol=1.e-4)
        return
    np.savez_compressed(FILE,score=score)
    meta = dict(inputs=lock(),hash=sha256(FILE.read_bytes()).hexdigest(),tokens=e.tokens,keys=len(todo),
                elapsed=perf_counter()-tic,peak=torch.cuda.max_memory_allocated())
    META.write_text(json.dumps(meta,allow_nan=False)+'\n')
    print(meta)


if __name__=='__main__':
    main()
