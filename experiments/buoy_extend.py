"""New combinations of held-out E/F paraphrases and fresh 10x10 histories."""
from __future__ import annotations

import json

import numpy as np

from experiments.buoy_cycle import schedule,text
from experiments.buoy_text import SEEDS,ROOT,DATA

CACHE = DATA/'buoy_extra.npz'


def additional(seed: int) -> list:
    rng = np.random.default_rng([seed,19612])
    _,course = schedule(seed)
    out = []
    cells = np.concatenate([rng.permutation(np.tile(np.arange(4),2)) for _ in 'EF'])
    for i,index in enumerate(rng.permutation(96)[:16]):
        pair = course[index][0]
        family,cell = 'EF'[i//8],int(cells[i])
        q,target = text(pair,family,cell)
        out.append((pair,0,[(family,cell,q,target)]))
    return out


def main() -> None:
    import torch
    from experiments.bridge_qwen import DEFAULT_MODEL,load_frozen
    from experiments.bridge_minicpm import sha256
    from mqr.studies.buoy_loop import intervene
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    texts = sorted({row[2] for s in SEEDS for _,_,qs in additional(s) for row in qs})
    model,tok = load_frozen(DEFAULT_MODEL,'cuda')
    chunks, lengths = [],[]
    for i in range(0,len(texts),12):
        x,n,_ = intervene(model,tok,texts[i:i+12])
        chunks.append(x)
        lengths.extend(n)
    np.savez(CACHE,texts=texts,states=np.concatenate(chunks),lengths=lengths)
    meta = dict(sha256=sha256(CACHE),count=len(texts))
    (ROOT/'analysis/results/buoy_extra.json').write_text(json.dumps(meta))
    print(meta)


if __name__=='__main__':
    main()

