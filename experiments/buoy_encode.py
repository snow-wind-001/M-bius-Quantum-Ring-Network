"""E14. Raw query to word-level Qwen states, no entity list, options or clause boundaries."""
from __future__ import annotations

import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_minicpm import sha256
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.buoy_text import corpus, ROOT, DATA

CACHE = DATA/'buoy_english.npz'
PATTERN = re.compile(r'[^\W\d_]+')
LAYERS = (13,21)


def words(text: str) -> list:
    return [m.group().casefold() for m in PATTERN.finditer(text)]


@torch.no_grad()
def encode(model, tokenizer, texts: list[str]) -> list:
    """Return states at every word end at blocks 14 and 22, each [words,2,1024]."""
    captured = {}
    handles = [model.model.layers[j].register_forward_hook(
        lambda _,args,out,i=j: captured.__setitem__(i,out)) for j in LAYERS]
    try:
        t = tokenizer(texts,padding=True,add_special_tokens=False,return_tensors='pt',return_offsets_mapping=True)
        end = t.pop('offset_mapping').numpy()[:,:,1]
        t = t.to(model.device)
        mask = t['attention_mask']
        t['position_ids'] = (mask.long().cumsum(1)-1).masked_fill(mask==0,0)
        model.model(**t,use_cache=False,return_dict=True)
        rows, cols, lengths = [],[],[]
        for i,text in enumerate(texts):
            targets = [m.end() for m in PATTERN.finditer(text)]
            hit = end[i,:,None] >= targets
            if not len(targets) or not hit.any(axis=0).all():
                raise ValueError('Empty or truncated prompt')
            rows.extend([i]*len(targets))
            cols.extend(hit.argmax(0).tolist())
            lengths.append(len(targets))
        out = torch.stack([captured[i][rows, cols] for i in LAYERS],dim=1)
        z = torch.nn.functional.normalize(out,dim=-1).half().cpu().numpy()
        if not np.isfinite(z).all():
            raise ValueError('Bad states')
        return np.split(z,np.cumsum(lengths)[:-1])
    finally:
        for h in handles:
            h.remove()


def origins() -> list:
    return [sha256(p) for p in [Path(__file__), ROOT/'experiments/buoy_text.py',
                                DEFAULT_MODEL/'model.safetensors']]


def main() -> None:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    texts = corpus()
    print('questions',len(texts),flush=True)
    model, tok = load_frozen(DEFAULT_MODEL,'cuda')
    start = perf_counter()
    blocks = []
    for i in range(0,len(texts),48):
        blocks.extend(encode(model,tok,texts[i:i+48]))
        if i % 960 == 0:
            print(i,round(perf_counter()-start,2),flush=True)
    lengths = [len(x) for x in blocks]
    matrix = np.concatenate(blocks)
    np.savez(CACHE,texts=texts,states=matrix,lengths=lengths,origin=origins())
    meta = dict(questions=len(texts),shape=matrix.shape,bytes=matrix.nbytes,sha256=sha256(CACHE),
                seconds=perf_counter()-start,origin=origins(),device=torch.cuda.get_device_name())
    (ROOT/'analysis/results/buoy_encode.json').write_text(json.dumps(meta,indent=2))
    print(meta)


if __name__=='__main__':
    main()

