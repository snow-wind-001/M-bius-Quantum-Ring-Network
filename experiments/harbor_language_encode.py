"""Freeze the English inputs before any policy learning. Use only E12 registration keys."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, sha256, last_live
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.harbor_language import design, locate
from mqr.studies.tide_language import TRIPLES

SEEDS = tuple(range(13309,13325))
CACHE = ROOT/'.external/harbor_language.npz'
PLAN = ROOT/'analysis/harbor_language_plan.md'


def inputs(seed: int) -> list:
    log = json.loads((ROOT/f'.external/tide_{seed}.json').read_text())
    return design(seed,[TRIPLES[r['question']] for r in log['streams']['active']['rows'] if r['registered']])


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    texts = sorted({q[2] for s in SEEDS for _,_,qs in inputs(s) for q in qs})
    print('questions',len(texts),flush=True)
    model, tok = load_frozen(DEFAULT_MODEL, 'cuda')
    chats = [tok.apply_chat_template([{'role':'user','content':t}], tokenize=False,
             add_generation_prompt=True, enable_thinking=False) for t in texts]
    ids = [tok.encode(s, add_special_tokens=False) for s in 'AB']
    if any(len(i) != 1 for i in ids):
        raise ValueError('Non-single token options')
    ids = [i[0] for i in ids]
    states, vectors, logits, top = {}, [], [], []
    def capture(_, args, output):
        states['hidden'] = output
    handle = model.model.layers[13].register_forward_hook(capture)
    try:
        for k in range(0,len(chats),16):
            batch = chats[k:k+16]
            z = tok(batch,padding=True,add_special_tokens=False,return_tensors='pt',return_offsets_mapping=True)
            offsets = z.pop('offset_mapping').numpy()
            z = z.to('cuda')
            mask = z['attention_mask']
            z['position_ids'] = (mask.long().cumsum(1)-1).masked_fill(mask == 0,0)
            hidden = model.model(**z, use_cache=False, return_dict=True).last_hidden_state
            score = model.lm_head(last_live(hidden,mask))
            if not torch.isfinite(score).all():
                raise ValueError('Invalid logits')
            logits.extend(score[:,ids].tolist())
            top.extend(score.argmax(1).tolist())
            indices = []
            for j, chat in enumerate(batch):
                text = texts[k+j]
                start = chat.index(text)
                spans = locate(text)[0]
                idx = (offsets[j,:,1,None] >= np.asarray(spans).ravel()+start)
                if not idx.any(0).all():
                    raise ValueError('Truncated text')
                indices.append(idx.argmax(0))
            h = states['hidden'][np.arange(len(batch))[:,None], np.asarray(indices)]
            unit = torch.nn.functional.normalize(h,dim=-1).reshape(len(batch),2,-1)
            vectors.append((unit-unit.mean(1,keepdim=True)).cpu().numpy())
            if k % 512 == 0:
                print(k,flush=True)
    finally:
        handle.remove()
    origin = [Path(__file__), ROOT/'mqr/studies/harbor_language.py', PLAN, DEFAULT_MODEL/'model.safetensors']
    np.savez(CACHE, texts=texts, vectors=np.concatenate(vectors), logits=logits, top=top,
             ids=ids, origin=[sha256(p) for p in origin])
    print('done',sha256(CACHE))


if __name__ == '__main__':
    main()
