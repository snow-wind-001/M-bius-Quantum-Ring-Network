"""Score only new Chinese authored forms with the frozen local Qwen3-0.6B."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import resource
from time import perf_counter

import numpy as np

from experiments.berth_text import OPTIONS
from experiments.sound39_text_data import ROOT, CACHE, LOCK, corpus, parts

WEIGHTS = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'


def sources() -> dict:
    names = ['experiments/sound39_text_encode.py','experiments/sound39_text_data.py',
             'analysis/sound39_text_plan.md','experiments/berth_text.py',
             'analysis/results/berth_text.json','experiments/bridge_qwen.py',
             'experiments/relay_consolidate.py']
    return {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in names}


def restore(raw: np.ndarray) -> np.ndarray:
    """[...,language,rotation,letter] to mean class logits."""
    if raw.shape[-3:]!=(2,3,3):
        raise ValueError('Expected Chinese and English prompts with three rotations')
    return np.stack([np.roll(raw[...,r,:],r,axis=-1) for r in range(3)],-2).mean((-2,-3))


def prompts(word: str,axis: int) -> list:
    lines = []
    for query,options in OPTIONS[axis]:
        for k in range(3):
            choices = '\n'.join(f'{key}. {options[(i+k)%3]}' for i,key in enumerate('ABC'))
            lines.append(f'{query}\n{word}\n{choices}\nReply with one letter.')
    return lines


def entries() -> list:
    train,test = corpus()
    words = [w for g in train for w,_ in g]+[w for g in test for w in g]
    return sorted({text for word in words for text in parts(word)})


def encode() -> dict:
    import torch
    from transformers import Qwen3ForCausalLM, AutoTokenizer
    from experiments.bridge_qwen import DEFAULT_MODEL
    from experiments.bridge_minicpm import sha256 as model_sha
    from experiments.relay_consolidate import chat
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    words = entries()
    if model_sha(DEFAULT_MODEL/'model.safetensors')!=WEIGHTS:
        raise ValueError('Wrong checkpoint')
    # Keep the local checkpoint in its native bfloat16 while moving off the CPU.
    model = Qwen3ForCausalLM.from_pretrained(DEFAULT_MODEL,local_files_only=True,
        trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa')
    model.eval().requires_grad_(False).to('cuda').float()
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL,local_files_only=True,trust_remote_code=False)
    tok.padding_side = 'left'
    letters = [tok.encode(k,add_special_tokens=False) for k in 'ABC']
    if not all(len(ids)==1 for ids in letters):
        raise ValueError('Single tokens required')
    projection = model.lm_head.weight[[ids[0] for ids in letters]]
    template = chat(tok,'MARKER')
    lines = [template.replace('MARKER',q) for w in words for axis in range(2) for q in prompts(w,axis)]
    order = sorted(range(len(lines)),key=lambda i:(len(lines[i]),lines[i]))
    scores,tokens = np.zeros((len(lines),3)),0
    with torch.inference_mode():
        for j in range(0,len(order),16):
            subset = order[j:j+16]
            x = tok([lines[i] for i in subset],padding=True,add_special_tokens=False,
                    return_tensors='pt').to('cuda')
            mask = x.attention_mask
            pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
            tokens += int(mask.sum())
            hidden = model.model(**x,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
            scores[subset] = (hidden@projection.T).cpu().double().numpy()
            if j%1024==0:
                print('Scored',j,'of',len(order),'rows',flush=True)
    values = restore(scores.reshape(len(words),2,2,3,3))
    result = dict(inputs=sources(),plan=LOCK,weights=WEIGHTS,
                  tokens=tokens,sentences=len(words),prompts=len(lines),
                  params=sum(p.numel() for p in model.parameters()),
                  device=torch.cuda.get_device_name(),peak_gpu=torch.cuda.max_memory_allocated(),
                  peak_cpu_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  seconds=perf_counter()-started,scores=dict(zip(words,values.tolist())))
    print({k:v for k,v in result.items() if k not in ('inputs','scores')})
    return result


def load() -> dict:
    d = json.loads(CACHE.read_bytes())
    if d['inputs']!=sources() or d['weights']!=WEIGHTS or d['plan']!=LOCK or sorted(d['scores'])!=entries():
        raise ValueError('Changed Qwen cache')
    return d['scores']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    verify = p.parse_args().verify
    if CACHE.exists() and not verify:
        raise FileExistsError('Use --verify')
    payload = encode()
    if verify:
        scores = load()
        for s,v in payload['scores'].items():
            np.testing.assert_allclose(scores[s],v,rtol=1.e-5,atol=2.e-4)
            np.testing.assert_array_equal(np.argmax(scores[s],1),np.argmax(v,1))
        print('Qwen views matched')
    else:
        with CACHE.open('x') as fp:
            json.dump(payload,fp,ensure_ascii=False,allow_nan=False,indent=1)
            fp.write('\n')
