"""E40 frozen Qwen3-0.6B inference for authored conversations and local new queries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from experiments.inlet40_words_data import ROOT, PLAN, RESULTS, CACHE, panel, digest, corpus
from experiments.sound39_text_encode import WEIGHTS, prompts, restore, load as previous
from mqr.studies.inlet40_words import turns, predict

LOCK = 'ae9c6f951b6b60b29bdb5d949446eef3bc4c2d900ea892614043caaba264f259'


def inputs() -> dict:
    names = ('experiments/inlet40_words_data.py','mqr/studies/inlet40_words.py',
             'mqr/studies/sound39_text.py','mqr/studies/cove_student.py',
             'experiments/sound39_text_encode.py','experiments/berth_text.py',
             'experiments/bridge_qwen.py','experiments/relay_consolidate.py',
             'analysis/results/sound39_text.json','analysis/results/sound39_text_cache.json')
    ret = {k:digest(ROOT/k) for k in names}
    ret[str(PLAN.relative_to(ROOT))] = digest(PLAN)
    return ret


def needed() -> list:
    existing = set(previous())
    train,_ = corpus()
    words = [w for g in train for w,_ in g]+[w for group in panel() for w in group]
    return sorted({s for word in words for s in [word,*turns(word)]}-existing)


def check() -> dict:
    files = inputs()
    from hashlib import sha256
    if sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()!=LOCK:
        raise ValueError('Changed data, plan or semantic architecture')
    return files


def load() -> dict:
    d = json.loads(CACHE.read_bytes())
    if d['inputs']!=check() or d['encoder']!=digest(Path(__file__)) or d['weights']!=WEIGHTS:
        raise ValueError('Changed frozen-language cache')
    if sorted(d['scores'])!=needed():
        raise ValueError('Cache entries')
    return {**previous(),**d['scores']}


def encode(words: list[str]) -> dict:
    import torch
    from transformers import Qwen3ForCausalLM, AutoTokenizer
    from experiments.bridge_qwen import DEFAULT_MODEL
    from experiments.bridge_minicpm import sha256 as model_sha
    from experiments.relay_consolidate import chat
    sources = check()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    if model_sha(DEFAULT_MODEL/'model.safetensors')!=WEIGHTS:
        raise ValueError('Wrong checkpoint')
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
        for j in range(0,len(order),12):
            subset = order[j:j+12]
            x = tok([lines[i] for i in subset],padding=True,add_special_tokens=False,
                    return_tensors='pt').to('cuda')
            mask = x.attention_mask
            pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
            tokens += int(mask.sum())
            hidden = model.model(**x,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
            scores[subset] = (hidden@projection.T).cpu().double().numpy()
            if j and j%1200==0:
                print('Scored',j,'of',len(order),'rows',flush=True)
    values = restore(scores.reshape(len(words),2,2,3,3))
    if sources!=check() or not np.isfinite(values).all():
        raise ValueError('Unstable scoring')
    return dict(inputs=sources,encoder=digest(Path(__file__)),weights=WEIGHTS,
                tokens=tokens,sentences=len(words),prompts=len(lines),
                params=sum(p.numel() for p in model.parameters()),
                device=torch.cuda.get_device_name(),peak_gpu=torch.cuda.max_memory_allocated(),
                peak_cpu_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=perf_counter()-started,scores=dict(zip(words,values.tolist())))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument('--verify',action='store_true')
    group.add_argument('--stdin',action='store_true',help='Read one local instruction, no write')
    opts = p.parse_args()
    if opts.stdin:
        word = input().strip()
        if not 1<=len(word)<=512:
            raise ValueError('Use 1 to 512 characters')
        sentences = turns(word)
        if len(sentences)>24:
            raise ValueError('Use at most 24 utterances')
        weights = json.loads((RESULTS/'inlet40_words_routes.json').read_bytes())['weight']
        raw = encode(sorted({word,*sentences}))['scores']
        t,s = predict(word,raw,np.array(weights))
        print(json.dumps(dict(route=[t,s],plies=4*t,area=['center','cross','diagonal'][s])))
    else:
        if CACHE.exists() and not opts.verify:
            raise FileExistsError('Use --verify')
        data = encode(needed())
        if opts.verify:
            scores = load()
            for s,v in data['scores'].items():
                np.testing.assert_allclose(scores[s],v,rtol=1.e-5,atol=2.e-4)
                np.testing.assert_array_equal(np.argmax(scores[s],1),np.argmax(v,1))
            print('E40 Qwen views matched')
        else:
            with CACHE.open('x') as fp:
                json.dump(data,fp,ensure_ascii=False,allow_nan=False,indent=1)
            print({k:v for k,v in data.items() if k not in ('inputs','scores')})
