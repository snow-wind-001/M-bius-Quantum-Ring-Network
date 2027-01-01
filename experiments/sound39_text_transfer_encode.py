"""Independent full frozen-language replay and new E39 transfer scores."""
from __future__ import annotations

from hashlib import sha256
import json
import resource
from time import perf_counter

import numpy as np

from experiments.sound39_text_data import ROOT, RESULTS, parts
from experiments.sound39_text_encode import WEIGHTS, load, prompts
from experiments.sound39_text_transfer_data import extra

FILE = RESULTS/'sound39_text_transfer_cache.json'
PLAN = ROOT/'analysis/sound39_text_transfer_plan.md'
DATA = ROOT/'experiments/sound39_text_transfer_data.py'
LOCK = '892de32d28e957cd8c24845ef83d4cb6dc7bb3c44c3651b37ae81771ea863057'


def encode() -> dict:
    import torch
    from transformers import AutoTokenizer,Qwen3ForCausalLM
    from experiments.bridge_qwen import DEFAULT_MODEL
    from experiments.bridge_minicpm import sha256 as digest
    from experiments.relay_consolidate import chat
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    if (sha256(PLAN.read_bytes()).hexdigest()!=LOCK or digest(DEFAULT_MODEL/'model.safetensors')!=WEIGHTS
            or sha256(DATA.read_bytes()).hexdigest()!='f26112b01bf8f2da241aec6e0b88ef914a69f5621049095b10ffd4513fd0f3c3'):
        raise ValueError('Inputs')
    old = load()
    needed = {s for group in extra() for text in group for s in parts(text)}
    words = sorted(needed|set(old))
    model = Qwen3ForCausalLM.from_pretrained(DEFAULT_MODEL,dtype=torch.bfloat16,
        local_files_only=True,trust_remote_code=False,attn_implementation='sdpa')
    model.eval().requires_grad_(False).to('cuda').float()
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL,local_files_only=True,trust_remote_code=False)
    tok.padding_side = 'left'
    code = [tok.encode(k,add_special_tokens=False)[0] for k in 'ABC']
    template = chat(tok,'MARKER')
    lines = [template.replace('MARKER',q) for w in words for a in range(2) for q in prompts(w,a)]
    order = sorted(range(len(lines)),key=lambda i:(len(lines[i]),lines[i]))
    logits = np.empty((len(lines),3),float)
    tokens = 0
    with torch.inference_mode():
        for j in range(0,len(order),16):
            ix = order[j:j+16]
            batch = tok([lines[i] for i in ix],padding=True,add_special_tokens=False,
                        return_tensors='pt').to('cuda')
            m = batch.attention_mask
            positions = (m.cumsum(1)-1).masked_fill(m==0,0)
            tokens += int(m.sum())
            h = model.model(**batch,position_ids=positions,use_cache=False).last_hidden_state[:,-1]
            logits[ix] = model.lm_head(h)[:,code].cpu().double().numpy()
            if j%1200==0:
                print(j,len(order),flush=True)
    values = logits.reshape(len(words),2,2,3,3)
    corrected = np.zeros((len(words),2,3))
    for k in range(3):
        for shift in range(3):
            corrected[:,:,k] += values[:,:,:,shift,(k-shift)%3].sum(2)/6.
    estimates = dict(zip(words,corrected))
    err = max(float(np.abs(estimates[k]-old[k]).max()) for k in old)
    if err>.001 or any(not np.array_equal(estimates[k].argmax(1),np.argmax(old[k],1)) for k in old):
        raise ValueError(('Old language scoring mismatch',err))
    return dict(peak_cpu_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_gpu=torch.cuda.max_memory_allocated(),tokens=tokens,prompts=len(lines),
                seconds=perf_counter()-start,max_error=err,plan=LOCK,weights=WEIGHTS,
                replayed=len(old),scores={k:estimates[k].tolist() for k in sorted(needed)})


if __name__=='__main__':
    if FILE.exists():
        raise FileExistsError(FILE)
    report = encode()
    with FILE.open('x') as fp:
        json.dump(report,fp,ensure_ascii=False,allow_nan=False,indent=1)
        fp.write('\n')
    print({k:v for k,v in report.items() if k!='scores'})
