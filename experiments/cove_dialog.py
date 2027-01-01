"""E36. Frozen Qwen with a shared, protected, selectively updated Taskmaster calibrator."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np

from experiments.prism_real_source import FINGERPRINT, download
from experiments.pier_real_source import allocate, unused

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'analysis/cove_dialog_plan.md'
LOCK = '1bde4a8b30bc624fe2a83b3ba04d28a78d5c1a5a88ca6bac91e0390793c6b8ce'
OUT = ROOT / 'analysis/results/cove_dialog.json'
DOMAINS = ('coffee_ordering','movie_ticket','pizza_ordering',
           'restaurant_reservation','auto_repair')
CUE = re.compile(r"\b(?:yes|yeah|yep|yup|sure|correct|right|ok|okay|exactly|fine|great|perfect|good|works?|sounds?|please)\b", re.I)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def match(rows: list) -> dict:
    """Match confirmations with unqualified observations at the same field and turn."""
    rng = random.Random(3600)
    by, selected = defaultdict(list), defaultdict(list)
    for row in rows:
        by[row[0],len(row[3])].append(row)
    for g in by.values():
        rng.shuffle(g)
    used, seen = set(), set()
    keys = [(k[:-7],n) for k,n in by if k.endswith('.accept')]

    def size(z):
        return min(len(by[z]),len(by[z[0]+'.accept',z[1]])),z

    for k,n in sorted(keys,key=size):
        for x in by[k+'.accept',n]:
            if x[1] in used or x[2] in seen:
                continue
            y = next((r for r in by[k,n] if r[1] not in used and r[1]!=x[1]
                      and r[2] not in seen and r[2]!=x[2]),None)
            if y is None:
                continue
            used.update((x[1],y[1]))
            seen.update((x[2],y[2]))
            selected[k.split('.')[0]].append((x,y))
    return selected


def split(raw: bytes) -> tuple:
    """Partition all dialogues and normalized exchanges before constructing model inputs."""
    from experiments.pier_real_shift import pairs
    require(sha256(raw).hexdigest()==FINGERPRINT, 'source hash')
    a, old, prior = unused(raw)
    earlier = [r for items in allocate(a).values() for r in items]
    earlier += [r for pair in pairs(raw)[:32] for r in pair]
    old.update(r[1] for r in earlier)
    prior.update(r[2] for r in earlier)
    require(len(old)==len(prior)==2104,'exclusions')
    groups = match([r for r in a if r[1] not in old and r[2] not in prior])
    require([len(groups[d]) for d in DOMAINS]==[98,97,96,79,73], 'coverage')
    rng = random.Random(3601)
    for d in DOMAINS:
        rng.shuffle(groups[d])
    texts, labels, streams = [], [], []
    ids, seen = set(), set()
    digest = sha256()
    fields = Counter()
    for i in range(10):
        courses = []
        for j in range(5):
            d = DOMAINS[(i+j)%5]
            teach, quiz = [], []
            for k,(x,y) in enumerate(groups[d][7*i:7*i+7]):
                require(x[0]==y[0]+'.accept' and len(x[3])==len(y[3]), 'match')
                fields[y[0]] += 1
                for row,t in ((x,1),(y,-1)):
                    key, uid, combo, history = row
                    require(uid not in old and uid not in ids and combo not in seen
                            and combo not in prior, 'record overlap')
                    ids.add(uid)
                    seen.add(combo)
                    digest.update(f'{key}-{uid}-{len(history)}'.encode())
                    (teach if k<3 else quiz).append(len(texts))
                    texts.append((history[-2][1],history[-1][1]))
                    labels.append(t)
            rng.shuffle(teach)
            rng.shuffle(quiz)
            digest.update(np.asarray(teach+quiz,dtype='<i4').tobytes())
            courses.append((np.array(teach),np.array(quiz)))
        streams.append(courses)
    require(len(ids)==len(seen)==700,'split size')
    meta = dict(split=digest.hexdigest(), previous=len(old), distinct=len(ids),
                pair_count=len(seen), overlap=len(old & ids), exchange_overlap=len(prior & seen),
                matched_fields=dict(fields), distinct_sentences=[len(set(t)) for t in zip(*texts)])
    return texts, np.asarray(labels), streams, meta


def questions(row: tuple) -> list:
    """Reverse answer order for each view. No task IDs, position, annotation or future."""
    a = 'Agent: ' + row[0].replace('<|','< |')
    u = 'Customer: ' + row[1].replace('<|','< |')
    yes = 'The customer confirms or accepts a detail already proposed.'
    other = 'The customer supplies a detail without confirming a proposal.'
    return [f'{text}\nWhat is the customer doing?\nA. {x}\nB. {y}\nAnswer only A or B.'
            for text in (a,u,a+'\n'+u) for x,y in ((yes,other),(other,yes))]


def encode(rows: list) -> tuple:
    """Encode each question independently. Return only the three clean margins per row."""
    import torch
    from experiments.bridge_minicpm import sha256 as file_digest
    from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model,tok = load_frozen(DEFAULT_MODEL,'cuda')
    require(not any(p.requires_grad for p in model.parameters()),'unfrozen')
    tok.padding_side = 'left'
    view = [questions(row) for row in rows]
    unique = sorted({q for row in view for q in row},key=lambda q:(len(q),q))
    lookup = {q:j for j,q in enumerate(unique)}
    link = np.array([[lookup[q] for q in row] for row in view])
    template = tok.apply_chat_template([dict(role='user',content='SUBJECT')],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
    prompts = [template.replace('SUBJECT',s) for s in unique]
    ids = tok.encode('A',add_special_tokens=False) + tok.encode('B',add_special_tokens=False)
    require(len(ids)==2,'letter tokens')
    axis = model.lm_head.weight[ids[0]]-model.lm_head.weight[ids[1]]
    values, tokens = [], 0
    with torch.inference_mode():
        for i in range(0,len(prompts),16):
            data = tok(prompts[i:i+16],padding=True,return_tensors='pt',
                       add_special_tokens=False).to(model.device)
            mask = data.attention_mask
            pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
            tokens += int(mask.sum())
            out = model.model(input_ids=data.input_ids,attention_mask=mask,position_ids=pos,
                              use_cache=False,output_hidden_states=False,return_dict=True)
            values.append((out.last_hidden_state[:,-1]@axis).cpu().numpy())
            del out
    margins = np.concatenate(values)[link].reshape(len(rows),3,2)
    raw = (margins[:,:,0]-margins[:,:,1])*.5
    require(np.isfinite(raw).all(), 'nonfinite scores')
    stats = dict(prompts=len(unique),tokens=tokens,parameters=sum(p.numel() for p in model.parameters()),
                 device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated(),
                 seconds=perf_counter()-started, score_hash=sha256(raw.tobytes()).hexdigest(),
                 model=file_digest(DEFAULT_MODEL/'model.safetensors'),
                 template=sha256(template.encode()).hexdigest())
    print('Qwen',len(unique),tokens,stats['seconds'],flush=True)
    del model, axis
    torch.cuda.empty_cache()
    return np.tanh(raw.astype(float)/2),stats


def run(verify: bool = False) -> None:
    """Use the upstream file once, retaining no transcripts, IDs, or per-message estimates."""
    require(sha256(PLAN.read_bytes()).hexdigest()==LOCK, 'plan hash')
    if OUT.exists() and not verify:
        raise FileExistsError('Use --verify to compare against the existing report')
    texts, labels, streams, source = split(download())
    print('WOZ records',len(texts),flush=True)
    clean, gpu = encode(texts)
    cue = np.array([1. if CUE.search(user) else -1. for _,user in texts])
    short = np.array([1. if len(user.split())<=4 else -1. for _,user in texts])
    from analysis.cove_dialog_score import assess
    scores = assess(clean,cue,short,labels,streams)
    result = dict(plan=LOCK,source=source,data=FINGERPRINT,gpu=gpu,**scores)
    if verify:
        expected = json.loads(OUT.read_text())
        for z in (result,expected):
            for key in ('seconds','peak_bytes'):
                z['gpu'].pop(key)
            z.pop('timing')
        require(expected==result,'replay mismatch')
        print('E36 dialog verified')
    else:
        with OUT.open('x') as target:
            json.dump(result,target,indent=2,allow_nan=False)
            target.write('\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    run(cli.parse_args().verify)
