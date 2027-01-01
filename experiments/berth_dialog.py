"""E37. Direct single-field identification on new English Taskmaster-1 WOZ turns.

Original data and attribution in analysis/prism_real_source.md. No conversation,
utterance, identifier, embedding or individual model score is persisted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.cove_dialog_coverage import OPTIONS
from experiments.cove_dialog import DOMAINS, FINGERPRINT, allocate, download, match, require, unused

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'analysis/berth_dialog_plan.md'
OUT = ROOT / 'analysis/results/berth_dialog.json'
LOCK = '9ed8b60931f79e0092113e7e4be539155692e6d22c72640e6376cca988c02b03'
TASKS = tuple(OPTIONS[k] for k in (4, 2, 1, 0, 3))
N = 10
PAIRS = 5
TRAIN = 2

# Use domain information only in the separate, stronger comparison.
OPTIONS_BY_DOMAIN = {
    'restaurant_reservation': ('reservation time or number of guests',
                               'restaurant name, location or seating preference'),
    'movie_ticket': ('show time or number of tickets',
                     'movie title, theater, location or screening format'),
    'coffee_ordering': ('drink size', 'drink name, milk or another preference'),
    'auto_repair': ('appointment date or time', 'reason for service'),
    'pizza_ordering': ('pizza size', 'pizza type, topping, crust or another preference'),
}
GENERIC = ('a date or time, a number of guests or tickets, or the size of an order',
           'an item, service, place, option, or preference other than size')


def pool(raw: bytes) -> tuple:
    """Replicate all earlier allocations before filtering single sentences in either role."""
    from experiments.pier_real_shift import pairs
    require(sha256(raw).hexdigest() == FINGERPRINT, 'WOZ fingerprint')
    rows, ids, seen = unused(raw)
    old = [r for part in allocate(rows).values() for r in part]
    old += [r for pair in pairs(raw)[:32] for r in pair]
    ids.update(r[1] for r in old)
    seen.update(r[2] for r in old)
    groups = match([r for r in rows if r[1] not in ids and r[2] not in seen])
    rng = random.Random(3601)
    for domain in DOMAINS:
        rng.shuffle(groups[domain])
        selected = [r for pair in groups[domain][:70] for r in pair]
        ids.update(r[1] for r in selected)
        seen.update(r[2] for r in selected)
    require(len(ids) == len(seen) == 2804, 'prior allocations')
    return [r for r in rows if r[1] not in ids and r[2] not in seen], ids, seen


def match_new(rows: list, seen: set) -> dict:
    """Same business and exact turn number. No text repeated in either role."""
    used = {t for pair in seen for t in pair}
    chosen = {}

    def keys(r: tuple) -> set:
        return {r[1], *r[2]}

    for domain, a, b in TASKS:
        categories = {domain+'.'+field: j for j, side in enumerate((a,b)) for field in side}
        data = [r for r in rows if r[0] in categories and not set(r[2]) & used]
        random.Random(3712).shuffle(data)
        by = defaultdict(lambda: [[], []])
        counts = Counter(u for r in data for u in (r[1], *r[2]))
        for r in data:
            by[len(r[3])][categories[r[0]]].append(r)
        pairs = []
        for i in sorted(by, key=lambda j: min(map(len, by[j]))):
            left, right = by[i]
            for half in (left, right):
                half.sort(key=lambda r: sum(counts[k] for k in keys(r)))
            for x in left:
                if keys(x) & used:
                    continue
                y = next((r for r in right if not keys(r) & (keys(x) | used)), None)
                if y:
                    pairs.append((x,y))
                    used.update(keys(x) | keys(y))
        chosen[domain] = pairs
    return chosen


def split(raw: bytes) -> tuple:
    """Return ephemeral role texts and a balanced chronological schedule."""
    rows, previous_ids, previous_pairs = pool(raw)
    choices = match_new(rows,previous_pairs)
    names = list(choices)
    counts = [len(choices[d]) for d in names]
    require(counts == [55,59,60,78,80], 'record allocation')
    rng = random.Random(3713)
    for d in names:
        rng.shuffle(choices[d])
    labels, samples, streams = [], [], []
    ids, sentences = set(), set()
    fields = Counter()
    orders = np.zeros((len(names),len(names)),int)
    digest = sha256()
    for i in range(N):
        tasks = []
        for j in range(len(names)):
            k = (i+j) % len(names)
            d = names[k]
            orders[j,k] += 1
            teach, quiz = [], []
            for p, pair in enumerate(choices[d][PAIRS*i:PAIRS*(i+1)]):
                require(len(pair[0][3]) == len(pair[1][3]), 'turn match')
                for side, (field,uid,combo,history) in enumerate(pair):
                    require(uid not in ids and uid not in previous_ids, 'dialogue overlap')
                    require(not set(combo) & sentences and len(set(combo)) == 2, 'repeated text')
                    require(field in {d+'.'+f for f in TASKS[k][side+1]}, 'category')
                    fields[field] += 1
                    ids.add(uid)
                    sentences.update(combo)
                    digest.update(f'{field}/{uid}/{len(history)}'.encode())
                    (teach if p < TRAIN else quiz).append(len(samples))
                    samples.append((history[-2][1], history[-1][1], d))
                    labels.append((1,-1)[side])
            rng.shuffle(teach)
            rng.shuffle(quiz)
            digest.update(np.asarray(teach+quiz,dtype='<i4').tobytes())
            tasks.append((np.array(teach), np.array(quiz)))
        streams.append(tasks)
    overlap = len(sentences & {x for pair in previous_pairs for x in pair})
    require(len(ids) == 500 and len(sentences) == 1000 and not overlap, 'coverage')
    require((orders == 2).all(), 'unbalanced sequence')
    return samples, np.array(labels), streams, dict(
        split=digest.hexdigest(), earlier=len(previous_ids), new_dialogues=len(ids),
        sentences=len(sentences), sentence_overlap=overlap, prior_id_overlap=len(previous_ids & ids),
        fields=dict(fields), available_pairs=counts, domain_order=names, per_slot=orders.tolist())


def questions(row: tuple) -> list:
    """The first three views stay domain blind. The fourth uses only domain-specific options."""
    a = 'Agent: ' + row[0].replace('<|','< |')
    u = 'Customer: ' + row[1].replace('<|','< |')
    views = [(a, GENERIC), (u, GENERIC), (a+'\n'+u,GENERIC),
             (a+'\n'+u,OPTIONS_BY_DOMAIN[row[2]])]
    return [
        f'{text}\nWhich kind of detail does the customer supply in this exchange?\n'
        f'A. {x}\nB. {y}\nAnswer only A or B.'
        for text, choices in views for x,y in (choices,choices[::-1])]


def encode(rows: list) -> tuple:
    """Encode each question independently. Return only the four clean margins per row."""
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
    margins = np.concatenate(values)[link].reshape(len(rows),4,2)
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


def inputs() -> dict:
    """Track the local source files used by a run."""
    paths = ['analysis/berth_dialog_plan.md', 'experiments/berth_dialog.py',
             'mqr/studies/berth_dialog.py','analysis/berth_dialog_score.py',
             'analysis/cove_dialog_coverage.py','experiments/cove_dialog.py',
             'experiments/pier_real_source.py','experiments/pier_real_shift.py',
             'experiments/prism_real_source.py','experiments/harbor_real_source.py',
             'experiments/bridge_qwen.py', 'analysis/cove_dialog_score.py',
             'mqr/studies/cove_dialog.py']
    return {name:sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}


def main(verify: bool) -> None:
    """Score the locked protocol, discarding texts and per-utterance scores after use."""
    from mqr.studies.berth_dialog import words
    from analysis.berth_dialog_score import assess
    lock = inputs()
    require(lock['analysis/berth_dialog_plan.md'] == LOCK, 'plan hash')
    if OUT.exists() and not verify:
        raise FileExistsError('Use --verify')
    rows, y, streams, source = split(download())
    print('WOZ unique records',len(rows),flush=True)
    scores, gpu = encode(rows)
    short = np.where([len(r[1].split())<=4 for r in rows],1.,-1.)
    stats = assess(scores,words(rows),short,y,streams)
    require(lock == inputs(), 'moving inputs')
    result = dict(inputs=lock,data=FINGERPRINT,source=source,gpu=gpu,**stats)
    if verify:
        expected = json.loads(OUT.read_text())
        for r in (result,expected):
            for k in ('seconds','peak_bytes'):
                r['gpu'].pop(k)
            r.pop('timing')
        require(result==expected,'replay mismatch')
        print('Replayed E37 successfully',flush=True)
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
        print(result['gates'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    main(cli.parse_args().verify)
