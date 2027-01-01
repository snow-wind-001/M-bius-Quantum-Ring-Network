"""Low-frequency consolidation. Test without a recurrent state or intermediate call."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.sound_lora import ANCHORS, CHECK, OTHER, behavior, inputs
from experiments.tidal_trace import trained, FILE
from mqr.studies.sound_lora import Retained, install, residual
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_words import apply_op, OUT, ROOT, WORDS

ARMS = ('base', 'single', 'compose', 'reverse')


def corpus() -> tuple:
    s = trained()
    known = sorted({i for i, _ in s.known})
    relative = [k for k in known if s.known[k, 0] != s.known[k, 1]]
    assert len(relative) == 32
    samples, labels, keys = [], [], []
    def add(kind: str, a: int, seq: list, y: int) -> None:
        text = '\n'.join(seq)
        color = ('White', 'Black')[a]
        samples.append(f'We play Black in Go. Current reference color: {color}\n'
                       f'Apply all instructions in order. Each modifies the previous selection.\n'
                       f'{text}\nAfter all changes, what color is selected? Reply White or Black.')
        labels.append(y)
        keys.append(kind)
    for k in known:
        for a in range(2):
            add('fit', a, [WORDS[k]], s.known[k, a])
    used = set()
    for kind, lengths, seed in (('distill', [2, 8], 300172), ('novel', [2, 8, 32], 300173)):
        rng = random.Random(seed)
        for n in lengths:
            for _ in range(32):
                while True:
                    seq = tuple(rng.choices(relative, k=n))
                    if seq not in used:
                        break
                used.add(seq)
                for a in range(2):
                    y = a
                    for i in seq:
                        y = s.known[i, y]
                    add(kind+str(n), a, [WORDS[k] for k in seq], y)
    for i, g in enumerate(RESERVE):
        for t in g:
            for a in range(2):
                add('unseen', a, [t], apply_op(a, i))
    assert len(set(samples)) == len(samples)
    return samples+list(ANCHORS+CHECK+OTHER), np.array(labels), np.array(keys)


def release(row: dict) -> bool:
    return (row['fit']['hits'] == 128 and all(row['novel'+str(k)]['pairs']>=26 for k in (2, 8, 32))
            and row['unseen']['gain'] >= 0 and row['anchor']['flips']==0 and row['old']['flips']<=1
            and row['old']['kl']<=.05)


@torch.no_grad()
def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    strings, labels, keys = corpus()
    model, tok = load_frozen(DEFAULT_MODEL, 'cuda')
    mlp, norm, head = model.model.layers[-1].mlp, model.model.norm, model.lm_head
    ids = [tok.encode(k, add_special_tokens=False) for k in ('White', 'Black')]
    assert all(len(i) == 1 for i in ids)
    ids = [i[0] for i in ids]
    left = F.normalize(head.weight[ids]*norm.weight, dim=1).T.contiguous()
    x, z, orig = inputs(model, tok, strings, batch=5)
    start = Retained.begin(x[-48:-32], 2)
    results = {}
    for mode in ARMS:
        if mode == 'base':
            state = start
        else:
            n = 128 if mode == 'single' else 256
            target = torch.tensor(labels[:n] ^ int(mode == 'reverse'), device=model.device)
            words = torch.tensor(ids, device=model.device)[target]
            pos = torch.arange(n, device=model.device)
            gap = orig[:n].max(1).values-orig[pos, words]
            scale = (gap+10.)*z[:n].square().mean(1).sqrt() / (head.weight[words]*norm.weight).norm(dim=1)
            coeff = x.new_zeros(n, 2)
            coeff[pos, target] = scale
            state = start.proposal(x[:n], coeff)
        edited = head(norm(residual(x, z, state.right, left)))
        r = dict(anchor=behavior(orig[-48:-32], edited[-48:-32]), old=behavior(orig[-32:], edited[-32:]),
                 max_drift=float((orig[-48:-32]-edited[-48:-32]).abs().max()),
                 trainable=int(state.right.numel()), fixed=int(left.numel()), norm=float(state.right.norm()))
        hits = (edited[:len(labels)].argmax(1).cpu().numpy() == np.asarray(ids)[labels])
        forced = (edited[:len(labels), ids].argmax(1).cpu().numpy() == labels)
        for k in sorted(set(keys)):
            a, b = hits[keys==k], forced[keys==k]
            r[k] = dict(n=len(a), hits=int(a.sum()), pairs=int(a.reshape(-1, 2).all(1).sum()),
                        forced=int(b.sum()), forced_pairs=int(b.reshape(-1, 2).all(1).sum()))
        r['pred'] = edited[:len(labels)].argmax(1).tolist()
        r['unseen']['gain'] = r['unseen']['hits'] - (results['base']['unseen']['hits'] if results else r['unseen']['hits'])
        r['eligible'] = release(r)
        if mode == 'compose':
            old = install(mlp, state.right, left)
            try:
                _, _, direct = inputs(model, tok, strings, batch=5)
            finally:
                mlp.down_proj = old
            r['installed_flips'] = int((direct.argmax(1)!=edited.argmax(1)).sum())
            r['installed_error'] = float((direct-edited).abs().max())
            assert not r['installed_flips'] and r['installed_error'] < .01
            del direct
        results[mode] = r
        print(mode, {k: v for k, v in r.items() if k not in ('pred', 'distill2', 'distill8')}, flush=True)
        del edited
    info = dict(study=results, labels=labels.tolist(), groups=keys.tolist(), tokens=sum(len(tok.encode(
        tok.apply_chat_template([dict(role='user', content=v)], tokenize=False,
            add_generation_prompt=True, enable_thinking=False))) for v in strings),
        seconds=perf_counter()-t, peak=torch.cuda.max_memory_allocated(), inputs={
            str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in (
                Path(__file__).resolve(), FILE, ROOT/'analysis/tidal_lora_plan.md', ROOT/'experiments/tidal_trace.py',
                ROOT/'mqr/studies/sound_lora.py', ROOT/'experiments/sound_lora.py')})
    file = OUT/'tidal_lora.json'
    if file.exists():
        prior = json.loads(file.read_bytes())
        assert info['inputs'] == prior['inputs']
        for k in ARMS:
            assert results[k]['pred'] == prior['study'][k]['pred']
    else:
        file.write_text(json.dumps(info, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
