"""Online exclusion experiments on E12 readouts, with no option-label updates."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.stride_arena import draw
from experiments.tide_online import DATA, ROOT, digest, inputs, label, previous
from mqr.studies.stride_state import Encoder
from mqr.studies.tide_exclude import Router
from mqr.studies.tide_filter import products, value
from mqr.studies.tide_language import NAMES, TRIPLES

CHECKS = (0, 2, 4, 8, 16, 32, 64)
PLAN = ROOT/'analysis/tide_exclude.md'


def prompt(order: list, drop: int, family: str) -> tuple:
    """Return visible text, word offsets, and a local outlier baseline."""
    keep, omit = {'X': ('Keep {} on the checklist.', 'Leave {} off the checklist.'),
                  'Y': ('Use {}.', 'Ignore {}.'),
                  'Z': ('Do not ignore {}.', 'Ignore {}.')}[family]
    text = 'A referee is checking a game. Four possible rules have been mentioned.'
    spans, clauses = [], []
    for j, i in enumerate(order):
        word = NAMES[i]
        text += ' '
        clause = (omit if j == drop else keep).format(word)
        start = len(text) + clause.index(word)
        text += clause
        spans.append((start, start+len(word), len(text)))
        clauses.append(clause.replace(word, '_'))
    counts = Counter(clauses)
    return (text+' After reviewing the moves against the active rules, would you grant a pass?',
            spans, np.asarray([counts[c] for c in clauses]))


def design(seed: int, bank: dict) -> list:
    rng = np.random.default_rng([seed, 12557])
    groups = [u for u in combinations(range(10), 4)
              if sum(t in bank for t in combinations(u, 3)) >= 2]
    if len(groups) < 64:
        raise ValueError('Insufficient coverage')
    sets = []
    for j, p in enumerate(rng.permutation(len(groups))[:64]):
        order = rng.permutation(groups[p]).tolist()
        keys = [tuple(sorted(set(order)-{w})) for w in order]
        ix = np.array([i for i,k in enumerate(keys) if k in bank])
        targets = [int(rng.choice(ix))] if j < 32 else ix.tolist()
        rows = np.sort(rng.choice(32, 2, replace=False))
        items = [(t, family, *prompt(order, t, family))
                 for t in targets for family in ('X' if j < 32 else 'XYZ')]
        sets.append((order, ix, [bank[keys[i]] for i in ix], items, rows))
    return sets


@torch.inference_mode()
def features(model, tokenizer, items: list) -> dict:
    storage, result = {}, {}
    def capture(_, args, output):
        storage['hidden'] = output
    handle = model.model.layers[13].register_forward_hook(capture)
    try:
        for i in range(0, len(items), 24):
            batch = items[i:i+24]
            tok = tokenizer([p[2] for p in batch], padding=True, return_offsets_mapping=True,
                            return_tensors='pt')
            offset = tok.pop('offset_mapping').numpy()
            tok = tok.to('cuda')
            mask = tok['attention_mask']
            tok['position_ids'] = (mask.long().cumsum(1)-1).masked_fill(mask == 0, 0)
            model.model(**tok, use_cache=False, return_dict=True)
            for j, (_, _, text, spans, _) in enumerate(batch):
                ends = offset[j,:,1]
                ids = [[np.flatnonzero(ends > a)[0]-1, np.flatnonzero(ends >= b)[0],
                        np.flatnonzero(ends >= c)[0]] for a,b,c in spans]
                state = storage['hidden'][j, np.asarray(ids)].cpu().numpy().astype(float)
                z = state / np.linalg.norm(state, axis=-1, keepdims=True)
                result[text] = z.reshape(4,-1)
    finally:
        handle.remove()
    return result


def run(seed: int, model, tokenizer, event, forms) -> dict:
    raw = (DATA/f'tide_{seed}.json').read_bytes()
    log = json.loads(raw)
    parent, h = previous(seed, event)
    assert log['seed'] == seed and h == log['parent']
    encoder = Encoder(parent.parent, event)
    bank = {TRIPLES[r['question']]:(r['code'], log['rules'][r['t']])
            for r in log['streams']['active']['rows'] if r['registered']}
    cases = design(seed, bank)
    hidden = features(model, tokenizer, [it for g in cases for it in g[3]])
    routes = dict(bag=Router(1), position=Router(4), qwen=Router(3072))
    audit, held, layouts = [], [], set()
    for k,(order, ix, candidates, items, rows) in enumerate(cases):
        ep = draw(469000000+100*(seed-13301)+k, 2*(k % 13))
        layouts.add(tuple(sorted(ep.moves[0,:20])))
        frame = encoder.encode(ep.moves)
        x = products(frame.bits)
        actions = np.stack([value(x, code) for code,_ in candidates])
        for t, family, text, spans, rarity in items:
            f = {'bag':np.ones((len(ix),1)), 'position':np.eye(4)[ix], 'qwen':hidden[text][ix]}
            target = ix.tolist().index(t)
            if k >= 32:
                y = label(ep.truth, candidates[target][1])
                held.append((family, k, target, f, (actions == y).mean(1), int(rarity[ix].argmin())))
                continue
            trace = {}
            follow = np.stack([np.sign(encoder.old.book.score(frame.base, forms[0][j]))
                               for j in (0,1)], axis=1)
            for name,r in routes.items():
                game = ep.fork()
                opt = r.choose(f[name])
                a = r.offer(f[name], actions, rows)
                game.play(a)
                branch,_ = game.reply()
                game.finish(follow[np.arange(32), branch])
                y = label(ep.truth, candidates[target][1])
                verdicts = game.feedback(y, np.isin(np.arange(32),rows))
                agree = r.feedback(verdicts)
                assert game.paid == 2 and game.complete == 32
                trace[name] = dict(choice=opt, correct=int((a == y).sum()), compatible=agree,
                                   verdicts=verdicts, committed=np.packbits(a > 0).tobytes().hex(),
                                   weights=r.w.copy())
            audit.append(dict(rows=rows.tolist(), target=target, options=ix.tolist(), trace=trace))
    assert len(layouts) == 64 and all(r.paid == 64 for r in routes.values())
    series = {}
    for family in 'XYZ':
        records = [x for x in held if x[0] == family]
        series[family] = {}
        for name in [*routes,'rarity','oracle']:
            scores = []
            for n in CHECKS:
                if name in routes:
                    w = audit[n//2-1]['trace'][name]['weights'] if n else np.zeros_like(routes[name].w)
                out, ok = [], set(range(32,64))
                for _,k,j,f,values,rare in records:
                    idx = (j if name == 'oracle' else rare if name == 'rarity'
                           else int((f[name] @ w).argmax()))
                    out.append((j == idx, values[idx]))
                    if j != idx:
                        ok.discard(k)
                scores.append([*np.mean(out,axis=0),len(ok)/32])
            series[family][name] = dict(n=len(records), scores=scores,
                n80=next((n for n,s in zip(CHECKS,scores) if s[0]>=.8),None))
    for row in audit:
        for values in row['trace'].values():
            del values['weights']
    return dict(seed=seed, log=digest(raw), parent=h, words=[g[0] for g in cases], paid=64,
                audit=audit, series=series)


def main() -> None:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    model, tokenizer = load_frozen(DEFAULT_MODEL,'cuda')
    event,forms = inputs()
    trials = []
    for seed in range(13301,13309):
        trials.append(run(seed, model, tokenizer, event, forms))
        print(seed,flush=True)
    plan = digest(PLAN.read_text().split('\n## 实测')[0].rstrip().encode())
    files = [Path(__file__), ROOT/'mqr/studies/tide_exclude.py']
    out = dict(plan=plan, checks=CHECKS, metrics=['option','action','group'],
               sources={p.name:digest(p.read_bytes()) for p in files}, trials=trials)
    (ROOT/'analysis/results/tide_exclude.json').write_text(json.dumps(out, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
