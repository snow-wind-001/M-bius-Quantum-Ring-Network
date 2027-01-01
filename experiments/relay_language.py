"""Training-only-support language diagnostics and unlabelled Qwen3 caches for E6."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, last_live, numerator_vector, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.relay_language import Retrieval, combine, lexemes, unit

TRAIN = ('T0', 'T1', 'T2')
DEV = ('D0', 'D1')
TEST = ('H0', 'H1', 'H2')
PREFIX = '10x10 Go. Rows 1-10, columns ABCDEFGHJK. '
SUFFIX = ' Answer A for yes or B for no. Answer:'
CACHE = ROOT / '.external/relay_language.npz'
PLAN = ROOT / 'analysis/relay_language_plan.md'


def questions(family: str) -> list[str]:
    """Generate prompt bodies only. IDs are used only by this evaluator and corpus builder."""
    directions = ('upper', 'right', 'lower', 'left')
    alt = ('top', 'right', 'bottom', 'left')
    coords = ('rows 6 to 10', 'columns F G H J K', 'rows 1 to 5', 'columns A B C D E')
    bodies = []
    for j, side in enumerate(directions):
        for color in ('Black', 'White'):
            bodies.append({
                'T0': f"Was {color}'s first move in the {side} half of the board?",
                'T1': f"Did {color} play its opening stone in the {side} half?",
                'T2': f"Is the first stone of {color} in the {alt[j]} half?",
                'D0': f"Did the first move made by {color} land in the {side} half?",
                'D1': f"Which half held the initial stone of {color}? Was it the {alt[j]} one?",
                'H0': f"In the {side} half, did {color} place its first stone?",
                'H1': f"Think of the {alt[j]} half. Is that where {color} started?",
                'H2': f"Is {color}'s initial play located within {coords[j]}?",
            }[family])
    for relation, equivalent in [('same', 'identical'), ('different', 'distinct')]:
        for axis, (sides, other) in enumerate([('upper and lower', 'top and bottom'),
                                                ('left and right', 'left and right')]):
            group = ('row groups 1-5 and 6-10', 'column groups ABCDE and FGHJK')[axis]
            bodies.append({
                'T0': f"Were Black's and White's first moves in {relation} halves ({sides})?",
                'T1': f"Using the {sides} halves, did Black and White open in {relation} halves?",
                'T2': f"Are the halves containing the first stones of Black and White {relation} "
                      f"when comparing {other}?",
                'D0': f"Compare the opening moves of Black and White. Are their {sides} half "
                      f"assignments {relation}?",
                'D1': f"By the split into {other}, are the starting regions for both colors {equivalent}?",
                'H0': f"For the {sides} division, did both players choose {relation} halves "
                      f"for their first stones?",
                'H1': f"Think of {other}. Are the two players' opening regions {equivalent}?",
                'H2': f"Using {group}, are the groups of Black's and White's initial plays {relation}?",
            }[family])
    return [PREFIX + q.replace('in same halves', 'in the same half').replace(
            'choose same halves', 'choose the same half') + SUFFIX for q in bodies]


@torch.inference_mode()
def encode(model, tokenizer, texts: list[str], device: str) -> dict:
    """Pool the visible body of each question independently of other rows."""
    q, pooled, lexical = [], [], []
    for text in texts:
        words = lexemes(text[len(PREFIX):-len(SUFFIX)])
        ids = [tokenizer.encode(' ' + word, add_special_tokens=False) for word in words]
        lexical.append(ids)
    word_ids = [idx for words in lexical for idx in words]
    distinct = sorted({idx for word in word_ids for idx in word})
    embeddings = model.model.embed_tokens.weight[distinct].cpu().numpy().astype(float)
    lookup = dict(zip(distinct, embeddings))
    token_mean = unit(np.stack([np.mean([unit(np.mean([lookup[i] for i in ids], axis=0))
                                        for ids in words], axis=0) for words in lexical]))
    store = {}

    def block(_module, _args, output):
        store['middle'] = output

    def pre_norm(_module, args):
        store['pre'] = args[0]

    hooks = [model.model.layers[13].register_forward_hook(block),
             model.model.norm.register_forward_pre_hook(pre_norm)]
    try:
        for start in range(0, len(texts), 12):
            group = texts[start:start+12]
            tok = tokenizer(group, padding=True, return_offsets_mapping=True, return_tensors='pt')
            offsets = tok.pop('offset_mapping').numpy()
            tok = tok.to(device)
            mask = tok['attention_mask']
            tok['position_ids'] = (mask.long().cumsum(1) - 1).masked_fill(mask == 0, 0)
            model.model(**tok, use_cache=False, return_dict=True)
            q.append(last_live(store['pre'], mask).cpu().numpy())
            hidden = store['middle'].cpu().numpy().astype(float)
            for i, text in enumerate(group):
                keep = [j for j, (a, b) in enumerate(offsets[i])
                        if b > len(PREFIX) and a < len(text)-len(SUFFIX)
                        and any(c.isalnum() for c in text[a:b])]
                if not keep:
                    raise ValueError('No content tokens')
                pooled.append(unit(hidden[i, keep]).mean(0))
    finally:
        for hook in hooks:
            hook.remove()
    middle = unit(np.stack(pooled))
    final = np.concatenate(q)
    return dict(question=final, lexical=token_mean, middle=middle, last=unit(final.astype(float)),
                cue=combine(token_mean, middle))


def retrieval(x: np.ndarray, train_count: int, support: list[int]) -> dict:
    """All nearest-neighbour choices precede label comparisons. Held-out queries never write."""
    matrix = x.reshape(-1, 12, x.shape[-1])
    earlier = [(family, task) for family in range(train_count) for task in support]
    order = np.random.default_rng(6129).permutation(len(earlier))
    previous = [earlier[i] for i in order]
    memory = Retrieval()
    if memory.nearest(matrix[0, 0]) is not None:
        raise RuntimeError('Nonempty initial memory')
    for f, j in previous:
        memory.remember(matrix[f, j])
    rows = []
    for f in range(3, len(matrix)):
        choices = [memory.nearest(matrix[f, j]) for j in support]
        predicted = [previous[k][1] for k in choices]
        rows.append(dict(predicted=predicted, hits=int(np.sum(np.array(predicted) == support))))
    return dict(rows=rows, hits=sum(r['hits'] for r in rows), n=len(support)*len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev', 'seal'))
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    dev = RESULTS / 'relay_language_dev.json'
    if args.stage == 'seal' and not dev.exists():
        raise ValueError('Run dev before seal')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    start = time.perf_counter()
    model, tokenizer = load_frozen(args.model, args.device)
    families = TRAIN + (DEV if args.stage == 'dev' else TEST)
    texts = [x for name in families for x in questions(name)]
    forms, ids = token_pair(tokenizer, texts)
    if len(set(texts)) != len(texts):
        raise RuntimeError('Duplicate prompts')
    features = encode(model, tokenizer, texts, args.device)
    q = features.pop('question').reshape(len(families), 12, -1)
    g = model.model.norm.weight
    v = numerator_vector(model.lm_head.weight, g, ids).cpu().numpy()
    eps = float(model.model.norm.variance_epsilon)
    scale = 3 * np.sqrt(np.mean(q.astype(float)**2, axis=-1) + eps)
    base = q.astype(float) @ v / scale
    cue = features['cue'].reshape(len(families), 12, -1)
    if not np.allclose(np.linalg.norm(cue, axis=2), 1, atol=1e-10, rtol=0):
        raise RuntimeError('Unnormalized cues')
    report = dict(stage=args.stage, families=families, forms=forms, token_ids=ids.tolist(),
                  width=cue.shape[-1], model=str(args.model.name), plan_sha256=sha256(PLAN),
                  code_sha256=sha256(Path(__file__)),
                  pool_sha256=sha256(ROOT/'mqr/studies/relay_language.py'),
                  min_median_max_base=np.quantile(base, [0,.5,1]).tolist(),
                  order='T0,T1,T2, then dev/test', torch=torch.__version__)
    if args.stage == 'seal':
        prev = json.loads(dev.read_text())
        if any(report[k] != prev[k] for k in ['plan_sha256','code_sha256','pool_sha256']):
            raise RuntimeError('Code changed between development and test')
        np.savez(CACHE, text=np.asarray(texts).reshape(6, 12), cue=cue, base=base,
                 scale=scale, question=q, v=v, eps=eps, token_ids=ids)
        report['cache_sha256'] = sha256(CACHE)
    for mode, array in features.items():
        report[mode] = dict(all=retrieval(array, 3, list(range(12))),
                            one=retrieval(array, 1, list(range(12))),
                            vertical=retrieval(array, 3, [0,1,8,10]),
                            horizontal=retrieval(array, 3, [2,3,9,11]))
        print(mode, [r['hits'] for r in report[mode]['all']['rows']])
    report['seconds'] = time.perf_counter()-start
    (RESULTS / f'relay_language_{args.stage}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
