"""Separate the expression of relative intent from the two possible absolute colors."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.relay_consolidate import chat
from experiments.tidal_encode import Internal, CACHE, INFO, NULLS
from mqr.studies.tidal_words import WORDS, OUT, ROOT
from mqr.studies.tidal_new import CATALOG

PATH = OUT/'tidal_meaning.npz'
INDEX = OUT/'tidal_meaning.json'
OPTIONS = (
    ('围棋教练正在修改要参考的棋子颜色。我方执黑，对手执白。教练说「{}」。这句话要求什么？',
     (('原样保留当前选择', '黑白互换，选择与当前相反的颜色', '最终指定白方', '最终指定黑方'),
      ('根据此前选择保留或反选', '直接指定黑或白，与原选择无关'),
      ('不换，维持原选择', '选当前颜色的对家'), ('要求看白棋', '要求看黑棋'))),
    ('In Go our team is Black. Our opponent plays White. Which instruction is being given?\n{}',
     (('keep the existing choice', 'switch to the opposite color', 'always White', 'always Black'),
      ('depends on the current selection', 'names a specific final side independent of current choice'),
      ('leave the choice as it is', 'change to the other side'), ('pick White', 'pick Black'))),
)


def lock() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(), CACHE, INFO, ROOT/'mqr/studies/tidal_new.py',
             ROOT/'analysis/tidal_semantic_plan.md')}


@torch.inference_mode()
def score(net: Internal, word: str) -> np.ndarray:
    prompts = []
    for form, groups in OPTIONS:
        for opts in groups:
            for j in range(len(opts)):
                answers = '\n'.join(f'{a}. {opts[(i+j)%len(opts)]}'
                                     for i, a in enumerate('ABCD'[:len(opts)]))
                prompts.append(chat(net.tok, form.format(word)+'\n'+answers+'\nReply with a letter.'))
    letters = [net.tok.encode(s, add_special_tokens=False)[0] for s in 'ABCD']
    data = net.tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(net.device)
    mask = data.attention_mask
    net.tokens += int(mask.sum())
    positions = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
    u = net.model.model(**data, position_ids=positions, use_cache=False).last_hidden_state[:, -1]
    z = net.model.lm_head(u)[:, letters].cpu().double().numpy()
    i, result = 0, []
    for n in [4, 2, 2, 2]*2:
        v = np.mean([np.roll(z[i+j, :n], j) for j in range(n)], 0)
        result.extend(v-v.mean() if n == 4 else [v[1]-v[0]])
        i += n
    return np.array(result)


def main() -> None:
    torch.set_num_threads(1)
    t = perf_counter()
    net = Internal()
    data = {}
    extras = sorted(set(CATALOG)-set(WORDS))
    with np.load(CACHE, allow_pickle=False) as old:
        for mode in ('neutral', 'explicit', 'inject'):
            n = old[mode].shape[1]
            lines = [(x, i) for x in extras for i in range(n)]
            buf = []
            for j in range(0, len(lines), 12):
                texts, colors = zip(*lines[j:j+12])
                buf.append(net.run(list(texts), list(colors), mode)[0])
            extra = np.concatenate(buf).reshape(-1, n, 1024)
            data[mode] = np.concatenate((old[mode][:len(WORDS)], extra, old[mode][len(WORDS):]))
    base = perf_counter()
    tokens = net.tokens
    data['diagnostic'] = np.array([score(net, w) for w in WORDS+tuple(extras)+NULLS])
    elapsed = perf_counter()-base
    if PATH.exists():
        assert json.loads(INDEX.read_bytes())['inputs'] == lock()
        with np.load(PATH, allow_pickle=False) as old:
            for k, v in data.items():
                np.testing.assert_allclose(old[k], v, atol=2.e-4, rtol=1.e-4)
        return
    np.savez_compressed(PATH, **data)
    meta = dict(inputs=lock(), extra_tokens=tokens, query_tokens=net.tokens-tokens, elapsed=elapsed,
                total=perf_counter()-t, peak=torch.cuda.max_memory_allocated(), cache=sha256(PATH.read_bytes()).hexdigest())
    INDEX.write_text(json.dumps(meta, allow_nan=False)+'\n')
    print(meta)


if __name__ == '__main__':
    main()
