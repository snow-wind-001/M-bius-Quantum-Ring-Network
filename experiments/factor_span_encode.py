"""Compute local ordered question features, no accessed gameplay labels."""
from __future__ import annotations

import json

import numpy as np
import torch

from experiments.bridge_minicpm import sha256
from experiments.bridge_qwen import load_frozen, DEFAULT_MODEL
from experiments.factor_online import CACHE, FAMILIES, TASKS, ROOT
from experiments.factor_pairs import features
from experiments.relay_language import encode, lexemes, PREFIX, SUFFIX
from mqr.studies.factor_language import bodies
from mqr.studies.factor_span import Spans


def main() -> None:
    torch.set_num_threads(3)
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cpu')
    spans = Spans()
    words = {}

    def lookup(w):
        if w not in words:
            idx = tokenizer.encode(' '+w, add_special_tokens=False)
            words[w] = model.model.embed_tokens.weight[idx].mean(0).cpu().numpy().astype(float)
        return words[w]
    text = [bodies(f, *spec) for f in FAMILIES for spec in TASKS]
    text.extend(bodies(f, j, i, t) for f in FAMILIES[:2] for i, j, t in TASKS)
    full = [PREFIX+t+SUFFIX for t in text]
    if len(set(full)) != 168:
        raise RuntimeError('Duplicate question')
    tokens = [np.stack([lookup(w) for w in lexemes(t)]) for t in text]
    data = dict(ordered=np.stack([spans.cue(x) for x in tokens]),
                singles=np.stack([spans.cue(x, singles=True) for x in tokens]),
                random=np.stack([spans.random(t) for t in text]),
                lexical=np.stack([features(t) for t in text]), text=np.array(full))
    extra = encode(model, tokenizer, full[120:], 'cpu')
    with np.load(CACHE, allow_pickle=False) as prev:
        np.testing.assert_array_equal(prev['text'], full[:120])
        data['pooled'] = np.vstack((prev['cue'], extra['cue']))
        h = extra['question'].astype(float)
        a = 6*np.sqrt(np.mean(h**2, axis=-1)+float(prev['eps']))
        data['bias'] = np.r_[prev['bias'], h @ prev['v']/a]
        data['scale'] = np.r_[prev['scale'], a]
    for k in ('ordered','singles','random','lexical','pooled'):
        np.testing.assert_allclose(np.linalg.norm(data[k],axis=1), 1., atol=1e-9, rtol=0)
    path = ROOT/'.external/factor_span.npz'
    np.savez(path, **data)
    spec = dict(cache=sha256(path), earlier=sha256(CACHE), words=len(words), size=len(full),
                collisions={k:168-len(np.unique(data[k].round(10),axis=0))
                            for k in ('ordered','singles','random','lexical','pooled')})
    (ROOT/'analysis/results/factor_span_encode.json').write_text(json.dumps(spec, indent=2)+'\n')
    print(spec)


if __name__ == '__main__':
    main()
