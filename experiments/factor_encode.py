"""Build E8 question-only features locally. No observations or answers enter the encoder."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies.factor_language import FAMILIES, OPS, bodies

CACHE = ROOT/'.external/factor_questions.npz'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    model, tokenizer = load_frozen(DEFAULT_MODEL, args.device)
    texts = [PREFIX + bodies(f, i, j, op) + SUFFIX for f in FAMILIES
             for i, j in combinations(range(4), 2) for op in OPS]
    if len(texts) != 120 or len(set(texts)) != len(texts):
        raise ValueError('Question collision')
    forms, ids = token_pair(tokenizer, texts)
    v = numerator_vector(model.lm_head.weight, model.model.norm.weight, ids).cpu().numpy()
    with np.load(ROOT/'.external/compose_language.npz', allow_pickle=False) as prev:
        np.testing.assert_array_equal(prev['v'], v)
        np.testing.assert_array_equal(prev['token_ids'], ids)
    eps = float(model.model.norm.variance_epsilon)
    raw = encode(model, tokenizer, texts, args.device)
    h = raw['question'].astype(float)
    scale = 6 * np.sqrt(np.mean(h*h, axis=-1) + eps)
    out = dict(text=np.asarray(texts), v=v, eps=eps, token_ids=ids,
               bias=h @ v / scale, scale=scale, **raw)
    for k, x in out.items():
        if k != 'text' and not np.isfinite(x).all():
            raise ArithmeticError(k)
    np.testing.assert_allclose(np.linalg.norm(out['cue'], axis=1), 1., atol=1e-10, rtol=0)
    np.savez(CACHE, **out)
    sources = [Path(__file__).resolve(), ROOT/'mqr/studies/factor_language.py',
               ROOT/'experiments/relay_language.py', ROOT/'mqr/studies/relay_language.py']
    info = dict(families=FAMILIES, size=len(texts), device=args.device, torch=torch.__version__,
                cache=sha256(CACHE), source={str(f.relative_to(ROOT)):sha256(f) for f in sources},
                model=DEFAULT_MODEL.name, forms=forms, ids=ids.tolist(),
                files={f:sha256(DEFAULT_MODEL/f) for f in
                       ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')})
    (RESULTS/'factor_encode.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    main()
