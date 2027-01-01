"""Extract frozen Qwen3 responses to unlabeled council questions before any teaching."""
from __future__ import annotations

import json

import numpy as np
import torch

from experiments.bridge_minicpm import RESULTS, numerator_vector, score_rows, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import encode
from experiments.stride_encode import RESIDUALS, outputs
from mqr.studies import harbor_prompt, tide_language


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    texts = harbor_prompt.texts()
    if len(set(texts)) != 360 or set(texts).intersection(tide_language.corpus()):
        raise ArithmeticError('Unexpected duplicate in prompt family')
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    _, ids = token_pair(tokenizer, texts)
    norm, head = model.model.norm, model.lm_head.weight
    eps = float(norm.variance_epsilon)
    v = numerator_vector(head, norm.weight, ids)
    with np.load(tide_language.CACHE, allow_pickle=False) as old:
        np.testing.assert_array_equal(old['v'], v.cpu().numpy())
        np.testing.assert_array_equal(old['token_ids'], ids)
    raw = encode(model, tokenizer, texts, 'cuda')
    h = raw['question'].astype(float)
    scale = 6*np.sqrt(np.mean(h*h, axis=1)+eps)
    bias = h @ v.cpu().numpy()/scale
    idx = np.repeat(np.arange(len(h)), 3)
    result = score_rows(torch.as_tensor(h, device=head.device), v, norm, head, ids, eps,
                        idx, np.tile(RESIDUALS, len(h))*scale[idx], 120)
    scores = outputs(result, ids, bias)
    np.savez(harbor_prompt.CACHE, text=texts, cue=raw['cue'], bias=bias, scale=scale,
             top=scores['top_sign'])
    harbor_prompt.bank()
    out = dict(cache=sha256(harbor_prompt.CACHE), model=DEFAULT_MODEL.name, texts=texts,
               weights=sha256(DEFAULT_MODEL/'model.safetensors'), bias=bias.tolist(),
               max_bias=float(abs(bias).max()), hits=scores['hit'].reshape(120,3,3).sum(0).tolist(),
               native=scores['top'].tolist(), forced=scores['forced'].tolist(), ids=ids.tolist(),
               max_error=float(abs(scores['delta']-scores['analytic']).max()))
    (RESULTS/'harbor_prompts.json').write_text(json.dumps(out, allow_nan=False))
    print(out['hits'], out['max_bias'], out['max_error'])


if __name__ == '__main__':
    main()
