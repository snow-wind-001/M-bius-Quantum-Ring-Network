"""Encode 135 unlabeled E11 prompts and verify all ternary native Qwen3 answers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, score_rows, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies import stride_language as language
from mqr.studies.relay_language import lexemes

REPORT = RESULTS/'stride_language.json'
RESIDUALS = (-1, 0, 1)


def audit(cue: np.ndarray) -> dict:
    """Cosine H-to-T/P nearest neighbour with all 45 pairs present and no answers."""
    n = len(language.PAIRS)
    if cue.shape != (3*n, 512) or not np.allclose(np.linalg.norm(cue, axis=1), 1., atol=1e-10, rtol=0):
        raise ValueError('Need three complete sets of normalized vectors')
    sim = cue[2*n:] @ cue[:2*n].T
    best = sim.argmax(1)
    same = np.arange(n)[:, None] == np.tile(np.arange(n), 2)
    gap = np.where(same, sim, -np.inf).max(1)-np.where(same, -np.inf, sim).max(1)
    shared = [len(set(pair).intersection(language.PAIRS[k % n]))
              for pair, k in zip(language.PAIRS, best)]
    return dict(n=n, hits=shared.count(2), one_word=shared.count(1), no_word=shared.count(0),
                strict_wins=int((gap > 0).sum()), ties=int((gap == 0).sum()),
                gap=gap.tolist(), winners=best.tolist())


def outputs(result: dict, ids: np.ndarray, bias: np.ndarray) -> dict:
    """Decode native scores into [prompt, residual+1] tables. Hit means winner is forced A/B."""
    shape = (len(bias), 3)
    if not (np.abs(bias) < 1.).all():
        raise ValueError('A signed correction must be able to control the answer')
    forced = np.where(np.asarray(result['native']).reshape(shape) == 0, 1, -1)
    top = np.asarray(result['argmax']).reshape(shape)
    top_sign = np.where(top == ids[0], 1, np.where(top == ids[1], -1, 0))
    proxy = np.where(bias[:, None]+np.asarray(RESIDUALS) >= 0, 1, -1)
    if not np.array_equal(proxy, forced):
        raise ArithmeticError('Full head A/B disagrees with the signed answer')
    return dict(top=top, forced=forced, top_sign=top_sign, hit=top_sign == forced,
                delta=np.asarray(result['delta']).reshape(shape),
                analytic=np.asarray(result['analytic_delta']).reshape(shape),
                mass=np.asarray(result['mass']).reshape(shape))


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    texts = language.corpus()
    if ((PREFIX, SUFFIX) != (language.PREFIX, language.SUFFIX)
            or len(texts) != 135 or len(set(texts)) != 135):
        raise RuntimeError('Unexpected prompt header or duplicate question')
    words = {s.lower() for s in language.NAMES}
    if 'ember' in words or len(words) != 10:
        raise ValueError('Name reuse')
    for i, j in language.PAIRS:
        a, b, c = (set(lexemes(language.bodies(f, i, j))) for f in language.FAMILIES)
        names = {language.NAMES[k].lower() for k in (i, j)}
        if a & b != names or c & words != names:
            raise ValueError('Ambiguous pair identity')
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    forms, ids = token_pair(tokenizer, texts)
    norm, head = model.model.norm, model.lm_head.weight
    v = numerator_vector(head, norm.weight, ids)
    eps = float(norm.variance_epsilon)
    references = {}
    for series in ('factor', 'weave', 'orbit'):
        source = ROOT/f'.external/{series}_questions.npz'
        with np.load(source, allow_pickle=False) as old:
            np.testing.assert_array_equal(v.cpu().numpy(), old['v'])
            np.testing.assert_array_equal(ids, old['token_ids'])
            if eps != float(old['eps']) or words.intersection(lexemes(' '.join(old['text'].ravel()))):
                raise ValueError('Incompatible normalization or earlier use of name')
        references[series] = sha256(source)
    raw = encode(model, tokenizer, texts, 'cuda')
    h = raw['question'].astype(float)
    scale = 6*np.sqrt(np.mean(h*h, axis=1)+eps)
    bias = (h @ v.cpu().numpy())/scale
    index = np.repeat(np.arange(len(h)), len(RESIDUALS))
    correction = np.tile(RESIDUALS, len(h))
    result = score_rows(torch.as_tensor(h, device='cuda'), v, norm, head, ids, eps, index,
                        correction*scale[index], 135)
    if result['audit']['max_abs_delta_error'] > 1e-3 or result['audit']['tied_native']:
        raise ArithmeticError('Native Qwen3 margin mismatch or tie')
    tables = outputs(result, ids, bias)
    out = dict(text=np.asarray(texts), eps=eps, token_ids=ids, v=v.cpu().numpy(),
               scale=scale, bias=bias, pairs=np.asarray(language.PAIRS), residuals=RESIDUALS,
               **raw, **{'native_'+k:x for k, x in tables.items()})
    if not all(np.isfinite(x).all() for k, x in out.items() if k != 'text'):
        raise ValueError('Nonfinite feature')
    retrieval = audit(raw['cue'])
    np.savez(language.CACHE, **out)
    bank = language.questions()
    for k, row in enumerate(out['cue']):
        f, pos = divmod(k, len(language.PAIRS))
        q = bank[language.PAIRS[pos]][f]
        np.testing.assert_array_equal(q.cue, row)
        np.testing.assert_allclose(q.scale*q.bias, h[k] @ out['v'], atol=1e-12, rtol=0)
    files = [Path(__file__).resolve(), ROOT/'mqr/studies/stride_language.py',
             ROOT/'mqr/studies/weave_language.py', ROOT/'experiments/relay_language.py',
             ROOT/'mqr/studies/relay_language.py', ROOT/'experiments/bridge_qwen.py',
             ROOT/'experiments/bridge_minicpm.py']
    info = dict(families=language.FAMILIES, names=language.NAMES, pairs=language.PAIRS,
                text=texts, size=len(texts), residuals=RESIDUALS, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cache=sha256(language.CACHE), old_cache=references,
                source={str(p.relative_to(ROOT)):sha256(p) for p in files},
                model=DEFAULT_MODEL.name, forms=forms, ids=ids.tolist(), retrieval=retrieval,
                bias=bias.tolist(), scale=scale.tolist(), max_abs_bias=float(np.abs(bias).max()),
                vocabulary=len(head), audit=result['audit'], native={k:x.tolist() for k,x in tables.items()},
                files={f:sha256(DEFAULT_MODEL/f) for f in
                       ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')})
    REPORT.write_text(json.dumps(info, allow_nan=False, separators=(',', ':'))+'\n')
    print('Saved', info['cache'], 'H pair hits', retrieval['hits'], 'bias', info['max_abs_bias'])
    print(info['audit'], tables['hit'].reshape(3, 45, 3).sum(1))


if __name__ == '__main__':
    main()
