"""E12 frozen language extraction and ternary full-vocabulary checks, without an episode loader."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, score_rows, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import PREFIX, SUFFIX, encode
from experiments.stride_encode import RESIDUALS, outputs
from experiments.stride_render import MULTIPLIERS, calibrate
from mqr.studies import stride_language as prior
from mqr.studies import tide_language as language

REPORT = RESULTS/'tide_language.json'


def retrieval(features: np.ndarray) -> dict:
    """Cosine only against the complete T/P bank. No parsed codewords or support labels."""
    n = len(language.TRIPLES)
    if features.ndim != 2 or len(features) != 4*n or not np.isfinite(features).all():
        raise ValueError('Require four complete, finite feature blocks')
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Undefined cosine')
    unit = features/norms
    # First pick the nearest actual point without giving the retriever any triple IDs.
    sim = unit[2*n:] @ unit[:2*n].T
    selected = sim.argmax(1)
    stats = {}
    for j, form in enumerate(('H', 'U')):
        choices = selected[j*n:(j+1)*n]
        scores = sim[j*n:(j+1)*n]
        # Compare prompt indices only after retrieving.
        correct = np.arange(n)
        matches = correct[:, None] == np.tile(correct, 2)
        gap = np.where(matches, scores, -np.inf).max(1)-np.where(matches, -np.inf, scores).max(1)
        stats[form] = dict(hits=int((choices % n == correct).sum()), n=n, winners=choices.tolist(),
                           via_t=int((choices < n).sum()), via_p=int((choices >= n).sum()),
                           strict_wins=int((gap > 0).sum()), ties=int((gap == 0).sum()), gap=gap.tolist())
    return stats


def main() -> None:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    texts = language.corpus()
    if ((PREFIX, SUFFIX) != (language.PREFIX, language.SUFFIX) or set(texts).intersection(prior.corpus())
            or len(texts) != 480 or len(set(texts)) != 480):
        raise ValueError('Non-unique prompt or inconsistent board header')
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    forms, ids = token_pair(tokenizer, texts)
    norm, head = model.model.norm, model.lm_head.weight
    eps = float(norm.variance_epsilon)
    vector = numerator_vector(head, norm.weight, ids)
    v = vector.cpu().numpy()
    with np.load(prior.CACHE, allow_pickle=False) as previous:
        np.testing.assert_array_equal(previous['v'], v)
        np.testing.assert_array_equal(previous['token_ids'], ids)
        if float(previous['eps']) != eps or previous['text'].tolist() != prior.corpus():
            raise ValueError('E11 normalization or vocabulary mismatch')
    raw = encode(model, tokenizer, texts, 'cuda')
    h = raw['question'].astype(float)
    scale = 6*np.sqrt(np.mean(h*h, axis=1)+eps)
    bias = h @ v / scale
    if not (np.abs(bias) < 1.).all():
        raise ArithmeticError('Prompt bias can override a unit intervention')
    matrix = torch.as_tensor(h, device=head.device)

    def invoke(index: np.ndarray, residual: np.ndarray) -> dict:
        return score_rows(matrix, vector, norm, head, ids, eps, index, scale[index]*residual, 120)

    index = np.repeat(np.arange(len(h)), 3)
    residual = np.tile(RESIDUALS, len(h))
    reference = invoke(index, residual)
    native = outputs(reference, ids, bias)

    def evaluate(keys: np.ndarray, shift: np.ndarray) -> dict:
        if np.array_equal(index, keys) and np.array_equal(residual, shift):
            return reference
        return invoke(keys, shift)

    verified = calibrate(bias, ids, evaluate, native)
    calibrated = verified.pop('native')
    np.testing.assert_array_equal(native['forced'], calibrated['forced'])
    for field in native:
        np.testing.assert_array_equal(native[field][:, 1], np.asarray(calibrated[field])[:, 1])
    out = dict(text=np.asarray(texts), eps=eps, token_ids=ids, v=v, scale=scale, bias=bias,
               triples=np.asarray(language.TRIPLES), residuals=RESIDUALS,
               multipliers=verified['multipliers'], attempts=verified['attempts'], **raw,
               **{'native_'+k:x for k,x in native.items()},
               **{'calibrated_'+k:x for k,x in calibrated.items()})
    if not all(np.isfinite(x).all() for k,x in out.items() if k != 'text'):
        raise ArithmeticError('Nonfinite output')
    np.savez(language.CACHE, **out)
    bank = language.questions()
    for k, row in enumerate(out['cue']):
        form, pos = divmod(k, len(language.TRIPLES))
        query = bank[language.TRIPLES[pos]][form]
        np.testing.assert_array_equal(query.cue, row)
        np.testing.assert_allclose(query.scale*query.bias, h[k] @ v, rtol=0, atol=1e-12)
    sources = [Path(__file__).resolve(), ROOT/'mqr/studies/tide_language.py',
               ROOT/'mqr/studies/stride_language.py', ROOT/'mqr/studies/weave_language.py',
               ROOT/'experiments/stride_encode.py', ROOT/'experiments/stride_render.py',
               ROOT/'experiments/relay_language.py', ROOT/'mqr/studies/relay_language.py',
               ROOT/'experiments/bridge_qwen.py', ROOT/'experiments/bridge_minicpm.py']
    report = dict(families=language.FAMILIES, names=language.NAMES, triples=language.TRIPLES,
                  size=len(texts), text=texts, model=DEFAULT_MODEL.name, vocabulary=len(head),
                  cache=sha256(language.CACHE), old_cache=sha256(prior.CACHE),
                  source={str(p.relative_to(ROOT)):sha256(p) for p in sources},
                  files={f:sha256(DEFAULT_MODEL/f) for f in
                         ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')},
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, residuals=RESIDUALS,
                  forms=forms, ids=ids.tolist(), bias=bias.tolist(), max_abs_bias=float(np.abs(bias).max()),
                  scale=scale.tolist(), retrieval=retrieval(raw['cue']),
                  diagnostics={k:retrieval(raw[k]) for k in ('lexical','middle','last')},
                  audit=reference['audit'], native={k:x.tolist() for k,x in native.items()},
                  calibrated=calibrated, grid=MULTIPLIERS, **verified)
    REPORT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print('E12 cache', report['cache'], 'max |bias|', report['max_abs_bias'])
    for mode, result in {'cue':report['retrieval'], **report['diagnostics']}.items():
        print(mode, {key:x['hits'] for key,x in result.items()})
    for key in ('native', 'calibrated'):
        print(key, np.asarray(report[key]['hit']).reshape(4, 120, 3).sum(1))
    print(report['audit'], report['evaluations'], report['unresolved_signed'])


if __name__ == '__main__':
    main()
