"""CPU-only construction of E9 question features and a frozen name retrieval audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies import weave_language as language

REPORT = RESULTS/'weave_encode.json'


def audit(cue: np.ndarray) -> dict:
    """H -> {T,P} by cosine only. Reveal name indices only for evaluation."""
    n = len(language.NAMES)
    if cue.ndim != 2 or len(cue) != 3*n or not np.isfinite(cue).all():
        raise ValueError('Need three sets of finite question vectors')
    norm = np.linalg.norm(cue, axis=1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError('Undefined cosine for zero vector')
    points = cue/norm
    sim = points[2*n:] @ points[:2*n].T
    retrieved = sim.argmax(axis=1)
    # Only after retrieval, compare the selected name with the text's own name.
    names = np.arange(n)
    matches = (names[:, None] == np.tile(names, 2))
    own = np.where(matches, sim, -np.inf).max(1)
    rival = np.where(matches, -np.inf, sim).max(1)
    return dict(hits=int(np.sum(retrieved % n == names)), n=n,
                accuracy=float(np.mean(retrieved % n == names)),
                selected_rows=retrieved.tolist(), selected_nicks=(retrieved % n).tolist(),
                strict_wins=int(np.sum(own > rival)), exact_ties=int(np.sum(own == rival)),
                own_minus_best_other=(own-rival).tolist())


def main() -> None:
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    texts = language.corpus()
    if ((PREFIX, SUFFIX) != (language.PREFIX, language.SUFFIX)
            or len(texts) != 96 or len(set(texts)) != 96):
        raise RuntimeError('Unexpected board prompt or duplicate text')
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cpu')
    forms, ids = token_pair(tokenizer, texts)
    v = numerator_vector(model.lm_head.weight, model.model.norm.weight, ids).cpu().numpy()
    eps = float(model.model.norm.variance_epsilon)
    with np.load(ROOT/'.external/factor_questions.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(v, old['v'])
        np.testing.assert_array_equal(ids, old['token_ids'])
        if float(old['eps']) != eps:
            raise RuntimeError('E8 and E9 normalization conventions differ')
    raw = encode(model, tokenizer, texts, 'cpu')
    h = raw['question'].astype(float)
    scale = 6*np.sqrt(np.mean(h*h, axis=1)+eps)
    out = dict(text=np.asarray(texts), eps=eps, token_ids=ids, v=v, scale=scale,
               bias=(h @ v)/scale, **raw)
    if any(not np.isfinite(x).all() for k, x in out.items() if k != 'text'):
        raise ValueError('Nonfinite feature')
    np.testing.assert_allclose(np.linalg.norm(out['cue'], axis=1), 1., rtol=0, atol=1e-10)
    np.savez(language.CACHE, **out)
    bank = language.questions()
    for i, row in enumerate(out['cue']):
        f, nick = divmod(i, len(language.NAMES))
        q = bank[nick][f]
        np.testing.assert_array_equal(q.cue, row)
        np.testing.assert_allclose(q.scale*q.bias, h[i] @ v, atol=1e-12, rtol=0)
    files = [Path(__file__).resolve(), ROOT/'mqr/studies/weave_language.py',
             ROOT/'experiments/relay_language.py', ROOT/'mqr/studies/relay_language.py',
             ROOT/'experiments/bridge_qwen.py', ROOT/'experiments/bridge_minicpm.py']
    info = dict(families=language.FAMILIES, size=len(texts), device='cpu', torch=torch.__version__,
                cache=sha256(language.CACHE), source={str(p.relative_to(ROOT)):sha256(p) for p in files},
                model=DEFAULT_MODEL.name, forms=forms, ids=ids.tolist(), retrieval=audit(raw['cue']),
                files={f:sha256(DEFAULT_MODEL/f) for f in
                       ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')})
    REPORT.write_text(json.dumps(info, indent=2)+'\n')
    print('Saved', info['cache'], 'H name hits', info['retrieval']['hits'], '/ 32')


if __name__ == '__main__':
    main()
