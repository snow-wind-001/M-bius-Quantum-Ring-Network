"""Build an unlabelled E10 query cache with the frozen local Qwen3-0.6B."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies import orbit_language as language
from mqr.studies.relay_language import lexemes

REPORT = RESULTS/'orbit_language.json'


def audit(cue: np.ndarray) -> dict:
    """Descriptive cosine baseline for H given *all* T/P names and no answers."""
    n = len(language.NAMES)
    if cue.shape != (3*n, 512) or not np.allclose(np.linalg.norm(cue, axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError('Invalid E10 query vectors')
    similarity = cue[2*n:] @ cue[:2*n].T
    best = np.argmax(similarity, axis=1)
    names = np.arange(n)
    same = names[:, None] == np.tile(names, 2)
    gap = np.where(same, similarity, -np.inf).max(1)-np.where(same, -np.inf, similarity).max(1)
    return dict(hits=int((best % n == names).sum()), n=n, winners=best.tolist(),
                strict_wins=int((gap > 0).sum()), ties=int((gap == 0).sum()), gap=gap.tolist())


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    texts = language.corpus()
    if ((PREFIX, SUFFIX) != (language.PREFIX, language.SUFFIX)
            or len(texts) != 48 or len(set(texts)) != 48):
        raise RuntimeError('Unexpected board prompt or duplicate text')
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    forms, ids = token_pair(tokenizer, texts)
    v = numerator_vector(model.lm_head.weight, model.model.norm.weight, ids).cpu().numpy()
    eps = float(model.model.norm.variance_epsilon)
    references = {}
    for series in ('factor', 'weave'):
        source = ROOT/f'.external/{series}_questions.npz'
        with np.load(source, allow_pickle=False) as old:
            np.testing.assert_array_equal(v, old['v'])
            np.testing.assert_array_equal(ids, old['token_ids'])
            if float(old['eps']) != eps:
                raise RuntimeError('Old and new normalization conventions differ')
            words = set(lexemes(' '.join(old['text'].ravel())))
            if words.intersection(word.lower() for word in language.NAMES):
                raise ValueError('Reused name')
        references[series] = sha256(source)
    raw = encode(model, tokenizer, texts, 'cuda')
    h = raw['question'].astype(float)
    scale = 6*np.sqrt(np.mean(h*h, axis=1)+eps)
    out = dict(text=np.asarray(texts), eps=eps, token_ids=ids, v=v, scale=scale,
               bias=(h @ v)/scale, **raw)
    if any(not np.isfinite(x).all() for k, x in out.items() if k != 'text'):
        raise ValueError('Nonfinite feature')
    np.savez(language.CACHE, **out)
    bank = language.questions()
    for i, row in enumerate(out['cue']):
        f, nick = divmod(i, len(language.NAMES))
        q = bank[nick][f]
        np.testing.assert_array_equal(q.cue, row)
        np.testing.assert_allclose(q.scale*q.bias, h[i] @ v, atol=1e-12, rtol=0)
    files = [Path(__file__).resolve(), ROOT/'mqr/studies/orbit_language.py',
             ROOT/'mqr/studies/weave_language.py', ROOT/'experiments/relay_language.py',
             ROOT/'mqr/studies/relay_language.py', ROOT/'experiments/bridge_qwen.py',
             ROOT/'experiments/bridge_minicpm.py']
    info = dict(families=language.FAMILIES, size=len(texts), gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cache=sha256(language.CACHE), old_cache=references,
                source={str(p.relative_to(ROOT)):sha256(p) for p in files},
                model=DEFAULT_MODEL.name, forms=forms, ids=ids.tolist(), retrieval=audit(raw['cue']),
                files={f:sha256(DEFAULT_MODEL/f) for f in
                       ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')})
    REPORT.write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print('Saved', info['cache'], 'H name hits', info['retrieval']['hits'], '/', len(language.NAMES))


if __name__ == '__main__':
    main()
