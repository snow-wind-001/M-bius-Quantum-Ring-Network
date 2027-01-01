"""Extend an unchanged E6 corpus with unlabelled visible-text Qwen3 features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, sha256, token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import CACHE as ORIGINAL, PREFIX, SUFFIX, encode
from experiments.relay_language import questions as previous_questions
from mqr.studies.compose_language import FAMILIES, cross_bodies, extra_bodies

CACHE = ROOT / '.external/compose_language.npz'
REPORT = RESULTS / 'compose_language.json'
OLD_SIGNATURE = '954a032655f1320c2ce2b2337993e99e58e75dc49751be9d1cca4f30c48705b0'


def questions(family: str) -> list[str]:
    """Provide the full 20 visible strings in rule order, without labels or metadata."""
    old = (previous_questions(family) if family in FAMILIES[:6] else
           [PREFIX + s + SUFFIX for s in extra_bodies(family)])
    return old + [PREFIX + s + SUFFIX for s in cross_bodies(family)]


def corpus() -> tuple[np.ndarray, np.ndarray]:
    """Return [8,20] full prompts and a mask selecting only the 88 new strings."""
    text = np.array([questions(f) for f in FAMILIES])
    if text.shape != (8, 20) or len(set(text.ravel())) != 160:
        raise ValueError('Question corpus must have 160 distinct strings')
    new = np.ones(text.shape, bool)
    new[:6, :12] = False
    return text, new


def assemble(old: dict, features: dict, text: np.ndarray, new: np.ndarray) -> dict:
    """Copy all previous rows exactly and use the original RMSNorm scale convention."""
    np.testing.assert_array_equal(text[:6, :12], old['text'])
    out = {k: old[k].copy() for k in ('eps', 'v', 'token_ids')}
    out['text'] = text
    for key in ('question', 'cue', 'base', 'scale'):
        out[key] = np.empty((*text.shape, *old[key].shape[2:]), dtype=old[key].dtype)
        out[key][:6, :12] = old[key]
    for key in ('question', 'cue'):
        out[key][new] = features[key]
    h = out['question'].astype(float)
    scale = 3 * np.sqrt(np.mean(h*h, axis=-1) + out['eps'])
    base = h @ out['v'] / scale
    out['base'][new], out['scale'][new] = base[new], scale[new]
    for key in ('question', 'cue', 'base', 'scale'):
        np.testing.assert_array_equal(out[key][:6, :12], old[key])
        if not np.isfinite(out[key]).all():
            raise ValueError('Nonfinite feature')
    np.testing.assert_allclose(out['base'], base, atol=1e-12, rtol=0)
    np.testing.assert_allclose(out['scale'], scale, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(out['cue'], axis=-1), 1., atol=1e-10, rtol=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    text, new = corpus()
    if sha256(ORIGINAL) != OLD_SIGNATURE:
        raise RuntimeError('Original E6 cache signature differs')
    with np.load(ORIGINAL, allow_pickle=False) as data:
        old = dict(data)
    model, tokenizer = load_frozen(args.model, args.device)
    forms, ids = token_pair(tokenizer, text.ravel().tolist())
    v = numerator_vector(model.lm_head.weight, model.model.norm.weight, ids).cpu().numpy()
    np.testing.assert_array_equal(v, old['v'])
    np.testing.assert_array_equal(ids, old['token_ids'])
    if float(model.model.norm.variance_epsilon) != old['eps']:
        raise RuntimeError('Mismatched RMSNorm epsilon')
    features = encode(model, tokenizer, text[new].tolist(), args.device)
    result = assemble(old, features, text, new)
    if sha256(ORIGINAL) != OLD_SIGNATURE:
        raise RuntimeError('Source changed during extraction')
    np.savez(CACHE, **result)
    files = [Path(__file__).resolve(), ROOT/'mqr/studies/compose_language.py',
             ROOT/'experiments/relay_language.py', ROOT/'mqr/studies/relay_language.py',
             ROOT/'experiments/bridge_qwen.py', ROOT/'experiments/bridge_minicpm.py']
    report = dict(families=FAMILIES, forms=forms, token_ids=ids.tolist(), copied=int((~new).sum()),
                  encoded=int(new.sum()), cache_sha256=sha256(CACHE), source_sha256=OLD_SIGNATURE,
                  torch=torch.__version__, device=args.device, model=args.model.name,
                  source_files={str(p.relative_to(ROOT)): sha256(p) for p in files},
                  model_files={p: sha256(args.model/p) for p in
                               ('model.safetensors','tokenizer.json','tokenizer_config.json','config.json')},
                  fields={k: dict(shape=v.shape, dtype=str(v.dtype)) for k, v in result.items()})
    REPORT.write_text(json.dumps(report, indent=2)+'\n')
    print('Verified 72 previous strings and encoded 88 new questions', report['cache_sha256'])


if __name__ == '__main__':
    main()
