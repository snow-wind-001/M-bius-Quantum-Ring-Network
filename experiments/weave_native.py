"""E9 active deployment. Audit original score files through the full frozen Qwen3 vocabulary."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, head_tensors
from experiments.factor_native import distinct
from mqr.studies.weave_language import CACHE, FAMILIES, corpus

SEEDS = tuple(range(9101, 9133))
PER_STUDENT = (32, 3, 128)
MANIFEST = RESULTS/'weave_encode.json'
OUT = RESULTS/'weave_native.json'
EXTERNAL = ROOT/'.external'
FIELDS = ('nick', 'registered', 'truth', 'scores', 'actions')
RANGES = {'1-8': (0, 8), '9-16': (8, 16), '17-24': (16, 24), '25-32': (24, 32),
          '1-32': (0, 32)}


def validate(seed: int, data: dict) -> None:
    """Each lesson permutes one of the 32 names, with 64 truths of each sign."""
    if (data['seed'].shape != () or data['seed'].dtype.kind not in 'iu'
            or int(data['seed']) != seed):
        raise ValueError('Unexpected student identity')
    nick, reg = data['nick'], data['registered']
    if (nick.shape != (32,) or nick.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(nick), np.arange(32))
            or reg.shape != (32,) or reg.dtype.kind != 'b'):
        raise ValueError('Unknown nickname assignment or registration mask')
    truth, scores, actions = data['truth'], data['scores'], data['actions']
    if (truth.shape != (32, 128) or not np.isin(truth, (-1, 1)).all()
            or not ((truth > 0).sum(1) == 64).all()):
        raise ValueError('Unbalanced or invalid terminal labels')
    if (scores.shape != PER_STUDENT or scores.dtype.kind != 'f' or not np.isfinite(scores).all()
            or actions.shape != scores.shape or not np.isin(actions, (-1, 1)).all()):
        raise ValueError('Expected finite deployed scores and signed actions')
    if not np.array_equal(actions, np.where(scores >= 0, 1, -1)):
        raise ValueError('Logged action and deployed score differ')


def read_student(seed: int, folder: Path = EXTERNAL) -> tuple[dict, dict]:
    """Verify the upstream file digest before opening the NPZ. Never load an object array."""
    trace = folder/f'weave_main_{seed}.json'
    source = folder/f'weave_scores_{seed}.npz'
    signature = sha256(trace)
    record = json.loads(trace.read_text())
    digest = sha256(source)
    if digest != record['score_hash'] or record.get('seed', seed) != seed:
        raise ValueError(f'Mismatched upstream score hash for {seed}')
    with np.load(source, allow_pickle=False) as d:
        arrays = {k: d[k] for k in ('seed', *FIELDS)}
    validate(seed, arrays)
    active, = [arm for arm in record['results'] if arm['mode'] == 'active']
    lessons = active['lessons']
    np.testing.assert_array_equal(arrays['nick'], record['names'])
    np.testing.assert_array_equal(arrays['truth'], np.asarray(record['tables'])[:, record['final']])
    np.testing.assert_array_equal(arrays['registered'], [r['decision']['action'] == 'add'
                                                       for r in lessons])
    for lesson, row in zip(lessons, arrays['actions'], strict=True):
        packed = [np.packbits(a > 0).tobytes().hex() for a in row]
        if packed != lesson['end']:
            raise ValueError('Archived terminal action mismatch')
    if sha256(source) != digest or sha256(trace) != signature:
        raise RuntimeError('Source changed while checking student')
    return arrays, dict(seed=seed, score_sha256=digest, trace_sha256=signature)


def question_ids(nick: np.ndarray) -> np.ndarray:
    """Flat corpus indices depend on the assigned name, never the lesson number."""
    if nick.ndim != 2 or nick.shape[1] != 32:
        raise ValueError('Expected [students,32] name schedule')
    index = nick[:, :, None]+32*np.arange(3)
    return np.broadcast_to(index[..., None], (len(nick), *PER_STUDENT))


def residuals(h: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor,
              index: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Inject only the correction in numerator units, preserving the orthogonal component."""
    return h[index]+((scores-bias[index])*scale[index])[:, None]*(v/v.dot(v))


def routes(cue: np.ndarray, nick: np.ndarray, registered: np.ndarray) -> np.ndarray:
    """Recover nearest visible T/P reference lesson for each H, without using any answers."""
    match = np.full(nick.shape, -1, dtype=int)
    for student, order in enumerate(nick):
        known = np.flatnonzero(registered[student])
        if not len(known):
            continue
        # Registration appends T then P for each accepted lesson in curriculum order.
        references = (order[known, None]+np.array([0, 32])).ravel()
        support = cue[references]
        for j, name in enumerate(order):
            match[student, j] = known[np.argmax(support @ cue[64+name])//2]
    return match


@torch.inference_mode()
def evaluate(data: dict) -> tuple[dict, dict]:
    """Use exact (question ID, score) deduplication, never round a score or assume +/-1."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    manifest = json.loads(MANIFEST.read_text())
    if (sha256(CACHE) != manifest['cache'] or
            sha256(DEFAULT_MODEL/'model.safetensors') != manifest['files']['model.safetensors']):
        raise RuntimeError('Model or language bank differs from the E9 manifest')
    w, gain, head_sha = head_tensors(DEFAULT_MODEL, 'cuda')
    with np.load(CACHE, allow_pickle=False) as cache:
        if cache['text'].tolist() != corpus():
            raise RuntimeError('Question order changed')
        ids, eps = cache['token_ids'], float(cache['eps'])
        raw, b, a = cache['question'].astype(float), cache['bias'], cache['scale']
        route = routes(cache['cue'], data['nick'], data['registered'])
        v = numerator_vector(w, gain, ids)
        np.testing.assert_array_equal(v.cpu().numpy(), cache['v'])
        np.testing.assert_allclose(raw @ cache['v'], a*b, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a, 6*np.sqrt((raw*raw).mean(1)+eps), atol=1e-12, rtol=0)
    if eps != json.loads((DEFAULT_MODEL/'config.json').read_text())['rms_norm_eps']:
        raise RuntimeError('Inconsistent norm')
    norm = Qwen3RMSNorm(len(gain), eps=eps).to(device=w.device, dtype=w.dtype).eval()
    norm.weight.copy_(gain)
    idx = question_ids(data['nick'])
    margin = data['scores'].astype(float)
    keys, scalar, inverse = distinct(idx, margin)
    h, bias, scale, index, scores = [torch.as_tensor(x, device=w.device)
                                    for x in (raw, b, a, keys, scalar)]
    chunks = []
    for k, m in zip(index.split(256), scores.split(256)):
        y = residuals(h, v, bias, scale, k, m)
        logits = torch.nn.functional.linear(norm(y.float()), w)
        ab = logits[:, ids.tolist()]
        analytic = (m*scale[k])/torch.sqrt(y.square().mean(1)+eps)
        mass = logits.softmax(1)[:, ids.tolist()].sum(1)
        chunks.append(torch.stack([ab[:, 0]-ab[:, 1], analytic, logits.argmax(1), mass], dim=1))
    actual, expected, winner, prob = torch.cat(chunks).cpu().numpy().T
    if not np.isfinite(actual+expected+winner+prob).all():
        raise FloatingPointError('Nonfinite native output')
    best = winner.astype(np.int64)[inverse]
    selected = np.where(actual >= 0, 1, -1)[inverse]
    truth = data['truth'][:, :, None, :]
    offsets = margin-b[idx]
    tolerance = 1e-6
    chosen = offsets[np.arange(len(route))[:, None], np.maximum(route, 0), 0]
    mismatch = np.abs(offsets[:, :, 2]-chosen) > tolerance
    values = dict(forced=selected == truth, exact=best == ids[(truth < 0).astype(int)],
                  mass=prob[inverse], top_ab=np.isin(best, ids), mismatch=selected != data['actions'])
    audit = dict(vocabulary=len(w), head_sha256=head_sha, ids=ids.tolist(),
                 gpu=torch.cuda.get_device_name(), torch=torch.__version__, rows=int(idx.size),
                 unique=len(keys), ties=int((actual[inverse] == 0).sum()),
                 max_abs_margin_error=float(np.max(np.abs(actual-expected))),
                 min_abs_margin=float(np.min(np.abs(actual))),
                 non_unit_offsets=int(np.sum(np.abs(np.abs(offsets)-1) > tolerance)),
                 zero_offsets=int(np.sum(np.abs(offsets) <= tolerance)),
                 h_reference_lesson=route.tolist(),
                 h_reference_mismatches=int(mismatch[route >= 0].sum()),
                 output_disagreements=int(values['mismatch'].sum()),
                 score_disagreements=int((selected != np.where(margin >= 0, 1, -1)).sum()),
                 winner_sha256=hashlib.sha256(best.tobytes()).hexdigest(),
                 choice_sha256=hashlib.sha256(selected.tobytes()).hexdigest())
    return values, audit


def interval(numerator: np.ndarray, denominator: np.ndarray, indices: np.ndarray) -> list | None:
    """Per-lesson ratio, resampling whole students. Empty denominators are undefined."""
    if denominator.sum() == 0:
        return None
    top = numerator[indices].sum(1)
    bottom = denominator[indices].sum(1)
    use = bottom > 0
    if not use.any():
        return [float(numerator.sum()/denominator.sum()), None, None]
    return [float(numerator.sum()/denominator.sum()),
            *np.quantile(top[use]/bottom[use], [.025, .975]).tolist()]


def summarize(registered: np.ndarray, totals: dict) -> dict:
    """[seed,lesson,family] sums over 128 rows. Report registered and unconditional groups."""
    n = len(registered)
    indices = np.random.default_rng(9181).integers(n, size=(10000, n))
    summary = {}
    for band, (start, stop) in RANGES.items():
        entry = {}
        for mode, include in [('all', np.ones_like(registered)), ('registered', registered)]:
            mask = include[:, start:stop]
            num = mask.sum(1)
            denom = num*PER_STUDENT[-1]
            meta = dict(students=int(np.count_nonzero(num)), lessons=int(num.sum()),
                        rows_per_family=int(denom.sum()),
                        empty_resamples=int((denom[indices].sum(1) == 0).sum()), families={})
            for j, family in enumerate(FAMILIES):
                sums = {k: (v[:, start:stop, j]*mask).sum(1) for k, v in totals.items()}
                sums['exact_minus_forced'] = sums['exact'].astype(float)-sums['forced']
                result = {key: interval(x, denom, indices) for key, x in sums.items()}
                result['counts'] = {k: int(sums[k].sum()) for k in ('exact','forced','top_ab','mismatch')}
                meta['families'][family] = result
            entry[mode] = meta
        summary[band] = entry
    return summary


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    students, signatures = zip(*(read_student(seed) for seed in SEEDS))
    data = {k: np.stack([s[k] for s in students]) for k in FIELDS}
    outcomes, audit = evaluate(data)
    totals = {key: x.sum(-1) for key, x in outcomes.items()}
    stats = summarize(data['registered'], totals)
    for record in signatures:
        seed = record['seed']
        if (sha256(EXTERNAL/f'weave_scores_{seed}.npz') != record['score_sha256']
                or sha256(EXTERNAL/f'weave_main_{seed}.json') != record['trace_sha256']):
            raise RuntimeError('Score source changed before publication')
    sources = [Path(__file__).resolve(), ROOT/'experiments/factor_native.py',
               ROOT/'experiments/weave_online.py', ROOT/'mqr/studies/weave_student.py',
               ROOT/'mqr/studies/weave_language.py', MANIFEST, CACHE]
    report = dict(seeds=SEEDS, inputs=signatures, mode='active', shape=data['scores'].shape,
                  families=FAMILIES, nick=data['nick'].tolist(), registered=data['registered'].tolist(),
                  files={str(p.relative_to(ROOT)):sha256(p) for p in sources},
                  audit=audit, totals={k:x.tolist() for k, x in totals.items()}, summary=stats)
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(audit)
    for band, cases in stats.items():
        for name, entry in cases.items():
            print(band, name, entry['lessons'], [x['counts'] for x in entry['families'].values()])


if __name__ == '__main__':
    main()
