"""E8 deployed readout audit via exact unique Qwen3 final hidden states."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import numerator_vector, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, head_tensors
from experiments.factor_online import (
    Arena, CACHE, FAMILIES, ROOT, TASKS, TEST_LAGS, inputs, panel, questions, score,
    sign, syllabus, targets, version,
)
from mqr.studies.factor_checkpoint import dump, load

SEEDS = tuple(range(8101, 8133))
SHAPE = (len(SEEDS), len(TASKS), len(FAMILIES), 128)
MANIFEST = ROOT/'analysis/results/factor_encode.json'
OUT = ROOT/'analysis/results/factor_native.json'


def replay() -> tuple[dict, list]:
    """Reconstruct both panels from the arena, then verify each recorded final action."""
    event, _ = inputs()
    queries = questions()
    tag = version()
    summaries = []
    scores = np.empty(SHAPE)
    truth = np.empty(SHAPE, dtype=np.int8)
    logged = np.empty(SHAPE, dtype=np.int8)
    sealed = np.empty(SHAPE[:2], dtype=bool)
    for i, seed in enumerate(SEEDS):
        trace = ROOT / f'.external/factor_main_{seed}.json'
        student = ROOT / f'.external/factor_student_{seed}.bin'
        original = student.read_bytes()
        book = load(original, tag)
        raw = json.loads(trace.read_text())
        result, = [v for v in raw['results'] if v['mode'] == 'factor']
        _, order, withheld = syllabus(seed)
        if (book.mode != 'factor' or raw['version'] != tag or raw['seed'] != seed
                or result['cost'] != book.cost() or raw['gate'] != book.base.search.selected
                or [tuple(r['task']) for r in result['lessons']] != order
                or [tuple(r['task']) for r in result['sealed']] != withheld
                or set(order+withheld) != set(TASKS) or len(withheld) != 4 or len(order) != 20):
            raise RuntimeError('Mismatched course, student or syllabus')
        arena = Arena(seed, event)
        process, terminal = [panel(arena, TEST_LAGS) for _ in range(2)]
        np.testing.assert_array_equal(raw['actions'], np.stack((process[0], terminal[0])))
        moves, states = terminal
        deployed = states[book.base.search.selected]
        reports = {tuple(r['task']): r['end'] for r in result['lessons']+result['sealed']}
        for j, task in enumerate(TASKS):
            sealed[i, j] = task in withheld
            truth[i, j] = targets(moves, task)
            for k, q in enumerate(queries[task]):
                margins = book.score(deployed, q)
                recorded = reports[task][k]
                saved = np.unpackbits(np.frombuffer(bytes.fromhex(recorded['actions']), np.uint8))
                logged[i, j, k] = 2*saved.astype(np.int8)-1
                scores[i, j, k] = margins
                if score(moves, task, sign(margins)) != recorded:
                    raise RuntimeError('Offline terminal cells or action bytes changed')
        if dump(book, tag) != original or student.read_bytes() != original:
            raise RuntimeError('Deployment changed during replay')
        summaries.append(dict(seed=seed, held_indices=np.flatnonzero(sealed[i]).tolist(),
                              trace_sha256=sha256(trace), checkpoint_sha256=sha256(student),
                              gate=book.base.search.selected, paid=book.paid))
    np.testing.assert_array_equal(sign(scores), logged)
    if tag != version():
        raise RuntimeError('Feature caches changed during replay')
    return dict(scores=scores, truth=truth, logged=logged, sealed=sealed), summaries


def distinct(index: np.ndarray, margin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group by exact (question ID, float64 score), including identical scores across seeds."""
    if not np.isfinite(margin).all() or margin.shape != index.shape:
        raise ValueError('Expected aligned finite scores')
    keys = np.column_stack((index.ravel(), margin.ravel()))
    unique, lookup = np.unique(keys, axis=0, return_inverse=True)
    return unique[:, 0].astype(int), unique[:, 1], lookup.reshape(index.shape)


@torch.inference_mode()
def evaluate(data: dict) -> tuple[dict, dict]:
    """Use the full native head once per distinct input, with no score quantization."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    manifest = json.loads(MANIFEST.read_text())
    if (manifest['cache'] != sha256(CACHE) or
            manifest['files']['model.safetensors'] != sha256(DEFAULT_MODEL/'model.safetensors')):
        raise RuntimeError('Feature bank and head must come from the original backbone')
    w, gain, digest = head_tensors(DEFAULT_MODEL, 'cuda')
    with np.load(CACHE, allow_pickle=False) as cache:
        ids, eps, h = cache['token_ids'], float(cache['eps']), cache['question'].astype(float)
        bias, scale = cache['bias'], cache['scale']
        v = numerator_vector(w, gain, ids)
        np.testing.assert_array_equal(v.cpu().numpy(), cache['v'])
        np.testing.assert_allclose(h @ cache['v'], scale*bias, atol=1e-12, rtol=0)
        np.testing.assert_allclose(scale, 6*np.sqrt((h*h).mean(1)+eps), atol=1e-12, rtol=0)
    assert eps == json.loads((DEFAULT_MODEL/'config.json').read_text())['rms_norm_eps']
    idx = np.arange(len(h)).reshape(len(FAMILIES), len(TASKS)).T
    idx = np.broadcast_to(idx[None, :, :, None], SHAPE)
    norm = Qwen3RMSNorm(len(gain), eps=eps).to(device=w.device, dtype=w.dtype).eval()
    norm.weight.copy_(gain)
    results = {}
    audit = dict(vocab_size=len(w), head_sha256=digest, token_ids=ids.tolist(),
                 evaluations_per_arm=int(idx.size), gpu=torch.cuda.get_device_name(),
                 torch=torch.__version__)
    for mode, m in (('factor', data['scores']), ('question_only', bias[idx])):
        key, value, inverse = distinct(idx, m)
        delta = (value-bias[key])*scale[key]
        states = torch.as_tensor(h[key], device=w.device)
        states += torch.as_tensor(delta[:, None], device=w.device)*(v/v.dot(v))
        scores = []
        for y in states.split(256):
            logits = torch.nn.functional.linear(norm(y.float()), w)
            ab = logits[:, ids.tolist()]
            theory = (y @ v)/torch.sqrt(y.square().mean(1)+eps)
            mass = logits.softmax(1)[:, ids.tolist()].sum(1)
            scores.append(torch.stack((ab[:, 0]-ab[:, 1], theory, logits.argmax(1), mass), dim=1))
        diff, expected, top, prob = torch.cat(scores).cpu().numpy().T
        if not np.isfinite(diff+expected+top+prob).all():
            raise ArithmeticError('Nonfinite native score')
        winners = top.astype(int)[inverse]
        choices = sign(diff)[inverse]
        results[mode] = dict(forced=choices == data['truth'],
                             exact=winners == ids[(data['truth'] < 0).astype(int)],
                             top_ab=np.isin(winners, ids), mass=prob[inverse])
        audit[mode] = dict(unique=len(key), offsets=np.unique(value-bias[key]).tolist(),
                           max_error=float(np.abs(diff-expected).max()),
                           min_margin=float(np.abs(diff).min()),
                           ties=int((diff[inverse] == 0).sum()),
                           sign_flips=int(np.sum(choices != sign(m))),
                           winner_sha256=hashlib.sha256(winners.tobytes()).hexdigest(),
                           forced_sha256=hashlib.sha256(choices.tobytes()).hexdigest(),
                           logged_mismatches=(int(np.sum(choices != data['logged']))
                                              if mode == 'factor' else None))
    return results, audit


def interval(seed_values: np.ndarray) -> list[float]:
    """Bootstrap student seeds; all prompts, tasks and layouts within one seed stay together."""
    rng = np.random.default_rng(8180)
    idx = rng.integers(len(seed_values), size=(10000, len(seed_values)))
    return [float(seed_values.mean()), *np.quantile(seed_values[idx].mean(1), [.025, .975]).tolist()]


def summarize(truth: np.ndarray, sealed: np.ndarray, results: dict) -> dict:
    """Balance signs per seed/task/form before averaging over each student's syllabus."""
    if (not np.isin(truth, (-1, 1)).all() or sealed.dtype != bool or
            sealed.shape != truth.shape[:2] or not (sealed.sum(1) == 4).all()):
        raise ValueError('Expected exactly four sealed tasks per seed')
    count = np.stack([(truth == y).sum(-1) for y in (-1, 1)], axis=-1)
    if not count.all():
        raise ValueError('Both answer signs required')
    detail = dict(count=count.tolist())
    balanced = {}
    for name, a in results.items():
        sums = np.stack([(a*(truth == y)).sum(-1) for y in (-1, 1)], axis=-1)
        detail[name] = sums.tolist()
        balanced[name] = (sums/count).mean(-1)
    report = {}
    for label, mask in (('taught', ~sealed), ('sealed', sealed)):
        count_per_student = int(mask[0].sum())
        scores = {}
        for j, f in enumerate(FAMILIES):
            selected = {k: a[:, :, j][mask].reshape(len(mask), count_per_student).mean(1)
                        for k, a in balanced.items()}
            scores[f] = {name: interval(s) for name, s in selected.items()}
            scores[f]['exact_minus_forced'] = interval(selected['exact']-selected['forced'])
            scores[f]['n'] = int(mask.sum()*truth.shape[-1])
        report[label] = scores
    return dict(summary=report, sums_by_sign=detail)


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    data, summaries = replay()
    results, audit = evaluate(data)
    groups = {name: summarize(data['truth'], data['sealed'], measures)
              for name, measures in results.items()}
    paths = [Path(__file__).resolve(), ROOT/'experiments/factor_online.py',
             ROOT/'mqr/studies/factor_student.py', ROOT/'mqr/studies/factor_checkpoint.py',
             ROOT/'experiments/factor_arena.py', ROOT/'mqr/studies/relay_arena.py', MANIFEST]
    report = dict(shape=SHAPE, classes=[-1, 1], seeds=SEEDS, tasks=TASKS, families=FAMILIES,
                  version=version(), students=summaries, audit=audit, results=groups,
                  files={str(p.relative_to(ROOT)): sha256(p) for p in paths})
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(audit)
    for scope, families in groups['factor']['summary'].items():
        for family, scores in families.items():
            print(scope, family, scores['forced'], scores['exact'])


if __name__ == '__main__':
    main()
