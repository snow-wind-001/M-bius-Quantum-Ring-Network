"""Verify the E10 ternary deployment against the full frozen Qwen3 vocabulary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, numerator_vector, score_rows, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, head_tensors
from mqr.studies.orbit_language import CACHE, FAMILIES, NAMES, corpus
from mqr.studies.orbit_student import MODES

SEEDS = tuple(range(9301, 9333))
SIZE = len(NAMES)
ROWS = 512
GROUPS = {'meaningful': tuple(range(15)), 'requires_bc': tuple(i for i in range(15) if i not in (0, 2)),
          'single': tuple(range(6)), 'product': tuple(range(6, 15)), 'noise': (15,)}
MANIFEST = RESULTS/'orbit_language.json'
OUT = RESULTS/'orbit_native.json'


@torch.inference_mode()
def grid() -> dict:
    """Each prompt has exactly three possible residuals. Evaluate all of them once."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    manifest = json.loads(MANIFEST.read_text())
    if (sha256(CACHE) != manifest['cache'] or
            sha256(DEFAULT_MODEL/'model.safetensors') != manifest['files']['model.safetensors']):
        raise ValueError('E10 cache or model changed')
    w, gain, signature = head_tensors(DEFAULT_MODEL, 'cuda')
    with np.load(CACHE, allow_pickle=False) as data:
        if data['text'].tolist() != corpus():
            raise ValueError('Prompt order mismatch')
        bias, scale, ids, eps = data['bias'], data['scale'], data['token_ids'], float(data['eps'])
        h = torch.as_tensor(data['question'], device=w.device)
        v = numerator_vector(w, gain, ids)
        np.testing.assert_array_equal(v.cpu().numpy(), data['v'])
        np.testing.assert_allclose(data['question'].astype(float) @ data['v'], bias*scale, rtol=0, atol=1e-12)
        np.testing.assert_allclose(6*np.sqrt(np.mean(data['question'].astype(float)**2, 1)+eps),
                                   scale, rtol=0, atol=1e-12)
    if eps != json.loads((DEFAULT_MODEL/'config.json').read_text())['rms_norm_eps']:
        raise ValueError('Unexpected RMSNorm epsilon')
    norm = Qwen3RMSNorm(len(gain), eps=eps).to(device=w.device, dtype=w.dtype).eval()
    norm.weight.copy_(gain)
    index = np.repeat(np.arange(len(h)), 3)
    correction = np.tile([-1, 0, 1], len(h))
    native = score_rows(h, v, norm, w, ids, eps, index, correction*scale[index], 144)
    proxy = np.where(bias[index]+correction >= 0, 1, -1)
    forced = np.where(np.asarray(native['native']) == 0, 1, -1)
    if (native['audit']['max_abs_delta_error'] > 1e-3 or native['audit']['tied_native']
            or not np.array_equal(proxy, forced)):
        raise ArithmeticError('Actual A/B head is inconsistent with signed deployment')
    return dict(vocabulary=len(w), head_sha256=signature, ids=ids.tolist(), gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, index=index.tolist(), correction=correction.tolist(),
                proxy=proxy.tolist(), forced=forced.tolist(), native=native)


def signs(symbols: str, *, zero: bool = False) -> np.ndarray:
    """Parse one terminal string with no implicit conversion of invalid symbols."""
    if not isinstance(symbols, str) or len(symbols) != ROWS or set(symbols)-set('+-0' if zero else '+-'):
        raise ValueError('Expected one terminal symbol per test row')
    raw = np.frombuffer(symbols.encode('ascii'), np.uint8)
    return (raw == ord('+')).astype(np.int8)-(raw == ord('-')).astype(np.int8)


def per_policy(names: np.ndarray, lessons: list, lookup: dict) -> tuple[np.ndarray, dict]:
    """Count outcomes by lesson and form. Signed corrections differ from deployed actions."""
    if (names.shape != (SIZE,) or names.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(names), np.arange(SIZE)) or len(lessons) != SIZE):
        raise ValueError('Expected all 16 exercises in scheduled name order')
    truth = np.stack([signs(row['truth']) for row in lessons])
    if np.any(truth[:15].sum(1)):
        raise ValueError('Unbalanced target for a structured lesson')
    offsets = np.array([[signs(s, zero=True) for s in row['end']] for row in lessons])
    actions = np.array([[signs(s) for s in row['actions']] for row in lessons])
    if offsets.shape != (SIZE, 3, ROWS) or actions.shape != offsets.shape:
        raise ValueError('Expect T, P and H for each lesson')
    idx = (names[:, None, None]+SIZE*np.arange(3)[None, :, None])*3+(offsets+1)
    pair = np.asarray(lookup['ids'])
    native = lookup['native']
    forced = np.asarray(lookup['forced'])[idx]
    winner = np.asarray(native['argmax'])[idx]
    proxy = np.asarray(lookup['proxy'])[idx]
    if not np.array_equal(actions, proxy) or not np.array_equal(forced, actions):
        raise ArithmeticError('Cached residual, recorded action and native A/B disagree')
    correct = pair[(truth[:, None, :] < 0).astype(int)]
    values = dict(forced=forced == truth[:, None, :], exact=winner == correct,
                  top_ab=np.isin(winner, pair), mass=np.asarray(native['mass'])[idx],
                  zero=offsets == 0, mismatch=forced != actions)
    return truth, {key: x.sum(2) for key, x in values.items()}


def summaries(stack: dict) -> dict:
    """Intervals resample complete students; every lesson contributes all 512 endpoint rows."""
    n = len(stack['exact'])
    bootstrap = np.random.default_rng(10181).integers(n, size=(10000, n))
    data = {}
    for name, ids in GROUPS.items():
        item = dict(rows_per_form=n*len(ids)*ROWS, forms={})
        for j, family in enumerate(FAMILIES):
            rows = {}
            for metric, arr in stack.items():
                per_seed = arr[:, ids, j].sum(1)/(len(ids)*ROWS)
                low, high = np.quantile(per_seed[bootstrap].mean(1), [.025, .975])
                rows[metric] = [float(per_seed.mean()), float(low), float(high)]
            item['forms'][family] = rows
        data[name] = item
    return data


def registered_scores(stack: dict, registered: np.ndarray) -> dict:
    """All 13 non-A-only lessons in the denominator, including rejected candidates."""
    focus = GROUPS['requires_bc']
    count = registered[:, focus]
    result = {}
    for metric in ('forced', 'exact'):
        score = stack[metric][:, focus, :2]
        passes = count & (score*10 >= 9*ROWS).all(2)
        result[metric] = dict(pass_count=int(passes.sum()), per_seed=passes.sum(1).tolist())
    return dict(total=int(count.size), registered=int(count.sum()), **result)


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    lookup = grid()
    all_rows = {}
    traces, registration = {}, {}
    for seed in SEEDS:
        path = ROOT/f'.external/orbit_{seed}.json'
        before = sha256(path)
        record = json.loads(path.read_text())
        if record.get('seed') != seed or before != sha256(path):
            raise ValueError('Archive changed or wrong seed')
        traces[seed] = before
        names = np.asarray(record['names'])
        if (record['rules'][-1] != [[], 0]
                or tuple(i for i, (cols, _) in enumerate(record['rules']) if any(j >= 4 for j in cols))
                != GROUPS['requires_bc']):
            raise ValueError('Expected the E10 single, product and noise schedule')
        reference = None
        seen = set()
        for entry in record['results']:
            mode = entry['mode']
            if mode in seen:
                raise ValueError('Repeated policy')
            seen.add(mode)
            truth, values = per_policy(names, entry['lessons'], lookup)
            logged = np.asarray([row['accuracy'] for row in entry['lessons']])
            np.testing.assert_array_equal(values['forced']/ROWS, logged)
            enrolled = [row['decision']['code'] != 0 for row in entry['lessons']]
            registration.setdefault(mode, []).append(enrolled)
            if reference is not None:
                np.testing.assert_array_equal(truth, reference)
            reference = truth
            all_rows.setdefault(mode, []).append(values)
        if seen != set(MODES):
            raise ValueError('Partial seed')
    grouped = {}
    for mode, entries in all_rows.items():
        if len(entries) != len(SEEDS):
            raise ValueError('Partial policy')
        stack = {k: np.stack([v[k] for v in entries]) for k in entries[0]}
        enrolled = np.asarray(registration[mode])
        grouped[mode] = dict(totals={k:x.tolist() for k, x in stack.items()}, summary=summaries(stack),
                             registered=enrolled.tolist(), registered_scores=registered_scores(stack, enrolled))
        print(mode, [round(v['exact'][0], 6) for v in grouped[mode]['summary']['meaningful']['forms'].values()])
    sources = [MANIFEST, CACHE, Path(__file__).resolve(), ROOT/'experiments/bridge_minicpm.py',
               ROOT/'experiments/bridge_qwen.py', ROOT/'mqr/studies/orbit_language.py',
               ROOT/'experiments/orbit_online.py', ROOT/'mqr/studies/orbit_student.py']
    result = dict(seeds=SEEDS, inputs=traces, families=FAMILIES, groups=GROUPS,
                  sources={str(p.relative_to(ROOT)):sha256(p) for p in sources},
                  table=lookup, arms=grouped, total_rows=len(grouped)*len(SEEDS)*SIZE*3*ROWS)
    OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    print('rows', result['total_rows'], lookup['native']['audit'])


if __name__ == '__main__':
    main()
