"""Reconstruct E11 endpoint signs from the frozen predecessor and regrade both native heads."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments import stride_online as online
from experiments.stride_arena import draw
from mqr.studies import stride_language as language
from mqr.studies.stride_state import Encoder

ROOT = online.ROOT
RESULTS = ROOT/'analysis/results'
PRIMARY = RESULTS/'stride_language.json'
SUPPLEMENT = RESULTS/'stride_render.json'
REPORT = RESULTS/'stride_native.json'
SEEDS = tuple(range(11301, 11333))
STAGES = (0, 8, 16, 24, 32)
METHODS = ('forced', 'original', 'supplement')
ROWS = 1024
PAIRS = np.asarray([(i, j) for i, j in combinations(range(20), 2) if i//4 != j//4])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables() -> np.ndarray:
    """[renderer,form,question,residual+1] where third-token output is zero."""
    base, calibrated = (json.loads(p.read_text()) for p in (PRIMARY, SUPPLEMENT))
    if (digest(PRIMARY) != calibrated['sources']['analysis/results/stride_language.json']
            or digest(language.CACHE) != base['cache'] or base['text'] != language.corpus()):
        raise ValueError('Different language grid or prompt source')
    a, b = base['native'], calibrated['native']
    for item in (base, calibrated):
        if (item['residuals'] != [-1, 0, 1] or item['families'] != ['T', 'P', 'H']
                or [tuple(x) for x in item['pairs']] != list(language.PAIRS)):
            raise ValueError('Unexpected question order')
        first, second = item['ids']
        top = np.asarray(item['native']['top'])
        np.testing.assert_array_equal(item['native']['top_sign'],
                                      np.where(top == first, 1, np.where(top == second, -1, 0)))
    np.testing.assert_array_equal(a['forced'], b['forced'])
    np.testing.assert_array_equal(np.asarray(a['top_sign'])[:, 1], np.asarray(b['top_sign'])[:, 1])
    proxy = np.where(np.asarray(base['bias'])[:, None]+np.arange(-1, 2) >= 0, 1, -1)
    np.testing.assert_array_equal(a['forced'], proxy)
    return np.array([a['forced'], a['top_sign'], b['top_sign']], dtype=np.int8).reshape(3, 3, 45, 3)


def endpoint(seed: int, source: int, event: np.ndarray, rules: list) -> tuple:
    """Independent physical reconstruction. Never substitute true coordinates for model bits."""
    parent, signature = online.predecessor(source, event)
    enc = Encoder(parent, event)
    book = parent.source.book
    directions, moves, signals, labels = set(), [], [], []
    for i in range(2000):
        ep = draw(seed*10000+4000+i, 12+2*(i % 7))
        x = ep.moves[:, :20]
        black = x[:, ::4]
        orientation = tuple((black[0] >= 50) == (black[0] % 10 >= 5))
        if orientation in directions:
            continue
        directions.add(orientation)
        moves.append(x)
        # Compute the five states directly and compare with the dense/compact deployment.
        state = np.stack([event[0, x[:, 2::4]]-event[0, x[:, 0::4]],
                          event[1, x[:, 3::4]]-event[1, x[:, 1::4]]], axis=2)
        bits = book.bits(state.reshape(-1, 2, event.shape[2])).reshape(32, 5, 4)
        np.testing.assert_array_equal(enc.encode(ep.moves).bits, bits)
        signals.append(bits.reshape(32, 20))
        labels.append(np.where(np.stack([black >= 50, black % 10 >= 5], 2), 1, -1).reshape(32, 10))
        if len(directions) == 32:
            break
    if len(directions) != 32:
        raise ArithmeticError('Incomplete orientation panel')
    predicted = np.concatenate(signals).astype(np.int8)
    if not np.all(np.abs(predicted) == 1):
        raise ArithmeticError('Missing atomic prediction')
    hidden = np.concatenate(labels)
    truth = []
    for k, (u, v, polarity) in enumerate(rules):
        if polarity:
            y = polarity*hidden[:, u]*hidden[:, v]
        else:
            rng = np.random.default_rng(seed*10000+8800+k)
            y = np.hstack([rng.permutation(np.repeat([-1, 1], 16)) for _ in range(32)])
        truth.append(y)
    target = np.stack(truth)
    if target.shape != (45, ROWS) or np.any(target.sum(1)):
        raise ArithmeticError('Unbalanced endpoint')
    meta = dict(parent=signature, e9=digest(online.DATA/f'weave_banks_{source}.e9'),
                prefixes=online.digest(np.vstack(moves).astype('<i8').tobytes()),
                bits=online.digest(predicted.tobytes()))
    return predicted, target, meta


def signed(bits: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """[lessons,rows] product of two actual predicted atoms, zero for every refusal."""
    if (codes.ndim != 1 or codes.dtype.kind != 'i' or np.any((codes < -len(PAIRS)) | (codes > len(PAIRS)))
            or bits.ndim != 2 or bits.shape[1] != 20 or not np.all(np.abs(bits) == 1)):
        raise ValueError('Invalid stored code or predicted atoms')
    idx = np.maximum(0, np.abs(codes)-1)
    left, right = PAIRS[idx].T
    return (bits[:, left]*bits[:, right]).T*np.sign(codes)[:, None]


def counts(grid: np.ndarray, ids: np.ndarray, residual: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Return [lesson,renderer,form] correct counts. No zero output can be correct."""
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= 45))
            or len(ids) != len(residual) or residual.ndim != 2 or residual.shape != truth.shape
            or not np.isin(residual, [-1, 0, 1]).all() or not np.isin(truth, [-1, 1]).all()):
        raise ValueError('Malformed score panel')
    outcomes = grid[:, :, ids[:, None], residual+1]
    return (outcomes == truth).sum(-1).transpose(2, 0, 1)


def check_bill(entry: dict, probe: bool) -> None:
    """Check the logged training counts and the four independent two-row monitor windows."""
    if probe:
        decision = entry['decision']
        path = entry['path']
    else:
        rows = entry['trace']
        if (len(rows) != 12 or [r['window'] for r in rows] != list(range(1, 13))
                or any(len(r['rows']) != len(r['correct']) for r in rows)
                or [len(r['rows']) for r in rows[8:]] != [2]*4):
            raise ValueError('Invalid purchase trace')
        decision = rows[-1]['decision']
        path = [[r['n'], r['code']] for r in rows[:8]]
        if ([v[0] for v in path] != np.cumsum([len(r['rows']) for r in rows[:8]]).tolist()
                or decision['hit'] != sum(sum(r['correct']) for r in rows[8:])):
            raise ValueError('Purchased verdict count mismatch')
    n = entry['paid']-8
    if (not 2 <= n <= 16 or n % 2 or [x[0] for x in path] != [min(i, n) for i in range(2, 17, 2)]
            or decision['paid'] != entry['paid'] or decision['code'] != entry['code']
            or bool(entry['code']) != entry['published'] or decision['proposal'] != path[-1][1]):
        raise ValueError('Invalid training, monitoring or deployment charge')


def measure(entries: list, ids: list, bits: np.ndarray, truth: np.ndarray,
            grid: np.ndarray, probe: bool) -> dict:
    """Regrade registered final responses and all failures at the same assessment boundary."""
    if [entry['pair'] for entry in entries] != ids:
        raise ValueError('Different assignments or terminal order')
    for entry in entries:
        check_bill(entry, probe)
    codes = np.asarray([e['code'] for e in entries])
    correction = signed(bits, codes)
    if not probe:
        packed = [row.tobytes().hex() for row in np.packbits(correction > 0, axis=1)]
        if packed != [e['positive'] for e in entries]:
            raise ValueError('Published terminal residual mismatch')
    correct = counts(grid, np.asarray(ids), correction, truth[ids])
    paid = np.asarray([e['paid'] for e in entries])
    ok = (codes != 0)[:, None] & (10*correct[:, :, :2] >= 9*ROWS).all(-1)
    np.testing.assert_array_equal(correct[:, 0]/ROWS,
                                  np.repeat([[e['score']] for e in entries], 3, axis=1))
    np.testing.assert_array_equal(ok[:, 0], [e['qualified'] for e in entries])
    np.testing.assert_array_equal(np.where(ok[:, 0], paid, 24), [e['cost'] for e in entries])
    return dict(pair=ids, code=codes.tolist(), paid=paid.tolist(), correct=correct.tolist())


def student(seed: int, grid: np.ndarray, event: np.ndarray) -> dict:
    """Verify an existing stream without training a student or consulting any probe at selection."""
    file = online.DATA/f'stride_{seed}.json'
    signature = digest(file)
    record = json.loads(file.read_text())
    source = 9301 if seed == 11201 else seed-2000
    if (record['seed'] != seed or record['source'] != source
            or record['plan'] != digest(online.PLAN)):
        raise ValueError('Incorrect seed, predecessor or cohort plan')
    mapping, rules, groups, orders = online.curriculum(seed)
    if (record['mapping'] != mapping or record['groups'] != groups or record['orders'] != orders
            or [tuple(x) for x in record['rules']] != rules):
        raise ValueError('Course order changed')
    bits, truth, meta = endpoint(seed, source, event, rules)
    if (meta['parent'] != record['root'] or
            [row.tobytes().hex() for row in np.packbits(truth > 0, axis=1)] != record['truth']):
        raise ValueError('Checkpoint or evaluator disagrees with published endpoints')
    main, probes = {}, {}
    for run in record['runs']:
        mode = run['mode']
        entries = sorted(run['lessons'], key=lambda row: row['pair'])
        out = measure(entries, list(range(45)), bits, truth, grid, False)
        if any(e['pair'] not in groups[e['stage']] for e in entries):
            raise ValueError('Incorrect lesson stage')
        main[mode] = out
        branch_fee = 0
        for label, stages in run['probes'].items():
            if (label in probes or len(stages) != 5
                    or mode != ('qwen' if label == 'qwen' else 'factor')):
                raise ValueError('Incorrect probe parent')
            probes[label] = [measure(stage, groups[4], bits, truth, grid, True) for stage in stages]
            branch_fee += sum(sum(row['paid']) for row in probes[label])
        if (sum(out['paid']) != run['bill']['paid'] or run['bill']['monitor'] != 45*8
                or branch_fee != run['bill']['probe_labels']
                or np.count_nonzero(out['code']) != run['bill']['accepted']):
            raise ValueError('Experiment bill mismatch')
    if (tuple(main) != online.ARMS or len(record['runs']) != len(main) or set(probes) != set(online.PROBES)
            or signature != digest(file)):
        raise ValueError('Partial or changed source')
    return dict(seed=seed, trace=signature, source=source, **meta, old_paid=record['base_paid'],
                clean=[i for i, r in enumerate(rules) if r[-1]], held=groups[4], main=main, probes=probes)


def summarize(rows: list, masks: list, boot: np.ndarray) -> tuple[dict, dict]:
    """Matched groups have equal size. Resample student-level means, never individual histories."""
    records = {}
    for name in ('code', 'paid', 'correct'):
        records[name] = np.stack([np.asarray(r[name])[m] for r, m in zip(rows, masks, strict=True)])
    code, paid, correct = (records[k] for k in ('code', 'paid', 'correct'))
    group = dict(lessons=int(code.size), published=int(np.count_nonzero(code)), paid=int(paid.sum()),
                 per_lesson=float(paid.mean()), monitor=int(code.size*8))
    metrics = dict(paid=paid.mean(1))
    for j, name in enumerate(METHODS):
        exact = correct[:, :, j]
        passed = (code != 0) & (10*exact[:, :, :2] >= 9*ROWS).all(-1)
        cost = np.where(passed, paid, 24)
        group[name] = dict(correct=exact.sum((0, 1)).tolist(), rows_per_form=int(code.size*ROWS),
                           accuracy=(exact.mean((0, 1))/ROWS).tolist(), passed=int(passed.sum()),
                           all_passed=int(passed.all(1).sum()), penalized=float(cost.mean()))
        metrics[name+'_rate'] = passed.mean(1)
        metrics[name+'_cost'] = cost.mean(1)
    group['ci'] = {k:interval(x, boot) for k, x in metrics.items()}
    return group, metrics


def interval(x: np.ndarray, boot: np.ndarray) -> list:
    return [float(x.mean()), *np.quantile(x[boot].mean(1), [.025,.975]).tolist()]


def aggregate(data: list) -> dict:
    n = len(data)
    boot = np.random.default_rng(11381).integers(n, size=(10000, n))
    masks = dict(all=[list(range(45))]*n, clean=[s['clean'] for s in data], held=[s['held'] for s in data],
                 noise=[[j for j in range(45) if j not in s['clean']] for s in data])
    main, probes, delta = {}, {}, {}
    for mode in online.ARMS:
        rows = [s['main'][mode] for s in data]
        main[mode] = {key:summarize(rows, mask, boot)[0] for key, mask in masks.items()}
    for mode in online.PROBES:
        probes[mode], metrics = {}, []
        for stage, level in enumerate(STAGES):
            rows = [s['probes'][mode][stage] for s in data]
            summary, values = summarize(rows, [list(range(8))]*n, boot)
            probes[mode][str(level)] = summary
            metrics.append(values)
        change = {k:interval(x-metrics[0][k], boot) for k, x in metrics[-1].items()}
        change['criteria'] = {name:bool(change['paid'][2] < 0 and change[name+'_cost'][2] < 0
                                       and change[name+'_rate'][1] > -.05) for name in METHODS}
        delta[mode] = change
    return dict(main=main, probes=probes, change_32_minus_0=delta)


def main() -> None:
    grid = tables()
    event = online.inputs()[0]
    data = [student(seed, grid, event) for seed in SEEDS]
    summary = aggregate(data)
    for row in data:
        if digest(online.DATA/f"stride_{row['seed']}.json") != row['trace']:
            raise RuntimeError('Cohort source changed during grading')
    source = [Path(__file__).resolve(), PRIMARY, SUPPLEMENT, online.PLAN, language.CACHE,
              Path(online.__file__), ROOT/'experiments/stride_arena.py', ROOT/'mqr/studies/stride_state.py',
              ROOT/'mqr/studies/stride_student.py', ROOT/'mqr/studies/factor_student.py',
              ROOT/'.external/bridge_qwen.npz']
    report = dict(methods=METHODS, forms=language.FAMILIES, rows_per_question=ROWS, stages=STAGES,
                  sources={str(p.relative_to(ROOT)):digest(p) for p in source}, seeds=SEEDS,
                  data=data, summary=summary)
    REPORT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    print(summary['change_32_minus_0'])


if __name__ == '__main__':
    main()
