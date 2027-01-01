"""Audit E4 raw logs and produce per-seed/aggregate metrics without retraining."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import readout_clear as study
else:
    import readout_clear as study


def ma_bounds(length: int) -> tuple[float, float]:
    """Two upper bounds on accuracy for endpoint-and-histogram MA encoders."""
    if length < 5:
        return 1., 1.
    blocks = ((length - 1) // 2 - 2) // 3
    p0, p = 8 / 45, 16 / 135
    loss = 1 - np.sqrt(5) / 4
    return (0.5 + 0.5 * (1 - p0) * (1 - p) ** blocks,
            0.2 + 0.8 * (1 - loss * p0) * (1 - loss * p) ** blocks)


def summarize(streams: list[dict], name: str, mode: str) -> tuple[dict, np.ndarray]:
    """Use seed as the sampling unit. Check pre-return and all-stage indicators."""
    logs = [s['runs'][name][mode] for s in streams]
    order = np.array([0, 1, 2, 3] if name == 'forward' else [3, 2, 1, 0])
    scores = np.array([[r['id_correct'][str(t)] for t in range(21)] for r in logs]) / 320
    bands = np.concatenate([scores[:, 16:17], np.array([r['ood_correct'] for r in logs]) / 160], 1)
    if mode == 'shared':
        limits = np.array([[p['binary_bound'] for p in s['panels']] for s in streams])
        assert np.all(bands[:, :, 2:].mean(2) <= limits + 1e-12)
    n80 = np.zeros((len(logs), 4), int)
    drop = np.zeros_like(n80, float)
    initial = np.zeros_like(drop)
    for pos, task in enumerate(order):
        t0, t1 = 4 * pos, 4 * (pos + 1)
        hit = scores[:, t0:t1 + 1, task] >= 0.8
        n80[:, task] = np.where(hit.any(1), 16 * hit.argmax(1), -1)
        initial[:, task] = scores[:, t1, task]
        drop[:, task] = initial[:, task] - scores[:, t1:17, task].min(1)
    bwt = (scores[:, 16] - initial)[:, order[:3]].mean(1)
    if mode in ('narrow', 'separate', 'decay'):
        assert not drop.any() and not bwt.any()
    costs = {k: logs[0][k] for k in ('trainable', 'parameter_bytes', 'optimizer_bytes',
                                    'active_prediction', 'state_bytes', 'replay_bytes')}
    for log in logs:
        assert all(log[k] == v for k, v in costs.items())
    costs['replays_main_return'] = [sum(logs[0]['replay_count'][:16]),
                                    sum(logs[0]['replay_count'][16:])]
    for key in ('step_l2', 'infer_ms', 'learn_ms'):
        raw = np.array([r[key][:16] for r in logs])
        costs[key + '_median_p95'] = np.quantile(raw, [0.5, 0.95]).tolist()
        costs[key + '_mean_sum'] = float(raw.sum(1).mean())
    costs['nonzero_updates_mean'] = float(np.mean([np.count_nonzero(r['step_l2'][:16])
                                                   for r in logs]))
    passed = (n80 >= 0)
    cumulative = [((n80 <= b) & passed).sum(0).tolist() for b in range(0, 65, 16)]
    result = dict(order=order.tolist(), costs=costs, n80_minus_one_censored=n80.tolist(),
                  cumulative_n80=cumulative, mean_restricted_wait=np.where(passed, n80, 64).mean(0).tolist(),
                  id_matrix=scores[:, [4, 8, 12, 16, 20]].mean(0).tolist(),
                  hits_initial_end=(initial >= 0.8).sum(0).tolist(),
                  hits_final=(scores[:, 16] >= 0.8).sum(0).tolist(),
                  hits_all_final=int(np.sum((scores[:, 16] >= 0.8).all(1))),
                  first_before_after_return=scores[:, [16, 20], order[0]].mean(0).tolist(),
                  id_online_main=float(np.mean([r['correct'][:16] for r in logs]) / 16),
                  id_online_return=float(np.mean([r['correct'][16:] for r in logs]) / 16),
                  bwt=float(bwt.mean()), bwt_per_seed=bwt.tolist(),
                  drops=drop.mean(0).tolist(), worst_drop=float(drop.max(1).mean()),
                  final_by_band=bands.mean(0).tolist(), macro_by_band=bands.mean((0, 2)).tolist())
    return result, bands


def paired(delta: np.ndarray) -> dict:
    """Percentile interval on paired differences of means over 32 seeds."""
    rng = np.random.default_rng(4466)
    sampled = delta[rng.integers(len(delta), size=(10_000, len(delta)))].mean(1)
    return dict(delta=delta.mean(0).tolist(), ci95=np.quantile(sampled, [0.025, 0.975], axis=0).tolist())


def normalization_control(seeds: list[int]) -> dict:
    """Post hoc scale check. Same labels and readout, invert decay with known length."""
    max_error = 0.
    disagreements = 0
    rows = 0
    for seed in seeds:
        baseline, restored = study.Ridge('separate'), study.Ridge('decay')
        exams = [study.exam(seed, i) for i in range(4)]
        for t in range(4):
            train = study.stream(seed, t, 128)
            words = [train.take(slice(i, i + 16)) for i in range(0, 64, 16)]
            for i, batch in enumerate(words + [e[t] for e in exams]):
                x = baseline.design(t, batch.observed())
                y = restored.design(t, batch.observed())
                y[:, :-1] /= 0.9 ** (batch.length[:, None] - 1)
                max_error = max(max_error, float(np.abs(x - y).max()))
                if i < 4:
                    baseline.learn(t, x, batch.y)
                    restored.learn(t, y, batch.y)
                else:
                    rows += len(x)
                    disagreements += int((baseline.predict(t, x) != restored.predict(t, y)).sum())
    return dict(max_feature_error=max_error, exam_predictions=rows,
                changed_predictions=disagreements)


def main() -> None:
    paths = [study.RESULTS / f'readout_clear_{stage}.json' for stage in ('dev', 'eval')]
    dev, data = [json.loads(path.read_text()) for path in paths]
    assert dev['plan'] == data['plan'] == hashlib.sha256(study.PLAN.read_bytes()).hexdigest()
    assert dev['source'] == data['source'] == hashlib.sha256(Path(study.__file__).read_bytes()).hexdigest()
    assert [s['seed'] for s in data['streams']] == list(range(4500, 4532))
    assert [s['seed'] for s in dev['streams']] == list(range(4400, 4404))
    for s in data['streams']:
        train = [study.stream(s['seed'], t, 128) for t in range(4)]
        assert study.digest(train) == s['train_sha256']
        panels = [study.exam(s['seed'], i) for i in range(4)]
        assert s['panels'] == [study.panel_info(p, train) for p in panels]
        for mode in study.MODELS:
            for name, order in [('forward', [0, 1, 2, 3]), ('reverse', [3, 2, 1, 0])]:
                raw = s['runs'][name][mode]
                for t, pred in enumerate(raw['predictions']):
                    task = order[(t // 4) % 4]
                    start = 16 * (t % 4) + (64 if t >= 16 else 0)
                    y = train[task].y[start:start + 16]
                    assert len(pred) == len(y) == 16
                    assert all(0 <= int(a) < study.CLASSES[task] for a in pred)
                    assert raw['correct'][t] == (np.array(list(map(int, pred))) == y).sum()
        for mode in ('shared', 'narrow', 'separate', 'decay'):
            left, right = [s['runs'][k][mode] for k in ('forward', 'reverse')]
            assert left['id_correct']['16'] == right['id_correct']['16']
            assert left['ood_correct'] == right['ood_correct']
    result = dict(source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    result['posthoc_normalized_decay'] = normalization_control([s['seed'] for s in data['streams']])
    result['development'] = {}
    for m in ('separate', 'gru'):
        single = [[[r[str(j)][0] for j in (4, 16, 64, 256)] for r in s[m]['single']]
                  for s in dev['streams']]
        joint = [s[m]['joint']['16'] for s in dev['streams']]
        result['development'][m] = dict(single=(np.mean(single, 0) / 320).tolist(),
                                        joint=(np.mean(joint, 0) / 320).tolist())
    result['mean_nested_bound'] = np.mean([[p['binary_bound'] for p in s['panels']]
                                           for s in data['streams']], 0).tolist()
    result['mean_id_overlap_rate'] = (np.mean([s['panels'][0]['overlap'] for s in data['streams']], 0)
                                      / 320).tolist()
    result['mean_ma_bound_by_band'] = [np.mean([min(ma_bounds(i)) for i in range(lo, hi + 1)])
                                      for lo, hi in study.BANDS]
    for name in ('forward', 'reverse'):
        bands = {}
        result[name] = {}
        for mode in study.MODELS:
            fit, bands[mode] = summarize(data['streams'], name, mode)
            result[name][mode] = fit
            print(name, mode, np.round(np.asarray(fit['final_by_band']) * 100, 2).tolist(),
                  'macro', np.round(np.asarray(fit['macro_by_band']) * 100, 2).tolist(),
                  'BWT/drop', round(fit['bwt'], 4), round(fit['worst_drop'], 4),
                  'hits', fit['cumulative_n80'][-1])
        delta = bands['separate'] - bands['shared']
        result[name]['binary_private_minus_shared'] = paired(delta[:, :, 2:].mean(2))
        result[name]['separate_minus_decay'] = paired(bands['separate'] - bands['decay'])
        result[name]['separate_minus_narrow'] = paired(bands['separate'] - bands['narrow'])
        print(result[name]['binary_private_minus_shared'])
    (study.RESULTS / 'readout_clear_summary.json').write_text(
        json.dumps(result, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
