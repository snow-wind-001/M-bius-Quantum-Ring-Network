"""E25 post hoc comparisons. Fixed logged bills, alternative language keys, frozen queries."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from experiments.shoal_engine_score import (
    ARMS, BOOT, DATA, LIVE, OUT as PRIMARY, SEEDS, check, digest, exams, interval, load,
    summarize, trace,
)
from mqr.studies.shoal_loop import TEXTS, load as fresh
from mqr.studies.shoal_loop_views import PRIOR, VIEWS, load as seven

OUT = DATA/'shoal_engine_replay.json'


def worker(corpus: str) -> dict:
    data = json.loads(LIVE.read_text())
    streams = [data['streams'][str(s)] for s in SEEDS]
    primary = json.loads(PRIMARY.read_text())
    check(primary['parent'] == digest(LIVE), 'streams changed')
    panel, _ = exams(data)
    unseen = None
    if corpus == 'fresh':
        unseen = tuple(row[j:j+2] for row in TEXTS[:8] for j in range(0, 8, 2))
    original = load() | fresh()
    richer = seven()
    masks = np.array([[r['mode'] for r in stream['roles'][1:]] for stream in streams]) != 0
    signs = 1.-2.*np.array([[r['bits'] for r in stream['roles'][1:]] for stream in streams])
    if unseen is not None:
        signs = np.repeat(signs, 4, 2)
    rng = np.random.default_rng(25501)
    def weights(n: int) -> np.ndarray:
        return rng.multinomial(n, np.full(n, 1./n), BOOT)/n
    sw = weights(len(streams))
    bw = weights(192)
    point = panel[:, :, 0].mean(0)
    sheets = bw @ panel[:, :, 0]
    arms = {}
    for source in ARMS:
        choices = (source,) if source in ('joint', 'simple') else ('late', 'local')
        for name in choices:
            for views, keys in [('3', original), ('7', richer)]:
                rec = [trace(s, name, keys, unseen, source) for s in streams]
                arr = {k:np.stack([s[k] for s in rec]) for k in rec[0]}
                fee = arr['cost'].sum((1, 2, 3))+arr['warm']
                check(fee.tolist() == primary['ledger'][source]['per_student'], 'billing difference')
                arms[f'{source}_{name}_{views}'] = arr
                if source == name and views == '3':
                    check(arr['warm'].sum() == primary['ledger'][name]['teaching'], 'tuition')
    def compare(ref: str, names: list, mask: np.ndarray, n80: bool) -> dict:
        raw = dict(joint=arms[ref], **{name:arms[name] for name in names})
        report = summarize(raw, mask, np.ones_like(signs), signs, sw, sheets, point, full=n80)
        result = {}
        for name, metrics in report.items():
            result[ref if name == 'joint' else name] = dict(
                n80=metrics['n80'], hit=metrics['hit'], end_hit=metrics['end_hit'],
                exam=metrics['values']['exam'], first=metrics['values']['first'],
                online=metrics['values']['online'], reference_minus=metrics['joint_minus']['exam'],
                speed_difference=metrics['joint_minus'].get('n80'))
        return result
    results = {}
    for scope, who in [('all', np.ones_like(masks)), ('shared', masks), ('independent', ~masks)]:
        comparisons = {}
        for name in ARMS:
            baseline = f'{name}_{name}_3'
            comparisons[name] = compare(baseline, [f'{name}_{name}_7'], who, False)
        comparisons['own'] = compare('late_late_3', ['local_local_3'], who, True)
        for source in ('local', 'late'):
            for views in ('3', '7'):
                comparisons[source+views] = compare(f'{source}_late_{views}',
                                                     [f'{source}_local_{views}'], who, False)
        results[scope] = comparisons
    delta = arms['late_late_3']['cost']-arms['local_local_3']['cost']
    delta = delta.sum((1, 2, 3))
    results['billed_late_minus_local'] = interval(delta.mean(), sw @ delta)
    results['protected_checks'] = len(arms)*len(SEEDS)*3*signs.shape[-1]
    results['original_noninferior'] = bool(results['all']['own']['local_local_3']
                                           ['reference_minus'][1] >= -.03)
    return results


def main() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        names = ('old', 'fresh')
        result = dict(zip(names, pool.map(worker, names)))
    result.update(parent=digest(LIVE), original=digest(PRIMARY), views=digest(VIEWS),
                  old_views=digest(PRIOR))
    OUT.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    for name in names:
        print(name, result[name]['billed_late_minus_local'])
        print(result[name]['all']['own']['local_local_3'])
        print(result[name]['shared']['joint']['joint_joint_7'])


if __name__ == '__main__':
    main()
