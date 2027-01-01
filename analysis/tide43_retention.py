"""E43A exploratory reanalysis of completed lessons from immutable real-action traces."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent/'results'
SOURCE = DATA/'tide43_stream.npz'
STATS = SOURCE.with_suffix('.json')
OUT = DATA/'tide43_retention.json'
ARMS = ('bank', 'solo', 'vote')
SEEDS = range(43101, 43119)
DEN = 43200
BUDGETS = np.arange(97)
STAGES = dict(early=slice(3), middle=slice(3, 6), late=slice(6, 9), all=slice(None))
DRAWS = 2500


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def bills(raw: dict, stats: dict) -> tuple:
    """Recount all paid and review bits from 18 journals independently of the scorer."""
    ledger = {k: np.zeros((len(SEEDS), 9, 6), dtype=int) for k in ARMS}
    sources = {}
    for i, seed in enumerate(SEEDS):
        path = DATA/'tide43_games'/f'{seed}.json'
        sources[path.name] = digest(path)
        assert stats['files'][str(seed)] == sources[path.name]
        stream = json.loads(path.read_bytes())
        assert stream['seed'] == seed
        for arm in ARMS:
            games = stream['arms'][arm]['games']
            assert len(games) == 21
            for g, game in enumerate(games):
                stage, offset = divmod(g, 7)
                review = offset == 6
                j = 3*stage + min(2, offset//2)
                assert game['idx'] == (stage if review else j) and game['review'] == review
                assert len(game['events']) == 8 and game['history'][-2:] == [100, 100]
                for e in game['events']:
                    assert not (review and e['buy'])
                    if review or e['buy']:
                        assert e['bit'] in (0, 1) and e['calls'] in (1, 2)
                        category = 3*int(review)
                        ledger[arm][i, j, category:category+3] += (1, e['act']==e['bit'], e['calls'])
                    else:
                        assert e['bit'] is None and e['calls'] == 0
    for arm, line in ledger.items():
        np.testing.assert_array_equal(line[:, :, 0], raw[arm]['paid'])
        assert np.all(line[:, :, 3] == np.tile([0, 0, 8], 3))
        paid, hits, calls, reviews, review_hits, other = line.sum((0, 1))
        saved = stats['ledger'][arm]
        assert [hits, paid] == saved['paid'] and [review_hits, reviews] == saved['review']
        assert calls+other == saved['calls']
    return ledger, sources


def consistent(past: np.ndarray, threshold: int) -> np.ndarray:
    """[...,9 closes,9 sources] -> [...,10] counts retained through each prefix."""
    reachable = np.tri(9, dtype=bool)
    ok = np.logical_and.accumulate(~reachable | (past >= threshold), axis=-2)
    counts = (ok & reachable).sum(-1)
    return np.concatenate((np.zeros_like(counts[..., :1]), counts), axis=-1)


def student_data(raw: dict, payments: np.ndarray) -> dict:
    """Check all 17 point scores per lesson, including carried-forward tails."""
    paid = raw['paid']
    hits, old = raw['hits'].sum(-1, dtype=np.int64), raw['old'].sum(-1, dtype=np.int64)
    assert hits.shape == (18, 9, 17) and old.shape == (18, 9, 9)
    assert np.all((paid >= 1) & (paid <= 8))
    assert np.all(np.where(np.arange(17)>=paid[..., None], hits==hits[..., -1:], True))
    np.testing.assert_array_equal(hits[..., -1], old.diagonal(axis1=1, axis2=2))
    assert np.all(hits[:, :, 0] < 75*432)
    fees = np.cumsum(paid+payments[:, :, 3], axis=1)
    np.testing.assert_array_equal(fees, np.cumsum(paid, axis=1)+8*(np.arange(1,10)//3))
    limit = (fees[:, :, None] <= BUDGETS).sum(1)
    floor = np.where(np.tri(9, dtype=bool), old, DEN).min(1)
    return dict(fees=fees, limit=limit, floor=floor, old=old, hits=hits, ledger=payments)


def counts(a: np.ndarray, b: np.ndarray) -> dict:
    """Strictly more, equal and strictly fewer, counting each student once."""
    return dict(more=int((a>b).sum()), equal=int((a==b).sum()), fewer=int((a<b).sum()))


def transfer(a: np.ndarray, b: np.ndarray) -> dict:
    """Average relative reduction given both attain and the comparator time is positive."""
    both = (a<17) & (b<17) & (b>0)
    return dict(eligible=int(both.sum()), total=a.size,
                mean=float(np.mean(1-a[both]/b[both])) if both.any() else None,
                faster=int((a<b).sum()), slower=int((a>b).sum()), tied=int((a==b).sum()),
                bank_only=int(((a<17)&(b==17)).sum()), control_only=int(((a==17)&(b<17)).sum()),
                neither=int(((a==17)&(b==17)).sum()))


def threshold_data(arms: dict, percent: int) -> tuple:
    """No look-ahead when counting skills for an intermediate payment prefix."""
    threshold = percent*432
    rows, summary = {}, {}
    for name, data in arms.items():
        hits = data['hits']
        passed = hits >= threshold
        stable = np.where(passed, 0, np.arange(1,18)).max(-1)
        first = np.where(passed, np.arange(17), 17).min(-1)
        kept = data['floor'] >= threshold
        durable = np.where(kept, stable, 17)
        prefix = consistent(data['old'], threshold)
        np.testing.assert_array_equal(prefix[:, -1], kept.sum(1))
        assert np.all(~kept | (stable < 17))
        rows[name] = dict(first=first, stable=stable, retained_time=durable, kept=kept, prefix=prefix)
        summary[name] = {}
        for k, ix in STAGES.items():
            subset = kept[:, ix]
            summary[name][k] = dict(reached=int((first[:, ix]<17).sum()),
                                    held=int((stable[:, ix]<17).sum()),
                                    retained=int(subset.sum()), all_retained=int(subset.all(1).sum()),
                                    minimum=int(subset.sum(1).min()), stable=float(stable[:, ix].mean()))
    for name in ARMS[1:]:
        summary[name]['contrasts'] = {k: {m: transfer(rows['bank'][m][:, ix], rows[name][m][:, ix])
                                          for m in ('first','stable','retained_time')}
                                      for k, ix in STAGES.items()}
    return rows, summary


def individual(arms: dict, rows: dict) -> dict:
    """Summarize paired billing and exact count dominance without treating lessons as IID."""
    result = {}
    for name, data in arms.items():
        line = data['ledger']
        result[name] = {}
        for i, seed in enumerate(SEEDS):
            end = data['hits'][i, :, -1]
            result[name][str(seed)] = dict(ledger=line[i].tolist(), full_cost=data['fees'][i].tolist(),
                prefix_retained=rows[name]['prefix'][i].tolist(), close=end.tolist(),
                least=data['floor'][i].tolist(), retained=rows[name]['kept'][i].tolist(),
                stable=rows[name]['stable'][i].tolist(), first=rows[name]['first'][i].tolist())
    return result


def dominance(arms: dict, rows: dict) -> dict:
    """Cost, review and achieved-skill comparisons for each comparator and each stage."""
    result = {}
    bank = arms['bank']
    for name in ARMS[1:]:
        other = arms[name]
        result[name] = {}
        for phase, ix in STAGES.items():
            a, b = (x['ledger'][:, ix].sum(1).T for x in (bank, other))
            saved = a[0]+a[3] < b[0]+b[3]
            train = a[1]*b[0] >= b[1]*a[0]
            review = a[4] >= b[4]
            passed, baseline = (rows[k]['kept'][:, ix] for k in ('bank', name))
            cover = passed.sum(1) >= baseline.sum(1)
            contains = (~baseline | passed).all(1)
            scores = bank['hits'][:, ix, -1].sum(1) >= other['hits'][:, ix, -1].sum(1)
            speed = rows['bank']['stable'][:, ix].sum(1) <= rows[name]['stable'][:, ix].sum(1)
            result[name][phase] = dict(
                cost=counts(a[0]+a[3], b[0]+b[3]), calls=counts(a[2]+a[5], b[2]+b[5]),
                retained=counts(passed.sum(1),baseline.sum(1)), saved_and_count=int((saved & cover).sum()),
                saved_and_superset=int((saved & contains).sum()),
                saved_and_superset_speed=int((saved & contains & speed).sum()),
                saved_and_close_review=int((saved & scores & review).sum()),
                saved_and_close_teaching=int((saved & scores & train).sum()),
                saved_and_all=int((saved & passed.all(1)).sum()),
                saved_and_joint=int((saved & contains & scores & review & train & speed).sum()))
        delta = (other['ledger'][:, :, 0]-bank['ledger'][:, :, 0]).reshape(18,3,3).sum(2)
        result[name]['both_middle_and_late'] = int((delta[:,1:] > 0).all(1).sum())
        result[name]['cumulative_after_stages'] = (delta.cumsum(1)>0).sum(0).tolist()
    return result


def trend(arms: dict) -> dict:
    result = {}
    for name,data in arms.items():
        stages = data['ledger'][:, :, 0].reshape(18, 3, 3).sum(2)
        result[name] = dict(teach=stages.sum(0).tolist(), total=(stages+8).sum(0).tolist(),
                            strictly_decreasing=int((np.diff(stages, axis=1)<0).all(1).sum()),
                            nonincreasing=int((np.diff(stages, axis=1)<=0).all(1).sum()),
                            late_cheaper=int((stages[:,2]<stages[:,0]).sum()),
                            late_above_middle=int((stages[:,2]>stages[:,1]).sum()))
    return result


def common_budget(arms: dict, rows: dict, raw: dict) -> dict:
    """Joint student/opening percentile intervals. Recompute the entire retention rule."""
    rng = np.random.default_rng(430321)
    people = rng.multinomial(18, np.full(18,1/18), size=DRAWS)
    boards = rng.multinomial(120, np.full(120,1/120), size=DRAWS)
    means, observed, result = {}, {}, {}
    for name,data in arms.items():
        maximum = data['limit']
        cover = np.take_along_axis(rows[name]['prefix'], maximum, 1)
        observed[name] = cover
        assert np.all(cover <= maximum) and (maximum[:, -1]==9).all()
        raw_old = raw[name]['old'].reshape(-1,120).astype(float)
        means[name] = []
        for i in range(0,DRAWS,100):
            old = (boards[i:i+100] @ raw_old.T).reshape(-1,18,9,9)
            regrade = consistent(old, 34560)
            take = np.take_along_axis(regrade, maximum[None], -1)
            means[name].append((take*people[i:i+100,:,None]).sum(1)/18.)
        means[name] = np.concatenate(means[name],axis=0)
        result[name] = dict(finished=maximum.sum(0).tolist(), retained=cover.sum(0).tolist(),
                            full_course=(maximum==9).sum(0).tolist())
    for name in ARMS[1:]:
        delta = observed['bank']-observed[name]
        ci = np.percentile(means['bank']-means[name], [2.5,97.5], axis=0)
        result[name]['bank_minus_control'] = dict(mean=delta.mean(0).tolist(),
            lo=ci[0].tolist(), hi=ci[1].tolist(), more=(delta>0).sum(0).tolist(),
            fewer=(delta<0).sum(0).tolist())
    return result


def main() -> None:
    stats = json.loads(STATS.read_bytes())
    assert stats['arrays']==digest(SOURCE)
    with np.load(SOURCE, allow_pickle=False) as z:
        raw = {k: {m:z[f'{k}_{m}'] for m in ('hits','old','paid')} for k in ARMS}
    ledger, inputs = bills(raw, stats)
    arms = {k:student_data(raw[k], ledger[k]) for k in ARMS}
    rows, summary = threshold_data(arms, 80)
    sweep = {}
    for t in range(75, 86):
        _, point = threshold_data(arms, t)
        for name in ARMS:
            data = point[name]['all']
            assert data['held'] == stats['sweep'][name][str(t)]['passed']
            assert abs(data['stable']-stats['sweep'][name][str(t)]['stable']) < 1.e-12
        sweep[str(t)] = point
    for name in ARMS[1:]:
        for stage in STAGES:
            value = summary[name]['contrasts'][stage]['stable']
            check = stats['transfer'][name][stage]
            assert abs(value['mean']-check['mean']) < 1.e-12 and value['eligible']==check['eligible']
    out = dict(thresholds=sweep, dominance=dominance(arms, rows), trend=trend(arms),
               ledger_fields=['teaching','teaching_correct','teaching_calls','review',
                              'review_correct','review_calls'],
               students=individual(arms, rows), common_budget=common_budget(arms, rows, raw),
               source={p.name:digest(p) for p in (Path(__file__), STATS, SOURCE)}, journals=inputs)
    if OUT.exists():
        assert out==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(out, f, indent=1, allow_nan=False)
    print(out['trend'], out['dominance'])


if __name__=='__main__':
    main()
